"""
Redis缓存服务
用于缓存热门推荐、用户画像等数据
"""

import json
import logging
import hashlib
from typing import Any, Dict, List, Optional, TypeVar, Generic
from datetime import datetime, timedelta
from contextlib import contextmanager
from functools import wraps

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    redis = None
    REDIS_AVAILABLE = False

from app.config import settings

logger = logging.getLogger(__name__)

T = TypeVar('T')


class CacheKey:
    @staticmethod
    def user_profile(user_id: str) -> str:
        return f"user:profile:{user_id}"
    
    @staticmethod
    def user_ratings(user_id: str) -> str:
        return f"user:ratings:{user_id}"
    
    @staticmethod
    def user_recommendations(user_id: str, emotion: str = None) -> str:
        if emotion:
            return f"recs:user:{user_id}:emotion:{emotion}"
        return f"recs:user:{user_id}"
    
    @staticmethod
    def popular_recommendations(emotion: str = None) -> str:
        if emotion:
            return f"recs:popular:emotion:{emotion}"
        return f"recs:popular"
    
    @staticmethod
    def emotion_trend(user_id: str) -> str:
        return f"emotion:trend:{user_id}"
    
    @staticmethod
    def rl_state(user_id: str, state_key: str) -> str:
        return f"rl:state:{user_id}:{state_key}"
    
    @staticmethod
    def music_track(track_id: str) -> str:
        return f"music:track:{track_id}"
    
    @staticmethod
    def similar_users(user_id: str) -> str:
        return f"similar:users:{user_id}"
    
    @staticmethod
    def custom(prefix: str, *parts) -> str:
        key_parts = [prefix] + list(parts)
        return ":".join(key_parts)


class CacheService:
    def __init__(
        self,
        redis_url: str = None,
        default_ttl: int = 300,
        use_fallback: bool = True
    ):
        self.redis_url = redis_url or getattr(settings, 'REDIS_URL', None)
        self.default_ttl = default_ttl
        self.use_fallback = use_fallback
        
        self.redis_client = None
        self._fallback_cache: Dict[str, Dict[str, Any]] = {}
        self._is_initialized = False
        self._using_redis = False
    
    def initialize(self):
        if self._is_initialized:
            return
        
        if REDIS_AVAILABLE and self.redis_url:
            try:
                self.redis_client = redis.from_url(
                    self.redis_url,
                    encoding="utf-8",
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5
                )
                
                self.redis_client.ping()
                self._using_redis = True
                logger.info("Redis cache initialized successfully")
            except Exception as e:
                logger.warning(f"Failed to connect to Redis: {e}")
                if self.use_fallback:
                    logger.info("Using in-memory fallback cache")
                else:
                    raise
        else:
            if self.use_fallback:
                logger.info("Redis not available, using in-memory fallback cache")
            else:
                raise RuntimeError("Redis not available and fallback disabled")
        
        self._is_initialized = True
    
    def _serialize(self, value: Any) -> str:
        if isinstance(value, (str, int, float, bool, type(None))):
            return json.dumps({"__type__": "primitive", "value": value})
        return json.dumps(value)
    
    def _deserialize(self, value: str) -> Any:
        try:
            data = json.loads(value)
            if isinstance(data, dict) and data.get("__type__") == "primitive":
                return data.get("value")
            return data
        except (json.JSONDecodeError, TypeError):
            return value
    
    def get(self, key: str) -> Optional[Any]:
        if not self._is_initialized:
            self.initialize()
        
        if self._using_redis and self.redis_client:
            try:
                value = self.redis_client.get(key)
                if value is not None:
                    return self._deserialize(value)
            except Exception as e:
                logger.warning(f"Redis get error: {e}")
        
        if key in self._fallback_cache:
            entry = self._fallback_cache[key]
            if entry["expires_at"] and datetime.utcnow() > entry["expires_at"]:
                del self._fallback_cache[key]
                return None
            entry["hit_count"] += 1
            return entry["value"]
        
        return None
    
    def set(
        self,
        key: str,
        value: Any,
        ttl: int = None
    ) -> bool:
        if not self._is_initialized:
            self.initialize()
        
        ttl = ttl or self.default_ttl
        serialized = self._serialize(value)
        
        if self._using_redis and self.redis_client:
            try:
                if ttl > 0:
                    self.redis_client.setex(key, ttl, serialized)
                else:
                    self.redis_client.set(key, serialized)
                return True
            except Exception as e:
                logger.warning(f"Redis set error: {e}")
        
        expires_at = None
        if ttl > 0:
            expires_at = datetime.utcnow() + timedelta(seconds=ttl)
        
        self._fallback_cache[key] = {
            "value": value,
            "expires_at": expires_at,
            "hit_count": 0,
            "created_at": datetime.utcnow()
        }
        
        return True
    
    def delete(self, key: str) -> bool:
        if not self._is_initialized:
            self.initialize()
        
        deleted = False
        
        if self._using_redis and self.redis_client:
            try:
                self.redis_client.delete(key)
                deleted = True
            except Exception as e:
                logger.warning(f"Redis delete error: {e}")
        
        if key in self._fallback_cache:
            del self._fallback_cache[key]
            deleted = True
        
        return deleted
    
    def exists(self, key: str) -> bool:
        if not self._is_initialized:
            self.initialize()
        
        if self._using_redis and self.redis_client:
            try:
                return bool(self.redis_client.exists(key))
            except Exception as e:
                logger.warning(f"Redis exists error: {e}")
        
        if key in self._fallback_cache:
            entry = self._fallback_cache[key]
            if entry["expires_at"] and datetime.utcnow() > entry["expires_at"]:
                del self._fallback_cache[key]
                return False
            return True
        
        return False
    
    def expire(self, key: str, ttl: int) -> bool:
        if not self._is_initialized:
            self.initialize()
        
        if self._using_redis and self.redis_client:
            try:
                return bool(self.redis_client.expire(key, ttl))
            except Exception as e:
                logger.warning(f"Redis expire error: {e}")
        
        if key in self._fallback_cache:
            self._fallback_cache[key]["expires_at"] = datetime.utcnow() + timedelta(seconds=ttl)
            return True
        
        return False
    
    def get_ttl(self, key: str) -> Optional[int]:
        if not self._is_initialized:
            self.initialize()
        
        if self._using_redis and self.redis_client:
            try:
                ttl = self.redis_client.ttl(key)
                return ttl if ttl >= 0 else None
            except Exception as e:
                logger.warning(f"Redis ttl error: {e}")
        
        if key in self._fallback_cache:
            entry = self._fallback_cache[key]
            if entry["expires_at"]:
                remaining = (entry["expires_at"] - datetime.utcnow()).total_seconds()
                return int(remaining) if remaining > 0 else None
            return None
        
        return None
    
    def increment(self, key: str, amount: int = 1) -> Optional[int]:
        if not self._is_initialized:
            self.initialize()
        
        if self._using_redis and self.redis_client:
            try:
                return self.redis_client.incrby(key, amount)
            except Exception as e:
                logger.warning(f"Redis increment error: {e}")
        
        if key in self._fallback_cache:
            current = self._fallback_cache[key]["value"]
            if isinstance(current, (int, float)):
                new_value = current + amount
                self._fallback_cache[key]["value"] = new_value
                return int(new_value)
        
        return None
    
    def clear_fallback_cache(self):
        self._fallback_cache.clear()
        logger.info("In-memory fallback cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        stats = {
            "using_redis": self._using_redis,
            "fallback_cache_size": len(self._fallback_cache),
            "initialized": self._is_initialized
        }
        
        if self._using_redis and self.redis_client:
            try:
                info = self.redis_client.info()
                stats["redis"] = {
                    "version": info.get("redis_version"),
                    "connected_clients": info.get("connected_clients"),
                    "used_memory_human": info.get("used_memory_human"),
                    "total_commands_processed": info.get("total_commands_processed")
                }
            except Exception as e:
                stats["redis_error"] = str(e)
        
        return stats


def cached(
    key_prefix: str,
    ttl: int = 300,
    key_builder=None
):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            cache_service = get_cache_service()
            
            if key_builder:
                cache_key = key_builder(*args, **kwargs)
            else:
                cache_parts = [key_prefix] + [str(a) for a in args]
                for k, v in sorted(kwargs.items()):
                    cache_parts.append(f"{k}:{v}")
                cache_key = ":".join(cache_parts)
            
            cached_result = cache_service.get(cache_key)
            if cached_result is not None:
                logger.debug(f"Cache hit: {cache_key}")
                return cached_result
            
            result = await func(*args, **kwargs)
            
            cache_service.set(cache_key, result, ttl)
            logger.debug(f"Cache set: {cache_key}")
            
            return result
        
        return wrapper
    return decorator


_cache_service_instance: Optional[CacheService] = None


def get_cache_service() -> CacheService:
    global _cache_service_instance
    if _cache_service_instance is None:
        _cache_service_instance = CacheService()
        _cache_service_instance.initialize()
    return _cache_service_instance
