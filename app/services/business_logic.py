"""
重构后的业务逻辑服务层
集成Repository模式、缓存和优化的推荐算法
"""

import logging
import uuid
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime
from collections import defaultdict

from sqlalchemy.orm import Session

from app.models.schemas import (
    MusicTrack, MusicRecommendationResponse,
    EmotionEnum
)
from app.models.database import (
    User, MusicTrack as DBUser, UserRating,
    UserInteraction, Recommendation, EmotionHistory, RLState
)
from app.repositories.repositories import (
    UserRepository, MusicTrackRepository, UserRatingRepository,
    UserInteractionRepository, RecommendationRepository,
    EmotionHistoryRepository, RLStateRepository
)
from app.services.recommendation_optimized import (
    CollaborativeFilteringOptimized, HybridRecommender
)
from app.services.cache import CacheService, CacheKey, get_cache_service
from app.services.music_service import get_music_service
from app.config import settings

logger = logging.getLogger(__name__)


class UserService:
    def __init__(self, session: Session):
        self.session = session
        self.user_repo = UserRepository(session)
        self.cache = get_cache_service()
    
    def get_or_create_user(self, user_id: str, **kwargs) -> User:
        cache_key = CacheKey.user_profile(user_id)
        
        cached = self.cache.get(cache_key)
        if cached:
            return User(**cached)
        
        user = self.user_repo.get_or_create(user_id, **kwargs)
        
        self.cache.set(cache_key, user.to_dict(), ttl=settings.CACHE_USER_TTL)
        
        return user
    
    def update_user_preferences(self, user_id: str, preferences: Dict[str, Any]):
        user = self.user_repo.update_preferences(user_id, preferences)
        
        if user:
            cache_key = CacheKey.user_profile(user_id)
            self.cache.delete(cache_key)
        
        return user
    
    def get_user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        cache_key = CacheKey.user_profile(user_id)
        
        cached = self.cache.get(cache_key)
        if cached:
            return cached
        
        user = self.user_repo.get_by_id(user_id)
        if user:
            profile = user.to_dict()
            self.cache.set(cache_key, profile, ttl=settings.CACHE_USER_TTL)
            return profile
        
        return None


class RatingService:
    def __init__(self, session: Session):
        self.session = session
        self.rating_repo = UserRatingRepository(session)
        self.cache = get_cache_service()
    
    def set_rating(
        self,
        user_id: str,
        track_id: str,
        rating: float,
        emotion: str = None
    ) -> UserRating:
        rating_obj = self.rating_repo.set_rating(user_id, track_id, rating, emotion)
        
        cache_key = CacheKey.user_ratings(user_id)
        self.cache.delete(cache_key)
        
        return rating_obj
    
    def get_user_ratings(self, user_id: str) -> Dict[str, float]:
        cache_key = CacheKey.user_ratings(user_id)
        
        cached = self.cache.get(cache_key)
        if cached:
            return cached
        
        ratings = self.rating_repo.get_all_user_ratings(user_id)
        
        self.cache.set(cache_key, ratings, ttl=settings.CACHE_USER_TTL)
        
        return ratings
    
    def get_rating_matrix(self) -> Dict[str, Dict[str, float]]:
        return self.rating_repo.get_rating_matrix()


class InteractionService:
    def __init__(self, session: Session):
        self.session = session
        self.interaction_repo = UserInteractionRepository(session)
        self.cache = get_cache_service()
    
    def record_interaction(
        self,
        user_id: str,
        track_id: str,
        interaction_type: str,
        emotion: str = None,
        score: float = None,
        context: Dict = None
    ):
        self.interaction_repo.create(
            user_id=user_id,
            track_id=track_id,
            interaction_type=interaction_type,
            emotion=emotion,
            score=score,
            context=context or {}
        )
        
        cache_key = CacheKey.user_profile(user_id)
        self.cache.delete(cache_key)
    
    def get_user_interactions(
        self,
        user_id: str,
        limit: int = 100,
        days: int = None
    ) -> List[Dict]:
        interactions = self.interaction_repo.get_by_user(user_id, limit, days)
        return [i.to_dict() for i in interactions]


class RecommendationServiceV2:
    def __init__(self, session: Session):
        self.session = session
        
        self.user_repo = UserRepository(session)
        self.rating_repo = UserRatingRepository(session)
        self.track_repo = MusicTrackRepository(session)
        self.rec_repo = RecommendationRepository(session)
        self.emotion_repo = EmotionHistoryRepository(session)
        self.rl_repo = RLStateRepository(session)
        
        self.cache = get_cache_service()
        self.music_service = get_music_service()
        
        self.cf_optimizer: Optional[CollaborativeFilteringOptimized] = None
        self.hybrid_recommender: Optional[HybridRecommender] = None
        
        self._initialized = False
    
    def _initialize_cf(self):
        if self._initialized:
            return
        
        self.cf_optimizer = CollaborativeFilteringOptimized(
            min_similarity=settings.CF_MIN_SIMILARITY,
            n_neighbors=settings.CF_NEIGHBORS_COUNT
        )
        
        rating_matrix = self.rating_repo.get_rating_matrix()
        self.cf_optimizer.fit(rating_matrix)
        
        self.hybrid_recommender = HybridRecommender(self.cf_optimizer)
        
        self._initialized = True
        logger.info("CollaborativeFilteringOptimized initialized from database")
    
    def _refresh_cf(self):
        self._initialized = False
        self._initialize_cf()
    
    def generate_recommendation(
        self,
        emotion: str,
        music_criteria: Dict,
        user_id: str = None,
        track_count: int = 10
    ) -> MusicRecommendationResponse:
        if not self._initialized:
            self._initialize_cf()
        
        recommendation_id = str(uuid.uuid4())
        
        cache_key = CacheKey.user_recommendations(user_id, emotion) if user_id else None
        if cache_key:
            cached = self.cache.get(cache_key)
            if cached:
                logger.debug(f"Cache hit for recommendations: {cache_key}")
                return MusicRecommendationResponse(**cached)
        
        music_tracks = self.music_service.get_tracks_by_emotion(
            emotion=emotion,
            music_criteria=music_criteria,
            limit=track_count * 2
        )
        
        emotion_track_ids = [t.id for t in music_tracks]
        
        if user_id and self.hybrid_recommender:
            user_exists = self.user_repo.exists(user_id)
            
            if user_exists:
                cf_recommendations = self.hybrid_recommender.generate_recommendations(
                    user_id=user_id,
                    emotion=emotion,
                    top_n=track_count,
                    emotion_item_ids=emotion_track_ids
                )
                
                if cf_recommendations:
                    cf_tracks = []
                    for item_id, score in cf_recommendations:
                        track = self.music_service.get_track_by_id(item_id)
                        if track:
                            cf_tracks.append(track)
                    
                    if cf_tracks:
                        half_count = track_count // 2
                        music_tracks = cf_tracks[:half_count] + music_tracks[:track_count - half_count]
        
        selected_tracks = music_tracks[:track_count]
        
        rec = self.rec_repo.create(
            id=recommendation_id,
            user_id=user_id,
            emotion=emotion,
            track_ids=[t.id for t in selected_tracks],
            scores=[getattr(t, 'recommendation_score', 0.5) for t in selected_tracks]
        )
        
        response = MusicRecommendationResponse(
            success=True,
            emotion=emotion,
            tracks=selected_tracks,
            timestamp=datetime.now(),
            recommendation_id=recommendation_id
        )
        
        if cache_key:
            self.cache.set(
                cache_key,
                response.model_dump(),
                ttl=settings.CACHE_RECOMMENDATION_TTL
            )
        
        return response
    
    def record_feedback(
        self,
        recommendation_id: str,
        track_id: str,
        action: str,
        user_id: str = None
    ) -> float:
        recommendation = self.rec_repo.get_by_id(recommendation_id)
        
        emotion = recommendation.emotion if recommendation else "neutral"
        
        action_scores = {
            "like": 1.0,
            "dislike": 0.0,
            "skip": 0.2,
            "play_complete": 0.8
        }
        
        score = action_scores.get(action.lower(), 0.5)
        
        if user_id:
            self.user_repo.get_or_create(user_id)
            
            self.rating_repo.set_rating(user_id, track_id, score, emotion)
            
            interaction_type = action.lower()
            self.rating_repo.session.flush()
            
            from app.repositories.repositories import UserInteractionRepository
            interaction_repo = UserInteractionRepository(self.session)
            interaction_repo.create(
                user_id=user_id,
                track_id=track_id,
                interaction_type=interaction_type,
                emotion=emotion,
                score=score
            )
            
            user_cache_key = CacheKey.user_profile(user_id)
            self.cache.delete(user_cache_key)
            
            ratings_cache_key = CacheKey.user_ratings(user_id)
            self.cache.delete(ratings_cache_key)
            
            self._refresh_cf()
        
        return score
    
    def get_popular_recommendations(
        self,
        emotion: str = None,
        limit: int = 10
    ) -> List[Dict]:
        cache_key = CacheKey.popular_recommendations(emotion)
        
        cached = self.cache.get(cache_key)
        if cached:
            return cached
        
        if emotion:
            recs = self.rec_repo.get_recent_by_emotion(emotion, limit)
        else:
            tracks = self.track_repo.get_popular(limit)
            recs = [{"track": t.to_dict()} for t in tracks]
        
        result = [
            r.to_dict() if hasattr(r, 'to_dict') else r
            for r in recs
        ]
        
        self.cache.set(cache_key, result, ttl=settings.CACHE_POPULAR_TTL)
        
        return result
    
    def get_similar_users(self, user_id: str, top_n: int = 10) -> List[Tuple[str, float]]:
        if not self._initialized:
            self._initialize_cf()
        
        cache_key = CacheKey.similar_users(user_id)
        
        cached = self.cache.get(cache_key)
        if cached:
            return [(u, float(s)) for u, s in cached]
        
        similar = self.cf_optimizer.find_similar_users(user_id, top_n)
        
        self.cache.set(cache_key, similar, ttl=settings.CACHE_DEFAULT_TTL)
        
        return similar
    
    def get_stats(self) -> Dict[str, Any]:
        if not self._initialized:
            self._initialize_cf()
        
        return {
            "collaborative_filtering": self.cf_optimizer.get_matrix_stats(),
            "cache_stats": self.cache.get_stats()
        }


class EmotionHistoryService:
    def __init__(self, session: Session):
        self.session = session
        self.emotion_repo = EmotionHistoryRepository(session)
        self.cache = get_cache_service()
    
    def record_emotion(
        self,
        user_id: str,
        emotion: str,
        confidence: float,
        emotion_probabilities: Dict[str, float],
        valence: float = None,
        arousal: float = None,
        intensity: float = None,
        source: str = "camera",
        context: Dict = None
    ) -> EmotionHistory:
        record = self.emotion_repo.create(
            user_id=user_id,
            emotion=emotion,
            confidence=confidence,
            emotion_probabilities=emotion_probabilities,
            valence=valence,
            arousal=arousal,
            intensity=intensity,
            source=source,
            context=context or {}
        )
        
        cache_key = CacheKey.emotion_trend(user_id)
        self.cache.delete(cache_key)
        
        return record
    
    def get_user_emotion_trend(self, user_id: str, hours: int = 24) -> Dict[str, Any]:
        cache_key = CacheKey.emotion_trend(user_id)
        
        cached = self.cache.get(cache_key)
        if cached:
            return cached
        
        dominant = self.emotion_repo.get_dominant_emotion(user_id, hours)
        stats = self.emotion_repo.get_emotion_statistics(user_id, days=7)
        history = self.emotion_repo.get_user_history(user_id, limit=50)
        
        trend = {
            "dominant_emotion": dominant,
            "statistics": stats,
            "recent_history": [h.to_dict() for h in history[:10]],
            "total_records": len(history)
        }
        
        self.cache.set(cache_key, trend, ttl=settings.CACHE_DEFAULT_TTL)
        
        return trend


class RLServiceV2:
    def __init__(self, session: Session):
        self.session = session
        self.rl_repo = RLStateRepository(session)
        self.cache = get_cache_service()
        
        self.learning_rate = settings.REINFORCEMENT_LEARNING_LEARNING_RATE
        self.discount_factor = settings.REINFORCEMENT_LEARNING_DISCOUNT_FACTOR
        
        self.action_to_genres = {
            "high_energy_upbeat": ["pop", "dance", "electronic", "upbeat"],
            "low_energy_calm": ["ambient", "classical", "piano", "acoustic"],
            "moderate_varied": ["indie", "r&b", "chill", "lo-fi"],
            "intense_aggressive": ["rock", "metal", "punk", "rap"],
            "melancholic_slow": ["blues", "melancholy", "slow"],
            "energetic_positive": ["disco", "funk", "soul"]
        }
        
        self.emotion_to_actions = {
            "happy": ["high_energy_upbeat", "moderate_varied", "energetic_positive"],
            "sad": ["low_energy_calm", "melancholic_slow", "moderate_varied"],
            "angry": ["intense_aggressive", "high_energy_upbeat", "moderate_varied"],
            "surprised": ["high_energy_upbeat", "moderate_varied", "energetic_positive"],
            "fearful": ["low_energy_calm", "moderate_varied"],
            "disgusted": ["low_energy_calm", "moderate_varied", "melancholic_slow"],
            "neutral": ["moderate_varied", "low_energy_calm", "high_energy_upbeat"]
        }
        
        self.exploration_rate = 0.1
        self.min_exploration_rate = 0.01
        self.exploration_decay = 0.995
    
    def _get_state_key(self, emotion: str, user_id: str = None) -> str:
        parts = [emotion]
        if user_id:
            parts.append(user_id[:8])
        return "_".join(parts)
    
    def get_recommended_genres(
        self,
        emotion: str,
        user_id: str = None
    ) -> Tuple[List[str], str]:
        import numpy as np
        
        state_key = self._get_state_key(emotion, user_id)
        available_actions = self.emotion_to_actions.get(emotion, ["moderate_varied"])
        
        if np.random.random() < self.exploration_rate:
            selected_action = np.random.choice(available_actions)
        else:
            q_values = self.rl_repo.get_all_q_values(user_id, state_key)
            
            if q_values:
                action_values = {a: q_values.get(a, 0.0) for a in available_actions}
                selected_action = max(action_values.keys(), key=lambda a: action_values[a])
            else:
                selected_action = np.random.choice(available_actions)
        
        recommended_genres = self.action_to_genres.get(selected_action, ["pop", "chill"])
        
        return recommended_genres, selected_action
    
    def record_feedback(
        self,
        emotion: str,
        action: str,
        feedback_action: str,
        user_id: str = None
    ) -> float:
        reward_map = {
            "like": 1.0,
            "play_complete": 0.5,
            "no_feedback": 0.0,
            "skip": -0.5,
            "dislike": -1.0
        }
        
        reward = reward_map.get(feedback_action, 0.0)
        state_key = self._get_state_key(emotion, user_id)
        
        current_q = self.rl_repo.get_q_value(user_id, state_key, action)
        
        new_q = current_q + self.learning_rate * (reward - current_q)
        
        self.rl_repo.update_q_values(user_id, state_key, action, new_q)
        
        self.exploration_rate = max(
            self.min_exploration_rate,
            self.exploration_rate * self.exploration_decay
        )
        
        return reward
    
    def get_stats(self, user_id: str = None) -> Dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "exploration_rate": self.exploration_rate,
            "user_id": user_id
        }
