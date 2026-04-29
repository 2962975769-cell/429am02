"""
情绪感知音乐伴侣 - FastAPI主应用
集成数据库持久化、缓存和优化的推荐算法
"""

import os
import sys
import logging
from datetime import datetime
from typing import Optional
import base64
import numpy as np
import cv2

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
import uvicorn

from app.config import settings
from app.models.schemas import (
    EmotionDetectionRequest,
    EmotionDetectionResponse,
    MusicRecommendationRequest,
    MusicRecommendationResponse,
    UserFeedbackRequest,
    UserFeedbackResponse,
    HealthCheckResponse,
    EmotionEnum
)
from app.models.session import get_db, get_db_manager
from app.services.emotion_detection import get_emotion_detector
from app.services.emotion_analysis import get_emotion_analyzer
from app.services.business_logic import (
    RecommendationServiceV2, UserService,
    EmotionHistoryService, RLServiceV2
)
from app.services.cache import get_cache_service

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="基于情绪感知的智能音乐推荐系统 - 支持数据库持久化、缓存和优化的推荐算法"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    logger.info("Starting up the application...")
    
    try:
        db_manager = get_db_manager()
        db_manager.initialize()
        
        if db_manager.test_connection():
            logger.info("Database connection successful")
        else:
            logger.warning("Database connection test failed")
    except Exception as e:
        logger.error(f"Database initialization error: {e}")
    
    try:
        cache = get_cache_service()
        cache.initialize()
        logger.info("Cache service initialized")
    except Exception as e:
        logger.error(f"Cache initialization error: {e}")
    
    try:
        emotion_detector = get_emotion_detector()
        emotion_detector.initialize()
        logger.info("Emotion detector initialized")
    except Exception as e:
        logger.error(f"Emotion detector initialization error: {e}")
    
    logger.info(f"{settings.PROJECT_NAME} v{settings.VERSION} started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down the application...")
    
    try:
        db_manager = get_db_manager()
        db_manager.dispose()
        logger.info("Database connections disposed")
    except Exception as e:
        logger.error(f"Shutdown error: {e}")


@app.get("/health", response_model=HealthCheckResponse)
async def health_check(db: Session = Depends(get_db)):
    db_status = "healthy"
    cache_status = "healthy"
    
    try:
        from sqlalchemy import text
        db.execute(text("SELECT 1"))
    except Exception as e:
        logger.warning(f"Health check - database error: {e}")
        db_status = "unhealthy"
    
    try:
        cache = get_cache_service()
        cache_stats = cache.get_stats()
    except Exception as e:
        logger.warning(f"Health check - cache error: {e}")
        cache_status = "unhealthy"
    
    return HealthCheckResponse(
        status="healthy" if db_status == "healthy" and cache_status == "healthy" else "degraded",
        version=settings.VERSION,
        timestamp=datetime.now()
    )


@app.get("/api/v1/health/detailed")
async def detailed_health_check():
    try:
        db_manager = get_db_manager()
        db_stats = db_manager.test_connection()
        
        cache = get_cache_service()
        cache_stats = cache.get_stats()
        
        return {
            "status": "healthy",
            "version": settings.VERSION,
            "timestamp": datetime.now(),
            "database": {
                "connected": db_stats,
                "url": settings.DATABASE_URL.replace("://", "://***:***@")
            },
            "cache": cache_stats
        }
    except Exception as e:
        logger.error(f"Detailed health check error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/emotion/detect", response_model=EmotionDetectionResponse)
async def detect_emotion(
    request: EmotionDetectionRequest,
    db: Session = Depends(get_db)
):
    try:
        emotion_detector = get_emotion_detector()
        emotion_analyzer = get_emotion_analyzer()
        emotion_history_service = EmotionHistoryService(db)
        
        if request.use_camera:
            cap = cv2.VideoCapture(settings.CAMERA_INDEX)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.FRAME_HEIGHT)
            
            if not cap.isOpened():
                raise HTTPException(status_code=500, detail="无法打开摄像头")
            
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                raise HTTPException(status_code=500, detail="无法读取摄像头画面")
        
        elif request.image_base64:
            try:
                img_data = base64.b64decode(request.image_base64)
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is None:
                    raise HTTPException(status_code=400, detail="无法解码图像数据")
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"图像解码失败: {str(e)}")
        
        else:
            raise HTTPException(
                status_code=400,
                detail="必须提供use_camera=True或image_base64"
            )
        
        detection_result = emotion_detector.detect_emotion_from_frame(frame)
        
        if not detection_result.get("success", False):
            return EmotionDetectionResponse(
                success=False,
                emotion=EmotionEnum.neutral,
                confidence=0.0,
                emotions={e: 0.0 for e in settings.EMOTION_CLASSES},
                timestamp=datetime.now()
            )
        
        analysis_result = emotion_analyzer.get_combined_analysis(detection_result)
        
        try:
            emotion_history_service.record_emotion(
                user_id=None,
                emotion=analysis_result["primary_emotion"],
                confidence=analysis_result["confidence"],
                emotion_probabilities=analysis_result["emotion_probabilities"],
                valence=analysis_result["emotion_dimensions"].get("valence"),
                arousal=analysis_result["emotion_dimensions"].get("arousal"),
                intensity=analysis_result.get("emotion_intensity"),
                source="camera"
            )
        except Exception as e:
            logger.warning(f"Failed to record emotion history: {e}")
        
        return EmotionDetectionResponse(
            success=True,
            emotion=analysis_result["primary_emotion"],
            confidence=analysis_result["confidence"],
            emotions=analysis_result["emotion_probabilities"],
            timestamp=analysis_result["timestamp"]
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"情绪检测错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"情绪检测失败: {str(e)}")


@app.post("/api/v1/recommendation/generate", response_model=MusicRecommendationResponse)
async def generate_recommendation(
    request: MusicRecommendationRequest,
    db: Session = Depends(get_db)
):
    try:
        recommendation_service = RecommendationServiceV2(db)
        emotion_analyzer = get_emotion_analyzer()
        rl_service = RLServiceV2(db)
        
        music_criteria = emotion_analyzer.get_music_criteria(request.emotion.value)
        
        rl_genres, selected_action = rl_service.get_recommended_genres(
            emotion=request.emotion.value,
            user_id=request.user_id
        )
        
        if rl_genres:
            music_criteria["genres"] = rl_genres
        
        recommendation = recommendation_service.generate_recommendation(
            emotion=request.emotion.value,
            music_criteria=music_criteria,
            user_id=request.user_id,
            track_count=request.track_count
        )
        
        return recommendation
    
    except Exception as e:
        logger.error(f"推荐生成错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"推荐生成失败: {str(e)}")


@app.post("/api/v1/recommendation/feedback", response_model=UserFeedbackResponse)
async def record_feedback(
    request: UserFeedbackRequest,
    db: Session = Depends(get_db)
):
    try:
        recommendation_service = RecommendationServiceV2(db)
        rl_service = RLServiceV2(db)
        
        if request.action not in ["like", "dislike", "skip", "play_complete"]:
            raise HTTPException(
                status_code=400,
                detail="无效的反馈类型，必须是: like, dislike, skip, play_complete"
            )
        
        cf_score = recommendation_service.record_feedback(
            recommendation_id=request.recommendation_id,
            track_id=request.track_id,
            action=request.action,
            user_id=request.user_id
        )
        
        from app.repositories.repositories import RecommendationRepository
        rec_repo = RecommendationRepository(db)
        recommendation = rec_repo.get_by_id(request.recommendation_id)
        emotion = recommendation.emotion if recommendation else "neutral"
        
        rl_service.record_feedback(
            emotion=emotion,
            action="moderate_varied",
            feedback_action=request.action,
            user_id=request.user_id
        )
        
        return UserFeedbackResponse(
            success=True,
            message=f"反馈已记录: {request.action}",
            new_recommendation_score=cf_score
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"反馈记录错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"反馈记录失败: {str(e)}")


@app.get("/api/v1/stats/emotion-trend")
async def get_emotion_trend(
    user_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    try:
        emotion_analyzer = get_emotion_analyzer()
        memory_trend = emotion_analyzer.analyze_trend()
        
        if user_id:
            emotion_history_service = EmotionHistoryService(db)
            db_trend = emotion_history_service.get_user_emotion_trend(user_id)
            return {
                "memory_based": memory_trend,
                "database_based": db_trend
            }
        
        return memory_trend
    except Exception as e:
        logger.error(f"情绪趋势获取错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取情绪趋势失败: {str(e)}")


@app.get("/api/v1/stats/rl-stats")
async def get_rl_stats(
    user_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    try:
        rl_service = RLServiceV2(db)
        stats = rl_service.get_stats(user_id)
        
        from app.services.reinforcement_learning import get_rl_service
        legacy_rl = get_rl_service()
        legacy_stats = legacy_rl.get_learning_stats(user_id)
        
        return {
            "v2_database_based": stats,
            "legacy_memory_based": legacy_stats
        }
    except Exception as e:
        logger.error(f"RL统计获取错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取RL统计失败: {str(e)}")


@app.get("/api/v1/stats/recommendation")
async def get_recommendation_stats(
    db: Session = Depends(get_db)
):
    try:
        recommendation_service = RecommendationServiceV2(db)
        stats = recommendation_service.get_stats()
        return stats
    except Exception as e:
        logger.error(f"推荐统计获取错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取推荐统计失败: {str(e)}")


@app.get("/api/v1/user/history/{user_id}")
async def get_user_history(
    user_id: str,
    db: Session = Depends(get_db)
):
    try:
        user_service = UserService(db)
        profile = user_service.get_user_profile(user_id)
        
        from app.repositories.repositories import UserRatingRepository, UserInteractionRepository
        rating_repo = UserRatingRepository(db)
        interaction_repo = UserInteractionRepository(db)
        
        ratings = rating_repo.get_user_ratings(user_id)
        interactions = interaction_repo.get_by_user(user_id)
        
        return {
            "profile": profile,
            "ratings": [r.to_dict() for r in ratings],
            "interactions": [i.to_dict() for i in interactions]
        }
    except Exception as e:
        logger.error(f"用户历史获取错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取用户历史失败: {str(e)}")


@app.get("/api/v1/recommendation/popular")
async def get_popular_recommendations(
    emotion: Optional[str] = None,
    limit: int = 10,
    db: Session = Depends(get_db)
):
    try:
        recommendation_service = RecommendationServiceV2(db)
        popular = recommendation_service.get_popular_recommendations(emotion, limit)
        return {
            "emotion": emotion,
            "recommendations": popular,
            "count": len(popular)
        }
    except Exception as e:
        logger.error(f"热门推荐获取错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取热门推荐失败: {str(e)}")


@app.post("/api/v1/user/create")
async def create_user(
    user_id: str,
    username: Optional[str] = None,
    email: Optional[str] = None,
    db: Session = Depends(get_db)
):
    try:
        user_service = UserService(db)
        user = user_service.get_or_create_user(
            user_id,
            username=username,
            email=email
        )
        return {
            "success": True,
            "user": user.to_dict()
        }
    except Exception as e:
        logger.error(f"用户创建错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"创建用户失败: {str(e)}")


if __name__ == "__main__":
    logger.info(f"启动 {settings.PROJECT_NAME} v{settings.VERSION}")
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
