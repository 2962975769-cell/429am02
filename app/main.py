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
from app.services.emotion_detection import get_emotion_detector
from app.services.emotion_analysis import get_emotion_analyzer
from app.services.recommendation import get_recommendation_service
from app.services.reinforcement_learning import get_rl_service

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="基于情绪感知的智能音乐推荐系统"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    return HealthCheckResponse(
        status="healthy",
        version=settings.VERSION,
        timestamp=datetime.now()
    )


@app.post("/api/v1/emotion/detect", response_model=EmotionDetectionResponse)
async def detect_emotion(request: EmotionDetectionRequest):
    try:
        emotion_detector = get_emotion_detector()
        emotion_analyzer = get_emotion_analyzer()
        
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
async def generate_recommendation(request: MusicRecommendationRequest):
    try:
        recommendation_service = get_recommendation_service()
        emotion_analyzer = get_emotion_analyzer()
        rl_service = get_rl_service()
        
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
async def record_feedback(request: UserFeedbackRequest):
    try:
        recommendation_service = get_recommendation_service()
        rl_service = get_rl_service()
        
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
        
        history = recommendation_service.recommendation_history.get(
            request.recommendation_id
        )
        emotion = history.get("emotion") if history else "neutral"
        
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
async def get_emotion_trend():
    try:
        emotion_analyzer = get_emotion_analyzer()
        trend = emotion_analyzer.analyze_trend()
        return trend
    except Exception as e:
        logger.error(f"情绪趋势获取错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取情绪趋势失败: {str(e)}")


@app.get("/api/v1/stats/rl-stats")
async def get_rl_stats(user_id: Optional[str] = None):
    try:
        rl_service = get_rl_service()
        stats = rl_service.get_learning_stats(user_id)
        return stats
    except Exception as e:
        logger.error(f"RL统计获取错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取RL统计失败: {str(e)}")


@app.get("/api/v1/user/history/{user_id}")
async def get_user_history(user_id: str):
    try:
        recommendation_service = get_recommendation_service()
        history = recommendation_service.get_user_history(user_id)
        return history
    except Exception as e:
        logger.error(f"用户历史获取错误: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"获取用户历史失败: {str(e)}")


if __name__ == "__main__":
    logger.info(f"启动 {settings.PROJECT_NAME} v{settings.VERSION}")
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
