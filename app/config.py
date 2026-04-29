import os
from pydantic_settings import BaseSettings
from typing import List, Optional


class Settings(BaseSettings):
    PROJECT_NAME: str = "情绪感知音乐伴侣"
    VERSION: str = "2.0.0"
    API_PREFIX: str = "/api/v1"
    
    SPOTIFY_CLIENT_ID: Optional[str] = None
    SPOTIFY_CLIENT_SECRET: Optional[str] = None
    SPOTIFY_REDIRECT_URI: Optional[str] = "http://localhost:8000/callback"
    
    EMOTION_CLASSES: List[str] = [
        "happy", "sad", "angry", "surprised", "fearful", "disgusted", "neutral"
    ]
    
    EMOTION_TO_MUSIC_MAPPING: dict = {
        "happy": ["pop", "dance", "electronic", "upbeat"],
        "sad": ["acoustic", "piano", "slow", "melancholy"],
        "angry": ["rock", "metal", "punk", "energetic"],
        "surprised": ["pop", "electronic", "varied"],
        "fearful": ["ambient", "calming", "meditation"],
        "disgusted": ["classical", "jazz", "instrumental"],
        "neutral": ["chill", "lo-fi", "easy listening"]
    }
    
    RECOMMENDATION_LIST_SIZE: int = 10
    REINFORCEMENT_LEARNING_LEARNING_RATE: float = 0.1
    REINFORCEMENT_LEARNING_DISCOUNT_FACTOR: float = 0.95
    
    FACE_CASCADE_PATH: str = "app/models/haarcascade_frontalface_default.xml"
    EMOTION_MODEL_PATH: str = "app/models/emotion_model.h5"
    
    CAMERA_INDEX: int = 0
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480
    
    DATABASE_URL: str = "sqlite:///./data/music_app.db"
    
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_TIMEOUT: int = 30
    DB_ECHO: bool = False
    
    REDIS_URL: Optional[str] = None
    CACHE_DEFAULT_TTL: int = 300
    CACHE_USER_TTL: int = 600
    CACHE_RECOMMENDATION_TTL: int = 120
    CACHE_POPULAR_TTL: int = 600
    
    CF_MIN_SIMILARITY: float = 0.3
    CF_NEIGHBORS_COUNT: int = 20
    CF_RECOMMENDATIONS_COUNT: int = 50
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
