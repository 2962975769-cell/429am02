from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class EmotionEnum(str, Enum):
    happy = "happy"
    sad = "sad"
    angry = "angry"
    surprised = "surprised"
    fearful = "fearful"
    disgusted = "disgusted"
    neutral = "neutral"


class EmotionDetectionRequest(BaseModel):
    image_base64: Optional[str] = None
    use_camera: bool = True


class EmotionDetectionResponse(BaseModel):
    success: bool
    emotion: EmotionEnum
    confidence: float
    emotions: Dict[str, float]
    timestamp: datetime


class MusicTrack(BaseModel):
    id: str
    name: str
    artist: str
    album: str
    duration_ms: int
    preview_url: Optional[str] = None
    external_url: Optional[str] = None
    genres: List[str] = []
    valence: Optional[float] = None
    energy: Optional[float] = None
    tempo: Optional[float] = None


class MusicRecommendationRequest(BaseModel):
    emotion: EmotionEnum
    user_id: Optional[str] = None
    track_count: int = 10
    include_history: bool = True


class MusicRecommendationResponse(BaseModel):
    success: bool
    emotion: EmotionEnum
    tracks: List[MusicTrack]
    timestamp: datetime
    recommendation_id: str


class UserFeedbackRequest(BaseModel):
    recommendation_id: str
    track_id: str
    action: str  # "like", "dislike", "skip"
    user_id: Optional[str] = None


class UserFeedbackResponse(BaseModel):
    success: bool
    message: str
    new_recommendation_score: float


class UserProfile(BaseModel):
    user_id: str
    preferred_genres: List[str] = []
    listening_history: List[str] = []
    emotion_preferences: Dict[str, Dict[str, float]] = {}
    created_at: datetime
    updated_at: datetime


class HealthCheckResponse(BaseModel):
    status: str
    version: str
    timestamp: datetime
