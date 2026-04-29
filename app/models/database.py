"""
数据库模型层 - SQLAlchemy ORM模型
"""

from datetime import datetime
from typing import Dict, Any, Optional
from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Boolean,
    ForeignKey, Index, UniqueConstraint, Text, JSON
)
from sqlalchemy.orm import relationship, DeclarativeBase
from sqlalchemy.ext.mutable import MutableDict


class Base(DeclarativeBase):
    def to_dict(self) -> Dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}
    
    def update_from_dict(self, data: Dict[str, Any]):
        for key, value in data.items():
            if hasattr(self, key):
                setattr(self, key, value)


class User(Base):
    __tablename__ = "users"
    
    id = Column(String(64), primary_key=True)
    external_id = Column(String(256), nullable=True, index=True)
    username = Column(String(128), nullable=True)
    email = Column(String(256), nullable=True)
    
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    preferences = Column(MutableDict.as_mutable(JSON), default=dict)
    
    interactions = relationship("UserInteraction", back_populates="user", cascade="all, delete-orphan")
    ratings = relationship("UserRating", back_populates="user", cascade="all, delete-orphan")
    recommendations = relationship("Recommendation", back_populates="user", cascade="all, delete-orphan")
    
    __table_args__ = (
        Index("idx_user_external_id", "external_id"),
        Index("idx_user_created_at", "created_at"),
    )


class MusicTrack(Base):
    __tablename__ = "music_tracks"
    
    id = Column(String(128), primary_key=True)
    external_id = Column(String(256), nullable=True, index=True)
    source = Column(String(32), default="local")
    
    name = Column(String(512), nullable=False)
    artist = Column(String(512), nullable=True)
    album = Column(String(512), nullable=True)
    
    duration_ms = Column(Integer, nullable=True)
    preview_url = Column(String(1024), nullable=True)
    external_url = Column(String(1024), nullable=True)
    
    genres = Column(MutableDict.as_mutable(JSON), default=list)
    
    valence = Column(Float, nullable=True)
    energy = Column(Float, nullable=True)
    tempo = Column(Float, nullable=True)
    danceability = Column(Float, nullable=True)
    loudness = Column(Float, nullable=True)
    speechiness = Column(Float, nullable=True)
    acousticness = Column(Float, nullable=True)
    instrumentalness = Column(Float, nullable=True)
    liveness = Column(Float, nullable=True)
    
    popularity = Column(Integer, default=0)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    ratings = relationship("UserRating", back_populates="track", cascade="all, delete-orphan")
    
    __table_args__ = (
        Index("idx_track_source", "source"),
        Index("idx_track_valence", "valence"),
        Index("idx_track_energy", "energy"),
        Index("idx_track_popularity", "popularity"),
    )


class UserInteraction(Base):
    __tablename__ = "user_interactions"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    track_id = Column(String(128), ForeignKey("music_tracks.id", ondelete="CASCADE"), nullable=True, index=True)
    
    interaction_type = Column(String(32), nullable=False)
    emotion = Column(String(32), nullable=True)
    
    score = Column(Float, default=0.0)
    context = Column(MutableDict.as_mutable(JSON), default=dict)
    
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    user = relationship("User", back_populates="interactions")
    
    __table_args__ = (
        Index("idx_interaction_user_time", "user_id", "created_at"),
        Index("idx_interaction_track_time", "track_id", "created_at"),
        Index("idx_interaction_type", "interaction_type"),
    )


class UserRating(Base):
    __tablename__ = "user_ratings"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    track_id = Column(String(128), ForeignKey("music_tracks.id", ondelete="CASCADE"), nullable=False, index=True)
    
    rating = Column(Float, nullable=False)
    emotion = Column(String(32), nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    user = relationship("User", back_populates="ratings")
    track = relationship("MusicTrack", back_populates="ratings")
    
    __table_args__ = (
        UniqueConstraint("user_id", "track_id", name="uq_user_rating"),
        Index("idx_rating_user", "user_id"),
        Index("idx_rating_track", "track_id"),
    )


class Recommendation(Base):
    __tablename__ = "recommendations"
    
    id = Column(String(64), primary_key=True)
    user_id = Column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    
    emotion = Column(String(32), nullable=False)
    context = Column(MutableDict.as_mutable(JSON), default=dict)
    
    track_ids = Column(MutableDict.as_mutable(JSON), default=list)
    scores = Column(MutableDict.as_mutable(JSON), default=dict)
    
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    user = relationship("User", back_populates="recommendations")
    
    __table_args__ = (
        Index("idx_recommendation_user_time", "user_id", "created_at"),
        Index("idx_recommendation_emotion", "emotion"),
    )


class EmotionHistory(Base):
    __tablename__ = "emotion_history"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    
    emotion = Column(String(32), nullable=False)
    confidence = Column(Float, default=0.0)
    emotion_probabilities = Column(MutableDict.as_mutable(JSON), default=dict)
    
    valence = Column(Float, nullable=True)
    arousal = Column(Float, nullable=True)
    intensity = Column(Float, nullable=True)
    
    source = Column(String(32), default="camera")
    context = Column(MutableDict.as_mutable(JSON), default=dict)
    
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    __table_args__ = (
        Index("idx_emotion_user_time", "user_id", "created_at"),
        Index("idx_emotion_type", "emotion"),
    )


class RLState(Base):
    __tablename__ = "rl_states"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    
    state_key = Column(String(256), nullable=False, index=True)
    
    q_values = Column(MutableDict.as_mutable(JSON), default=dict)
    visit_counts = Column(MutableDict.as_mutable(JSON), default=dict)
    
    total_episodes = Column(Integer, default=0)
    total_reward = Column(Float, default=0.0)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    __table_args__ = (
        UniqueConstraint("user_id", "state_key", name="uq_rl_state"),
        Index("idx_rl_user", "user_id"),
    )


class CacheEntry(Base):
    __tablename__ = "cache_entries"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    cache_key = Column(String(512), nullable=False, unique=True, index=True)
    
    value = Column(Text, nullable=False)
    value_type = Column(String(32), default="json")
    
    expires_at = Column(DateTime, nullable=True, index=True)
    hit_count = Column(Integer, default=0)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    __table_args__ = (
        Index("idx_cache_expires", "expires_at"),
    )
