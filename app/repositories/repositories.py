"""
数据访问层 - 各个实体的Repository
"""

import logging
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from collections import defaultdict

from sqlalchemy.orm import Session
from sqlalchemy import select, func, and_, or_, desc, text

from app.repositories.base import BaseRepository
from app.models.database import (
    User, MusicTrack, UserInteraction, UserRating,
    Recommendation, EmotionHistory, RLState
)

logger = logging.getLogger(__name__)


class UserRepository(BaseRepository[User]):
    def __init__(self, session: Session):
        super().__init__(session, User)
    
    def get_by_external_id(self, external_id: str) -> Optional[User]:
        stmt = select(User).where(User.external_id == external_id)
        result = self.session.execute(stmt)
        return result.scalar_one_or_none()
    
    def get_or_create(self, user_id: str, **kwargs) -> User:
        user = self.get_by_id(user_id)
        if not user:
            user = self.create(id=user_id, **kwargs)
        return user
    
    def update_preferences(self, user_id: str, preferences: Dict[str, Any]) -> Optional[User]:
        user = self.get_by_id(user_id)
        if user:
            current_prefs = user.preferences or {}
            current_prefs.update(preferences)
            user.preferences = current_prefs
            self.session.flush()
        return user


class MusicTrackRepository(BaseRepository[MusicTrack]):
    def __init__(self, session: Session):
        super().__init__(session, MusicTrack)
    
    def get_by_external_id(self, external_id: str, source: str = "spotify") -> Optional[MusicTrack]:
        stmt = select(MusicTrack).where(
            and_(
                MusicTrack.external_id == external_id,
                MusicTrack.source == source
            )
        )
        result = self.session.execute(stmt)
        return result.scalar_one_or_none()
    
    def get_or_create(self, track_id: str, **kwargs) -> MusicTrack:
        track = self.get_by_id(track_id)
        if not track:
            track = self.create(id=track_id, **kwargs)
        return track
    
    def search_by_emotion_criteria(
        self,
        valence_range: tuple = (0.0, 1.0),
        energy_range: tuple = (0.0, 1.0),
        genres: List[str] = None,
        limit: int = 50
    ) -> List[MusicTrack]:
        conditions = [
            MusicTrack.valence.between(valence_range[0], valence_range[1]),
            MusicTrack.energy.between(energy_range[0], energy_range[1])
        ]
        
        if genres:
            genre_conditions = []
            for genre in genres:
                genre_conditions.append(MusicTrack.genres.op('@>')(f'["{genre}"]'))
            if genre_conditions:
                    conditions.append(or_(*genre_conditions))
        
        stmt = (
            select(MusicTrack)
            .where(and_(*conditions))
            .order_by(desc(MusicTrack.popularity))
            .limit(limit)
        )
        
        result = self.session.execute(stmt)
        return result.scalars().all()
    
    def get_popular(self, limit: int = 100) -> List[MusicTrack]:
        stmt = (
            select(MusicTrack)
            .order_by(desc(MusicTrack.popularity))
            .limit(limit)
        )
        result = self.session.execute(stmt)
        return result.scalars().all()
    
    def update_popularity(self, track_id: str, increment: int = 1) -> Optional[MusicTrack]:
        track = self.get_by_id(track_id)
        if track:
            track.popularity = (track.popularity or 0) + increment
            self.session.flush()
        return track


class UserInteractionRepository(BaseRepository[UserInteraction]):
    def __init__(self, session: Session):
        super().__init__(session, UserInteraction)
    
    def get_by_user(
        self,
        user_id: str,
        limit: int = 100,
        days: int = None
    ) -> List[UserInteraction]:
        conditions = [UserInteraction.user_id == user_id]
        
        if days:
            cutoff = datetime.utcnow() - timedelta(days=days)
            conditions.append(UserInteraction.created_at >= cutoff)
        
        stmt = (
            select(UserInteraction)
            .where(and_(*conditions))
            .order_by(desc(UserInteraction.created_at))
            .limit(limit)
        )
        
        result = self.session.execute(stmt)
        return result.scalars().all()
    
    def get_recent_interactions(
        self,
        user_id: str,
        interaction_types: List[str] = None,
        limit: int = 50
    ) -> List[UserInteraction]:
        conditions = [UserInteraction.user_id == user_id]
        
        if interaction_types:
            conditions.append(UserInteraction.interaction_type.in_(interaction_types))
        
        stmt = (
            select(UserInteraction)
            .where(and_(*conditions))
            .order_by(desc(UserInteraction.created_at))
            .limit(limit)
        )
        
        result = self.session.execute(stmt)
        return result.scalars().all()
    
    def get_user_track_interaction_count(
        self,
        user_id: str,
        track_id: str
    ) -> int:
        stmt = (
            select(func.count())
            .select_from(UserInteraction)
            .where(and_(
                UserInteraction.user_id == user_id,
                UserInteraction.track_id == track_id
            ))
        )
        result = self.session.execute(stmt)
        return result.scalar() or 0


class UserRatingRepository(BaseRepository[UserRating]):
    def __init__(self, session: Session):
        super().__init__(session, UserRating)
    
    def get_user_rating(self, user_id: str, track_id: str) -> Optional[UserRating]:
        stmt = select(UserRating).where(
            and_(
                UserRating.user_id == user_id,
                UserRating.track_id == track_id
            )
        )
        result = self.session.execute(stmt)
        return result.scalar_one_or_none()
    
    def get_user_ratings(
        self,
        user_id: str,
        limit: int = 100
    ) -> List[UserRating]:
        stmt = (
            select(UserRating)
            .where(UserRating.user_id == user_id)
            .order_by(desc(UserRating.updated_at))
            .limit(limit)
        )
        result = self.session.execute(stmt)
        return result.scalars().all()
    
    def get_all_user_ratings(self, user_id: str) -> Dict[str, float]:
        ratings = self.get_user_ratings(user_id, limit=10000)
        return {r.track_id: r.rating for r in ratings}
    
    def set_rating(
        self,
        user_id: str,
        track_id: str,
        rating: float,
        emotion: str = None
    ) -> UserRating:
        existing = self.get_user_rating(user_id, track_id)
        
        if existing:
            existing.rating = rating
            if emotion:
                existing.emotion = emotion
            self.session.flush()
            return existing
        
        return self.create(
            user_id=user_id,
            track_id=track_id,
            rating=rating,
            emotion=emotion
        )
    
    def get_rating_matrix(self) -> Dict[str, Dict[str, float]]:
        stmt = select(UserRating)
        result = self.session.execute(stmt)
        ratings = result.scalars().all()
        
        matrix = defaultdict(dict)
        for r in ratings:
            matrix[r.user_id][r.track_id] = r.rating
        
        return dict(matrix)


class RecommendationRepository(BaseRepository[Recommendation]):
    def __init__(self, session: Session):
        super().__init__(session, Recommendation)
    
    def get_by_user(
        self,
        user_id: str,
        limit: int = 20
    ) -> List[Recommendation]:
        stmt = (
            select(Recommendation)
            .where(Recommendation.user_id == user_id)
            .order_by(desc(Recommendation.created_at))
            .limit(limit)
        )
        result = self.session.execute(stmt)
        return result.scalars().all()
    
    def get_recent_by_emotion(
        self,
        emotion: str,
        limit: int = 10
    ) -> List[Recommendation]:
        stmt = (
            select(Recommendation)
            .where(Recommendation.emotion == emotion)
            .order_by(desc(Recommendation.created_at))
            .limit(limit)
        )
        result = self.session.execute(stmt)
        return result.scalars().all()


class EmotionHistoryRepository(BaseRepository[EmotionHistory]):
    def __init__(self, session: Session):
        super().__init__(session, EmotionHistory)
    
    def get_user_history(
        self,
        user_id: str,
        limit: int = 100,
        days: int = None
    ) -> List[EmotionHistory]:
        conditions = [EmotionHistory.user_id == user_id]
        
        if days:
            cutoff = datetime.utcnow() - timedelta(days=days)
            conditions.append(EmotionHistory.created_at >= cutoff)
        
        stmt = (
            select(EmotionHistory)
            .where(and_(*conditions))
            .order_by(desc(EmotionHistory.created_at))
            .limit(limit)
        )
        
        result = self.session.execute(stmt)
        return result.scalars().all()
    
    def get_dominant_emotion(
        self,
        user_id: str,
        hours: int = 24
    ) -> Optional[str]:
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        
        stmt = (
            select(
                EmotionHistory.emotion,
                func.count(EmotionHistory.id).label('count')
            )
            .where(and_(
                EmotionHistory.user_id == user_id,
                EmotionHistory.created_at >= cutoff
            ))
            .group_by(EmotionHistory.emotion)
            .order_by(desc(text('count')))
            .limit(1)
        )
        
        result = self.session.execute(stmt)
        row = result.fetchone()
        if row:
            return row[0]
        return None
    
    def get_emotion_statistics(
        self,
        user_id: str,
        days: int = 7
    ) -> Dict[str, int]:
        cutoff = datetime.utcnow() - timedelta(days=days)
        
        stmt = (
            select(
                EmotionHistory.emotion,
                func.count(EmotionHistory.id).label('count')
            )
            .where(and_(
                EmotionHistory.user_id == user_id,
                EmotionHistory.created_at >= cutoff
            ))
            .group_by(EmotionHistory.emotion)
        )
        
        result = self.session.execute(stmt)
        return {row[0]: row[1] for row in result.fetchall()}


class RLStateRepository(BaseRepository[RLState]):
    def __init__(self, session: Session):
        super().__init__(session, RLState)
    
    def get_by_state_key(
        self,
        user_id: str,
        state_key: str
    ) -> Optional[RLState]:
        stmt = select(RLState).where(
            and_(
                RLState.user_id == user_id,
                RLState.state_key == state_key
            )
        )
        result = self.session.execute(stmt)
        return result.scalar_one_or_none()
    
    def get_or_create(
        self,
        user_id: str,
        state_key: str
    ) -> RLState:
        state = self.get_by_state_key(user_id, state_key)
        if not state:
            state = self.create(
                user_id=user_id,
                state_key=state_key
            )
        return state
    
    def update_q_values(
        self,
        user_id: str,
        state_key: str,
        action: str,
        q_value: float
    ) -> RLState:
        state = self.get_or_create(user_id, state_key)
        
        q_values = state.q_values or {}
        q_values[action] = q_value
        state.q_values = q_values
        
        visit_counts = state.visit_counts or {}
        visit_counts[action] = visit_counts.get(action, 0) + 1
        state.visit_counts = visit_counts
        
        self.session.flush()
        return state
    
    def get_q_value(
        self,
        user_id: str,
        state_key: str,
        action: str
    ) -> float:
        state = self.get_by_state_key(user_id, state_key)
        if state and state.q_values:
            return state.q_values.get(action, 0.0)
        return 0.0
    
    def get_all_q_values(
        self,
        user_id: str,
        state_key: str
    ) -> Dict[str, float]:
        state = self.get_by_state_key(user_id, state_key)
        if state:
            return state.q_values or {}
        return {}
