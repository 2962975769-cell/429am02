import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import uuid
import random
import numpy as np
from collections import defaultdict

from app.models.schemas import MusicTrack, MusicRecommendationResponse
from app.services.music_service import get_music_service
from app.config import settings

logger = logging.getLogger(__name__)


class CollaborativeFilteringRecommender:
    def __init__(self):
        self.user_item_matrix = defaultdict(dict)
        self.user_listening_history = defaultdict(list)
        self.user_preferences = defaultdict(lambda: defaultdict(float))
        self.item_popularity = defaultdict(int)
        self.emotion_to_items = defaultdict(list)
        
        self.min_similarity = 0.3
        self.max_history_items = 100
    
    def add_user_interaction(
        self,
        user_id: str,
        item_id: str,
        rating: float = 1.0,
        emotion: str = None
    ):
        self.user_item_matrix[user_id][item_id] = rating
        
        if len(self.user_listening_history[user_id]) >= self.max_history_items:
            self.user_listening_history[user_id].pop(0)
        self.user_listening_history[user_id].append(item_id)
        
        self.item_popularity[item_id] += 1
        
        if emotion:
            if item_id not in self.emotion_to_items[emotion]:
                self.emotion_to_items[emotion].append(item_id)
    
    def update_user_preferences(
        self,
        user_id: str,
        emotion: str,
        item_id: str,
        score: float
    ):
        self.user_preferences[user_id][f"{emotion}_{item_id}"] = score
    
    def calculate_user_similarity(self, user1_id: str, user2_id: str) -> float:
        user1_items = set(self.user_item_matrix[user1_id].keys())
        user2_items = set(self.user_item_matrix[user2_id].keys())
        
        common_items = user1_items.intersection(user2_items)
        
        if not common_items:
            return 0.0
        
        user1_ratings = np.array([self.user_item_matrix[user1_id][item] for item in common_items])
        user2_ratings = np.array([self.user_item_matrix[user2_id][item] for item in common_items])
        
        norm1 = np.linalg.norm(user1_ratings)
        norm2 = np.linalg.norm(user2_ratings)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = np.dot(user1_ratings, user2_ratings) / (norm1 * norm2)
        
        return max(0.0, min(1.0, similarity))
    
    def find_similar_users(self, target_user_id: str, top_n: int = 10) -> List[Tuple[str, float]]:
        similarities = []
        
        for user_id in self.user_item_matrix.keys():
            if user_id != target_user_id:
                similarity = self.calculate_user_similarity(target_user_id, user_id)
                if similarity >= self.min_similarity:
                    similarities.append((user_id, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]
    
    def get_user_based_recommendations(
        self,
        user_id: str,
        top_n: int = 10,
        exclude_history: bool = True
    ) -> List[Tuple[str, float]]:
        similar_users = self.find_similar_users(user_id)
        
        if not similar_users:
            return []
        
        recommendations = defaultdict(float)
        total_similarity = 0.0
        
        for similar_user, similarity in similar_users:
            total_similarity += similarity
            
            for item_id, rating in self.user_item_matrix[similar_user].items():
                if exclude_history and item_id in self.user_item_matrix[user_id]:
                    continue
                
                recommendations[item_id] += rating * similarity
        
        if total_similarity > 0:
            for item_id in recommendations:
                recommendations[item_id] /= total_similarity
        
        sorted_recommendations = sorted(
            recommendations.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_recommendations[:top_n]
    
    def get_popularity_based_recommendations(
        self,
        emotion: str = None,
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        if emotion and self.emotion_to_items[emotion]:
            emotion_items = self.emotion_to_items[emotion]
            sorted_items = sorted(
                emotion_items,
                key=lambda x: self.item_popularity.get(x, 0),
                reverse=True
            )
            
            max_popularity = max(self.item_popularity.values()) if self.item_popularity else 1
            
            return [
                (item_id, self.item_popularity.get(item_id, 0) / max_popularity)
                for item_id in sorted_items[:top_n]
            ]
        
        sorted_items = sorted(
            self.item_popularity.keys(),
            key=lambda x: self.item_popularity[x],
            reverse=True
        )
        
        max_popularity = self.item_popularity[sorted_items[0]] if sorted_items else 1
        
        return [
            (item_id, self.item_popularity[item_id] / max_popularity)
            for item_id in sorted_items[:top_n]
        ]
    
    def get_combined_recommendations(
        self,
        user_id: str = None,
        emotion: str = None,
        top_n: int = 10,
        user_based_weight: float = 0.4,
        popularity_weight: float = 0.3,
        emotion_weight: float = 0.3
    ) -> List[Tuple[str, float]]:
        all_recommendations = defaultdict(float)
        
        if user_id and user_based_weight > 0:
            user_recs = self.get_user_based_recommendations(user_id, top_n * 2)
            for item_id, score in user_recs:
                all_recommendations[item_id] += score * user_based_weight
        
        if popularity_weight > 0:
            pop_recs = self.get_popularity_based_recommendations(emotion, top_n * 2)
            for item_id, score in pop_recs:
                all_recommendations[item_id] += score * popularity_weight
        
        if emotion and emotion_weight > 0:
            if self.emotion_to_items[emotion]:
                emotion_items = self.emotion_to_items[emotion]
                for item_id in emotion_items[:top_n * 2]:
                    base_score = 0.5
                    if item_id in self.item_popularity:
                        max_pop = max(self.item_popularity.values())
                        base_score = self.item_popularity[item_id] / max_pop
                    all_recommendations[item_id] += base_score * emotion_weight
        
        sorted_recommendations = sorted(
            all_recommendations.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_recommendations[:top_n]


class RecommendationService:
    def __init__(self):
        self.cf_recommender = CollaborativeFilteringRecommender()
        self.music_service = get_music_service()
        self.recommendation_history = {}
    
    def generate_recommendation(
        self,
        emotion: str,
        music_criteria: Dict,
        user_id: str = None,
        track_count: int = 10
    ) -> MusicRecommendationResponse:
        recommendation_id = str(uuid.uuid4())
        
        music_tracks = self.music_service.get_tracks_by_emotion(
            emotion=emotion,
            music_criteria=music_criteria,
            limit=track_count
        )
        
        if user_id:
            cf_recommendations = self.cf_recommender.get_combined_recommendations(
                user_id=user_id,
                emotion=emotion,
                top_n=track_count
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
        
        self.recommendation_history[recommendation_id] = {
            "emotion": emotion,
            "user_id": user_id,
            "track_ids": [track.id for track in music_tracks],
            "tracks": music_tracks,
            "timestamp": datetime.now()
        }
        
        return MusicRecommendationResponse(
            success=True,
            emotion=emotion,
            tracks=music_tracks,
            timestamp=datetime.now(),
            recommendation_id=recommendation_id
        )
    
    def record_feedback(
        self,
        recommendation_id: str,
        track_id: str,
        action: str,
        user_id: str = None
    ) -> float:
        if recommendation_id not in self.recommendation_history:
            return 0.5
        
        recommendation_data = self.recommendation_history[recommendation_id]
        emotion = recommendation_data.get("emotion", "neutral")
        
        action_scores = {
            "like": 1.0,
            "dislike": 0.0,
            "skip": 0.2,
            "play_complete": 0.8
        }
        
        score = action_scores.get(action.lower(), 0.5)
        
        if user_id:
            self.cf_recommender.add_user_interaction(
                user_id=user_id,
                item_id=track_id,
                rating=score,
                emotion=emotion
            )
            
            self.cf_recommender.update_user_preferences(
                user_id=user_id,
                emotion=emotion,
                item_id=track_id,
                score=score
            )
        
        return score
    
    def get_user_history(self, user_id: str) -> Dict:
        return {
            "listening_history": self.cf_recommender.user_listening_history.get(user_id, []),
            "preferences": dict(self.cf_recommender.user_preferences.get(user_id, {})),
            "ratings": dict(self.cf_recommender.user_item_matrix.get(user_id, {}))
        }


_recommendation_service_instance = None


def get_recommendation_service() -> RecommendationService:
    global _recommendation_service_instance
    if _recommendation_service_instance is None:
        _recommendation_service_instance = RecommendationService()
    return _recommendation_service_instance
