"""
优化的协同过滤推荐算法
使用Scikit-learn进行高效的相似度计算和推荐
"""

import logging
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict
from datetime import datetime

from app.config import settings

logger = logging.getLogger(__name__)


try:
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import normalize
    from scipy.sparse import csr_matrix, lil_matrix
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("Scikit-learn not available, using fallback implementation")


class CollaborativeFilteringOptimized:
    def __init__(
        self,
        min_similarity: float = None,
        n_neighbors: int = None,
        use_knn: bool = True
    ):
        self.min_similarity = min_similarity or settings.CF_MIN_SIMILARITY
        self.n_neighbors = n_neighbors or settings.CF_NEIGHBORS_COUNT
        self.use_knn = use_knn and SKLEARN_AVAILABLE
        
        self.user_item_matrix: Dict[str, Dict[str, float]] = defaultdict(dict)
        self.item_user_matrix: Dict[str, List[str]] = defaultdict(list)
        
        self.user_index: Dict[str, int] = {}
        self.item_index: Dict[str, int] = {}
        self.index_user: Dict[int, str] = {}
        self.index_item: Dict[int, str] = {}
        
        self.sparse_matrix: Optional[csr_matrix] = None
        self.knn_model: Optional[NearestNeighbors] = None
        
        self._is_fitted = False
    
    def _build_indices(self):
        all_users = set(self.user_item_matrix.keys())
        all_items = set()
        
        for user_items in self.user_item_matrix.values():
            all_items.update(user_items.keys())
        
        self.user_index = {user: idx for idx, user in enumerate(sorted(all_users))}
        self.item_index = {item: idx for idx, item in enumerate(sorted(all_items))}
        self.index_user = {idx: user for user, idx in self.user_index.items()}
        self.index_item = {idx: item for item, idx in self.item_index.items()}
    
    def _build_sparse_matrix(self):
        if not self.user_index or not self.item_index:
            return None
        
        n_users = len(self.user_index)
        n_items = len(self.item_index)
        
        if n_users == 0 or n_items == 0:
            return None
        
        rows = []
        cols = []
        data = []
        
        for user, items in self.user_item_matrix.items():
            if user not in self.user_index:
                continue
            
            user_idx = self.user_index[user]
            for item, rating in items.items():
                if item not in self.item_index:
                    continue
                
                item_idx = self.item_index[item]
                rows.append(user_idx)
                cols.append(item_idx)
                data.append(rating)
        
        if not rows:
            return None
        
        self.sparse_matrix = csr_matrix(
            (data, (rows, cols)),
            shape=(n_users, n_items)
        )
        
        return self.sparse_matrix
    
    def _build_knn_model(self):
        if self.sparse_matrix is None:
            return
        
        if not SKLEARN_AVAILABLE:
            return
        
        n_samples = self.sparse_matrix.shape[0]
        actual_neighbors = min(self.n_neighbors, n_samples - 1)
        
        if actual_neighbors < 1:
            return
        
        self.knn_model = NearestNeighbors(
            n_neighbors=actual_neighbors + 1,
            metric='cosine',
            algorithm='brute'
        )
        self.knn_model.fit(self.sparse_matrix)
        
        logger.info(f"Built KNN model with {n_samples} users, {actual_neighbors} neighbors")
    
    def fit(self, rating_matrix: Dict[str, Dict[str, float]] = None):
        if rating_matrix:
            self.user_item_matrix = defaultdict(dict, rating_matrix)
        
        self._build_indices()
        self._build_sparse_matrix()
        
        if self.use_knn and self.sparse_matrix is not None:
            self._build_knn_model()
        
        self._is_fitted = True
        logger.info(f"CollaborativeFilteringOptimized fitted: {len(self.user_index)} users, {len(self.item_index)} items")
    
    def partial_fit(self, user_id: str, item_id: str, rating: float):
        self.user_item_matrix[user_id][item_id] = rating
        
        if item_id not in self.item_user_matrix:
            self.item_user_matrix[item_id] = []
        if user_id not in self.item_user_matrix[item_id]:
            self.item_user_matrix[item_id].append(user_id)
        
        self._is_fitted = False
    
    def calculate_user_similarity(
        self,
        user1_id: str,
        user2_id: str
    ) -> float:
        if not SKLEARN_AVAILABLE or self.sparse_matrix is None:
            return self._fallback_similarity(user1_id, user2_id)
        
        if user1_id not in self.user_index or user2_id not in self.user_index:
            return 0.0
        
        user1_idx = self.user_index[user1_id]
        user2_idx = self.user_index[user2_id]
        
        vec1 = self.sparse_matrix[user1_idx]
        vec2 = self.sparse_matrix[user2_idx]
        
        if vec1.nnz == 0 or vec2.nnz == 0:
            return 0.0
        
        similarity = cosine_similarity(vec1, vec2)[0][0]
        
        return max(0.0, min(1.0, similarity))
    
    def _fallback_similarity(self, user1_id: str, user2_id: str) -> float:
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
    
    def find_similar_users(
        self,
        target_user_id: str,
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        if not self._is_fitted:
            self.fit()
        
        if self.use_knn and self.knn_model and target_user_id in self.user_index:
            return self._knn_similar_users(target_user_id, top_n)
        
        return self._brute_force_similar_users(target_user_id, top_n)
    
    def _knn_similar_users(
        self,
        target_user_id: str,
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        if not SKLEARN_AVAILABLE or self.knn_model is None:
            return []
        
        if target_user_id not in self.user_index:
            return []
        
        user_idx = self.user_index[target_user_id]
        user_vec = self.sparse_matrix[user_idx]
        
        n_neighbors = min(top_n + 1, self.knn_model.n_neighbors)
        
        distances, indices = self.knn_model.kneighbors(user_vec, n_neighbors=n_neighbors)
        
        similarities = []
        for i, idx in enumerate(indices[0]):
            neighbor_id = self.index_user.get(idx)
            if neighbor_id and neighbor_id != target_user_id:
                similarity = 1 - distances[0][i]
                if similarity >= self.min_similarity:
                    similarities.append((neighbor_id, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]
    
    def _brute_force_similar_users(
        self,
        target_user_id: str,
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        if target_user_id not in self.user_item_matrix:
            return []
        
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
        similar_users = self.find_similar_users(user_id, top_n=self.n_neighbors)
        
        if not similar_users:
            return []
        
        user_history = set(self.user_item_matrix[user_id].keys()) if exclude_history else set()
        
        item_scores: Dict[str, float] = defaultdict(float)
        item_weights: Dict[str, float] = defaultdict(float)
        
        for similar_user, similarity in similar_users:
            for item_id, rating in self.user_item_matrix[similar_user].items():
                if exclude_history and item_id in user_history:
                    continue
                
                item_scores[item_id] += rating * similarity
                item_weights[item_id] += similarity
        
        recommendations = []
        for item_id, score_sum in item_scores.items():
            weight_sum = item_weights[item_id]
            if weight_sum > 0:
                normalized_score = score_sum / weight_sum
                recommendations.append((item_id, normalized_score))
        
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:top_n]
    
    def get_item_based_recommendations(
        self,
        item_id: str,
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        if not self._is_fitted:
            self.fit()
        
        if item_id not in self.item_user_matrix:
            return []
        
        co_occurrence: Dict[str, int] = defaultdict(int)
        
        for user_id in self.item_user_matrix[item_id]:
            for other_item in self.user_item_matrix[user_id]:
                if other_item != item_id:
                    co_occurrence[other_item] += 1
        
        if not co_occurrence:
            return []
        
        max_count = max(co_occurrence.values())
        recommendations = [
            (item, count / max_count)
            for item, count in sorted(co_occurrence.items(), key=lambda x: x[1], reverse=True)
        ]
        
        return recommendations[:top_n]
    
    def get_popularity_based_recommendations(
        self,
        top_n: int = 10
    ) -> List[Tuple[str, float]]:
        item_popularity: Dict[str, int] = defaultdict(int)
        
        for user_items in self.user_item_matrix.values():
            for item_id in user_items:
                item_popularity[item_id] += 1
        
        if not item_popularity:
            return []
        
        max_popularity = max(item_popularity.values())
        
        recommendations = [
            (item_id, popularity / max_popularity)
            for item_id, popularity in sorted(
                item_popularity.items(),
                key=lambda x: x[1],
                reverse=True
            )
        ]
        
        return recommendations[:top_n]
    
    def get_matrix_stats(self) -> Dict[str, Any]:
        return {
            "n_users": len(self.user_index),
            "n_items": len(self.item_index),
            "n_ratings": sum(len(items) for items in self.user_item_matrix.values()),
            "is_fitted": self._is_fitted,
            "using_sklearn": SKLEARN_AVAILABLE,
            "using_knn": self.use_knn and self.knn_model is not None,
            "sparse_density": (
                self.sparse_matrix.nnz / (self.sparse_matrix.shape[0] * self.sparse_matrix.shape[1])
                if self.sparse_matrix is not None else 0.0
            )
        }


class HybridRecommender:
    def __init__(
        self,
        cf_optimizer: CollaborativeFilteringOptimized = None
    ):
        self.cf = cf_optimizer or CollaborativeFilteringOptimized()
        
        self.weights = {
            "user_based": 0.4,
            "item_based": 0.3,
            "popularity": 0.2,
            "emotion": 0.1
        }
    
    def generate_recommendations(
        self,
        user_id: str = None,
        emotion: str = None,
        top_n: int = 10,
        emotion_item_ids: List[str] = None
    ) -> List[Tuple[str, float]]:
        all_scores: Dict[str, float] = defaultdict(float)
        
        if user_id:
            user_recs = self.cf.get_user_based_recommendations(user_id, top_n * 2)
            for item_id, score in user_recs:
                all_scores[item_id] += score * self.weights["user_based"]
            
            history_items = list(self.cf.user_item_matrix.get(user_id, {}).keys())
            if history_items:
                last_item = history_items[-1]
                item_recs = self.cf.get_item_based_recommendations(last_item, top_n * 2)
                for item_id, score in item_recs:
                    all_scores[item_id] += score * self.weights["item_based"]
        
        pop_recs = self.cf.get_popularity_based_recommendations(top_n * 2)
        for item_id, score in pop_recs:
            all_scores[item_id] += score * self.weights["popularity"]
        
        if emotion_item_ids:
            emotion_weight = self.weights["emotion"]
            for item_id in emotion_item_ids:
                if item_id in all_scores:
                    all_scores[item_id] += emotion_weight
                else:
                    all_scores[item_id] = emotion_weight
        
        sorted_recommendations = sorted(
            all_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_recommendations[:top_n]
    
    def update_weights(self, new_weights: Dict[str, float]):
        self.weights.update(new_weights)
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in self.weights.items()}
