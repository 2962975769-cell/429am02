from typing import Dict, List, Tuple, Optional
from datetime import datetime
import numpy as np
import logging

logger = logging.getLogger(__name__)


class EmotionAnalyzer:
    def __init__(self, emotion_classes: List[str] = None):
        from app.config import settings
        
        self.emotion_classes = emotion_classes or settings.EMOTION_CLASSES
        
        self.emotion_dimensions = {
            "happy": {"valence": 0.8, "arousal": 0.7},
            "sad": {"valence": 0.2, "arousal": 0.3},
            "angry": {"valence": 0.2, "arousal": 0.9},
            "surprised": {"valence": 0.6, "arousal": 0.8},
            "fearful": {"valence": 0.3, "arousal": 0.7},
            "disgusted": {"valence": 0.3, "arousal": 0.6},
            "neutral": {"valence": 0.5, "arousal": 0.5}
        }
        
        self.emotion_to_music = {
            "happy": {
                "valence_range": (0.6, 1.0),
                "energy_range": (0.5, 1.0),
                "tempo_range": (100, 180),
                "genres": ["pop", "dance", "electronic", "upbeat", "disco"]
            },
            "sad": {
                "valence_range": (0.0, 0.4),
                "energy_range": (0.0, 0.4),
                "tempo_range": (60, 100),
                "genres": ["acoustic", "piano", "slow", "melancholy", "blues"]
            },
            "angry": {
                "valence_range": (0.0, 0.4),
                "energy_range": (0.7, 1.0),
                "tempo_range": (120, 200),
                "genres": ["rock", "metal", "punk", "energetic", "rap"]
            },
            "surprised": {
                "valence_range": (0.4, 0.8),
                "energy_range": (0.5, 0.9),
                "tempo_range": (90, 160),
                "genres": ["pop", "electronic", "varied", "indie"]
            },
            "fearful": {
                "valence_range": (0.0, 0.5),
                "energy_range": (0.2, 0.6),
                "tempo_range": (70, 120),
                "genres": ["ambient", "calming", "meditation", "classical"]
            },
            "disgusted": {
                "valence_range": (0.0, 0.5),
                "energy_range": (0.3, 0.7),
                "tempo_range": (80, 130),
                "genres": ["classical", "jazz", "instrumental", "soul"]
            },
            "neutral": {
                "valence_range": (0.4, 0.6),
                "energy_range": (0.3, 0.7),
                "tempo_range": (80, 140),
                "genres": ["chill", "lo-fi", "easy listening", "r&b"]
            }
        }
        
        self.emotion_history = []
        self.max_history = 50
    
    def calculate_emotion_dimensions(
        self,
        emotion_probabilities: Dict[str, float]
    ) -> Dict[str, float]:
        weighted_valence = 0.0
        weighted_arousal = 0.0
        total_weight = 0.0
        
        for emotion, probability in emotion_probabilities.items():
            if emotion in self.emotion_dimensions and probability > 0:
                weighted_valence += self.emotion_dimensions[emotion]["valence"] * probability
                weighted_arousal += self.emotion_dimensions[emotion]["arousal"] * probability
                total_weight += probability
        
        if total_weight > 0:
            valence = weighted_valence / total_weight
            arousal = weighted_arousal / total_weight
        else:
            valence = 0.5
            arousal = 0.5
        
        return {
            "valence": valence,
            "arousal": arousal
        }
    
    def get_music_criteria(self, primary_emotion: str) -> Dict:
        if primary_emotion in self.emotion_to_music:
            return self.emotion_to_music[primary_emotion].copy()
        
        return self.emotion_to_music["neutral"].copy()
    
    def calculate_emotion_intensity(
        self,
        emotion_probabilities: Dict[str, float]
    ) -> float:
        probs = list(emotion_probabilities.values())
        entropy = -sum(p * np.log(p + 1e-10) for p in probs)
        max_entropy = np.log(len(probs))
        normalized_entropy = entropy / max_entropy
        intensity = 1 - normalized_entropy
        
        return max(0.0, min(1.0, intensity))
    
    def add_to_history(
        self,
        emotion: str,
        confidence: float,
        emotion_probabilities: Dict[str, float]
    ):
        self.emotion_history.append({
            "emotion": emotion,
            "confidence": confidence,
            "probabilities": emotion_probabilities,
            "timestamp": datetime.now()
        })
        
        if len(self.emotion_history) > self.max_history:
            self.emotion_history = self.emotion_history[-self.max_history:]
    
    def analyze_trend(self, window_size: int = 10) -> Dict:
        if len(self.emotion_history) == 0:
            return {
                "dominant_emotion": "neutral",
                "trend": "stable",
                "emotion_stability": 1.0,
                "average_confidence": 0.5
            }
        
        recent_history = self.emotion_history[-window_size:]
        
        emotion_counts = {}
        total_confidence = 0.0
        
        for record in recent_history:
            emotion = record["emotion"]
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            total_confidence += record["confidence"]
        
        dominant_emotion = max(emotion_counts, key=emotion_counts.get)
        average_confidence = total_confidence / len(recent_history)
        
        emotion_changes = 0
        for i in range(1, len(recent_history)):
            if recent_history[i]["emotion"] != recent_history[i-1]["emotion"]:
                emotion_changes += 1
        
        stability = 1 - (emotion_changes / (len(recent_history) - 1)) if len(recent_history) > 1 else 1.0
        
        if len(self.emotion_history) >= 2 * window_size:
            previous_history = self.emotion_history[-2*window_size:-window_size]
            prev_dominant = max(
                {e: sum(1 for r in previous_history if r["emotion"] == e) for e in set(r["emotion"] for r in previous_history)}.items(),
                key=lambda x: x[1],
                default=("neutral", 0)
            )[0]
            
            if dominant_emotion == prev_dominant:
                trend = "stable"
            else:
                trend = f"changed_to_{dominant_emotion}"
        else:
            trend = "insufficient_data"
        
        return {
            "dominant_emotion": dominant_emotion,
            "trend": trend,
            "emotion_stability": stability,
            "average_confidence": average_confidence,
            "history_size": len(self.emotion_history),
            "window_size": window_size
        }
    
    def get_combined_analysis(
        self,
        detection_result: Dict
    ) -> Dict:
        emotion = detection_result.get("emotion", "neutral")
        confidence = detection_result.get("confidence", 0.5)
        emotions = detection_result.get("emotions", {})
        
        self.add_to_history(emotion, confidence, emotions)
        
        dimensions = self.calculate_emotion_dimensions(emotions)
        music_criteria = self.get_music_criteria(emotion)
        intensity = self.calculate_emotion_intensity(emotions)
        trend = self.analyze_trend()
        
        return {
            "primary_emotion": emotion,
            "confidence": confidence,
            "emotion_dimensions": dimensions,
            "music_criteria": music_criteria,
            "emotion_intensity": intensity,
            "trend": trend,
            "emotion_probabilities": emotions,
            "timestamp": datetime.now()
        }


_emotion_analyzer_instance = None


def get_emotion_analyzer() -> EmotionAnalyzer:
    global _emotion_analyzer_instance
    if _emotion_analyzer_instance is None:
        _emotion_analyzer_instance = EmotionAnalyzer()
    return _emotion_analyzer_instance
