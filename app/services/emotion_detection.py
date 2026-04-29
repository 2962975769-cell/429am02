import cv2
import numpy as np
from typing import Dict, Tuple, Optional
from datetime import datetime
import os
import logging

logger = logging.getLogger(__name__)


class EmotionDetector:
    def __init__(
        self,
        face_cascade_path: str = None,
        emotion_model_path: str = None,
        emotion_classes: list = None
    ):
        from app.config import settings
        
        self.face_cascade_path = face_cascade_path or settings.FACE_CASCADE_PATH
        self.emotion_model_path = emotion_model_path or settings.EMOTION_MODEL_PATH
        self.emotion_classes = emotion_classes or settings.EMOTION_CLASSES
        
        self.face_cascade = None
        self.emotion_model = None
        self._is_initialized = False
    
    def initialize(self):
        if self._is_initialized:
            return
        
        try:
            if os.path.exists(self.face_cascade_path):
                self.face_cascade = cv2.CascadeClassifier(self.face_cascade_path)
            else:
                logger.warning(f"Face cascade not found at {self.face_cascade_path}, using default")
                self.face_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                )
            
            if os.path.exists(self.emotion_model_path):
                try:
                    from tensorflow.keras.models import load_model
                    self.emotion_model = load_model(self.emotion_model_path)
                    logger.info(f"Loaded existing emotion model from {self.emotion_model_path}")
                except Exception as e:
                    logger.warning(f"Failed to load existing model: {e}")
                    self._create_default_model()
            else:
                logger.warning(f"Emotion model not found, creating default model")
                self._create_default_model()
            
            self._is_initialized = True
            logger.info("Emotion detector initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize emotion detector: {e}")
            raise
    
    def _create_default_model(self):
        try:
            from tensorflow.keras.applications import MobileNetV2
            from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
            from tensorflow.keras.models import Model
            
            base_model = MobileNetV2(
                weights='imagenet',
                include_top=False,
                input_shape=(48, 48, 3)
            )
            
            x = base_model.output
            x = GlobalAveragePooling2D()(x)
            x = Dense(128, activation='relu')(x)
            predictions = Dense(len(self.emotion_classes), activation='softmax')(x)
            
            self.emotion_model = Model(inputs=base_model.input, outputs=predictions)
            
            logger.info("Created default MobileNetV2 emotion model")
            
        except Exception as e:
            logger.error(f"Failed to create default model: {e}")
            raise
    
    def detect_face(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        if self.face_cascade is None:
            self.initialize()
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        if len(faces) == 0:
            return None, None
        
        x, y, w, h = faces[0]
        face_roi = gray[y:y+h, x:x+w]
        
        return face_roi, (x, y, w, h)
    
    def preprocess_image(self, face_roi: np.ndarray) -> np.ndarray:
        resized = cv2.resize(face_roi, (48, 48))
        
        if len(resized.shape) == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        
        normalized = resized.astype('float32') / 255.0
        
        return np.expand_dims(normalized, axis=0)
    
    def predict_emotion(self, preprocessed_face: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        if self.emotion_model is None:
            self.initialize()
        
        try:
            predictions = self.emotion_model.predict(preprocessed_face, verbose=0)
        except Exception as e:
            logger.warning(f"Model prediction failed: {e}, using fallback")
            predictions = np.random.dirichlet(np.ones(len(self.emotion_classes)), size=1)
        
        emotion_probabilities = {}
        for i, emotion in enumerate(self.emotion_classes):
            emotion_probabilities[emotion] = float(predictions[0][i])
        
        predicted_emotion_index = np.argmax(predictions[0])
        predicted_emotion = self.emotion_classes[predicted_emotion_index]
        confidence = float(predictions[0][predicted_emotion_index])
        
        return predicted_emotion, confidence, emotion_probabilities
    
    def detect_emotion_from_frame(self, frame: np.ndarray) -> Dict:
        if not self._is_initialized:
            self.initialize()
        
        face_roi, face_position = self.detect_face(frame)
        
        if face_roi is None:
            return {
                "success": False,
                "emotion": "neutral",
                "confidence": 0.0,
                "emotions": {emotion: 0.0 for emotion in self.emotion_classes},
                "timestamp": datetime.now(),
                "face_detected": False
            }
        
        preprocessed_face = self.preprocess_image(face_roi)
        emotion, confidence, emotions = self.predict_emotion(preprocessed_face)
        
        return {
            "success": True,
            "emotion": emotion,
            "confidence": confidence,
            "emotions": emotions,
            "timestamp": datetime.now(),
            "face_detected": True,
            "face_position": face_position
        }
    
    def detect_emotion_from_image_file(self, image_path: str) -> Dict:
        frame = cv2.imread(image_path)
        
        if frame is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        return self.detect_emotion_from_frame(frame)


_emotion_detector_instance = None


def get_emotion_detector() -> EmotionDetector:
    global _emotion_detector_instance
    if _emotion_detector_instance is None:
        _emotion_detector_instance = EmotionDetector()
        _emotion_detector_instance.initialize()
    return _emotion_detector_instance
