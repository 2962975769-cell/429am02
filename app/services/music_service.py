import os
import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import random

from app.models.schemas import MusicTrack
from app.config import settings

logger = logging.getLogger(__name__)


class MusicService:
    def __init__(
        self,
        spotify_client_id: str = None,
        spotify_client_secret: str = None
    ):
        self.spotify_client_id = spotify_client_id or settings.SPOTIFY_CLIENT_ID
        self.spotify_client_secret = spotify_client_secret or settings.SPOTIFY_CLIENT_SECRET
        
        self.spotify = None
        self.local_music_database = self._create_local_database()
        self._spotify_available = False
        
        self._initialize_spotify()
    
    def _initialize_spotify(self):
        if not self.spotify_client_id or not self.spotify_client_secret:
            logger.warning("Spotify credentials not provided, using local database only")
            return
        
        try:
            import spotipy
            from spotipy.oauth2 import SpotifyClientCredentials
            
            auth_manager = SpotifyClientCredentials(
                client_id=self.spotify_client_id,
                client_secret=self.spotify_client_secret
            )
            
            self.spotify = spotipy.Spotify(auth_manager=auth_manager)
            self._spotify_available = True
            logger.info("Spotify API initialized successfully")
            
        except ImportError:
            logger.warning("spotipy library not installed, using local database only")
        except Exception as e:
            logger.error(f"Failed to initialize Spotify: {e}")
    
    def _create_local_database(self) -> Dict[str, List[Dict]]:
        return {
            "happy": [
                {
                    "id": "local_happy_1",
                    "name": "Happy Vibes",
                    "artist": "The Joyful",
                    "album": "Sunshine",
                    "duration_ms": 210000,
                    "valence": 0.85,
                    "energy": 0.78,
                    "tempo": 128,
                    "genres": ["pop", "dance"]
                },
                {
                    "id": "local_happy_2",
                    "name": "Dancing in the Rain",
                    "artist": "Summer Beats",
                    "album": "Feel Good",
                    "duration_ms": 185000,
                    "valence": 0.92,
                    "energy": 0.85,
                    "tempo": 135,
                    "genres": ["electronic", "upbeat"]
                },
                {
                    "id": "local_happy_3",
                    "name": "Morning Light",
                    "artist": "Bright Side",
                    "album": "Optimism",
                    "duration_ms": 220000,
                    "valence": 0.78,
                    "energy": 0.70,
                    "tempo": 118,
                    "genres": ["pop"]
                }
            ],
            "sad": [
                {
                    "id": "local_sad_1",
                    "name": "Quiet Tears",
                    "artist": "Soft Piano",
                    "album": "Emotions",
                    "duration_ms": 240000,
                    "valence": 0.15,
                    "energy": 0.20,
                    "tempo": 72,
                    "genres": ["piano", "acoustic"]
                },
                {
                    "id": "local_sad_2",
                    "name": "Empty Room",
                    "artist": "Melancholy",
                    "album": "Solitude",
                    "duration_ms": 195000,
                    "valence": 0.22,
                    "energy": 0.18,
                    "tempo": 68,
                    "genres": ["slow", "melancholy"]
                },
                {
                    "id": "local_sad_3",
                    "name": "November Rain",
                    "artist": "Heartstrings",
                    "album": "Emotional",
                    "duration_ms": 320000,
                    "valence": 0.18,
                    "energy": 0.25,
                    "tempo": 75,
                    "genres": ["acoustic", "blues"]
                }
            ],
            "angry": [
                {
                    "id": "local_angry_1",
                    "name": "Breaking Point",
                    "artist": "Heavy Riffs",
                    "album": "Outburst",
                    "duration_ms": 250000,
                    "valence": 0.12,
                    "energy": 0.95,
                    "tempo": 165,
                    "genres": ["rock", "metal"]
                },
                {
                    "id": "local_angry_2",
                    "name": "Thunder",
                    "artist": "Punk Rockers",
                    "album": "Rebel",
                    "duration_ms": 175000,
                    "valence": 0.20,
                    "energy": 0.90,
                    "tempo": 180,
                    "genres": ["punk", "energetic"]
                },
                {
                    "id": "local_angry_3",
                    "name": "Fire Inside",
                    "artist": "Rage Beats",
                    "album": "Intensity",
                    "duration_ms": 205000,
                    "valence": 0.15,
                    "energy": 0.88,
                    "tempo": 170,
                    "genres": ["rap", "energetic"]
                }
            ],
            "surprised": [
                {
                    "id": "local_surprised_1",
                    "name": "Unexpected Joy",
                    "artist": "Surprise!",
                    "album": "Moments",
                    "duration_ms": 180000,
                    "valence": 0.65,
                    "energy": 0.85,
                    "tempo": 140,
                    "genres": ["pop", "electronic"]
                },
                {
                    "id": "local_surprised_2",
                    "name": "Wow Factor",
                    "artist": "Indie Lights",
                    "album": "Discovery",
                    "duration_ms": 215000,
                    "valence": 0.58,
                    "energy": 0.75,
                    "tempo": 120,
                    "genres": ["indie", "varied"]
                }
            ],
            "fearful": [
                {
                    "id": "local_fearful_1",
                    "name": "Safe Space",
                    "artist": "Ambient Dreams",
                    "album": "Calm",
                    "duration_ms": 300000,
                    "valence": 0.35,
                    "energy": 0.25,
                    "tempo": 80,
                    "genres": ["ambient", "calming"]
                },
                {
                    "id": "local_fearful_2",
                    "name": "Peaceful Mind",
                    "artist": "Classical Echo",
                    "album": "Meditation",
                    "duration_ms": 280000,
                    "valence": 0.40,
                    "energy": 0.20,
                    "tempo": 72,
                    "genres": ["classical", "meditation"]
                }
            ],
            "disgusted": [
                {
                    "id": "local_disgusted_1",
                    "name": "Clean Air",
                    "artist": "Jazz Ensemble",
                    "album": "Smooth",
                    "duration_ms": 260000,
                    "valence": 0.45,
                    "energy": 0.50,
                    "tempo": 100,
                    "genres": ["jazz", "instrumental"]
                },
                {
                    "id": "local_disgusted_2",
                    "name": "Pure Melody",
                    "artist": "Classical Masters",
                    "album": "Elegance",
                    "duration_ms": 290000,
                    "valence": 0.48,
                    "energy": 0.45,
                    "tempo": 95,
                    "genres": ["classical", "soul"]
                }
            ],
            "neutral": [
                {
                    "id": "local_neutral_1",
                    "name": "Lazy Sunday",
                    "artist": "Lo-Fi Beats",
                    "album": "Chill",
                    "duration_ms": 200000,
                    "valence": 0.50,
                    "energy": 0.45,
                    "tempo": 90,
                    "genres": ["chill", "lo-fi"]
                },
                {
                    "id": "local_neutral_2",
                    "name": "Easy Going",
                    "artist": "Smooth R&B",
                    "album": "Relax",
                    "duration_ms": 230000,
                    "valence": 0.55,
                    "energy": 0.50,
                    "tempo": 95,
                    "genres": ["r&b", "easy listening"]
                },
                {
                    "id": "local_neutral_3",
                    "name": "Ocean Breeze",
                    "artist": "Chill Waves",
                    "album": "Serene",
                    "duration_ms": 250000,
                    "valence": 0.52,
                    "energy": 0.42,
                    "tempo": 85,
                    "genres": ["chill", "ambient"]
                }
            ]
        }
    
    def search_spotify_by_emotion(
        self,
        emotion: str,
        music_criteria: Dict,
        limit: int = 10
    ) -> List[MusicTrack]:
        if not self._spotify_available or not self.spotify:
            logger.info("Spotify not available, using local database")
            return []
        
        try:
            genres = music_criteria.get("genres", [])
            valence_range = music_criteria.get("valence_range", (0.4, 0.6))
            energy_range = music_criteria.get("energy_range", (0.3, 0.7))
            
            search_queries = [
                f"genre:{genre}" for genre in genres[:2]
            ] if genres else ["mood:happy", "mood:chill"]
            
            tracks = []
            
            for query in search_queries[:1]:
                try:
                    results = self.spotify.search(q=query, type='track', limit=limit)
                    
                    for item in results.get('tracks', {}).get('items', []):
                        track_id = item['id']
                        
                        try:
                            audio_features = self.spotify.audio_features([track_id])[0]
                            
                            if audio_features:
                                valence = audio_features.get('valence', 0.5)
                                energy = audio_features.get('energy', 0.5)
                                
                                if (valence_range[0] <= valence <= valence_range[1] and
                                    energy_range[0] <= energy <= energy_range[1]):
                                    
                                    tracks.append(MusicTrack(
                                        id=track_id,
                                        name=item['name'],
                                        artist=", ".join([a['name'] for a in item['artists']]),
                                        album=item['album']['name'],
                                        duration_ms=item['duration_ms'],
                                        preview_url=item.get('preview_url'),
                                        external_url=item['external_urls'].get('spotify') if item.get('external_urls') else None,
                                        genres=genres,
                                        valence=valence,
                                        energy=energy,
                                        tempo=audio_features.get('tempo')
                                    ))
                        except Exception as e:
                            logger.warning(f"Failed to get audio features for {track_id}: {e}")
                            continue
                            
                except Exception as e:
                    logger.warning(f"Spotify search failed: {e}")
                    continue
            
            return tracks
            
        except Exception as e:
            logger.error(f"Spotify search error: {e}")
            return []
    
    def get_local_tracks(
        self,
        emotion: str,
        music_criteria: Dict,
        limit: int = 10
    ) -> List[MusicTrack]:
        tracks_data = self.local_music_database.get(emotion, [])
        
        valence_range = music_criteria.get("valence_range", (0.0, 1.0))
        energy_range = music_criteria.get("energy_range", (0.0, 1.0))
        
        filtered_tracks = []
        for track_data in tracks_data:
            valence = track_data.get("valence", 0.5)
            energy = track_data.get("energy", 0.5)
            
            if (valence_range[0] <= valence <= valence_range[1] and
                energy_range[0] <= energy <= energy_range[1]):
                filtered_tracks.append(track_data)
        
        if len(filtered_tracks) < limit:
            all_tracks = []
            for emotion_tracks in self.local_music_database.values():
                all_tracks.extend(emotion_tracks)
            
            random.shuffle(all_tracks)
            additional = [t for t in all_tracks if t not in filtered_tracks][:limit - len(filtered_tracks)]
            filtered_tracks.extend(additional)
        
        random.shuffle(filtered_tracks)
        selected_tracks = filtered_tracks[:limit]
        
        return [
            MusicTrack(
                id=track_data["id"],
                name=track_data["name"],
                artist=track_data["artist"],
                album=track_data["album"],
                duration_ms=track_data["duration_ms"],
                valence=track_data.get("valence"),
                energy=track_data.get("energy"),
                tempo=track_data.get("tempo"),
                genres=track_data.get("genres", [])
            )
            for track_data in selected_tracks
        ]
    
    def get_tracks_by_emotion(
        self,
        emotion: str,
        music_criteria: Dict,
        limit: int = 10,
        prefer_spotify: bool = True
    ) -> List[MusicTrack]:
        tracks = []
        
        if prefer_spotify and self._spotify_available:
            spotify_tracks = self.search_spotify_by_emotion(emotion, music_criteria, limit)
            tracks.extend(spotify_tracks)
        
        if len(tracks) < limit:
            local_tracks = self.get_local_tracks(
                emotion, 
                music_criteria, 
                limit - len(tracks)
            )
            tracks.extend(local_tracks)
        
        return tracks
    
    def get_track_by_id(self, track_id: str) -> Optional[MusicTrack]:
        if track_id.startswith("local_"):
            for emotion_tracks in self.local_music_database.values():
                for track_data in emotion_tracks:
                    if track_data["id"] == track_id:
                        return MusicTrack(
                            id=track_data["id"],
                            name=track_data["name"],
                            artist=track_data["artist"],
                            album=track_data["album"],
                            duration_ms=track_data["duration_ms"],
                            valence=track_data.get("valence"),
                            energy=track_data.get("energy"),
                            tempo=track_data.get("tempo"),
                            genres=track_data.get("genres", [])
                        )
            return None
        
        if self._spotify_available and self.spotify:
            try:
                item = self.spotify.track(track_id)
                audio_features = self.spotify.audio_features([track_id])[0]
                
                return MusicTrack(
                    id=item['id'],
                    name=item['name'],
                    artist=", ".join([a['name'] for a in item['artists']]),
                    album=item['album']['name'],
                    duration_ms=item['duration_ms'],
                    preview_url=item.get('preview_url'),
                    external_url=item['external_urls'].get('spotify') if item.get('external_urls') else None,
                    valence=audio_features.get('valence') if audio_features else None,
                    energy=audio_features.get('energy') if audio_features else None,
                    tempo=audio_features.get('tempo') if audio_features else None
                )
            except Exception as e:
                logger.error(f"Failed to get track {track_id}: {e}")
        
        return None


_music_service_instance = None


def get_music_service() -> MusicService:
    global _music_service_instance
    if _music_service_instance is None:
        _music_service_instance = MusicService()
    return _music_service_instance
