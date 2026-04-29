import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import numpy as np
from collections import defaultdict, deque

from app.config import settings

logger = logging.getLogger(__name__)


class QLearningAgent:
    def __init__(
        self,
        learning_rate: float = None,
        discount_factor: float = None,
        exploration_rate: float = 0.1,
        exploration_decay: float = 0.995
    ):
        self.learning_rate = learning_rate or settings.REINFORCEMENT_LEARNING_LEARNING_RATE
        self.discount_factor = discount_factor or settings.REINFORCEMENT_LEARNING_DISCOUNT_FACTOR
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration_rate = 0.01
        
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.state_action_counts = defaultdict(lambda: defaultdict(int))
        
        self.recent_transitions = deque(maxlen=1000)
        self.episode_rewards = []
    
    def get_state(
        self,
        emotion: str,
        user_id: str = None,
        time_of_day: str = None
    ) -> str:
        state_parts = [emotion]
        
        if user_id:
            state_parts.append(user_id[:8])
        
        if time_of_day:
            state_parts.append(time_of_day)
        
        return "_".join(state_parts)
    
    def get_action(self, state: str, available_actions: List[str]) -> str:
        if not available_actions:
            return ""
        
        if np.random.random() < self.exploration_rate:
            return np.random.choice(available_actions)
        
        if state not in self.q_table:
            return np.random.choice(available_actions)
        
        state_q_values = {
            action: self.q_table[state][action]
            for action in available_actions
            if action in self.q_table[state]
        }
        
        if not state_q_values:
            return np.random.choice(available_actions)
        
        return max(state_q_values.keys(), key=lambda a: state_q_values[a])
    
    def update(
        self,
        state: str,
        action: str,
        reward: float,
        next_state: str = None,
        next_actions: List[str] = None
    ):
        current_q = self.q_table[state][action]
        
        if next_state and next_actions:
            next_max_q = max(
                [self.q_table[next_state].get(a, 0.0) for a in next_actions
            ) if next_actions else 0.0
        else:
            next_max_q = 0.0
        
        td_target = reward + self.discount_factor * next_max_q
        td_error = td_target - current_q
        
        new_q = current_q + self.learning_rate * td_error
        self.q_table[state][action] = new_q
        
        self.state_action_counts[state][action] += 1
        
        self.recent_transitions.append({
            "state": state,
            "action": action,
            "reward": reward,
            "next_state": next_state,
            "timestamp": datetime.now()
        })
    
    def decay_exploration(self):
        self.exploration_rate = max(
            self.min_exploration_rate,
            self.exploration_rate * self.exploration_decay
        )
    
    def get_q_value(self, state: str, action: str) -> float:
        return self.q_table[state][action]
    
    def get_best_action(self, state: str, available_actions: List[str]) -> Tuple[str, float]:
        if not available_actions:
            return "", 0.0
        
        action_values = {
            action: self.q_table[state][action]
            for action in available_actions
        }
        
        best_action = max(action_values.keys(), key=lambda a: action_values[a])
        best_value = action_values[best_action]
        
        return best_action, best_value


class ReinforcementLearningService:
    def __init__(self):
        self.q_agent = QLearningAgent()
        
        self.emotion_to_actions = defaultdict(list)
        self.action_to_genres = {
            "high_energy_upbeat": ["pop", "dance", "electronic", "upbeat"],
            "low_energy_calm": ["ambient", "classical", "piano", "acoustic"],
            "moderate_varied": ["indie", "r&b", "chill", "lo-fi"],
            "intense_aggressive": ["rock", "metal", "punk", "rap"],
            "melancholic_slow": ["blues", "melancholy", "slow"],
            "energetic_positive": ["disco", "funk", "soul"]
        }
        
        self.reward_map = {
            "like": 1.0,
            "dislike": -1.0,
            "skip": -0.5,
            "play_complete": 0.5,
            "no_feedback": 0.0
        }
        
        self._initialize_action_mappings()
        
        self.user_specific_agents = {}
    
    def _initialize_action_mappings(self):
        self.emotion_to_actions = {
            "happy": ["high_energy_upbeat", "moderate_varied", "energetic_positive"],
            "sad": ["low_energy_calm", "melancholic_slow", "moderate_varied"],
            "angry": ["intense_aggressive", "high_energy_upbeat", "moderate_varied"],
            "surprised": ["high_energy_upbeat", "moderate_varied", "energetic_positive"],
            "fearful": ["low_energy_calm", "moderate_varied"],
            "disgusted": ["low_energy_calm", "moderate_varied", "melancholic_slow"],
            "neutral": ["moderate_varied", "low_energy_calm", "high_energy_upbeat"]
        }
    
    def get_agent_for_user(self, user_id: str = None) -> QLearningAgent:
        if not user_id:
            return self.q_agent
        
        if user_id not in self.user_specific_agents:
            self.user_specific_agents[user_id] = QLearningAgent()
        
        return self.user_specific_agents[user_id]
    
    def get_recommended_genres(
        self,
        emotion: str,
        user_id: str = None
    ) -> Tuple[List[str], str]:
        agent = self.get_agent_for_user(user_id)
        
        state = agent.get_state(emotion, user_id)
        
        available_actions = self.emotion_to_actions.get(
            emotion,
            ["moderate_varied"]
        )
        
        selected_action = agent.get_action(state, available_actions)
        
        recommended_genres = self.action_to_genres.get(
            selected_action,
            ["pop", "chill"]
        )
        
        return recommended_genres, selected_action
    
    def record_feedback(
        self,
        emotion: str,
        action: str,
        feedback_action: str,
        user_id: str = None,
        next_emotion: str = None
    ) -> float:
        agent = self.get_agent_for_user(user_id)
        
        state = agent.get_state(emotion, user_id)
        
        reward = self.reward_map.get(feedback_action, 0.0)
        
        next_state = None
        next_actions = None
        
        if next_emotion:
            next_state = agent.get_state(next_emotion, user_id)
            next_actions = self.emotion_to_actions.get(
                next_emotion,
                ["moderate_varied"]
            )
        
        agent.update(state, action, reward, next_state, next_actions)
        
        agent.decay_exploration()
        
        return reward
    
    def get_genre_weights(
        self,
        emotion: str,
        music_criteria: Dict,
        user_id: str = None
    ) -> Dict[str, float]:
        agent = self.get_agent_for_user(user_id)
        
        state = agent.get_state(emotion, user_id)
        
        available_actions = self.emotion_to_actions.get(
            emotion,
            ["moderate_varied"]
        )
        
        base_genres = music_criteria.get("genres", ["chill"])
        
        genre_weights = {}
        for genre in base_genres:
            genre_weights[genre] = 0.5
        
        for action in available_actions:
            _, q_value = agent.get_best_action(state, [action])
            
            genres_for_action = self.action_to_genres.get(action, [])
            
            normalized_q = np.clip(q_value + 0.5, 0.1, 1.0)
            
            for genre in genres_for_action:
                if genre in genre_weights:
                    genre_weights[genre] = (genre_weights[genre] * 0.5 + normalized_q * 0.5
                else:
                    genre_weights[genre] = normalized_q
        
        total = sum(genre_weights.values())
        if total > 0:
            genre_weights = {k: v / total for k, v in genre_weights.items()}
        
        return genre_weights
    
    def get_learning_stats(self, user_id: str = None) -> Dict:
        agent = self.get_agent_for_user(user_id)
        
        state_count = len(agent.q_table)
        total_transitions = len(agent.recent_transitions)
        exploration_rate = agent.exploration_rate
        
        action_counts = {}
        for state, actions in agent.state_action_counts.items():
            for action, count in actions.items():
                if action not in action_counts:
                    action_counts[action] = 0
                action_counts[action] += count
        
        return {
            "state_count": state_count,
            "total_transitions": total_transitions,
            "exploration_rate": exploration_rate,
            "action_counts": action_counts,
            "is_user_specific": user_id is not None
        }
    
    def reset_user_agent(self, user_id: str):
        if user_id in self.user_specific_agents:
            del self.user_specific_agents[user_id]


_rl_service_instance = None


def get_rl_service() -> ReinforcementLearningService:
    global _rl_service_instance
    if _rl_service_instance is None:
        _rl_service_instance = ReinforcementLearningService()
    return _rl_service_instance
