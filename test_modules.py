"""
情绪感知音乐伴侣 - 测试脚本
用于测试各个模块的功能
"""

import os
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

import numpy as np
from datetime import datetime


def test_emotion_detection():
    print("\n=== 测试情绪检测模块 ===")
    
    try:
        from app.services.emotion_detection import EmotionDetector
        detector = EmotionDetector()
        detector.initialize()
        
        test_image = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        
        result = detector.detect_emotion_from_frame(test_image)
        
        print(f"检测成功: {result.get('success', False)}")
        print(f"检测到的情绪: {result.get('emotion', 'N/A')}")
        print(f"置信度: {result.get('confidence', 0):.4f}")
        
        return True
        
    except Exception as e:
        print(f"情绪检测测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_emotion_analysis():
    print("\n=== 测试情感分析模块 ===")
    
    try:
        from app.services.emotion_analysis import EmotionAnalyzer
        analyzer = EmotionAnalyzer()
        
        test_probabilities = {
            "happy": 0.6,
            "sad": 0.1,
            "angry": 0.05,
            "surprised": 0.1,
            "fearful": 0.05,
            "disgusted": 0.05,
            "neutral": 0.05
        }
        
        dimensions = analyzer.calculate_emotion_dimensions(test_probabilities)
        print(f"情绪维度 (Valence): {dimensions['valence']:.4f}")
        print(f"情绪维度 (Arousal): {dimensions['arousal']:.4f}")
        
        music_criteria = analyzer.get_music_criteria("happy")
        print(f"音乐标准 - 流派: {music_criteria['genres']}")
        print(f"音乐标准 - 情感范围: {music_criteria['valence_range']}")
        
        intensity = analyzer.calculate_emotion_intensity(test_probabilities)
        print(f"情绪强度: {intensity:.4f}")
        
        return True
        
    except Exception as e:
        print(f"情感分析测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_music_service():
    print("\n=== 测试音乐服务模块 ===")
    
    try:
        from app.services.music_service import MusicService
        service = MusicService()
        
        music_criteria = {
            "valence_range": (0.6, 1.0),
            "energy_range": (0.5, 1.0),
            "tempo_range": (100, 180),
            "genres": ["pop", "dance"]
        }
        
        tracks = service.get_local_tracks("happy", music_criteria, limit=3)
        
        print(f"获取到的本地音乐数量: {len(tracks)}")
        for i, track in enumerate(tracks[:2]):
            print(f"  曲目 {i+1}: {track.name} - {track.artist}")
        
        return True
        
    except Exception as e:
        print(f"音乐服务测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_recommendation():
    print("\n=== 测试推荐算法模块 ===")
    
    try:
        from app.services.recommendation import CollaborativeFilteringRecommender
        cf = CollaborativeFilteringRecommender()
        
        cf.add_user_interaction("user1", "track1", 1.0, "happy")
        cf.add_user_interaction("user1", "track2", 0.8, "happy")
        cf.add_user_interaction("user1", "track3", 0.5, "sad")
        cf.add_user_interaction("user2", "track1", 0.9, "happy")
        cf.add_user_interaction("user2", "track4", 1.0, "happy")
        
        similarity = cf.calculate_user_similarity("user1", "user2")
        print(f"用户相似度: {similarity:.4f}")
        
        recs = cf.get_combined_recommendations(
            user_id="user1",
            emotion="happy",
            top_n=5
        )
        
        print(f"推荐数量: {len(recs)}")
        for track_id, score in recs[:3]:
            print(f"  曲目: {track_id}, 分数: {score:.4f}")
        
        return True
        
    except Exception as e:
        print(f"推荐算法测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_reinforcement_learning():
    print("\n=== 测试强化学习模块 ===")
    
    try:
        from app.services.reinforcement_learning import QLearningAgent, ReinforcementLearningService
        
        agent = QLearningAgent(
            learning_rate=0.1,
            discount_factor=0.95,
            exploration_rate=0.2
        )
        
        state = agent.get_state("happy", "test_user")
        print(f"状态表示: {state}")
        
        available_actions = ["high_energy_upbeat", "moderate_varied", "low_energy_calm"]
        action = agent.get_action(state, available_actions)
        print(f"选择的动作: {action}")
        
        agent.update(state, action, 1.0)
        
        q_value = agent.get_q_value(state, action)
        print(f"Q值: {q_value:.4f}")
        
        rl_service = ReinforcementLearningService()
        
        genres, selected_action = rl_service.get_recommended_genres(
            emotion="happy",
            user_id="test_user"
        )
        print(f"推荐流派: {genres}")
        print(f"选择的动作: {selected_action}")
        
        reward = rl_service.record_feedback(
            emotion="happy",
            action=selected_action,
            feedback_action="like",
            user_id="test_user"
        )
        print(f"获得的奖励: {reward}")
        
        stats = rl_service.get_learning_stats("test_user")
        print(f"学习统计: 状态数={stats['state_count']}, 探索率={stats['exploration_rate']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"强化学习测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("========================================")
    print("   情绪感知音乐伴侣 - 模块测试")
    print("========================================")
    
    results = {}
    
    results["情绪检测"] = test_emotion_detection()
    results["情感分析"] = test_emotion_analysis()
    results["音乐服务"] = test_music_service()
    results["推荐算法"] = test_recommendation()
    results["强化学习"] = test_reinforcement_learning()
    
    print("\n========================================")
    print("   测试结果汇总")
    print("========================================")
    
    all_passed = True
    for test_name, passed in results.items():
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {test_name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n========================================")
    if all_passed:
        print("   所有测试通过! ✓")
    else:
        print("   部分测试失败，请检查错误信息")
    print("========================================")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
