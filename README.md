# 情绪感知音乐伴侣 (Emotion-Aware Music Companion)

基于Python的智能音乐推荐系统，利用OpenCV和深度学习模型实时捕捉用户面部表情，结合情感分析、协同过滤推荐算法和强化学习机制，实现个性化的音乐推荐体验。

## 项目特点

- **实时情绪检测**: 使用OpenCV和MobileNet深度学习模型实时捕捉并分析用户面部表情
- **多维度情感分析**: 从效价(Valence)和唤醒度(Arousal)两个维度量化情绪状态
- **智能音乐推荐**: 结合协同过滤算法和情感匹配，提供个性化歌单
- **强化学习优化**: 根据用户行为(点赞、跳过等)不断微调推荐策略
- **Spotify集成**: 支持从Spotify获取真实音乐数据(可选)
- **本地音乐库**: 内置本地音乐数据库，无需外部依赖即可使用

## 技术栈

- **后端框架**: FastAPI
- **计算机视觉**: OpenCV
- **深度学习**: TensorFlow/Keras (MobileNetV2)
- **推荐算法**: 协同过滤 (User-based Collaborative Filtering)
- **强化学习**: Q-Learning
- **音乐API**: Spotipy (Spotify Web API)
- **数据处理**: NumPy, Pandas

## 项目结构

```
429am02/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI主应用入口
│   ├── config.py               # 配置管理
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py          # Pydantic数据模型
│   └── services/
│       ├── __init__.py
│       ├── emotion_detection.py    # 面部表情检测模块
│       ├── emotion_analysis.py     # 情感分析模块
│       ├── music_service.py        # 音乐服务模块
│       ├── recommendation.py       # 协同过滤推荐模块
│       └── reinforcement_learning.py # 强化学习模块
├── data/                      # 数据存储目录
├── app/models/                # 模型文件目录
├── .env.example              # 环境变量示例
├── requirements.txt          # Python依赖
├── run.py                    # 主运行脚本
└── test_modules.py           # 模块测试脚本
```

## 安装与配置

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env` 并填写相应配置：

```bash
cp .env.example .env
```

**配置项说明**:

- `SPOTIFY_CLIENT_ID`: Spotify API客户端ID (可选)
- `SPOTIFY_CLIENT_SECRET`: Spotify API客户端密钥 (可选)
- `EMOTION_MODEL_PATH`: 自定义情绪检测模型路径 (可选)
- `CAMERA_INDEX`: 摄像头索引 (默认: 0)

### 3. 获取Spotify API凭证 (可选)

1. 访问 [Spotify Developer Dashboard](https://developer.spotify.com/dashboard)
2. 创建新应用
3. 获取Client ID和Client Secret
4. 填入 `.env` 文件

## 运行项目

### 启动API服务

```bash
python run.py
```

服务启动后，访问以下地址:

- **API文档**: http://localhost:8000/docs
- **健康检查**: http://localhost:8000/health
- **ReDoc文档**: http://localhost:8000/redoc

### 运行模块测试

```bash
python test_modules.py
```

## API接口说明

### 1. 情绪检测

**端点**: `POST /api/v1/emotion/detect`

**请求体**:
```json
{
    "use_camera": true,
    "image_base64": "base64_encoded_image_string (可选)"
}
```

**响应**:
```json
{
    "success": true,
    "emotion": "happy",
    "confidence": 0.85,
    "emotions": {
        "happy": 0.85,
        "sad": 0.05,
        "angry": 0.03,
        "surprised": 0.04,
        "fearful": 0.01,
        "disgusted": 0.01,
        "neutral": 0.01
    },
    "timestamp": "2026-04-29T10:30:00"
}
```

### 2. 生成音乐推荐

**端点**: `POST /api/v1/recommendation/generate`

**请求体**:
```json
{
    "emotion": "happy",
    "user_id": "user123",
    "track_count": 10,
    "include_history": true
}
```

**响应**:
```json
{
    "success": true,
    "emotion": "happy",
    "tracks": [
        {
            "id": "local_happy_1",
            "name": "Happy Vibes",
            "artist": "The Joyful",
            "album": "Sunshine",
            "duration_ms": 210000,
            "genres": ["pop", "dance"],
            "valence": 0.85,
            "energy": 0.78,
            "tempo": 128
        }
    ],
    "timestamp": "2026-04-29T10:30:00",
    "recommendation_id": "uuid-string"
}
```

### 3. 记录用户反馈

**端点**: `POST /api/v1/recommendation/feedback`

**请求体**:
```json
{
    "recommendation_id": "uuid-string",
    "track_id": "local_happy_1",
    "action": "like",
    "user_id": "user123"
}
```

**可用的反馈类型**:
- `like`: 点赞 (正奖励)
- `dislike`: 不喜欢 (负奖励)
- `skip`: 跳过 (轻微负奖励)
- `play_complete`: 完整播放 (正奖励)

### 4. 获取情绪趋势

**端点**: `GET /api/v1/stats/emotion-trend`

返回最近的情绪变化趋势和稳定性分析。

### 5. 获取强化学习统计

**端点**: `GET /api/v1/stats/rl-stats?user_id=user123`

返回强化学习模型的学习状态和统计信息。

## 核心模块说明

### 情绪检测模块 (`emotion_detection.py`)

- 使用OpenCV的Haar级联检测器进行人脸检测
- 基于MobileNetV2的深度学习模型进行情绪分类
- 支持7种基本情绪: 快乐、悲伤、愤怒、惊讶、恐惧、厌恶、中性

### 情感分析模块 (`emotion_analysis.py`)

- 将情绪映射到Valence-Arousal二维空间
- 计算情绪强度和稳定性
- 提供音乐匹配标准(流派、情感范围、节奏等)

### 推荐算法模块 (`recommendation.py`)

- **基于用户的协同过滤**: 找到相似用户的听歌偏好
- **基于流行度的推荐**: 推荐热门歌曲
- **混合推荐**: 结合多种策略生成最终推荐列表

### 强化学习模块 (`reinforcement_learning.py`)

- **Q-Learning算法**: 学习最优推荐策略
- **状态表示**: 结合情绪、用户ID、时间等因素
- **奖励机制**: 根据用户反馈动态调整
- **探索-利用平衡**: 随时间衰减探索率

## 支持的情绪类型

| 情绪 | 英文 | 推荐音乐风格 |
|------|------|-------------|
| 快乐 | happy | 流行、电子、舞曲 |
| 悲伤 | sad | 钢琴、原声、慢节奏 |
| 愤怒 | angry | 摇滚、金属、朋克 |
| 惊讶 | surprised | 流行、电子、独立 |
| 恐惧 | fearful | 氛围、古典、冥想 |
| 厌恶 | disgusted | 古典、爵士、器乐 |
| 中性 | neutral |  chill、lo-fi、轻音乐 |

## 强化学习奖励机制

| 用户行为 | 奖励值 | 说明 |
|---------|-------|------|
| like | +1.0 | 强烈正反馈 |
| play_complete | +0.5 | 完成播放 |
| no_feedback | 0.0 | 无反馈 |
| skip | -0.5 | 跳过歌曲 |
| dislike | -1.0 | 强烈负反馈 |

## 自定义开发

### 添加自定义情绪检测模型

1. 将训练好的模型文件放入 `app/models/` 目录
2. 在 `.env` 文件中设置 `EMOTION_MODEL_PATH`
3. 确保模型输入为 (48, 48, 3) 的图像

### 扩展本地音乐库

编辑 `app/services/music_service.py` 中的 `_create_local_database` 方法，添加更多音乐数据。

### 调整推荐策略

在 `app/services/recommendation.py` 中调整推荐权重:
- `user_based_weight`: 协同过滤权重
- `popularity_weight`: 流行度权重
- `emotion_weight`: 情感匹配权重

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request!

---

**享受智能音乐推荐体验! 🎵✨**
