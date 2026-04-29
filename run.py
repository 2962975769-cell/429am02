"""
情绪感知音乐伴侣 - 主运行脚本
"""

import os
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

if __name__ == "__main__":
    import uvicorn
    from app.config import settings
    
    print(f"========================================")
    print(f"   {settings.PROJECT_NAME}")
    print(f"   版本: {settings.VERSION}")
    print(f"========================================")
    print()
    print("启动服务...")
    print(f"API文档: http://localhost:8000/docs")
    print(f"健康检查: http://localhost:8000/health")
    print()
    print("API 端点:")
    print("  POST /api/v1/emotion/detect    - 检测情绪")
    print("  POST /api/v1/recommendation/generate - 生成推荐")
    print("  POST /api/v1/recommendation/feedback - 记录反馈")
    print("  GET  /api/v1/stats/emotion-trend - 获取情绪趋势")
    print("  GET  /api/v1/stats/rl-stats    - 获取RL统计")
    print()
    print("按 Ctrl+C 停止服务")
    print("========================================")
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
