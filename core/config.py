import os
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple


@dataclass
class MatchingConfig:
    # 匹配参数
    similarity_threshold: float = 0.7
    max_matches: int = 50
    min_shot_duration: float = 1.0  # 最小镜头时长(秒)
    max_shot_duration: float = 10.0  # 最大镜头时长(秒)

    # 特征提取参数
    frame_interval: float = 0.5  # 帧采样间隔(秒)
    embedding_dim: int = 512

    # 匹配算法参数
    use_spatial_matching: bool = True
    use_temporal_matching: bool = True
    matching_algorithm: str = "cosine"  # cosine, euclidean, faiss


@dataclass
class ProcessingConfig:
    output_format: str = "mp4"
    output_quality: int = 23  # CRF值，越小质量越高
    resolution: Tuple[int, int] = (1920, 1080)
    fps: int = 30
    transition_type: str = "crossfade"  # 转场类型


class SystemConfig:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
    TEMP_DIR = os.path.join(PROJECT_ROOT, "temp")

    # 创建必要目录
    @classmethod
    def initialize_directories(cls):
        for dir_path in [cls.WEIGHTS_DIR, cls.OUTPUT_DIR, cls.TEMP_DIR]:
            os.makedirs(dir_path, exist_ok=True)


# 初始化目录
SystemConfig.initialize_directories()