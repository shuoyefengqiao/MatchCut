import os
import json
from typing import List, Dict, Any
import numpy as np
from .embedding_extractor import EmbeddingExtractor
from .matcher import FrameMatcher
from .video_processor import VideoProcessor
from .config import MatchingConfig, ProcessingConfig, SystemConfig


class FrameMatchingSystem:
    def __init__(self, config_path: str = None):
        self.matching_config = MatchingConfig()
        self.processing_config = ProcessingConfig()
        self.system_config = SystemConfig()

        # 初始化组件
        self.embedding_extractor = EmbeddingExtractor()
        self.frame_matcher = FrameMatcher(self.matching_config)
        self.video_processor = VideoProcessor(self.processing_config)

        self.last_matches = []
        self.embeddings_cache = {}

    def update_config(self, config_dict: Dict[str, Any]):
        """更新配置参数"""
        for key, value in config_dict.items():
            if hasattr(self.matching_config, key):
                setattr(self.matching_config, key, value)  # 修复这行
            elif hasattr(self.processing_config, key):
                setattr(self.processing_config, key, value)

        # 重新初始化匹配器以应用新配置
        self.frame_matcher = FrameMatcher(self.matching_config)
        self.video_processor = VideoProcessor(self.processing_config)

    def extract_embeddings(self, video_path: str, use_cache: bool = True) -> Dict[int, np.ndarray]:
        """提取视频特征嵌入"""
        # 检查缓存
        video_hash = self._get_video_hash(video_path)
        cache_path = os.path.join(self.system_config.TEMP_DIR, f"{video_hash}_embeddings.json")

        if use_cache and os.path.exists(cache_path):
            print(f"从缓存加载特征: {cache_path}")
            return self.embedding_extractor.load_embeddings(cache_path)

        # 提取特征
        print(f"正在提取特征: {video_path}")
        embeddings = self.embedding_extractor.extract_from_video(
            video_path,
            self.matching_config.frame_interval
        )

        # 保存到缓存
        self.embedding_extractor.save_embeddings(embeddings, cache_path)
        return embeddings

    def _get_video_hash(self, video_path: str) -> str:
        """生成视频文件的哈希值用于缓存"""
        import hashlib
        file_stats = os.stat(video_path)
        hash_input = f"{video_path}_{file_stats.st_size}_{file_stats.st_mtime}"
        return hashlib.md5(hash_input.encode()).hexdigest()

    def find_matching_cuts(self, video1_path: str, video2_path: str,
                           embeddings1: Dict[int, np.ndarray] = None,
                           embeddings2: Dict[int, np.ndarray] = None) -> List[Dict[str, Any]]:
        """寻找匹配的剪辑点"""
        # 如果未提供特征，则提取特征
        if embeddings1 is None:
            embeddings1 = self.extract_embeddings(video1_path)
        if embeddings2 is None:
            embeddings2 = self.extract_embeddings(video2_path)

        # 寻找匹配点
        cuts = self.frame_matcher.find_optimal_cuts(
            video1_path, video2_path, embeddings1, embeddings2
        )

        # 保存匹配结果
        self.last_matches = cuts
        return cuts

    def create_final_video(self, video1_path: str, video2_path: str,
                           cuts: List[Dict[str, Any]], output_path: str):
        """生成最终视频"""
        if not cuts:
            raise ValueError("没有找到匹配的剪辑点")

        print(f"正在生成最终视频，使用 {len(cuts)} 个剪辑点")

        try:
            self.video_processor.merge_videos_with_cuts(
                video1_path, video2_path, cuts, output_path
            )
        except Exception as e:
            print(f"视频合并失败: {e}")
            print("尝试使用简单蒙太奇方案...")
            self.video_processor.create_simple_montage(
                video1_path, video2_path, cuts, output_path
            )

    def batch_process(self, video_pairs: List[tuple], output_dir: str):
        """批量处理视频对"""
        results = []

        for i, (video1, video2) in enumerate(video_pairs):
            print(f"处理视频对 {i + 1}/{len(video_pairs)}: {os.path.basename(video1)} + {os.path.basename(video2)}")

            try:
                # 提取特征
                embeddings1 = self.extract_embeddings(video1)
                embeddings2 = self.extract_embeddings(video2)

                # 寻找匹配点
                cuts = self.find_matching_cuts(video1, video2, embeddings1, embeddings2)

                # 生成输出路径
                output_name = f"output_{i + 1:03d}.mp4"
                output_path = os.path.join(output_dir, output_name)

                # 生成视频
                self.create_final_video(video1, video2, cuts, output_path)

                results.append({
                    'video1': video1,
                    'video2': video2,
                    'output': output_path,
                    'matches_found': len(cuts),
                    'status': 'success'
                })

            except Exception as e:
                print(f"处理失败: {str(e)}")
                results.append({
                    'video1': video1,
                    'video2': video2,
                    'error': str(e),
                    'status': 'failed'
                })

        return results

    def get_system_info(self) -> Dict[str, Any]:
        """获取系统信息"""
        return {
            'matching_config': {
                'similarity_threshold': self.matching_config.similarity_threshold,
                'max_matches': self.matching_config.max_matches,
                'frame_interval': self.matching_config.frame_interval,
                'matching_algorithm': self.matching_config.matching_algorithm
            },
            'processing_config': {
                'output_format': self.processing_config.output_format,
                'resolution': self.processing_config.resolution,
                'fps': self.processing_config.fps
            },
            'system_status': {
                'embeddings_cache_size': len(self.embeddings_cache),
                'last_matches_count': len(self.last_matches)
            }
        }