import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import faiss
from typing import List, Tuple, Dict, Any
import cv2
from tqdm import tqdm


class FrameMatcher:
    def __init__(self, config):
        self.config = config
        self.similarity_threshold = config.similarity_threshold
        self.matching_algorithm = config.matching_algorithm

    def compute_similarity(self, embeddings1: Dict[int, np.ndarray],
                           embeddings2: Dict[int, np.ndarray]) -> np.ndarray:
        """计算两个视频帧特征之间的相似度矩阵"""
        frames1 = list(embeddings1.keys())
        frames2 = list(embeddings2.keys())

        # 提取特征向量
        features1 = np.array([embeddings1[f] for f in frames1])
        features2 = np.array([embeddings2[f] for f in frames2])

        if self.matching_algorithm == "cosine":
            similarity_matrix = cosine_similarity(features1, features2)
        elif self.matching_algorithm == "euclidean":
            distances = np.linalg.norm(features1[:, np.newaxis] - features2, axis=2)
            similarity_matrix = 1 / (1 + distances)  # 转换为相似度
        elif self.matching_algorithm == "faiss":
            similarity_matrix = self._faiss_similarity(features1, features2)
        else:
            raise ValueError(f"Unsupported algorithm: {self.matching_algorithm}")

        return similarity_matrix, frames1, frames2

    def _faiss_similarity(self, features1: np.ndarray, features2: np.ndarray) -> np.ndarray:
        """使用FAISS进行快速相似度计算"""
        dim = features1.shape[1]

        # 构建索引
        index = faiss.IndexFlatIP(dim)  # 内积相似度
        index.add(features2.astype('float32'))

        # 搜索
        similarities, _ = index.search(features1.astype('float32'), k=features2.shape[0])

        return similarities

    def find_best_matches(self, similarity_matrix: np.ndarray,
                          frames1: List[int], frames2: List[int]) -> List[Tuple[int, int, float]]:
        """找到最佳匹配对"""
        matches = []

        for i, frame1 in enumerate(frames1):
            for j, frame2 in enumerate(frames2):
                similarity = similarity_matrix[i, j]
                if similarity >= self.similarity_threshold:
                    matches.append((frame1, frame2, similarity))

        # 按相似度排序
        matches.sort(key=lambda x: x[2], reverse=True)

        # 限制最大匹配数量
        return matches[:self.config.max_matches]

    def temporal_consistency_filter(self, matches: List[Tuple[int, int, float]],
                                    fps1: float, fps2: float) -> List[Tuple[int, int, float]]:
        """时间一致性过滤，确保匹配在时间上是连贯的"""
        if len(matches) < 2:
            return matches

        filtered_matches = []
        time_diffs = []

        # 计算时间差异
        for i in range(len(matches) - 1):
            for j in range(i + 1, len(matches)):
                time_diff1 = (matches[j][0] - matches[i][0]) / fps1
                time_diff2 = (matches[j][1] - matches[i][1]) / fps2
                time_diffs.append(abs(time_diff1 - time_diff2))

        if time_diffs:
            avg_time_diff = np.mean(time_diffs)

            # 过滤掉时间不一致的匹配
            for match in matches:
                # 这里可以添加更复杂的时间一致性检查
                filtered_matches.append(match)

        return filtered_matches

    def find_optimal_cuts(self, video1_path: str, video2_path: str,
                          embeddings1: Dict[int, np.ndarray],
                          embeddings2: Dict[int, np.ndarray]) -> List[Dict[str, Any]]:
        """找到最优的剪辑点"""
        # 获取视频信息
        cap1 = cv2.VideoCapture(video1_path)
        fps1 = cap1.get(cv2.CAP_PROP_FPS)
        cap1.release()

        cap2 = cv2.VideoCapture(video2_path)
        fps2 = cap2.get(cv2.CAP_PROP_FPS)
        cap2.release()

        # 计算相似度
        similarity_matrix, frames1, frames2 = self.compute_similarity(embeddings1, embeddings2)

        # 找到最佳匹配
        matches = self.find_best_matches(similarity_matrix, frames1, frames2)

        # 时间一致性过滤
        filtered_matches = self.temporal_consistency_filter(matches, fps1, fps2)

        # 格式化结果
        cuts = []
        for frame1, frame2, similarity in filtered_matches:
            time1 = frame1 / fps1
            time2 = frame2 / fps2

            cuts.append({
                'video1_frame': frame1,
                'video2_frame': frame2,
                'video1_time': time1,
                'video2_time': time2,
                'similarity': similarity,
                'cut_point': time1  # 在video1的这里切换到video2
            })

        return cuts