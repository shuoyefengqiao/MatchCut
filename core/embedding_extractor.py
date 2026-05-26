import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import os
import ssl
from typing import List, Dict, Any
import json

# 禁用SSL证书验证
ssl._create_default_https_context = ssl._create_unverified_context


class EmbeddingExtractor:
    def __init__(self, model_type: str = "resnet50", device: str = "auto", use_pretrained_weights: bool = True):
        self.model_type = model_type
        self.device = self._setup_device(device)
        self.use_pretrained_weights = use_pretrained_weights
        self.model = self._load_model()
        self.transform = self._get_transform()

    def _setup_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_model(self) -> nn.Module:
        """加载预训练模型"""
        if self.model_type == "resnet50":
            # 使用新版本的weights参数
            try:
                model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            except:
                # 回退到旧版本
                model = models.resnet50(pretrained=True)
            # 移除最后的全连接层，使用特征层
            model = nn.Sequential(*list(model.children())[:-1])
        elif self.model_type == "clip":
            try:
                import clip
                model, preprocess = clip.load("ViT-B/32", device=self.device)
                return model, preprocess
            except ImportError:
                print("CLIP not available, falling back to ResNet50")
                return self._load_model()
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        model = model.to(self.device)
        model.eval()
        return model

    def _get_transform(self):
        """获取图像预处理transform"""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def extract_from_image(self, image: Image.Image) -> np.ndarray:
        """从单张图像提取特征"""
        if isinstance(self.model, tuple):  # CLIP模型
            model, preprocess = self.model
            image_input = preprocess(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                image_features = model.encode_image(image_input)
            return image_features.cpu().numpy().flatten()
        else:
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = self.model(image_tensor)
            return features.cpu().numpy().flatten()

    def extract_from_video(self, video_path: str, frame_interval: float = 0.5) -> Dict[int, np.ndarray]:
        """从视频中提取帧特征"""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval_frames = int(fps * frame_interval)

        embeddings = {}
        frame_count = 0
        success = True

        with torch.no_grad():
            while success:
                success, frame = cap.read()
                if not success:
                    break

                if frame_count % frame_interval_frames == 0:
                    # 修正：BGR到RGB转换的正确常量名
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # 修正这里
                    image = Image.fromarray(frame_rgb)

                    # 提取特征
                    embedding = self.extract_from_image(image)
                    embeddings[frame_count] = embedding

                frame_count += 1

        cap.release()
        return embeddings

    def save_embeddings(self, embeddings: Dict[int, np.ndarray], output_path: str):
        """保存特征到JSON文件"""
        embeddings_serializable = {
            str(k): v.tolist() for k, v in embeddings.items()
        }

        with open(output_path, 'w') as f:
            json.dump(embeddings_serializable, f)

    def load_embeddings(self, embeddings_path: str) -> Dict[int, np.ndarray]:
        """从JSON文件加载特征"""
        with open(embeddings_path, 'r') as f:
            embeddings_loaded = json.load(f)

        return {int(k): np.array(v) for k, v in embeddings_loaded.items()}