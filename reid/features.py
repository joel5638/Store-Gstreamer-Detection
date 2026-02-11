"""Feature extraction for re-ID (ResNet50-style embeddings)."""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T


class FeatureExtractor:
    def __init__(self, height: int = 256, width: int = 128, device: str = "auto"):
        self.h, self.w = height, width
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.model = nn.Sequential(*list(backbone.children())[:-1])
        self.model.eval().to(self.device)
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def extract(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.empty((0, 2048), dtype=np.float32)
        tensors = []
        for crop in crops:
            resized = cv2.resize(crop, (self.w, self.h))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            t = self.transform(rgb)
            tensors.append(t)
        batch = torch.stack(tensors).to(self.device)
        feats = self.model(batch).squeeze(-1).squeeze(-1)
        feats = nn.functional.normalize(feats, p=2, dim=1)
        return feats.cpu().numpy().astype(np.float32)
