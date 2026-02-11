"""Gallery: store feature vectors per person for re-identification."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field


@dataclass
class GalleryEntry:
    person_id: str
    # Exponential moving average of features (single 2048-d vector, L2-normalised)
    ema_feature: np.ndarray
    # Recent raw features for robust matching
    recent_features: list[np.ndarray] = field(default_factory=list)
    frame_index: int = 0
    hit_count: int = 0  # how many times this person has been matched


class ReIDGallery:
    """Stores (person_id, features) for querying. Entries expire by frame age."""

    def __init__(self, max_age_frames: int = 9000, max_features: int = 30, ema_alpha: float = 0.3):
        self.max_age_frames = max_age_frames
        self.max_features = max_features
        self.ema_alpha = ema_alpha
        self._entries: list[GalleryEntry] = []
        self._current_frame = 0

    def add(self, person_id: str, feature: np.ndarray, frame_index: int):
        feature = feature / (np.linalg.norm(feature) + 1e-8)
        existing = next((e for e in self._entries if e.person_id == person_id), None)
        if existing:
            # Update EMA: new_ema = alpha * new_feature + (1-alpha) * old_ema
            existing.ema_feature = self.ema_alpha * feature + (1.0 - self.ema_alpha) * existing.ema_feature
            existing.ema_feature = existing.ema_feature / (np.linalg.norm(existing.ema_feature) + 1e-8)
            existing.recent_features.append(feature)
            if len(existing.recent_features) > self.max_features:
                existing.recent_features = existing.recent_features[-self.max_features:]
            existing.frame_index = frame_index
            existing.hit_count += 1
        else:
            self._entries.append(GalleryEntry(
                person_id=person_id,
                ema_feature=feature.copy(),
                recent_features=[feature],
                frame_index=frame_index,
                hit_count=1,
            ))
        self._prune()

    def set_frame(self, frame_index: int):
        self._current_frame = frame_index
        self._prune()

    def _prune(self):
        self._entries = [e for e in self._entries if (self._current_frame - e.frame_index) < self.max_age_frames]

    def get_all_person_ids(self) -> list[str]:
        return [e.person_id for e in self._entries]

    def get_features_for_person(self, person_id: str) -> np.ndarray:
        entry = next((e for e in self._entries if e.person_id == person_id), None)
        if not entry or not entry.recent_features:
            return np.empty((0, 0))
        return np.array(entry.recent_features, dtype=np.float32)

    def get_all_gallery_features(self) -> tuple[list[str], np.ndarray]:
        """Return (person_ids, features) using EMA features for stable matching."""
        ids = []
        feats = []
        for e in self._entries:
            ids.append(e.person_id)
            feats.append(e.ema_feature)
        if not feats:
            return [], np.empty((0, 0))
        return ids, np.array(feats, dtype=np.float32)

    def get_hit_count(self, person_id: str) -> int:
        entry = next((e for e in self._entries if e.person_id == person_id), None)
        return entry.hit_count if entry else 0
