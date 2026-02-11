"""Gallery: store feature vectors per person for re-identification."""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field


@dataclass
class GalleryEntry:
    person_id: str
    features: list[np.ndarray]
    frame_index: int


class ReIDGallery:
    """Stores (person_id, features) for querying. Entries expire by frame age."""

    def __init__(self, max_age_frames: int = 300):
        self.max_age_frames = max_age_frames
        self._entries: list[GalleryEntry] = []
        self._current_frame = 0

    def add(self, person_id: str, feature: np.ndarray, frame_index: int):
        existing = next((e for e in self._entries if e.person_id == person_id), None)
        if existing:
            existing.features.append(feature)
            existing.frame_index = frame_index
            if len(existing.features) > 50:
                existing.features = existing.features[-50:]
        else:
            self._entries.append(GalleryEntry(person_id=person_id, features=[feature], frame_index=frame_index))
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
        if not entry or not entry.features:
            return np.empty((0, 0))
        return np.array(entry.features, dtype=np.float32)

    def get_all_gallery_features(self) -> tuple[list[str], np.ndarray]:
        ids = []
        feats = []
        for e in self._entries:
            if e.features:
                avg = np.mean(e.features, axis=0)
                avg = avg / (np.linalg.norm(avg) + 1e-8)
                ids.append(e.person_id)
                feats.append(avg)
        if not feats:
            return [], np.empty((0, 0))
        return ids, np.array(feats, dtype=np.float32)
