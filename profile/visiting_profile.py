"""Person Store Visiting Profile: PersonID, enterTime, exitTime, positions, bodyImages."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class Position:
    timestamp: float
    camera_id: str
    x: float
    y: float
    w: float
    h: float


@dataclass
class PersonStoreVisitingProfile:
    person_id: str
    enter_time: float
    exit_time: float
    positions: list[Position] = field(default_factory=list)
    body_images: list[str] = field(default_factory=list)  # paths or refs

    def to_dict(self):
        return {
            "person_id": self.person_id,
            "enter_time": self.enter_time,
            "exit_time": self.exit_time,
            "positions": [
                {"t": p.timestamp, "camera": p.camera_id, "x": p.x, "y": p.y, "w": p.w, "h": p.h}
                for p in self.positions
            ],
            "body_images": self.body_images,
        }


class ProfileStore:
    """Holds visiting profiles; updates enter/exit/positions/body_images."""

    def __init__(self, max_body_images: int = 50):
        self._profiles: dict[str, PersonStoreVisitingProfile] = {}
        self._max_body_images = max_body_images

    def get_or_create(self, person_id: str, timestamp: float, camera_id: str = "default") -> PersonStoreVisitingProfile:
        if person_id not in self._profiles:
            self._profiles[person_id] = PersonStoreVisitingProfile(
                person_id=person_id,
                enter_time=timestamp,
                exit_time=timestamp,
            )
        return self._profiles[person_id]

    def update_seen(self, person_id: str, timestamp: float, camera_id: str, x: float, y: float, w: float, h: float):
        p = self.get_or_create(person_id, timestamp, camera_id)
        p.exit_time = timestamp
        p.positions.append(Position(timestamp=timestamp, camera_id=camera_id, x=x, y=y, w=w, h=h))

    def add_body_image(self, person_id: str, path_or_ref: str, timestamp: float, camera_id: str = "default"):
        p = self.get_or_create(person_id, timestamp, camera_id)
        p.body_images.append(path_or_ref)
        if len(p.body_images) > self._max_body_images:
            p.body_images = p.body_images[-self._max_body_images:]

    def get(self, person_id: str) -> Optional[PersonStoreVisitingProfile]:
        return self._profiles.get(person_id)

    def all_profiles(self) -> list[PersonStoreVisitingProfile]:
        return list(self._profiles.values())
