"""Shared data models for BlindPath detection and alert decisions."""

from dataclasses import dataclass
from typing import Literal

Direction = Literal["left", "front", "right"]


@dataclass(frozen=True, slots=True)
class Detection:
    """A raw object detection in pixel coordinates."""

    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center_x(self) -> float:
        """Horizontal center of the bounding box in pixels."""
        return (self.x1 + self.x2) / 2.0

    @property
    def width(self) -> float:
        """Bounding box width in pixels."""
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        """Bounding box height in pixels."""
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        """Bounding box area in square pixels."""
        return self.width * self.height


@dataclass(frozen=True, slots=True)
class DirectedObject:
    """A detected object enriched with spatial zone and proximity estimate."""

    detection: Detection
    direction: Direction
    proximity: float
    priority_score: float = 0.0


@dataclass(frozen=True, slots=True)
class AlertDecision:
    """Output of the decision-making system for a single frame."""

    prioritized_objects: tuple[DirectedObject, ...]
    message: str
    should_speak: bool
