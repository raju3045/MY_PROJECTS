"""Step 2: YOLO object detection and presentation demo scene generator."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from blindpath.models import Detection


class BaseDetector(ABC):
    """Interface for frame object detectors."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run object detection on an OpenCV BGR frame."""


class YoloDetector(BaseDetector):
    """Ultralytics YOLO wrapper for real-time object detection."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence_threshold: float = 0.40,
        imgsz: int = 416,
    ) -> None:
        self._model_path = model_path
        self._confidence_threshold = confidence_threshold
        self._imgsz = imgsz
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self._model_path)
        return self._model

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect objects in a BGR frame using YOLO."""
        model = self._ensure_loaded()
        results = model.predict(
            frame,
            conf=self._confidence_threshold,
            imgsz=self._imgsz,
            max_det=20,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        names = result.names
        boxes = result.boxes
        if boxes is None:
            return []

        detections: list[Detection] = []
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            label = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(names[cls_id])
            detections.append(
                Detection(
                    label=label,
                    confidence=conf,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections


@dataclass(frozen=True, slots=True)
class _DemoObjectSpec:
    label: str
    confidence: float
    nx1: float
    ny1: float
    nx2: float
    ny2: float
    color: tuple[int, int, int]


_DEMO_SCENES: tuple[tuple[str, tuple[_DemoObjectSpec, ...]], ...] = (
    (
        "Scenario 1: Street Crossing (Presentation Example)",
        (
            _DemoObjectSpec("person", 0.93, 0.08, 0.34, 0.25, 0.86, (80, 210, 120)),
            _DemoObjectSpec("bicycle", 0.90, 0.40, 0.45, 0.60, 0.84, (0, 200, 255)),
            _DemoObjectSpec("car", 0.96, 0.72, 0.40, 0.95, 0.80, (70, 90, 240)),
        ),
    ),
    (
        "Scenario 2: Sidewalk Approach",
        (
            _DemoObjectSpec("bench", 0.84, 0.06, 0.56, 0.27, 0.84, (190, 160, 80)),
            _DemoObjectSpec("bus", 0.95, 0.36, 0.22, 0.66, 0.78, (50, 70, 240)),
            _DemoObjectSpec("person", 0.91, 0.76, 0.36, 0.91, 0.86, (80, 210, 120)),
        ),
    ),
    (
        "Scenario 3: Park & Driveway",
        (
            _DemoObjectSpec("dog", 0.88, 0.12, 0.58, 0.28, 0.86, (180, 140, 220)),
            _DemoObjectSpec("car", 0.94, 0.38, 0.42, 0.62, 0.82, (70, 90, 240)),
        ),
    ),
)


def _draw_demo_silhouette(
    frame: np.ndarray,
    spec: _DemoObjectSpec,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> None:
    """Draw a simple recognizable visual shape for a demo object."""
    cx = (x1 + x2) // 2
    w = max(10, x2 - x1)
    h = max(10, y2 - y1)

    if spec.label == "person":
        head_r = max(8, w // 5)
        cv2.circle(frame, (cx, y1 + head_r + 4), head_r, spec.color, -1)
        cv2.rectangle(
            frame,
            (cx - w // 4, y1 + 2 * head_r + 8),
            (cx + w // 4, y2 - h // 3),
            spec.color,
            -1,
        )
        cv2.line(frame, (cx - w // 7, y2 - h // 3), (cx - w // 5, y2), spec.color, 6)
        cv2.line(frame, (cx + w // 7, y2 - h // 3), (cx + w // 5, y2), spec.color, 6)
    elif spec.label in {"car", "bus"}:
        body_top = y1 + h // 4
        cv2.rectangle(frame, (x1 + 4, body_top), (x2 - 4, y2 - 14), spec.color, -1)
        cv2.rectangle(
            frame,
            (x1 + w // 5, y1 + 4),
            (x2 - w // 5, body_top + 6),
            spec.color,
            -1,
        )
        wheel_r = max(8, h // 9)
        cv2.circle(frame, (x1 + w // 4, y2 - wheel_r), wheel_r, (35, 35, 35), -1)
        cv2.circle(frame, (x2 - w // 4, y2 - wheel_r), wheel_r, (35, 35, 35), -1)
    elif spec.label == "bicycle":
        wheel_r = max(12, min(w, h) // 4)
        left_w = (x1 + wheel_r + 6, y2 - wheel_r - 4)
        right_w = (x2 - wheel_r - 6, y2 - wheel_r - 4)
        cv2.circle(frame, left_w, wheel_r, spec.color, 4)
        cv2.circle(frame, right_w, wheel_r, spec.color, 4)
        cv2.line(frame, left_w, (cx, y1 + h // 3), spec.color, 4)
        cv2.line(frame, (cx, y1 + h // 3), right_w, spec.color, 4)
        cv2.line(frame, left_w, right_w, spec.color, 3)
    else:
        cv2.rectangle(frame, (x1 + 6, y1 + 8), (x2 - 6, y2 - 6), spec.color, -1)


class DemoDetector(BaseDetector):
    """Generates synthetic camera scenes and matching detections for demos/tests."""

    def __init__(self, width: int = 960, height: int = 540, frames_per_scene: int = 90) -> None:
        self.width = width
        self.height = height
        self.frames_per_scene = max(1, frames_per_scene)
        self._frame_index = 0
        self._last_detections: list[Detection] = []

    def next_frame(self) -> np.ndarray:
        """Render the next synthetic street scene frame."""
        scene_idx = (self._frame_index // self.frames_per_scene) % len(_DEMO_SCENES)
        scene_title, specs = _DEMO_SCENES[scene_idx]

        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Sky and sidewalk gradient background.
        horizon = int(self.height * 0.42)
        frame[:horizon, :] = (55, 42, 34)
        frame[horizon:, :] = (72, 72, 78)

        # Perspective road lines for visual context.
        cv2.line(frame, (self.width // 2, horizon), (self.width // 6, self.height), (120, 120, 125), 2)
        cv2.line(frame, (self.width // 2, horizon), (5 * self.width // 6, self.height), (120, 120, 125), 2)

        sway = int(math.sin(self._frame_index * 0.08) * 10)
        detections: list[Detection] = []
        for spec in specs:
            x1 = max(0, int(spec.nx1 * self.width) + sway)
            y1 = max(0, int(spec.ny1 * self.height))
            x2 = min(self.width - 1, int(spec.nx2 * self.width) + sway)
            y2 = min(self.height - 1, int(spec.ny2 * self.height))
            _draw_demo_silhouette(frame, spec, x1, y1, x2, y2)
            detections.append(
                Detection(
                    label=spec.label,
                    confidence=spec.confidence,
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                )
            )

        cv2.putText(
            frame,
            f"DEMO MODE | {scene_title}",
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 240, 240),
            2,
        )

        self._last_detections = detections
        self._frame_index += 1
        return frame

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Return detections aligned with the most recently generated demo frame."""
        if not self._last_detections:
            # Allow direct detect() calls with a blank frame in tests.
            _, specs = _DEMO_SCENES[0]
            h, w = frame.shape[:2]
            return [
                Detection(
                    label=spec.label,
                    confidence=spec.confidence,
                    x1=spec.nx1 * w,
                    y1=spec.ny1 * h,
                    x2=spec.nx2 * w,
                    y2=spec.ny2 * h,
                )
                for spec in specs
            ]
        return list(self._last_detections)
