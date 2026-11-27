"""Step 3: Direction detection and proximity estimation."""

from blindpath.config import BlindPathConfig
from blindpath.models import Detection, DirectedObject, Direction


def classify_direction(
    detection: Detection,
    frame_width: int,
    left_threshold: float = 0.35,
    right_threshold: float = 0.65,
) -> Direction:
    """Classify a detection as 'left', 'front', or 'right' by horizontal center."""
    if frame_width <= 0:
        raise ValueError("frame_width must be positive.")

    normalized_x = detection.center_x / float(frame_width)
    if normalized_x < left_threshold:
        return "left"
    if normalized_x > right_threshold:
        return "right"
    return "front"


def estimate_proximity(
    detection: Detection,
    frame_width: int,
    frame_height: int,
) -> float:
    """Estimate relative closeness from bounding-box coverage in [0.0, 1.0]."""
    frame_area = float(frame_width * frame_height)
    if frame_area <= 0:
        return 0.0
    ratio = detection.area / frame_area
    return min(1.0, max(0.0, ratio * 2.5))


def analyze_directions(
    detections: list[Detection],
    frame_width: int,
    frame_height: int,
    config: BlindPathConfig,
) -> list[DirectedObject]:
    """Attach direction and proximity metadata to all detections in a frame."""
    return [
        DirectedObject(
            detection=det,
            direction=classify_direction(
                det,
                frame_width=frame_width,
                left_threshold=config.left_threshold,
                right_threshold=config.right_threshold,
            ),
            proximity=estimate_proximity(det, frame_width, frame_height),
        )
        for det in detections
    ]
