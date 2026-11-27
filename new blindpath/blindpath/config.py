"""Configuration settings for the BlindPath assistive navigation system."""

from dataclasses import dataclass, field


DEFAULT_CLASS_PRIORITIES: dict[str, float] = {
    "car": 1.00,
    "truck": 1.00,
    "bus": 1.00,
    "train": 1.00,
    "motorcycle": 0.95,
    "pothole": 0.95,
    "bicycle": 0.90,
    "wall": 0.90,
    "stairs": 0.90,
    "person": 0.85,
    "dog": 0.75,
    "stop sign": 0.70,
    "fire hydrant": 0.70,
    "traffic light": 0.65,
    "bench": 0.65,
    "chair": 0.60,
    "potted plant": 0.55,
    "suitcase": 0.55,
    "backpack": 0.50,
}


@dataclass(slots=True)
class BlindPathConfig:
    """Runtime configuration for detection, direction zones, alerts, and TTS."""

    model_path: str = "yolo11n.pt"
    confidence_threshold: float = 0.40
    inference_imgsz: int = 416
    enable_hazard_heuristics: bool = True
    left_threshold: float = 0.35
    right_threshold: float = 0.65
    max_alerts_per_utterance: int = 3
    speak_cooldown_seconds: float = 1.8
    speech_rate: int = 195
    front_weight_bonus: float = 0.25
    default_class_priority: float = 0.40
    class_priorities: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CLASS_PRIORITIES)
    )

    def __post_init__(self) -> None:
        if not 0.0 < self.left_threshold < self.right_threshold < 1.0:
            raise ValueError(
                "Thresholds must satisfy 0.0 < left_threshold < right_threshold < 1.0."
            )
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0.")
        if self.inference_imgsz < 128:
            raise ValueError("inference_imgsz must be at least 128.")
        if self.max_alerts_per_utterance < 1:
            raise ValueError("max_alerts_per_utterance must be at least 1.")
        if self.speak_cooldown_seconds < 0.0:
            raise ValueError("speak_cooldown_seconds must be non-negative.")
