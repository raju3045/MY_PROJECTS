import time
import cv2
import numpy as np
from blindpath.config import BlindPathConfig
from blindpath.detector import BaseDetector, DemoDetector, YoloDetector
from blindpath.direction import analyze_directions
from blindpath.models import AlertDecision, DirectedObject
from blindpath.prioritizer import AlertPrioritizer
from blindpath.voice import VoiceAssistant
_ZONE_COLORS = {
    "high": (50, 70, 240),
    "medium": (0, 190, 255),
    "low": (80, 210, 120),
}
def _box_color(obj: DirectedObject) -> tuple[int, int, int]:
    if obj.priority_score >= 1.15 or obj.direction == "front":
        return _ZONE_COLORS["high"]
    if obj.priority_score >= 0.85:
        return _ZONE_COLORS["medium"]
    return _ZONE_COLORS["low"]
def draw_hud(
    frame: np.ndarray,
    directed_objects: list[DirectedObject],
    decision: AlertDecision,
    config: BlindPathConfig,
    last_spoken_message: str,
    voice_enabled: bool,
 ) -> np.ndarray:
    """Render direction zones, bounding boxes, and the active voice subtitle."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    left_x = int(w * config.left_threshold)
    right_x = int(w * config.right_threshold)
    # Vertical dividers for left / front / right zones.
    cv2.line(canvas, (left_x, 0), (left_x, h), (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(canvas, (right_x, 0), (right_x, h), (180, 180, 180), 1, cv2.LINE_AA)
    zone_headers = [
        ("LEFT", left_x // 2),
        ("FRONT", (left_x + right_x) // 2),
        ("RIGHT", (right_x + w) // 2),
    ]
    for label, center_x in zone_headers:
        cv2.putText(
            canvas,
            label,
            (center_x - 32, h - 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    prioritized_ids = {id(obj.detection) for obj in decision.prioritized_objects}
    for obj in directed_objects:
        det = obj.detection
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        color = _box_color(obj)
        thickness = 3 if id(det) in prioritized_ids else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        tag = f"{det.label} [{obj.direction}] {det.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = max(th + 8, y1)
        cv2.rectangle(
            canvas,
            (x1, label_y - th - 8),
            (x1 + tw + 8, label_y),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            tag,
            (x1 + 4, label_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )
    # Bottom subtitle bar for spoken instruction.
    cv2.rectangle(canvas, (0, h - 52), (w, h), (20, 20, 24), -1)
    voice_badge = "VOICE ON" if voice_enabled else "MUTED"
    subtitle = last_spoken_message or "Path clear."
    cv2.putText(
        canvas,
        f"[{voice_badge}] {subtitle}",
        (16, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
         cv2.LINE_AA,
    )
    return canvas
class BlindPathPipeline:
    """Coordinates capture, YOLO detection, direction analysis, prioritization, and TTS."""
    def __init__(
        self,
        config: BlindPathConfig | None = None,
        detector: BaseDetector | None = None,
        voice: VoiceAssistant | None = None,
    ) -> None:
        self.config = config or BlindPathConfig()
        self.detector = detector or YoloDetector(
            model_path=self.config.model_path,
            confidence_threshold=self.config.confidence_threshold,
        )
        self.prioritizer = AlertPrioritizer(self.config)
        self.voice = voice or VoiceAssistant(
            enabled=True,
            rate=self.config.speech_rate,
            on_speak=lambda msg: print(f"[BlindPath Voice] {msg}"),
        )
        self.last_spoken_message = ""
    def process_frame(
        self, frame: np.ndarray, now: float | None = None
    ) -> tuple[np.ndarray, AlertDecision]:
        """Run Steps 2-5 on a single BGR frame and return annotated HUD + decision."""
        h, w = frame.shape[:2]
        detections = self.detector.detect(frame)
        directed = analyze_directions(detections, frame_width=w, frame_height=h, config=self.config)
        decision = self.prioritizer.prioritize(directed, now=now)
        if decision.should_speak and decision.message:
            self.last_spoken_message = decision.message
            self.voice.speak(decision.message)
        annotated = draw_hud(
            frame=frame,
            directed_objects=directed,
            decision=decision,
            config=self.config,
            last_spoken_message=self.last_spoken_message or decision.message,
            voice_enabled=self.voice.enabled,
        )
        return annotated, decision
     def run(
        self,
        source: str | int = 0,
        demo: bool = False,
        headless: bool = False,
        max_frames: int | None = None,
    ) -> int:
        """Run the live capture-and-assist loop until stopped or max_frames reached."""
        cap: cv2.VideoCapture | None = None
        demo_detector: DemoDetector | None = None
        if demo:
            if not isinstance(self.detector, DemoDetector):
                demo_detector = DemoDetector()
                self.detector = demo_detector
            else:
                demo_detector = self.detector
        else:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise RuntimeError(
                    f"Could not open video source {source!r}. "
                    "Use --demo to run without a camera."
                )
        frames_processed = 0
        paused = False
        last_annotated: np.ndarray | None = None
        try:
            while max_frames is None or frames_processed < max_frames:
                if not paused:
                    if demo_detector is not None:
                        frame = demo_detector.next_frame()
                        time.sleep(0.03)
                    else:
                        assert cap is not None
                        ok, frame = cap.read()
                        if not ok:
                            break
                    last_annotated, _ = self.process_frame(frame)
                    frames_processed += 1
                if not headless and last_annotated is not None:
                    cv2.imshow("BlindPath - Assistive Navigation Prototype", last_annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord(" "):
                        paused = not paused
                    elif key == ord("m"):
                        self.voice.enabled = not self.voice.enabled
        finally:
            if cap is not None:
                cap.release()
            if not headless:
                cv2.destroyAllWindows()
            self.voice.stop()
        return frames_processed