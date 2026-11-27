import unittest
import numpy as np
from blindpath.config import BlindPathConfig
from blindpath.detector import BaseDetector, DemoDetector
from blindpath.direction import analyze_directions, classify_direction
from blindpath.models import Detection
from blindpath.pipeline import BlindPathPipeline
from blindpath.prioritizer import AlertPrioritizer
from blindpath.voice import VoiceAssistant
class _StubDetector(BaseDetector):
    def __init__(self, detections: list[Detection]) -> None:
        self._detections = detections
    def detect(self, frame: np.ndarray) -> list[Detection]:
        return list(self._detections)
class BlindPathTests(unittest.TestCase):
    def test_direction_classification_zones(self) -> None:
        frame_w = 1000
        left_obj = Detection("person", 0.9, 50, 100, 200, 400)     # center 125 (0.125)
        front_obj = Detection("bicycle", 0.9, 400, 150, 600, 420)  # center 500 (0.500)
        right_obj = Detection("car", 0.9, 700, 150, 950, 450)      # center 825 (0.825)
        self.assertEqual(classify_direction(left_obj, frame_w), "left")
        self.assertEqual(classify_direction(front_obj, frame_w), "front")
        self.assertEqual(classify_direction(right_obj, frame_w), "right")
    def test_presentation_example_alert_formatting(self) -> None:
        config = BlindPathConfig()
        prioritizer = AlertPrioritizer(config)
        detections = [
             Detection("person", 0.92, 60, 150, 220, 460),
            Detection("bicycle", 0.89, 390, 200, 610, 460),
            Detection("car", 0.95, 720, 180, 940, 440),
        ]
        directed = analyze_directions(
            detections, frame_width=1000, frame_height=500, config=config
        )
        decision = prioritizer.prioritize(directed, now=10.0)
        self.assertTrue(decision.should_speak)
        self.assertEqual(
            decision.message,
            "Person on your left. Bicycle in front. Car on your right.",
        )
    def test_prioritizer_selects_highest_urgency_and_deduplicates(self) -> None:
        config = BlindPathConfig(max_alerts_per_utterance=2, speak_cooldown_seconds=5.0)
        prioritizer = AlertPrioritizer(config)
        detections = [
            Detection("chair", 0.80, 100, 300, 200, 450),     # lower priority on left
            Detection("car", 0.95, 420, 180, 620, 460),       # high priority in front
            Detection("person", 0.90, 740, 200, 880, 460),    # high priority on right
            Detection("person", 0.85, 760, 220, 860, 450),    # duplicate person on right
        ]
         directed = analyze_directions(
            detections, frame_width=1000, frame_height=500, config=config
        )
        first = prioritizer.prioritize(directed, now=1.0)
        self.assertTrue(first.should_speak)
        self.assertEqual(first.message, "Car in front. Person on your right.")
        # Same scene before cooldown expires should not re-trigger speech.
        repeat = prioritizer.prioritize(directed, now=3.0)
        self.assertFalse(repeat.should_speak)
        # After cooldown expires, alert should trigger again.
        after_cooldown = prioritizer.prioritize(directed, now=6.5)
        self.assertTrue(after_cooldown.should_speak)
    def test_pipeline_end_to_end_with_demo_detector(self) -> None:
        spoken: list[str] = []
        config = BlindPathConfig(speak_cooldown_seconds=1.0)
        detector = DemoDetector(width=640, height=360, frames_per_scene=2)
        voice = VoiceAssistant(enabled=False, on_speak=spoken.append)
        pipeline = BlindPathPipeline(config=config, detector=detector, voice=voice)
        frames = pipeline.run(demo=True, headless=True, max_frames=4)
        self.assertEqual(frames, 4)
        self.assertGreaterEqual(len(spoken), 2)
        self.assertEqual(
            spoken[0],
             "Person on your left. Bicycle in front. Car on your right.",
        )
    def test_pipeline_process_frame_empty_scene(self) -> None:
        spoken: list[str] = []
        pipeline = BlindPathPipeline(
            detector=_StubDetector([]),
            voice=VoiceAssistant(enabled=False, on_speak=spoken.append),
        )
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        annotated, decision = pipeline.process_frame(blank, now=1.0)
        self.assertEqual(annotated.shape, (360, 640, 3))
        self.assertFalse(decision.should_speak)
        self.assertEqual(decision.message, "")
        self.assertEqual(spoken, [])
if __name__ == "__main__":
    unittest.main()