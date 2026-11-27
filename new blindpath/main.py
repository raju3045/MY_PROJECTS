"""CLI entry point for the BlindPath assistive navigation prototype."""

import argparse

from blindpath.config import BlindPathConfig
from blindpath.detector import DemoDetector, YoloDetector
from blindpath.pipeline import BlindPathPipeline, list_available_cameras
from blindpath.voice import VoiceAssistant


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for running BlindPath."""
    parser = argparse.ArgumentParser(
        description="BlindPath: AI-powered assistive navigation prototype (OpenCV + YOLO + TTS)."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0), video path, or phone stream URL (e.g. http://IP:8080/video).",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List available webcam/virtual camera indices and exit.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in synthetic presentation scenarios without a webcam.",
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="YOLO model weights path or name (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="YOLO confidence threshold between 0 and 1 (default: 0.40).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="YOLO inference image size; smaller (e.g. 320) is faster on CPU (default: 416).",
    )
    parser.add_argument(
        "--no-hazards",
        action="store_true",
        help="Disable built-in OpenCV pothole and close-wall heuristic checks.",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=1.8,
        help="Seconds between repeated identical voice alerts (default: 1.8).",
    )
    parser.add_argument(
        "--rate",
        type=int,
        default=195,
        help="Speech rate in words per minute (default: 195).",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable spoken audio output (print alerts to console only).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening an OpenCV display window.",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process before exiting.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run BlindPath with the requested options."""
    args = parse_args(argv)
    if args.list_cameras:
        cameras = list_available_cameras()
        if cameras:
            print(f"Available camera indices: {', '.join(map(str, cameras))}")
        else:
            print("No cameras detected on indices 0-4.")
        return 0

    config = BlindPathConfig(
        model_path=args.model,
        confidence_threshold=args.conf,
        inference_imgsz=args.imgsz,
        enable_hazard_heuristics=not args.no_hazards and not args.demo,
        speak_cooldown_seconds=args.cooldown,
        speech_rate=args.rate,
    )

    source: str | int = int(args.source) if args.source.isdigit() else args.source
    detector = (
        DemoDetector()
        if args.demo
        else YoloDetector(
            model_path=config.model_path,
            confidence_threshold=config.confidence_threshold,
            imgsz=config.inference_imgsz,
        )
    )
    voice = VoiceAssistant(
        enabled=not args.no_tts,
        rate=config.speech_rate,
        on_speak=lambda msg: print(f"[BlindPath Voice] {msg}"),
    )

    pipeline = BlindPathPipeline(config=config, detector=detector, voice=voice)
    pipeline.run(
        source=source,
        demo=args.demo,
        headless=args.headless,
        max_frames=args.frames,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
