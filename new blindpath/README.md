# BlindPath – Assistive Navigation Prototype

BlindPath is an AI-powered assistive navigation prototype built with **Python**, **OpenCV**, **YOLO (`ultralytics`)**, and **Text-to-Speech (`pyttsx3`)**.

## How It Maps to the 5-Step Pipeline

1. **Camera Capture** (`blindpath/pipeline.py`): Reads live frames from a webcam, video file, or the built-in synthetic demo generator.
2. **YOLO Object Detection** (`blindpath/detector.py`): Detects surrounding objects (`person`, `bicycle`, `car`, `bus`, `bench`, etc.).
3. **Direction Detection** (`blindpath/direction.py`): Classifies each object into **left**, **front**, or **right** based on its horizontal position in the frame and estimates relative proximity.
4. **Decision-Making & Prioritization** (`blindpath/prioritizer.py`): Ranks hazards by object risk, closeness, and front-zone urgency, deduplicates alerts, applies speech cooldowns, and builds clear instructions such as:
   > *"Person on your left. Bicycle in front. Car on your right."*
5. **Voice Assistant** (`blindpath/voice.py`): Speaks prioritized instructions asynchronously using `pyttsx3` without blocking video frames.

## Quick Start

### 1. Run Presentation Demo Mode (No Webcam Needed)

Runs synthetic street scenarios (starting with *"Person on your left. Bicycle in front. Car on your right."*) with live OpenCV HUD and voice output:

```powershell
python main.py --demo
```

Press `Space` to pause/resume, `m` to mute/unmute voice, and `q` or `Esc` to exit.

### 2. Run with Live Webcam (YOLO)

> Note: On first run, Ultralytics downloads `yolo11n.pt` if not already cached locally.

```powershell
# Optional: check available camera indices
python main.py --list-cameras

# Run with webcam index 0 (or 1 if using an external/phone virtual camera)
python main.py --source 0 --model yolo11n.pt
```

### 3. Run with a Phone Camera

- **Option A (Wi-Fi IP stream, no PC driver needed):** Run an app like **IP Webcam** on Android on the same Wi-Fi network, then pass its video URL:
  ```powershell
  python main.py --source "http://192.168.1.50:8080/video" --model yolo11n.pt
  ```
- **Option B (USB or Wi-Fi virtual webcam):** Install **DroidCam**, **Iriun Webcam**, or **Camo** on phone + PC, run `python main.py --list-cameras` to find its index (often `1`), then run:
  ```powershell
  python main.py --source 1 --model yolo11n.pt
  ```

### 4. Run on a Video File

```powershell
python main.py --source path/to/street_walk.mp4
```

### 5. Speed & Accuracy Tuning (CPU Laptops)

- **Faster response on CPU:** Lower `--imgsz` to `320` (default is `416`):
  ```powershell
  python main.py --source 0 --model yolo11n.pt --imgsz 320
  ```
- **Higher accuracy:** Use `yolo11s.pt` (slower on CPU than `yolo11n.pt`, more accurate):
  ```powershell
  python main.py --source 0 --model yolo11s.pt --imgsz 416
  ```
- **Walls & potholes:** Standard COCO YOLO models (`yolo11n.pt`) do not have `wall` or `pothole` classes. BlindPath includes fast OpenCV heuristic checks in `blindpath/hazards.py` (disable with `--no-hazards`), and also supports custom YOLO weights trained on pothole/wall datasets via `--model path\to\best.pt`.

### 6. Headless / Text-Only Testing

```powershell
python main.py --demo --headless --no-tts --frames 10
```

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
