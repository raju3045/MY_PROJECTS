
import cv2
import time
from ultralytics import YOLO

# Use the faster nano model
model = YOLO("yolov8n.pt")

# IMPORTANT: Keep your existing mobile camera URL here
STREAM_URL = "http://192.168.1.107:8080/video"

camera = cv2.VideoCapture(STREAM_URL)

# Reduce camera buffering
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Objects we currently want to recognize
allowed_objects = [
    "person", "chair", "couch",
    "dining table", "car", "bicycle",
    "motorcycle", "bus", "truck",
    "dog", "cat", "bottle",
    "backpack", "suitcase",
    "bench", "potted plant"
]

if not camera.isOpened():
    print("Camera connection failed!")
    exit()

print("BLINDPATH AI STARTED")

while True:
    

    start_time = time.time()

    success, frame = camera.read()

    if not success:
        print("Frame not received")
        break

    # Reduce frame size for faster processing
    frame = cv2.resize(frame, (640, 480))

    # Run YOLO only ONCE per frame
    results = model.predict(
        frame,
        imgsz=416,
        conf=0.55,
        verbose=False
    )

    detected = []

    for box in results[0].boxes:

        class_id = int(box.cls[0])
        name = model.names[class_id]
        confidence = float(box.conf[0])

        if name in allowed_objects:
            detected.append(name)

    # Draw detection boxes
    output = results[0].plot()

    # Calculate processing FPS
    elapsed = time.time() - start_time
    fps = 1 / elapsed if elapsed > 0 else 0

    cv2.putText(
        output,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("BLINDPATH AI", output)

    if detected:
        print("Detected:", detected)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
