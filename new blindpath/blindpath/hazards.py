"""Lightweight OpenCV ground-hazard (pothole) and close-wall detector."""

import cv2
import numpy as np

from blindpath.models import Detection


def _overlaps_existing(
    box: tuple[float, float, float, float],
    existing: list[Detection],
    iou_threshold: float = 0.25,
) -> bool:
    """Return True if a candidate box substantially overlaps an existing detection."""
    x1, y1, x2, y2 = box
    area_a = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area_a <= 0:
        return False

    for det in existing:
        ix1 = max(x1, det.x1)
        iy1 = max(y1, det.y1)
        ix2 = min(x2, det.x2)
        iy2 = min(y2, det.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            continue
        area_b = det.area
        union = area_a + area_b - inter
        if union > 0 and (inter / union) >= iou_threshold:
            return True
    return False


class HazardDetector:
    """Fast OpenCV heuristic detector for potholes and close front walls.

    Note: Standard COCO-pretrained YOLO weights do not include 'pothole' or 'wall'
    classes. This detector complements YOLO (or a custom-trained model) with
    millisecond-level OpenCV checks for ground depressions and blocked flat walls.
    """

    def __init__(
        self,
        detect_potholes: bool = True,
        detect_walls: bool = True,
    ) -> None:
        self.detect_potholes = detect_potholes
        self.detect_walls = detect_walls

    def detect(
        self,
        frame: np.ndarray,
        existing_detections: list[Detection] | None = None,
    ) -> list[Detection]:
        """Detect candidate potholes and close walls not already explained by YOLO."""
        h, w = frame.shape[:2]
        if h < 40 or w < 40:
            return []

        existing = existing_detections or []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        results: list[Detection] = []

        if self.detect_potholes:
            results.extend(self._find_potholes(gray, w, h, existing))
        if self.detect_walls:
            wall = self._find_close_wall(gray, w, h, existing)
            if wall is not None:
                results.append(wall)

        return results

    def _find_potholes(
        self,
        gray: np.ndarray,
        w: int,
        h: int,
        existing: list[Detection],
    ) -> list[Detection]:
        """Highlight dark enclosed depressions on the lower walking surface."""
        roi_top = int(h * 0.55)
        roi_bottom = int(h * 0.95)
        roi = gray[roi_top:roi_bottom, :]
        if roi.size == 0 or float(np.mean(roi)) < 45.0:
            return []

        blurred = cv2.GaussianBlur(roi, (7, 7), 0)
        bg_w = max(31, (w // 6) | 1)
        bg_h = max(31, (roi.shape[0] // 2) | 1)
        local_bg = cv2.boxFilter(blurred, -1, (bg_w, bg_h))
        depression = cv2.subtract(local_bg, blurred)
        _, mask = cv2.threshold(depression, 32, 255, cv2.THRESH_BINARY)

        clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, clean_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, clean_kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi_area = float(roi.shape[0] * roi.shape[1])
        min_area = max(350.0, roi_area * 0.008)
        max_area = roi_area * 0.35

        potholes: list[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh <= 0 or bw <= 0:
                continue
            aspect = bw / float(bh)
            if not (0.4 <= aspect <= 4.5):
                continue

            # Ensure the region is genuinely darker than its surrounding ground.
            patch_mean = float(np.mean(roi[y : y + bh, x : x + bw]))
            surround_mean = float(np.mean(roi))
            if surround_mean - patch_mean < 22.0:
                continue

            box = (float(x), float(roi_top + y), float(x + bw), float(roi_top + y + bh))
            if _overlaps_existing(box, existing):
                continue

            confidence = min(0.85, 0.45 + ((surround_mean - patch_mean) / 140.0))
            potholes.append(
                Detection(
                    label="pothole",
                    confidence=round(confidence, 2),
                    x1=box[0],
                    y1=box[1],
                    x2=box[2],
                    y2=box[3],
                )
            )
            if len(potholes) >= 2:
                break

        return potholes

    def _find_close_wall(
        self,
        gray: np.ndarray,
        w: int,
        h: int,
        existing: list[Detection],
    ) -> Detection | None:
        """Detect a large uniform/low-texture surface blocking the forward path."""
        x1, x2 = int(w * 0.25), int(w * 0.75)
        y1, y2 = int(h * 0.20), int(h * 0.75)
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        mean_luma = float(np.mean(roi))
        std_luma = float(np.std(roi))
        # Reject dark/unlit frames (e.g., covered camera) and completely flat digital blanks.
        if mean_luma < 40.0 or std_luma < 1.5:
            return None

        edges = cv2.Canny(roi, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / float(edges.size)
        lap_var = float(cv2.Laplacian(roi, cv2.CV_64F).var())

        if edge_density < 0.012 and lap_var < 28.0:
            box = (float(x1), float(y1), float(x2), float(y2))
            if _overlaps_existing(box, existing, iou_threshold=0.15):
                return None
            return Detection(
                label="wall",
                confidence=0.65,
                x1=box[0],
                y1=box[1],
                x2=box[2],
                y2=box[3],
            )
        return None
