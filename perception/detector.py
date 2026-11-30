"""
Real-time Target Detector for Autonomous Search and Rescue.
Combines RGB visual features, motion/silhouette cues, and thermal hotspot detections.
Outputs candidates for deep Generative AI (VLM) verification.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class DetectionCandidate:
    bbox: List[int]               # [x1, y1, x2, y2]
    class_name: str              # e.g., 'person', 'thermal_hotspot', 'clothing'
    confidence: float            # 0.0 to 1.0
    center_px: Tuple[int, int]   # (cx, cy)
    area_px: int
    thermal_temp_c: Optional[float] = None
    crop: Optional[np.ndarray] = None


class EdgeSARDetector:
    """
    Onboard edge detector optimized for UAV search and rescue.
    Identifies people, bright clothing, tents, and thermal anomalies.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.40,
        nms_iou_threshold: float = 0.45,
        target_classes: Optional[List[str]] = None
    ):
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.target_classes = target_classes or ["person", "human", "clothing", "tent", "backpack"]

    def compute_iou(self, boxA: List[int], boxB: List[int]) -> float:
        """Compute Intersection over Union (IoU) between two bounding boxes."""
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0

        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return float(iou)

    def non_max_suppression(self, candidates: List[DetectionCandidate]) -> List[DetectionCandidate]:
        """Suppresses overlapping bounding boxes keeping highest confidence."""
        if not candidates:
            return []

        # Sort descending by confidence
        sorted_candidates = sorted(candidates, key=lambda c: c.confidence, reverse=True)
        keep: List[DetectionCandidate] = []

        for cand in sorted_candidates:
            discard = False
            for kept in keep:
                if self.compute_iou(cand.bbox, kept.bbox) > self.nms_iou_threshold:
                    # If overlapping candidate has thermal information, transfer to kept
                    if cand.thermal_temp_c and not kept.thermal_temp_c:
                        kept.thermal_temp_c = cand.thermal_temp_c
                    discard = True
                    break
            if not discard:
                keep.append(cand)

        return keep

    def detect_prominent_clothing(self, rgb_frame: np.ndarray) -> List[DetectionCandidate]:
        """
        Detects high-visibility search & rescue clothing (safety orange, bright yellow, red, royal blue)
        commonly worn by hikers or rescue gear.
        """
        hsv = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2HSV)
        h, w = rgb_frame.shape[:2]

        # Orange & Red mask
        lower_red1 = np.array([0, 110, 90])
        upper_red1 = np.array([12, 255, 255])
        lower_red2 = np.array([168, 110, 90])
        upper_red2 = np.array([180, 255, 255])
        mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)

        # High-vis Yellow / Neon Green mask
        lower_yellow = np.array([20, 120, 120])
        upper_yellow = np.array([35, 255, 255])
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # Royal Blue mask
        lower_blue = np.array([100, 130, 90])
        upper_blue = np.array([130, 255, 255])
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        combined_mask = mask_red | mask_yellow | mask_blue
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_DILATE, kernel)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: List[DetectionCandidate] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter noise and huge landscape blobs
            if 60 < area < (h * w * 0.15):
                x, y, bw, bh = cv2.boundingRect(cnt)
                # Aspect ratio check: humans/backpacks/tents usually have aspect ratio 0.3 to 2.5
                aspect_ratio = float(bw) / float(bh)
                if 0.25 <= aspect_ratio <= 3.0:
                    cx = x + bw // 2
                    cy = y + bh // 2
                    pad = 12
                    x1 = max(0, x - pad)
                    y1 = max(0, y - pad)
                    x2 = min(w, x + bw + pad)
                    y2 = min(h, y + bh + pad)
                    crop = rgb_frame[y1:y2, x1:x2].copy()

                    confidence = min(0.92, 0.50 + float(area) / (area + 1500.0) * 0.4)
                    candidates.append(DetectionCandidate(
                        bbox=[x1, y1, x2, y2],
                        class_name="high_vis_subject",
                        confidence=confidence,
                        center_px=(cx, cy),
                        area_px=int(area),
                        crop=crop
                    ))

        return candidates

    def detect(
        self,
        rgb_frame: np.ndarray,
        thermal_hotspots: Optional[List[Dict[str, Any]]] = None
    ) -> List[DetectionCandidate]:
        """
        Runs full detection pass over the RGB frame and integrates thermal hotspots.
        Returns deduplicated detection candidates with cropped visual regions.
        """
        h, w = rgb_frame.shape[:2]
        all_candidates: List[DetectionCandidate] = []

        # 1. Detect high-visibility clothing / gear
        clothing_candidates = self.detect_prominent_clothing(rgb_frame)
        all_candidates.extend(clothing_candidates)

        # 2. Integrate thermal hotspots if provided
        if thermal_hotspots:
            for spot in thermal_hotspots:
                x1, y1, x2, y2 = spot["bbox"]
                # Add bounding box padding for visual context
                pad = 15
                cx1 = max(0, x1 - pad)
                cy1 = max(0, y1 - pad)
                cx2 = min(w, x2 + pad)
                cy2 = min(h, y2 + pad)

                crop = rgb_frame[cy1:cy2, cx1:cx2].copy() if (cx2 > cx1 and cy2 > cy1) else None
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                all_candidates.append(DetectionCandidate(
                    bbox=[x1, y1, x2, y2],
                    class_name="thermal_human_signature",
                    confidence=float(spot["confidence"]),
                    center_px=(cx, cy),
                    area_px=int(spot["area"]),
                    thermal_temp_c=spot.get("max_temp_c"),
                    crop=crop
                ))

        # 3. Filter candidates below threshold and apply NMS
        filtered = [c for c in all_candidates if c.confidence >= self.confidence_threshold]
        suppressed = self.non_max_suppression(filtered)

        return suppressed
