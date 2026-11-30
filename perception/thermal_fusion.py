"""
Multi-Spectral Thermal & RGB Sensor Fusion for Search & Rescue.
Fuses standard RGB visual camera frames with long-wave infrared (LWIR/thermal) frames.
Detects biological heat signatures (31°C - 40°C) beneath foliage or in low light.
"""

from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import cv2


class ThermalSensorSimulator:
    """
    Simulates or calibrates raw thermal radiometric data (temperatures in Celsius)
    and maps them to 8-bit visual false-color heatmaps.
    """

    def __init__(self, temp_min: float = 10.0, temp_max: float = 42.0):
        self.temp_min = temp_min
        self.temp_max = temp_max

    def radiometric_to_display(self, thermal_matrix_celsius: np.ndarray, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
        """
        Convert float matrix of temperatures in Celsius to 3-channel BGR heatmap.
        """
        clipped = np.clip(thermal_matrix_celsius, self.temp_min, self.temp_max)
        normalized = ((clipped - self.temp_min) / (self.temp_max - self.temp_min) * 255.0).astype(np.uint8)
        heatmap = cv2.applyColorMap(normalized, colormap)
        return heatmap


class ThermalRGBFusion:
    """
    Aligns and fuses thermal infrared and visible RGB camera streams.
    Extracts thermal hotspots matching human biological temperature signatures.
    """

    def __init__(
        self,
        human_temp_min: float = 31.0,
        human_temp_max: float = 40.0,
        fusion_weight: float = 0.40,
        min_hotspot_area_px: int = 15
    ):
        self.human_temp_min = human_temp_min
        self.human_temp_max = human_temp_max
        self.fusion_weight = fusion_weight
        self.min_hotspot_area_px = min_hotspot_area_px
        self.thermal_sim = ThermalSensorSimulator()

    def fuse(
        self,
        rgb_frame: np.ndarray,
        thermal_celsius: np.ndarray,
        homography_matrix: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Align thermal feed with RGB feed and generate an augmented multi-spectral view.
        Returns:
            fused_frame: RGB frame with thermal heatmap blended over high-interest zones.
            hotspots: List of bounding boxes and max temperatures of biological heat sources.
        """
        h_rgb, w_rgb = rgb_frame.shape[:2]

        # Resize/warp thermal frame to match RGB dimensions if resolutions differ
        if homography_matrix is not None:
            thermal_warped = cv2.warpPerspective(thermal_celsius, homography_matrix, (w_rgb, h_rgb))
        else:
            thermal_warped = cv2.resize(thermal_celsius, (w_rgb, h_rgb), interpolation=cv2.INTER_LINEAR)

        # Segment biological heat signatures
        thermal_mask = (
            (thermal_warped >= self.human_temp_min) &
            (thermal_warped <= self.human_temp_max)
        ).astype(np.uint8) * 255

        # Clean noise with morphological opening and closing
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned_mask = cv2.morphologyEx(thermal_mask, cv2.MORPH_OPEN, kernel)
        cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_DILATE, kernel)

        # Detect hotspot contours
        contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hotspots: List[Dict[str, Any]] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self.min_hotspot_area_px:
                x, y, w, h = cv2.boundingRect(cnt)
                roi_temps = thermal_warped[y:y+h, x:x+w]
                max_temp = float(np.max(roi_temps)) if roi_temps.size > 0 else 0.0
                mean_temp = float(np.mean(roi_temps)) if roi_temps.size > 0 else 0.0

                hotspots.append({
                    "bbox": [x, y, x + w, y + h],
                    "area": float(area),
                    "max_temp_c": round(max_temp, 1),
                    "mean_temp_c": round(mean_temp, 1),
                    "type": "thermal_hotspot",
                    "confidence": min(1.0, 0.5 + (max_temp - self.human_temp_min) / 15.0)
                })

        # Generate blended view
        thermal_display = self.thermal_sim.radiometric_to_display(thermal_warped)
        
        # Apply thermal blend preferentially to hotspot regions
        mask_3ch = cv2.cvtColor(cleaned_mask, cv2.COLOR_GRAY2BGR) / 255.0
        blended_thermal = (
            rgb_frame * (1.0 - self.fusion_weight * mask_3ch) +
            thermal_display * (self.fusion_weight * mask_3ch)
        ).astype(np.uint8)

        return blended_thermal, hotspots
