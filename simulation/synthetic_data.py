"""
Synthetic SAR Imagery and Environment Generator.
Generates realistic aerial visual (RGB) frames, thermal radiometric matrices,
and simulated environmental obstacles (trees, radio towers, cliffs).
"""

from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import cv2


class SyntheticSAREnvironment:
    """
    Simulates top-down aerial multispectral imagery (RGB + Thermal)
    over forested and mountainous terrain for testing SAR algorithms.
    """

    def __init__(self, frame_width: int = 640, frame_height: int = 480):
        self.width = frame_width
        self.height = frame_height

    def generate_aerial_frame(
        self,
        has_victim: bool = False,
        victim_clothing_color: Tuple[int, int, int] = (0, 0, 220), # BGR: Bright Red
        victim_posture: str = "prone",                             # 'standing', 'prone', 'sitting'
        has_obstacle: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
        """
        Generates synthetic synchronized RGB and thermal frames.
        Returns:
            rgb_frame: (H, W, 3) BGR image
            thermal_matrix: (H, W) float matrix in Celsius
            ground_truth: Ground truth metadata
        """
        # 1. Base Terrain: Forest canopy (ambient temp ~17°C)
        rgb_frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Deep green base
        rgb_frame[:] = (28, 80, 24)

        # Ambient thermal temperature in forest: 16.5°C to 18.5°C
        thermal_celsius = np.random.normal(17.5, 0.4, (self.height, self.width)).astype(np.float32)

        # Add tree texture & canopy noise
        for _ in range(50):
            cx = np.random.randint(0, self.width)
            cy = np.random.randint(0, self.height)
            rad = np.random.randint(12, 35)
            color_var = np.random.randint(-15, 15)
            leaf_color = (
                int(np.clip(28 + color_var, 15, 45)),
                int(np.clip(95 + color_var, 60, 130)),
                int(np.clip(24 + color_var, 10, 45))
            )
            cv2.circle(rgb_frame, (cx, cy), rad, leaf_color, -1)
            # Tree crowns are slightly cooler/shaded
            cv2.circle(thermal_celsius, (cx, cy), rad, float(np.random.uniform(15.8, 16.8)), -1)

        # 2. Add Obstacle if requested (e.g. Communication Tower or Bare Cliff Peak)
        if has_obstacle:
            obs_x, obs_y = int(self.width * 0.4), int(self.height * 0.5)
            # Metallic tower structure in RGB
            cv2.rectangle(rgb_frame, (obs_x - 12, obs_y - 12), (obs_x + 12, obs_y + 12), (180, 180, 190), -1)
            cv2.line(rgb_frame, (obs_x - 18, obs_y), (obs_x + 18, obs_y), (220, 220, 230), 2)
            cv2.line(rgb_frame, (obs_x, obs_y - 18), (obs_x, obs_y + 18), (220, 220, 230), 2)
            # Metal heated by sun ~26°C
            thermal_celsius[obs_y - 12:obs_y + 12, obs_x - 12:obs_x + 12] = 26.5

        gt_info = None

        # 3. Add Missing Person target if requested
        if has_victim:
            vx = int(self.width * 0.55)
            vy = int(self.height * 0.48)

            if victim_posture == "standing":
                bw, bh = 14, 28
            elif victim_posture == "prone":
                bw, bh = 32, 16
            else: # sitting
                bw, bh = 20, 20

            x1 = vx - bw // 2
            y1 = vy - bh // 2
            x2 = x1 + bw
            y2 = y1 + bh

            # Render victim in RGB with bright clothing
            cv2.rectangle(rgb_frame, (x1, y1), (x2, y2), victim_clothing_color, -1)
            # Head / skin tone blip
            cv2.circle(rgb_frame, (vx - bw // 3, vy), 4, (120, 160, 220), -1)

            # Thermal human body signature: 36.6°C
            human_temp = 36.6
            cv2.ellipse(thermal_celsius, (vx, vy), (bw // 2, bh // 2), 0, 0, 360, human_temp, -1)

            gt_info = {
                "bbox": [x1, y1, x2, y2],
                "center_px": (vx, vy),
                "posture": victim_posture,
                "body_temp_c": human_temp
            }

        return rgb_frame, thermal_celsius, gt_info
