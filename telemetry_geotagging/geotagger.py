"""
Target Geo-Localization and Incident Dispatcher.
Translates pixel coordinates from camera frames and gimbal/drone attitude
into precision ground coordinates (WGS-84 Latitude, Longitude) using ray-casting.
"""

from typing import Tuple, Dict, Any, Optional
import math
import time
import uuid
import numpy as np
from navigation_planning.path_planner import GeoUtils
from perception.vlm_analyst import SituationReport


class CameraModel:
    """Pinhole camera model with gimbal attitude."""

    def __init__(
        self,
        image_width: int = 1920,
        image_height: int = 1080,
        fov_horizontal_deg: float = 72.0,
        fov_vertical_deg: float = 54.0
    ):
        self.w = image_width
        self.h = image_height
        self.fov_h = math.radians(fov_horizontal_deg)
        self.fov_v = math.radians(fov_vertical_deg)

        # Compute focal lengths in pixels
        self.fx = (self.w / 2.0) / math.tan(self.fov_h / 2.0)
        self.fy = (self.h / 2.0) / math.tan(self.fov_v / 2.0)
        self.cx = self.w / 2.0
        self.cy = self.h / 2.0


class TargetGeoTagger:
    """
    Computes precise ground geodetic coordinates for visual detections.
    Projects line-of-sight ray from camera center through detection bounding box onto ground.
    """

    def __init__(self, camera_model: Optional[CameraModel] = None):
        self.camera = camera_model or CameraModel()

    def pixel_to_ray_camera_frame(self, u: float, v: float) -> np.ndarray:
        """Normalized unit vector in camera coordinate system (X: right, Y: down, Z: optical axis forward)."""
        x_c = (u - self.camera.cx) / self.camera.fx
        y_c = (v - self.camera.cy) / self.camera.fy
        z_c = 1.0

        ray = np.array([x_c, y_c, z_c], dtype=np.float64)
        return ray / np.linalg.norm(ray)

    def euler_to_rotation_matrix(self, roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
        """Rotation matrix from Euler angles (ZYX convention)."""
        # Yaw (Z)
        Rz = np.array([
            [math.cos(yaw_rad), -math.sin(yaw_rad), 0],
            [math.sin(yaw_rad),  math.cos(yaw_rad), 0],
            [0,                  0,                 1]
        ])
        # Pitch (Y)
        Ry = np.array([
            [math.cos(pitch_rad), 0, math.sin(pitch_rad)],
            [0,                   1, 0],
            [-math.sin(pitch_rad), 0, math.cos(pitch_rad)]
        ])
        # Roll (X)
        Rx = np.array([
            [1, 0,                  0],
            [0, math.cos(roll_rad), -math.sin(roll_rad)],
            [0, math.sin(roll_rad),  math.cos(roll_rad)]
        ])
        return Rz @ Ry @ Rx

    def project_pixel_to_ground(
        self,
        pixel_u: float,
        pixel_v: float,
        drone_lat: float,
        drone_lon: float,
        drone_alt_agl_m: float,
        drone_yaw_deg: float,
        gimbal_pitch_deg: float = -60.0,
        gimbal_roll_deg: float = 0.0,
        ground_elevation_m: float = 0.0
    ) -> Dict[str, Any]:
        """
        Projects pixel location (u, v) to ground coordinate (Latitude, Longitude).
        Returns target position in WGS-84 and estimated horizontal accuracy radius.
        """
        if drone_alt_agl_m <= 0.5:
            return {
                "latitude": drone_lat,
                "longitude": drone_lon,
                "distance_from_drone_m": 0.0,
                "ground_accuracy_radius_m": 1.0
            }

        # 1. Ray in camera coordinate frame
        ray_cam = self.pixel_to_ray_camera_frame(pixel_u, pixel_v)

        # 2. Camera-to-Drone mapping
        # In typical drone gimbal:
        # Camera Z is forward, X is right, Y is down
        # Drone NED: X is North, Y is East, Z is Down
        # Total pitch is gimbal pitch + drone pitch
        total_pitch_rad = math.radians(gimbal_pitch_deg)
        total_roll_rad = math.radians(gimbal_roll_deg)
        total_yaw_rad = math.radians(drone_yaw_deg)

        R = self.euler_to_rotation_matrix(total_roll_rad, total_pitch_rad, total_yaw_rad)

        # In NED orientation, camera looking along vehicle axis
        # Transform camera optical frame [X_right, Y_down, Z_forward] to body frame [X_fwd, Y_right, Z_down]
        T_cam_to_body = np.array([
            [0,  0,  1],
            [1,  0,  0],
            [0,  1,  0]
        ], dtype=np.float64)

        ray_body = T_cam_to_body @ ray_cam
        ray_ned = R @ ray_body

        # Ray must point downward (Z_ned > 0) to intersect ground
        if ray_ned[2] <= 0.01:
            ray_ned[2] = 0.01  # clamp to grazing angle

        # 3. Intersection with ground plane (Z = altitude AGL)
        t_intersect = drone_alt_agl_m / ray_ned[2]
        delta_north = ray_ned[0] * t_intersect
        delta_east = ray_ned[1] * t_intersect
        ground_dist_m = math.hypot(delta_north, delta_east)

        # 4. Convert NED offset (meters) to target GPS
        target_lat, target_lon = GeoUtils.xy_to_latlon(delta_east, delta_north, drone_lat, drone_lon)

        # Estimate geolocation error ellipse based on altitude and grazing angle
        slant_range = math.hypot(ground_dist_m, drone_alt_agl_m)
        accuracy_radius = max(1.5, slant_range * 0.04)

        return {
            "latitude": round(target_lat, 6),
            "longitude": round(target_lon, 6),
            "ground_distance_m": round(ground_dist_m, 1),
            "offset_north_m": round(delta_north, 1),
            "offset_east_m": round(delta_east, 1),
            "estimated_accuracy_m": round(accuracy_radius, 1)
        }

    def create_incident_alert(
        self,
        pixel_u: float,
        pixel_v: float,
        drone_telemetry: Dict[str, Any],
        sitrep: SituationReport,
        gimbal_pitch_deg: float = -60.0
    ) -> Dict[str, Any]:
        """
        Creates a structured, broadcast-ready SAR alert packet for rescue dispatchers.
        """
        geo_result = self.project_pixel_to_ground(
            pixel_u=pixel_u,
            pixel_v=pixel_v,
            drone_lat=drone_telemetry["latitude"],
            drone_lon=drone_telemetry["longitude"],
            drone_alt_agl_m=drone_telemetry["altitude_m"],
            drone_yaw_deg=drone_telemetry.get("heading_deg", 0.0),
            gimbal_pitch_deg=gimbal_pitch_deg
        )

        alert_id = f"SAR-INCIDENT-{str(uuid.uuid4())[:8].upper()}"

        return {
            "alert_id": alert_id,
            "timestamp": time.time(),
            "target_coordinates": {
                "latitude": geo_result["latitude"],
                "longitude": geo_result["longitude"],
                "accuracy_radius_m": geo_result["estimated_accuracy_m"]
            },
            "situation_report": {
                "human_verified": sitrep.human_verified,
                "confidence": sitrep.confidence,
                "posture": sitrep.posture,
                "clothing_and_gear": sitrep.clothing_and_gear,
                "environmental_hazards": sitrep.environmental_hazards,
                "urgency_level": sitrep.urgency_level,
                "recommended_rescue_gear": sitrep.recommended_rescue_gear,
                "dispatch_summary": sitrep.dispatch_summary,
                "thermal_temp_c": sitrep.thermal_temp_c
            },
            "drone_status": {
                "drone_id": drone_telemetry.get("drone_id", "SAR-UAV-01"),
                "drone_lat": drone_telemetry["latitude"],
                "drone_lon": drone_telemetry["longitude"],
                "altitude_m": drone_telemetry["altitude_m"],
                "battery_pct": drone_telemetry.get("battery_pct", 88.0)
            }
        }
