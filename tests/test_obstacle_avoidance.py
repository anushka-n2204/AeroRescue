"""
Unit tests for Obstacle Avoidance and Geotagging.
"""

import pytest
import math
import numpy as np
from navigation_planning.obstacle_avoidance import ReactiveObstacleAvoidance, Obstacle
from telemetry_geotagging.geotagger import TargetGeoTagger, CameraModel
from perception.vlm_analyst import SituationReport


def test_obstacle_avoidance_repulsion():
    avoider = ReactiveObstacleAvoidance(
        safety_distance_m=5.0,
        influence_radius_m=15.0,
        attraction_gain=1.0,
        repulsion_gain=30.0
    )

    drone_pos = (0.0, 0.0, 30.0)
    target_pos = (50.0, 0.0, 30.0)  # Move East
    # Obstacle directly in front of the drone at (10.0, 0.0, 30.0)
    tree_obstacle = Obstacle(x=10.0, y=0.0, z=30.0, radius=2.0, name="Tall Pine Tree")

    cmd_vel, is_avoiding = avoider.plan_velocity_step(
        current_pos=drone_pos,
        target_pos=target_pos,
        obstacles=[tree_obstacle]
    )

    assert is_avoiding is True
    # The obstacle should push the drone sideways (Y != 0) or alter its direct path
    assert abs(cmd_vel[1]) > 0.05
    # Velocity magnitude should be bounded
    speed = math.hypot(cmd_vel[0], cmd_vel[1])
    assert speed <= avoider.max_speed_mps


def test_geotagger_ground_projection():
    camera = CameraModel(image_width=1920, image_height=1080, fov_horizontal_deg=72.0, fov_vertical_deg=54.0)
    geotagger = TargetGeoTagger(camera)

    drone_lat = 37.7749
    drone_lon = -122.4194
    drone_alt = 40.0
    heading_deg = 0.0 # Facing North

    # Nadir (center pixel 960, 540) with -90 degree pitch
    res_nadir = geotagger.project_pixel_to_ground(
        pixel_u=960,
        pixel_v=540,
        drone_lat=drone_lat,
        drone_lon=drone_lon,
        drone_alt_agl_m=drone_alt,
        drone_yaw_deg=0.0,
        gimbal_pitch_deg=-90.0
    )

    # Should land extremely close to the drone's own lat/lon
    assert abs(res_nadir["latitude"] - drone_lat) < 0.0001
    assert abs(res_nadir["longitude"] - drone_lon) < 0.0001
    assert res_nadir["ground_distance_m"] < 2.0

    # Angled gimbal (-60 deg pitch, looking North): target should be north of drone
    res_angled = geotagger.project_pixel_to_ground(
        pixel_u=960,
        pixel_v=540,
        drone_lat=drone_lat,
        drone_lon=drone_lon,
        drone_alt_agl_m=drone_alt,
        drone_yaw_deg=0.0,
        gimbal_pitch_deg=-60.0
    )

    assert res_angled["offset_north_m"] > 10.0
    assert res_angled["latitude"] > drone_lat


def test_create_incident_alert():
    geotagger = TargetGeoTagger()
    sitrep = SituationReport(
        human_verified=True,
        confidence=0.92,
        posture="waving_for_help",
        clothing_and_gear="Bright yellow jacket",
        environmental_hazards=["Steep slope"],
        urgency_level="HIGH",
        recommended_rescue_gear=["Thermal blanket", "Rope"],
        dispatch_summary="Survivor waving on northern ridge.",
        thermal_temp_c=36.7
    )

    telemetry = {
        "drone_id": "SAR-ALPHA-1",
        "latitude": 37.7750,
        "longitude": -122.4190,
        "altitude_m": 35.0,
        "heading_deg": 45.0,
        "battery_pct": 78.5
    }

    alert = geotagger.create_incident_alert(
        pixel_u=960,
        pixel_v=540,
        drone_telemetry=telemetry,
        sitrep=sitrep,
        gimbal_pitch_deg=-60.0
    )

    assert "SAR-INCIDENT" in alert["alert_id"]
    assert alert["situation_report"]["human_verified"] is True
    assert alert["target_coordinates"]["latitude"] is not None
    assert alert["target_coordinates"]["longitude"] is not None
