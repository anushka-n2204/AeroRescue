"""
End-to-End Simulation Tests.
"""

import pytest
import os
import json
from simulation.drone_simulator import SimulatedSARDrone
from simulation.synthetic_data import SyntheticSAREnvironment
from navigation_planning.path_planner import GeoUtils
from navigation_planning.obstacle_avoidance import Obstacle


def test_synthetic_data_generation():
    env = SyntheticSAREnvironment(frame_width=320, frame_height=240)
    rgb, thermal, gt = env.generate_aerial_frame(
        has_victim=True,
        victim_clothing_color=(0, 0, 220),
        victim_posture="prone",
        has_obstacle=True
    )
    assert rgb.shape == (240, 320, 3)
    assert thermal.shape == (240, 320)
    assert gt is not None
    assert gt["body_temp_c"] >= 36.0


def test_mission_simulation_run():
    drone = SimulatedSARDrone(altitude_m=30.0, cruise_speed_mps=10.0)
    center_lat, center_lon = 37.7765, -122.4167

    p1 = GeoUtils.xy_to_latlon(-60.0, -60.0, center_lat, center_lon)
    p2 = GeoUtils.xy_to_latlon(60.0, -60.0, center_lat, center_lon)
    p3 = GeoUtils.xy_to_latlon(60.0, 60.0, center_lat, center_lon)
    p4 = GeoUtils.xy_to_latlon(-60.0, 60.0, center_lat, center_lon)

    obstacle = Obstacle(x=0.0, y=20.0, z=30.0, radius=5.0, name="Tall Pine Tree")
    drone.load_search_mission([p1, p2, p3, p4], obstacles=[obstacle])

    assert len(drone.waypoints) > 0

    found_alert = False
    for step in range(120):
        res = drone.step_simulation(dt_sec=0.5, victim_at_wp_idx=1)
        if res["alert_created"]:
            found_alert = True
            break
        if res["status"] == "complete":
            break

    assert found_alert is True
    assert len(drone.incident_alerts) >= 1
    alert = drone.incident_alerts[0]
    assert "target_coordinates" in alert
    assert alert["situation_report"]["human_verified"] is True
