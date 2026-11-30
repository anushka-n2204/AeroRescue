"""
Autonomous Search and Rescue Flight Simulator.
Orchestrates kinematic drone motion, 3D obstacle avoidance, onboard perception,
multimodal Generative AI assessment, and GCS telemetry dispatch.
"""

from typing import List, Dict, Any, Tuple, Optional
import math
import time
import numpy as np

from navigation_planning.path_planner import CoveragePathPlanner, GeoUtils
from navigation_planning.search_grid import BayesianSearchGrid
from navigation_planning.obstacle_avoidance import ReactiveObstacleAvoidance, Obstacle
from perception.thermal_fusion import ThermalRGBFusion
from perception.detector import EdgeSARDetector
from perception.vlm_analyst import VLMAnalyst
from telemetry_geotagging.geotagger import TargetGeoTagger
from simulation.synthetic_data import SyntheticSAREnvironment
from dashboard.app import tactical_state


class SimulatedSARDrone:
    """
    Simulates autonomous search drone flight over designated search perimeter.
    """

    def __init__(
        self,
        home_lat: float = 37.7749,
        home_lon: float = -122.4194,
        altitude_m: float = 35.0,
        cruise_speed_mps: float = 8.0,
        vlm_provider: str = "auto"
    ):
        self.ref_lat = home_lat
        self.ref_lon = home_lon
        self.altitude_m = altitude_m
        self.cruise_speed_mps = cruise_speed_mps

        # State
        self.lat = home_lat
        self.lon = home_lon
        self.x = 0.0
        self.y = 0.0
        self.heading_deg = 0.0
        self.battery_pct = 100.0
        self.flight_mode = "SEARCH"
        self.current_wp_idx = 0
        self.waypoints: List[Dict[str, Any]] = []

        # Subsystems
        self.planner = CoveragePathPlanner(default_altitude_m=altitude_m, cruise_speed_mps=cruise_speed_mps)
        self.search_grid = BayesianSearchGrid(home_lat, home_lon, grid_width_m=400.0, grid_height_m=400.0)
        self.avoider = ReactiveObstacleAvoidance(max_speed_mps=cruise_speed_mps)
        self.fusion = ThermalRGBFusion()
        self.detector = EdgeSARDetector()
        self.vlm = VLMAnalyst(provider=vlm_provider)
        self.geotagger = TargetGeoTagger()
        self.env_sim = SyntheticSAREnvironment()

        # World State
        self.obstacles: List[Obstacle] = []
        self.incident_alerts: List[Dict[str, Any]] = []

    def load_search_mission(
        self,
        polygon_gps: List[Tuple[float, float]],
        obstacles: Optional[List[Obstacle]] = None
    ) -> None:
        """Configures flight plan and obstacles for the search mission."""
        self.waypoints = self.planner.generate_boustrophedon_path(polygon_gps, altitude_m=self.altitude_m)
        self.obstacles = obstacles or []
        self.current_wp_idx = 0

        # Update tactical dashboard state
        tactical_state.search_polygon = [[lat, lon] for lat, lon in polygon_gps]
        tactical_state.waypoints = self.waypoints
        tactical_state.obstacles = [
            {
                "latitude": GeoUtils.xy_to_latlon(obs.x, obs.y, self.ref_lat, self.ref_lon)[0],
                "longitude": GeoUtils.xy_to_latlon(obs.x, obs.y, self.ref_lat, self.ref_lon)[1],
                "radius_m": obs.radius,
                "name": obs.name
            }
            for obs in self.obstacles
        ]
        tactical_state.drone_telemetry["total_waypoints"] = len(self.waypoints)

    def step_simulation(
        self,
        dt_sec: float = 1.0,
        victim_at_wp_idx: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Executes one discrete simulation step:
        Moves drone -> Checks obstacles -> Captures imagery -> Runs AI perception -> Broadcasts telemetry.
        """
        if self.current_wp_idx >= len(self.waypoints):
            self.flight_mode = "MISSION_COMPLETE"
            return {"status": "complete"}

        target_wp = self.waypoints[self.current_wp_idx]
        tx, ty = GeoUtils.latlon_to_xy(target_wp["latitude"], target_wp["longitude"], self.ref_lat, self.ref_lon)

        # 1. Obstacle Avoidance & Kinematic Velocity Step
        drone_pos = (self.x, self.y, self.altitude_m)
        goal_pos = (tx, ty, self.altitude_m)

        cmd_vel, is_avoiding = self.avoider.plan_velocity_step(
            current_pos=drone_pos,
            target_pos=goal_pos,
            obstacles=self.obstacles
        )

        # Update position
        self.x += cmd_vel[0] * dt_sec
        self.y += cmd_vel[1] * dt_sec
        self.lat, self.lon = GeoUtils.xy_to_latlon(self.x, self.y, self.ref_lat, self.ref_lon)

        # Heading calculation
        if math.hypot(cmd_vel[0], cmd_vel[1]) > 0.1:
            self.heading_deg = math.degrees(math.atan2(cmd_vel[0], cmd_vel[1])) % 360.0

        # Battery drain (~0.05% per sec)
        self.battery_pct = max(0.0, self.battery_pct - 0.05 * dt_sec)

        # Waypoint arrival check (within 6 meters)
        dist_to_wp = math.hypot(tx - self.x, ty - self.y)
        if dist_to_wp < 6.0:
            self.current_wp_idx += 1

        # 2. Perception & Sensor Frame Processing
        has_victim = (victim_at_wp_idx is not None and self.current_wp_idx == victim_at_wp_idx)
        rgb_frame, thermal_matrix, _ = self.env_sim.generate_aerial_frame(
            has_victim=has_victim,
            victim_clothing_color=(0, 0, 230),  # Bright Red jacket
            victim_posture="prone",
            has_obstacle=is_avoiding
        )

        fused_frame, hotspots = self.fusion.fuse(rgb_frame, thermal_matrix)
        candidates = self.detector.detect(rgb_frame, hotspots)

        new_alert = None
        if candidates and has_victim:
            top_cand = candidates[0]
            # 3. Generative AI Multimodal Analysis (VLM)
            sitrep = self.vlm.analyze_candidate(
                crop_image=top_cand.crop if top_cand.crop is not None else rgb_frame,
                thermal_temp_c=top_cand.thermal_temp_c,
                search_query=tactical_state.active_search_query
            )

            if sitrep.human_verified:
                # 4. Target Geo-Localization
                u, v = top_cand.center_px
                drone_telem_dict = {
                    "drone_id": "SAR-UAV-01",
                    "latitude": self.lat,
                    "longitude": self.lon,
                    "altitude_m": self.altitude_m,
                    "heading_deg": self.heading_deg,
                    "battery_pct": self.battery_pct
                }
                new_alert = self.geotagger.create_incident_alert(
                    pixel_u=float(u),
                    pixel_v=float(v),
                    drone_telemetry=drone_telem_dict,
                    sitrep=sitrep,
                    gimbal_pitch_deg=-60.0
                )
                self.incident_alerts.append(new_alert)
                tactical_state.incidents.append(new_alert)

                # Update Bayesian Search Grid with positive clue
                t_lat = new_alert["target_coordinates"]["latitude"]
                t_lon = new_alert["target_coordinates"]["longitude"]
                self.search_grid.update_clue_observation(t_lat, t_lon, clue_weight=15.0)

        else:
            # Negative scan observation (update cleared area)
            self.search_grid.update_negative_observation(self.lat, self.lon, sensor_radius_m=28.0)

        # 5. Update Telemetry State
        tactical_state.drone_telemetry.update({
            "latitude": self.lat,
            "longitude": self.lon,
            "altitude_m": self.altitude_m,
            "heading_deg": self.heading_deg,
            "speed_mps": round(math.hypot(cmd_vel[0], cmd_vel[1]), 1),
            "battery_pct": round(self.battery_pct, 1),
            "flight_mode": self.flight_mode,
            "is_avoiding_obstacle": is_avoiding,
            "current_waypoint_idx": self.current_wp_idx
        })

        return {
            "status": "flying",
            "waypoint_idx": self.current_wp_idx,
            "is_avoiding": is_avoiding,
            "alert_created": new_alert is not None
        }
