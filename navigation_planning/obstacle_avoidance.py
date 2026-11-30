"""
Real-time 3D Reactive Obstacle Avoidance for Autonomous UAVs.
Uses 3D Artificial Potential Fields (APF) with vortex/tangential escape vectors
to prevent local minima traps around trees, cliffs, and structures.
"""

from typing import List, Tuple, Dict, Any, Optional
import math
import numpy as np


class Obstacle:
    """Represents a 3D detected obstacle (e.g. tree, rock, cliff face, tower)."""

    def __init__(self, x: float, y: float, z: float, radius: float = 2.0, name: str = "obstacle"):
        self.x = x
        self.y = y
        self.z = z  # Altitude Above Ground Level
        self.radius = radius
        self.name = name

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)


class ReactiveObstacleAvoidance:
    """
    Computes modified 3D velocity vectors that steer the drone toward its goal
    while proactively maintaining a safe standoff distance from obstacles.
    """

    def __init__(
        self,
        safety_distance_m: float = 5.0,
        influence_radius_m: float = 16.0,
        attraction_gain: float = 1.2,
        repulsion_gain: float = 25.0,
        vortex_gain: float = 12.0,
        max_speed_mps: float = 10.0,
        max_climb_rate_mps: float = 3.0
    ):
        self.safety_distance_m = safety_distance_m
        self.influence_radius_m = influence_radius_m
        self.attraction_gain = attraction_gain
        self.repulsion_gain = repulsion_gain
        self.vortex_gain = vortex_gain
        self.max_speed_mps = max_speed_mps
        self.max_climb_rate_mps = max_climb_rate_mps

    def compute_attractive_force(self, drone_pos: np.ndarray, goal_pos: np.ndarray) -> np.ndarray:
        """Attractive force pulling drone toward current waypoint."""
        diff = goal_pos - drone_pos
        dist = np.linalg.norm(diff)
        if dist < 0.1:
            return np.zeros(3, dtype=np.float64)

        # Linear attraction for far targets, quadratic when close
        unit_dir = diff / dist
        magnitude = self.attraction_gain * min(dist, 10.0)
        return unit_dir * magnitude

    def compute_repulsive_force(
        self,
        drone_pos: np.ndarray,
        obstacles: List[Obstacle],
        current_vel: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, bool]:
        """
        Calculates net repulsive force and tangential circulation force to navigate around obstacles.
        Returns:
            f_rep: 3D repulsion vector [fx, fy, fz]
            is_avoiding: True if any obstacle is actively triggering avoidance
        """
        net_rep = np.zeros(3, dtype=np.float64)
        is_avoiding = False

        for obs in obstacles:
            diff = drone_pos - obs.position
            dist = np.linalg.norm(diff) - obs.radius

            if dist < self.influence_radius_m:
                is_avoiding = True
                safe_dist = max(0.5, dist)
                unit_vec = diff / max(0.001, np.linalg.norm(diff))

                # Standard potential field repulsion
                rep_mag = self.repulsion_gain * ((1.0 / safe_dist) - (1.0 / self.influence_radius_m)) / (safe_dist ** 2)
                f_rep_i = unit_vec * rep_mag

                # Tangential vortex force to prevent stalling in local minima (perpendicular in XY plane)
                tangent_xy = np.array([-unit_vec[1], unit_vec[0], 0.2], dtype=np.float64)
                vortex_f = tangent_xy * (self.vortex_gain / safe_dist)

                net_rep += f_rep_i + vortex_f

        return net_rep, is_avoiding

    def plan_velocity_step(
        self,
        current_pos: Tuple[float, float, float],
        target_pos: Tuple[float, float, float],
        obstacles: List[Obstacle],
        current_vel: Optional[Tuple[float, float, float]] = None
    ) -> Tuple[Tuple[float, float, float], bool]:
        """
        Computes safe 3D velocity command (vx, vy, vz) for the drone.
        """
        p_drone = np.array(current_pos, dtype=np.float64)
        p_goal = np.array(target_pos, dtype=np.float64)
        v_curr = np.array(current_vel, dtype=np.float64) if current_vel else np.zeros(3)

        f_att = self.compute_attractive_force(p_drone, p_goal)
        f_rep, is_avoiding = self.compute_repulsive_force(p_drone, obstacles, v_curr)

        net_force = f_att + f_rep

        # Convert force to desired velocity command
        force_norm = np.linalg.norm(net_force)
        if force_norm > 0.01:
            cmd_vel = net_force / force_norm * min(self.max_speed_mps, force_norm)
        else:
            cmd_vel = np.zeros(3)

        # Enforce kinematic flight limits
        horiz_speed = math.hypot(cmd_vel[0], cmd_vel[1])
        if horiz_speed > self.max_speed_mps:
            scale = self.max_speed_mps / horiz_speed
            cmd_vel[0] *= scale
            cmd_vel[1] *= scale

        cmd_vel[2] = np.clip(cmd_vel[2], -self.max_climb_rate_mps, self.max_climb_rate_mps)

        return (float(cmd_vel[0]), float(cmd_vel[1]), float(cmd_vel[2])), is_avoiding
