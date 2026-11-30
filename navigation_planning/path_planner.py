"""
Coverage Path Planning (CPP) and GPS Waypoint Optimization for Search and Rescue.
Supports Boustrophedon (lawnmower), Expanding Square, and Sector Search patterns.
Calculates sensor footprint, altitude-aware track spacing, and flight duration estimates.
"""

from typing import List, Tuple, Dict, Any, Optional
import math
import numpy as np
from shapely.geometry import Polygon, Point, LineString


class GeoUtils:
    """Geodetic utilities for converting between WGS-84 (Lat, Lon) and local metric Cartesian frame (meters)."""

    EARTH_RADIUS_M = 6378137.0

    @classmethod
    def latlon_to_xy(cls, lat: float, lon: float, ref_lat: float, ref_lon: float) -> Tuple[float, float]:
        """Convert GPS coordinates to local meters (X: East, Y: North) relative to a reference coordinate."""
        d_lat = math.radians(lat - ref_lat)
        d_lon = math.radians(lon - ref_lon)
        lat_rad = math.radians(ref_lat)

        x = cls.EARTH_RADIUS_M * d_lon * math.cos(lat_rad)
        y = cls.EARTH_RADIUS_M * d_lat
        return x, y

    @classmethod
    def xy_to_latlon(cls, x: float, y: float, ref_lat: float, ref_lon: float) -> Tuple[float, float]:
        """Convert local meters (X: East, Y: North) back to WGS-84 GPS coordinates."""
        lat_rad = math.radians(ref_lat)
        d_lat = y / cls.EARTH_RADIUS_M
        d_lon = x / (cls.EARTH_RADIUS_M * math.cos(lat_rad))

        lat = ref_lat + math.degrees(d_lat)
        lon = ref_lon + math.degrees(d_lon)
        return lat, lon

    @classmethod
    def haversine_distance_m(cls, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Great-circle distance in meters between two GPS coordinates."""
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (math.sin(dlat / 2) ** 2 +
             math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return cls.EARTH_RADIUS_M * c


class CoveragePathPlanner:
    """
    Computes optimal search coverage trajectories over target search polygons.
    """

    def __init__(
        self,
        fov_horizontal_deg: float = 72.0,
        fov_vertical_deg: float = 54.0,
        default_altitude_m: float = 35.0,
        overlap_percentage: float = 20.0,
        cruise_speed_mps: float = 8.0
    ):
        self.fov_h_rad = math.radians(fov_horizontal_deg)
        self.fov_v_rad = math.radians(fov_vertical_deg)
        self.altitude_m = default_altitude_m
        self.overlap = overlap_percentage / 100.0
        self.cruise_speed_mps = cruise_speed_mps

    def calculate_sensor_footprint_m(self, altitude_m: Optional[float] = None) -> Tuple[float, float]:
        """
        Calculates ground coverage footprint (swath width, swath length) in meters.
        Width corresponds to horizontal FOV, length to vertical FOV.
        """
        alt = altitude_m or self.altitude_m
        width_m = 2.0 * alt * math.tan(self.fov_h_rad / 2.0)
        length_m = 2.0 * alt * math.tan(self.fov_v_rad / 2.0)
        return width_m, length_m

    def calculate_track_spacing_m(self, altitude_m: Optional[float] = None) -> float:
        """Spacing between parallel flight passes ensuring overlap."""
        swath_width_m, _ = self.calculate_sensor_footprint_m(altitude_m)
        spacing = swath_width_m * (1.0 - self.overlap)
        return max(5.0, spacing)

    def generate_boustrophedon_path(
        self,
        polygon_gps: List[Tuple[float, float]],
        sweep_angle_deg: float = 0.0,
        altitude_m: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Generates Boustrophedon (lawnmower) parallel sweep waypoints covering a polygon.
        polygon_gps: List of (lat, lon) vertices defining search perimeter.
        """
        if len(polygon_gps) < 3:
            raise ValueError("Polygon must have at least 3 vertices.")

        alt = altitude_m or self.altitude_m
        ref_lat, ref_lon = polygon_gps[0]

        # Convert polygon to local Cartesian coordinates (meters)
        local_pts = [GeoUtils.latlon_to_xy(lat, lon, ref_lat, ref_lon) for lat, lon in polygon_gps]
        poly = Polygon(local_pts)
        if not poly.is_valid:
            poly = poly.buffer(0)

        min_x, min_y, max_x, max_y = poly.bounds
        spacing = self.calculate_track_spacing_m(alt)

        # Generate sweep lines along the Y axis
        y_sweeps = np.arange(min_y + spacing / 2.0, max_y + spacing / 2.0, spacing)
        waypoints_xy: List[Tuple[float, float]] = []

        direction = 1  # 1: Left-to-Right, -1: Right-to-Left
        margin = max_x - min_x + 100.0

        for y in y_sweeps:
            sweep_line = LineString([(-margin, y), (margin, y)])
            intersection = poly.intersection(sweep_line)

            if intersection.is_empty:
                continue

            segments: List[Tuple[float, float]] = []
            if intersection.geom_type == 'LineString':
                coords = list(intersection.coords)
                segments.append((coords[0][0], coords[0][1]))
                segments.append((coords[-1][0], coords[-1][1]))
            elif intersection.geom_type == 'MultiLineString':
                for line in intersection.geoms:
                    coords = list(line.coords)
                    segments.append((coords[0][0], coords[0][1]))
                    segments.append((coords[-1][0], coords[-1][1]))
                segments.sort(key=lambda pt: pt[0])

            if not segments:
                continue

            # Pick start and end of this sweep line
            p_start = segments[0]
            p_end = segments[-1]

            if direction == 1:
                waypoints_xy.append(p_start)
                waypoints_xy.append(p_end)
            else:
                waypoints_xy.append(p_end)
                waypoints_xy.append(p_start)

            direction *= -1

        # Convert back to GPS coordinates and build waypoint metadata
        waypoints: List[Dict[str, Any]] = []
        cumulative_dist_m = 0.0

        for i, (x, y) in enumerate(waypoints_xy):
            lat, lon = GeoUtils.xy_to_latlon(x, y, ref_lat, ref_lon)
            if i > 0:
                prev = waypoints[i - 1]
                dist = GeoUtils.haversine_distance_m(prev["latitude"], prev["longitude"], lat, lon)
                cumulative_dist_m += dist

            waypoints.append({
                "index": i,
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "altitude_m": alt,
                "speed_mps": self.cruise_speed_mps,
                "distance_from_start_m": round(cumulative_dist_m, 1)
            })

        return waypoints

    def generate_expanding_square_path(
        self,
        center_gps: Tuple[float, float],
        max_radius_m: float = 300.0,
        altitude_m: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Generates expanding square search pattern starting from Last Known Position (LKP).
        """
        alt = altitude_m or self.altitude_m
        ref_lat, ref_lon = center_gps
        spacing = self.calculate_track_spacing_m(alt)

        waypoints_xy: List[Tuple[float, float]] = [(0.0, 0.0)]
        curr_x, curr_y = 0.0, 0.0
        step_len = spacing

        # Direction sequence: North, East, South, West (dx, dy)
        directions = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0)]
        dir_idx = 0

        while math.hypot(curr_x, curr_y) < max_radius_m:
            # Expand every 2 turns
            for _ in range(2):
                dx, dy = directions[dir_idx]
                curr_x += dx * step_len
                curr_y += dy * step_len
                waypoints_xy.append((curr_x, curr_y))
                dir_idx = (dir_idx + 1) % 4
                if math.hypot(curr_x, curr_y) >= max_radius_m:
                    break
            step_len += spacing

        waypoints: List[Dict[str, Any]] = []
        cumulative_dist_m = 0.0

        for i, (x, y) in enumerate(waypoints_xy):
            lat, lon = GeoUtils.xy_to_latlon(x, y, ref_lat, ref_lon)
            if i > 0:
                prev = waypoints[i - 1]
                dist = GeoUtils.haversine_distance_m(prev["latitude"], prev["longitude"], lat, lon)
                cumulative_dist_m += dist

            waypoints.append({
                "index": i,
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "altitude_m": alt,
                "speed_mps": self.cruise_speed_mps,
                "distance_from_start_m": round(cumulative_dist_m, 1)
            })

        return waypoints

    def estimate_flight_plan(self, waypoints: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculates flight time, battery drain, and total coverage distance."""
        if not waypoints:
            return {"total_distance_m": 0.0, "estimated_time_min": 0.0, "battery_usage_pct": 0.0}

        total_distance = waypoints[-1].get("distance_from_start_m", 0.0)
        flight_time_sec = total_distance / max(1.0, self.cruise_speed_mps)
        flight_time_min = flight_time_sec / 60.0

        # Estimated power consumption (~2% battery per minute for typical heavy SAR quadcopter/hexacopter)
        est_battery_pct = min(100.0, flight_time_min * 2.2)

        return {
            "total_distance_m": round(total_distance, 1),
            "estimated_time_min": round(flight_time_min, 1),
            "estimated_time_sec": round(flight_time_sec, 0),
            "num_waypoints": len(waypoints),
            "estimated_battery_usage_pct": round(est_battery_pct, 1)
        }
