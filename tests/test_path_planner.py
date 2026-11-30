"""
Unit tests for Path Planning and Bayesian Search Grid.
"""

import pytest
import numpy as np
from navigation_planning.path_planner import CoveragePathPlanner, GeoUtils
from navigation_planning.search_grid import BayesianSearchGrid


def test_geoutils_conversion():
    ref_lat, ref_lon = 37.7749, -122.4194
    # Move ~100m east and ~100m north
    x, y = 100.0, 100.0
    lat, lon = GeoUtils.xy_to_latlon(x, y, ref_lat, ref_lon)
    
    # Convert back to local frame
    x_rec, y_rec = GeoUtils.latlon_to_xy(lat, lon, ref_lat, ref_lon)
    assert abs(x_rec - x) < 0.1
    assert abs(y_rec - y) < 0.1


def test_boustrophedon_coverage_path():
    planner = CoveragePathPlanner(
        fov_horizontal_deg=72.0,
        fov_vertical_deg=54.0,
        default_altitude_m=35.0,
        overlap_percentage=20.0
    )
    
    # Define a 200m x 200m search polygon
    ref_lat, ref_lon = 37.7749, -122.4194
    p1 = GeoUtils.xy_to_latlon(-100.0, -100.0, ref_lat, ref_lon)
    p2 = GeoUtils.xy_to_latlon(100.0, -100.0, ref_lat, ref_lon)
    p3 = GeoUtils.xy_to_latlon(100.0, 100.0, ref_lat, ref_lon)
    p4 = GeoUtils.xy_to_latlon(-100.0, 100.0, ref_lat, ref_lon)
    polygon = [p1, p2, p3, p4]
    
    waypoints = planner.generate_boustrophedon_path(polygon)
    assert len(waypoints) >= 4
    
    plan = planner.estimate_flight_plan(waypoints)
    assert plan["total_distance_m"] > 200.0
    assert plan["estimated_time_min"] > 0.0


def test_bayesian_search_grid():
    grid = BayesianSearchGrid(
        center_lat=37.7749,
        center_lon=-122.4194,
        grid_width_m=200.0,
        grid_height_m=200.0,
        cell_size_m=10.0
    )
    
    # Sum should initially be 1.0
    assert np.isclose(np.sum(grid.grid), 1.0)
    
    # Drone scans north-east quadrant, finding nothing
    ne_lat, ne_lon = GeoUtils.xy_to_latlon(50.0, 50.0, 37.7749, -122.4194)
    grid.update_negative_observation(ne_lat, ne_lon, sensor_radius_m=30.0)
    assert np.isclose(np.sum(grid.grid), 1.0)
    
    # Positive clue reported in south-west quadrant
    sw_lat, sw_lon = GeoUtils.xy_to_latlon(-60.0, -60.0, 37.7749, -122.4194)
    grid.update_clue_observation(sw_lat, sw_lon, clue_weight=10.0)
    
    target = grid.get_highest_probability_target()
    assert target["probability"] > 0.01
    
    # The highest target should now be close to the clue in the SW
    dist = GeoUtils.haversine_distance_m(target["latitude"], target["longitude"], sw_lat, sw_lon)
    assert dist < 30.0
