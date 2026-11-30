"""
SAR Mission Orchestration & Autonomous Flight Execution.
Runs the complete autonomous Search & Rescue loop:
Path Planning -> Obstacle Avoidance -> Perception -> GenAI SitRep -> Geo-Location Dispatch.
"""

import sys
import os
import time
import json
import argparse
from typing import List, Tuple

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from simulation.drone_simulator import SimulatedSARDrone
from navigation_planning.obstacle_avoidance import Obstacle
from navigation_planning.path_planner import GeoUtils


def run_autonomous_mission(
    headless: bool = True,
    steps_limit: int = 120,
    time_step_sec: float = 0.5
):
    print("=" * 70)
    print("🚀 INITIALIZING AUTONOMOUS SEARCH AND RESCUE DRONE MISSION")
    print("=" * 70)

    # 1. Mission Area Definition (Dense mountain forest perimeter)
    center_lat, center_lon = 37.7765, -122.4167
    
    # Define ~350m x ~350m search sector
    p1 = GeoUtils.xy_to_latlon(-150.0, -150.0, center_lat, center_lon)
    p2 = GeoUtils.xy_to_latlon(150.0, -150.0, center_lat, center_lon)
    p3 = GeoUtils.xy_to_latlon(150.0, 150.0, center_lat, center_lon)
    p4 = GeoUtils.xy_to_latlon(-150.0, 150.0, center_lat, center_lon)
    search_polygon = [p1, p2, p3, p4]

    # 2. Add realistic environmental obstacles (e.g., Radio relay tower, cliff outcrop)
    obstacles = [
        Obstacle(x=-20.0, y=25.0, z=35.0, radius=8.0, name="Communication Relay Mast"),
        Obstacle(x=60.0, y=-40.0, z=35.0, radius=12.0, name="Granite Ridge Peak")
    ]

    # 3. Instantiate Autonomous SAR Drone
    drone = SimulatedSARDrone(
        home_lat=center_lat,
        home_lon=center_lon,
        altitude_m=35.0,
        cruise_speed_mps=8.0,
        vlm_provider="auto"
    )

    print(f"[*] Search Area: Centered at {center_lat:.4f}, {center_lon:.4f}")
    print(f"[*] Obstacles Seeded: {len(obstacles)} active collision hazards")
    print("[*] Generating Boustrophedon Coverage Path...")
    drone.load_search_mission(search_polygon, obstacles)
    print(f"[+] Flight Plan Ready: {len(drone.waypoints)} waypoints computed.")

    # Place missing person at Waypoint #4
    victim_wp = min(4, len(drone.waypoints) - 1)
    print(f"[*] Missing Person Scenario: Located near flight segment #{victim_wp}")
    print("-" * 70)
    print("🛰️  TAKEOFF: Autonomous mission in progress...")

    step_count = 0
    victim_found = False

    while step_count < steps_limit:
        step_count += 1
        res = drone.step_simulation(dt_sec=time_step_sec, victim_at_wp_idx=victim_wp)

        if res["is_avoiding"]:
            print(f"  [AVOIDANCE] ⚠️  Obstacle detected! APF repulsive vector active at Step #{step_count}")

        if res["alert_created"]:
            victim_found = True
            latest_alert = drone.incident_alerts[-1]
            sitrep = latest_alert["situation_report"]
            coords = latest_alert["target_coordinates"]
            print("\n" + "!" * 70)
            print(f"🚨 TARGET IDENTIFIED & VERIFIED BY GENERATIVE AI VLM (Step #{step_count})")
            print(f"   Alert ID       : {latest_alert['alert_id']}")
            print(f"   Target GPS     : Lat {coords['latitude']:.6f}, Lon {coords['longitude']:.6f} (±{coords['accuracy_radius_m']}m)")
            print(f"   VLM Confidence : {sitrep['confidence'] * 100:.1f}%")
            print(f"   Posture        : {sitrep['posture'].upper()}")
            print(f"   Clothing       : {sitrep['clothing_and_gear']}")
            print(f"   Urgency        : {sitrep['urgency_level']}")
            print(f"   Rescue Gear    : {', '.join(sitrep['recommended_rescue_gear'])}")
            print(f"   SitRep Radio   : \"{sitrep['dispatch_summary']}\"")
            print("!" * 70 + "\n")
            break

        if res["status"] == "complete":
            print("[+] All coverage search waypoints surveyed.")
            break

        if not headless:
            time.sleep(time_step_sec)

    # 4. Export Mission Summary
    output_path = os.path.join(os.path.dirname(__file__), "..", "mission_summary.json")
    summary = {
        "mission_status": "SUCCESS" if victim_found else "SEARCH_INCOMPLETE",
        "steps_executed": step_count,
        "victim_located": victim_found,
        "drone_final_telemetry": {
            "latitude": drone.lat,
            "longitude": drone.lon,
            "altitude_m": drone.altitude_m,
            "battery_pct": drone.battery_pct
        },
        "incidents": drone.incident_alerts
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[+] Mission complete. Summary saved to: {os.path.abspath(output_path)}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Autonomous SAR Drone Simulation")
    parser.add_argument("--server", action="store_true", help="Launch GCS Web Dashboard server on port 8080")
    parser.add_argument("--steps", type=int, default=250, help="Max simulation steps")
    args = parser.parse_args()

    if args.server:
        import uvicorn
        from dashboard.app import app
        print("🌍 Launching GCS Web Tactical Dashboard on http://localhost:8080")
        uvicorn.run(app, host="0.0.0.0", port=8080)
    else:
        run_autonomous_mission(headless=True, steps_limit=args.steps)


if __name__ == "__main__":
    main()
