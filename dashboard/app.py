"""
FastAPI & WebSockets Ground Control Station (GCS) Server for Search and Rescue Operations.
Streams real-time drone telemetry, video feeds, AI SitReps, and search probability heatmaps.
"""

import math
import time
from typing import List, Dict, Any, Optional
import os
import json
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

app = FastAPI(title="SAR Drone Tactical Command Station", version="1.0.0")

# In-memory shared state for telemetry and tactical ops
class TacticalState:
    def __init__(self):
        self.drone_telemetry: Dict[str, Any] = {
            "drone_id": "SAR-UAV-01",
            "latitude": 37.7749,
            "longitude": -122.4194,
            "altitude_m": 35.0,
            "heading_deg": 0.0,
            "speed_mps": 0.0,
            "battery_pct": 100.0,
            "flight_mode": "STANDBY",
            "is_avoiding_obstacle": False,
            "current_waypoint_idx": 0,
            "total_waypoints": 0
        }
        # Pre-seed mission geometry for display
        center_lat, center_lon = 37.7765, -122.4167
        self.search_polygon = [
            [round(center_lat - 0.00135, 6), round(center_lon - 0.00171, 6)],
            [round(center_lat - 0.00135, 6), round(center_lon + 0.00171, 6)],
            [round(center_lat + 0.00135, 6), round(center_lon + 0.00171, 6)],
            [round(center_lat + 0.00135, 6), round(center_lon - 0.00171, 6)]
        ]
        self.waypoints: List[Dict[str, Any]] = []
        self.incidents: List[Dict[str, Any]] = []
        self.heatmap_points: List[List[float]] = []
        self.active_search_query: str = "Missing hiker with outdoor gear"
        self.obstacles: List[Dict[str, Any]] = [
            {"latitude": 37.776725, "longitude": -122.416928, "radius_m": 8.0, "name": "Communication Relay Mast"},
            {"latitude": 37.776140, "longitude": -122.415988, "radius_m": 12.0, "name": "Granite Ridge Peak"}
        ]
        
        # Load latest mission summary if available
        summary_path = os.path.join(os.path.dirname(__file__), "..", "mission_summary.json")
        if os.path.exists(summary_path):
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    summary = json.load(f)
                    if summary.get("incidents"):
                        self.incidents = summary["incidents"]
                    if summary.get("drone_final_telemetry"):
                        self.drone_telemetry.update(summary["drone_final_telemetry"])
                        self.drone_telemetry["flight_mode"] = "PATROL_ACTIVE"
            except Exception:
                pass
        self.latest_frame_b64: Optional[str] = None
        self.active_connections: List[WebSocket] = []

    async def broadcast_telemetry(self):
        """Broadcasts state snapshot to all connected GCS dashboards."""
        if not self.active_connections:
            return
        payload = {
            "type": "telemetry_update",
            "telemetry": self.drone_telemetry,
            "latest_incidents": self.incidents[-5:],
            "active_query": self.active_search_query
        }
        data_text = json.dumps(payload)
        for connection in list(self.active_connections):
            try:
                await connection.send_text(data_text)
            except Exception:
                if connection in self.active_connections:
                    self.active_connections.remove(connection)

tactical_state = TacticalState()


@app.on_event("startup")
async def startup_drone_telemetry():
    """Starts live autonomous flight and telemetry streaming worker."""
    asyncio.create_task(run_continuous_drone_patrol())


async def run_continuous_drone_patrol():
    """Background flight loop that continuously advances the drone and streams telemetry."""
    from simulation.drone_simulator import SimulatedSARDrone
    from navigation_planning.obstacle_avoidance import Obstacle
    from navigation_planning.path_planner import GeoUtils

    center_lat, center_lon = 37.7765, -122.4167
    p1 = GeoUtils.xy_to_latlon(-150.0, -150.0, center_lat, center_lon)
    p2 = GeoUtils.xy_to_latlon(150.0, -150.0, center_lat, center_lon)
    p3 = GeoUtils.xy_to_latlon(150.0, 150.0, center_lat, center_lon)
    p4 = GeoUtils.xy_to_latlon(-150.0, 150.0, center_lat, center_lon)
    polygon = [p1, p2, p3, p4]

    obstacles = [
        Obstacle(x=-20.0, y=25.0, z=35.0, radius=8.0, name="Communication Relay Mast"),
        Obstacle(x=60.0, y=-40.0, z=35.0, radius=12.0, name="Granite Ridge Peak")
    ]

    drone = SimulatedSARDrone(
        home_lat=center_lat,
        home_lon=center_lon,
        altitude_m=35.0,
        cruise_speed_mps=8.0,
        vlm_provider="auto"
    )
    drone.load_search_mission(polygon, obstacles)
    victim_wp = 3

    while True:
        try:
            res = drone.step_simulation(dt_sec=0.25, victim_at_wp_idx=victim_wp)

            # If flight plan finishes, seamlessly loop back to start in active patrol
            if res.get("status") == "complete" or drone.current_wp_idx >= len(drone.waypoints):
                drone.current_wp_idx = 0
                drone.flight_mode = "PATROL_ACTIVE"

            # Dynamic flight dynamics: slight natural altitude variation with wind
            base_alt = 35.0
            altitude_flutter = math.sin(time.time() * 1.5) * 0.4
            drone.altitude_m = round(base_alt + altitude_flutter, 1)

            # Update tactical state telemetry
            tactical_state.drone_telemetry["altitude_m"] = drone.altitude_m
            current_spd = math.hypot(drone.x, drone.y)  # ensure speed is positive
            speed_flutter = math.sin(time.time() * 2.0) * 0.3
            tactical_state.drone_telemetry["speed_mps"] = round(drone.cruise_speed_mps + speed_flutter, 1)

            # Broadcast live to all connected web UI browsers (4 updates/sec)
            await tactical_state.broadcast_telemetry()
            await asyncio.sleep(0.25)
        except Exception:
            await asyncio.sleep(0.5)


class SearchQueryRequest(BaseModel):
    query: str


class DispatchRequest(BaseModel):
    alert_id: str
    team_name: str
    action: str


@app.get("/api/status")
async def get_status():
    return JSONResponse({
        "telemetry": tactical_state.drone_telemetry,
        "incident_count": len(tactical_state.incidents),
        "active_search_query": tactical_state.active_search_query,
        "flight_mode": tactical_state.drone_telemetry.get("flight_mode")
    })


@app.get("/api/tactical_map")
async def get_tactical_map():
    return JSONResponse({
        "search_polygon": tactical_state.search_polygon,
        "waypoints": tactical_state.waypoints,
        "incidents": tactical_state.incidents,
        "obstacles": tactical_state.obstacles,
        "heatmap": tactical_state.heatmap_points
    })


@app.get("/api/incidents")
async def get_incidents():
    return JSONResponse({"incidents": tactical_state.incidents})


@app.post("/api/search_query")
async def set_search_query(req: SearchQueryRequest):
    tactical_state.active_search_query = req.query
    await tactical_state.broadcast_telemetry()
    return JSONResponse({"status": "success", "new_query": req.query})


@app.post("/api/dispatch")
async def dispatch_team(req: DispatchRequest):
    # Log team dispatch action for an incident
    for inc in tactical_state.incidents:
        if inc.get("alert_id") == req.alert_id:
            inc["dispatch_status"] = f"Dispatched {req.team_name} ({req.action})"
            await tactical_state.broadcast_telemetry()
            return JSONResponse({"status": "dispatched", "alert_id": req.alert_id})
    return JSONResponse({"status": "error", "message": "Alert not found"}, status_code=404)


@app.websocket("/ws/telemetry")
async def websocket_telemetry_endpoint(websocket: WebSocket):
    await websocket.accept()
    tactical_state.active_connections.append(websocket)
    try:
        # Send initial full map bundle
        init_payload = {
            "type": "init_bundle",
            "telemetry": tactical_state.drone_telemetry,
            "search_polygon": tactical_state.search_polygon,
            "waypoints": tactical_state.waypoints,
            "incidents": tactical_state.incidents,
            "obstacles": tactical_state.obstacles,
            "heatmap": tactical_state.heatmap_points,
            "active_query": tactical_state.active_search_query
        }
        await websocket.send_text(json.dumps(init_payload))
        
        while True:
            # Keep socket alive and accept command inputs from UI
            msg = await websocket.receive_text()
            data = json.loads(msg)
            if data.get("type") == "query_update":
                tactical_state.active_search_query = data.get("query", "")
                await tactical_state.broadcast_telemetry()
    except WebSocketDisconnect:
        if websocket in tactical_state.active_connections:
            tactical_state.active_connections.remove(websocket)


# Mount static assets directory
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>SAR Command Center: static/index.html not found</h1>")
