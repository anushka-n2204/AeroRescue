# Autonomous Search and Rescue (SAR) Drone AI System
## Architecture & Implementation Blueprint

### 1. System Overview
An autonomous, AI-guided unmanned aerial vehicle (UAV) designed for rapid Search and Rescue (SAR) missions in complex and GPS-compromised environments (dense forests, mountainous terrain, collapsed structures). The system fuses real-time edge vision, multimodal Generative AI for contextual human verification, proactive obstacle avoidance, terrain-aware path planning, and target geo-localization for rescue teams.

---

### 2. High-Level Architecture

```
                  +----------------------------------------------+
                  |         Onboard Sensors & Flight Ops         |
                  |  - RGB / Thermal (FLIR) Dual-Gimbal Camera   |
                  |  - LiDAR / Stereo Depth Cameras              |
                  |  - GNSS (GPS/RTK) + IMU + Barometric Altimeter|
                  +----------------------------------------------+
                                         |
                                         v
   +----------------------------------------------------------------------------+
   |                            Onboard AI Core                                 |
   |                                                                            |
   |  [ 1. Real-Time Perception ]             [ 2. Path & Navigation Engine ]   |
   |  - YOLOv11/v8 Edge Detector               - Coverage Path Planner (CPP)    |
   |    (RGB + Thermal Hotspots)               - Bayesian Probability Heatmap   |
   |  - Multi-spectral Sensor Fusion           - 3D Obstacle Avoidance (APF/VFH)|
   |                                                                            |
   |  [ 3. Generative AI Assessment ]         [ 4. Geo-Localization Engine ]   |
   |  - Vision-Language Model (VLM)            - Pixel-to-Ground Ray Tracing    |
   |  - Condition & Pose Analysis (SitRep)     - Digital Elevation Model (DEM)  |
   |  - Zero-shot Clue Finder ("red jacket")   - WGS-84 Coordinate Projection   |
   +----------------------------------------------------------------------------+
                                         |
                       MAVLink / Encrypted Mesh / 4G-5G / LoRa
                                         v
                  +----------------------------------------------+
                  |       Ground Control Station (GCS) UI        |
                  |  - Live Drone Path & Telemetry               |
                  |  - Probability Search Heatmap Grid           |
                  |  - Verified Target Alerts & AI SitReps       |
                  |  - Rescue Team Dispatch Coordinates          |
                  +----------------------------------------------+
```

---

### 3. Core Software Modules (to build in `~/Desktop/drone`)

#### Module 1: `perception/` (Detection & Multi-Spectral Fusion)
- **Fast Edge Detector (`detector.py`)**: Real-time object detection tuned for humans, silhouettes, clothing, campsites, vehicles, and thermal anomalies.
- **Thermal-RGB Fusion (`fusion.py`)**: Cross-aligns thermal hot-spots with visible RGB frames to identify body heat through dense forest canopy or nighttime conditions.
- **Multimodal GenAI Analyst (`vlm_analyst.py`)**:
  - Leverages Vision-Language Models (VLM) to verify edge detections and filter false positives (mannequins, rocks, animals).
  - Generates automated **Situational Reports (SitReps)**: victim pose (standing, waving, immobilized, trapped), visible injuries, surrounding environmental hazards.
  - Natural Language Clue Search (e.g. Prompt: *"Find a child with yellow backpack"*).

#### Module 2: `navigation_planning/` (Search Optimization & Obstacle Avoidance)
- **Coverage Path Planning (`path_planner.py`)**:
  - Implements energy-efficient search patterns (Boustrophedon/Lawnmower, Expanding Square, Sector Search) adapted to search area polygon boundaries.
  - Terrain-aware altitude adjustment (maintaining constant Above Ground Level [AGL] over mountains and ridges).
- **Bayesian Probability Search (`search_grid.py`)**:
  - Models probability of containment (POC) and probability of detection (POD).
  - Dynamically updates the search priority grid when clues (footprints, gear, thermal signals) are sighted.
- **Reactive Obstacle Avoidance (`obstacle_avoidance.py`)**:
  - Real-time 3D vector field / Artificial Potential Field (APF) collision avoidance using simulated depth maps or point clouds (dodging tree branches, cliff faces, power lines).

#### Module 3: `telemetry_geotagging/` (Precision Target Coordinates)
- **Ground Projection (`geotagger.py`)**:
  - Mathematical ray-casting algorithm transforming:
    `[Bounding Box Center (u, v)] + [Drone Lat/Lon/Alt] + [Gimbal Pitch/Roll/Yaw]` $\rightarrow$ `Target WGS-84 (Lat, Lon, Elevation)`.
- **MAVLink Bridge (`mavlink_bridge.py`)**:
  - Interfaces with PX4 / ArduPilot autopilots for autonomous flight control, waypoint injection, and telemetry extraction.

#### Module 4: `dashboard/` (Rescue Ops Command Center)
- **FastAPI / WebSocket Server (`server.py`)**:
  - Streams telemetry, alerts, and live video frames with detected bounding boxes.
- **Mission Web UI (`index.html`)**:
  - Interactive tactical map (Leaflet.js) displaying search boundary, drone trail, target discovery pins, and AI incident situation cards.

#### Module 5: `simulation/` (Testbench & Synthetic Run)
- **SITL Test Harness (`simulate_mission.py`)**:
  - Simulates a drone mission over a mock forest/mountain zone with synthetic video feeds or image sequences, testing the entire detection $\rightarrow$ verification $\rightarrow$ geotagging $\rightarrow$ alert broadcast loop.

---

### 4. Implementation Technology Stack

| Layer | Tools & Libraries |
|---|---|
| **Programming Language** | Python 3.10+ |
| **Object Detection** | Ultralytics YOLO (v8/v11), OpenCV |
| **Generative AI / VLM** | Hugging Face Transformers (PaliGemma / Moondream) or Gemini API (with edge fallback) |
| **Spatial / Geodesy** | NumPy, PyProj, Shapely, GeoPandas |
| **UAV Protocol** | MAVSDK / pymavlink (PX4 / ArduPilot compatible) |
| **GCS Dashboard** | FastAPI, Uvicorn, WebSockets, Leaflet.js, TailwindCSS |

---

### 5. Step-by-Step Execution Plan

1. **Phase 1: Project Setup & Core Structure**:
   Initialize directory layout, dependencies (`requirements.txt`), configuration files, and sample datasets/synthetic video frames.
2. **Phase 2: Perception & Generative AI Verification**:
   Build the detection pipeline, thermal-fusion logic, and the VLM prompt-driven situation analysis engine.
3. **Phase 3: Search Path Planning & Dynamic Grid**:
   Implement polygon search pattern generators and Bayesian probability updating.
4. **Phase 4: Real-Time 3D Obstacle Avoidance & Geo-Tagging**:
   Implement APF/VFH reactive avoidance and the camera-to-ground target GPS projection math.
5. **Phase 5: Rescue Team Dashboard & Telemetry Server**:
   Create the FastAPI backend and web-based tactical map for ground rescue teams.
6. **Phase 6: End-to-End Simulation & Verification**:
   Run full simulated SAR mission end-to-end to validate autonomy, detection accuracy, and alert dispatch.
