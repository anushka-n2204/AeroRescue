# 🚁 AeroRescue AI — Autonomous SAR Drone Simulation & Mission System

[![CI](https://github.com/anushka-n2204/AeroRescue-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/anushka-n2204/AeroRescue-AI/actions/workflows/ci.yml)

An autonomous Search and Rescue (SAR) UAV mission-planning and perception simulation system. It combines synthetic dual-spectral RGB + thermal perception, multimodal Generative AI situation reporting (with local heuristic fallback), real-time 3D obstacle avoidance, Bayesian search optimization, pixel-to-ground WGS-84 geo-localization, and a live FastAPI + WebSocket Ground Control Station dashboard.

---

## 📸 Ground Control Station Preview

![AeroRescue AI Tactical Ground Control Station](docs/gcs_preview.jpg)

---

## Key Features

1. **Dual-Spectral Perception & Thermal Fusion (`perception/`)**:
   - Synchronizes visual RGB and long-wave infrared (thermal FLIR) video streams.
   - Extracts human body heat anomalies (31°C - 40°C) beneath tree canopies and in darkness.
   - Fast edge detector identifies silhouettes, high-visibility clothing, backpacks, and tents.

2. **Generative AI Vision-Language Model Analyst (`perception/vlm_analyst.py`)**:
   - **Verification**: Filters out false positives (warm rocks, animals, debris).
   - **Autonomous SitRep Generation**: Detects victim posture (`standing`, `prone/unresponsive`, `waving_for_help`), identifies clothing colors, assesses terrain hazards, and assigns urgency levels (`CRITICAL`, `HIGH`, `MEDIUM`).
   - **Zero-Shot Natural Language Search**: Allows rescue operators to command the drone with plain-text prompts (e.g., *"Search for hiker in bright orange parka with blue backpack"*).

3. **Coverage Path Planning & Bayesian Probability Grid (`navigation_planning/`)**:
   - Generates optimal Boustrophedon (lawnmower), Expanding Square, or Sector search patterns adapted to any search polygon.
   - Updates cell-by-cell Probability of Containment (POC) using Bayes' theorem as areas are cleared or clues are spotted.

4. **Real-Time 3D Reactive Obstacle Avoidance (`navigation_planning/obstacle_avoidance.py`)**:
   - 3D Artificial Potential Fields (APF) with tangential vortex vectors to avoid trees, radio towers, and cliff faces without getting trapped in local minima.

5. **Camera-to-Ground Precision Geo-Tagging (`telemetry_geotagging/geotagger.py`)**:
   - Mathematical ray-casting algorithm projecting pixel detection coordinates to ground WGS-84 (Latitude, Longitude) using drone telemetry and camera gimbal pitch/yaw.

6. **Tactical Ground Control Station (GCS) Dashboard (`dashboard/`)**:
   - Interactive tactical web UI (FastAPI + WebSockets + Leaflet.js).
   - Live telemetry, drone trail, probability heatmap, dual-spectral camera HUD, and instant ground rescue dispatch actions.

---

## Directory Structure

```text
AeroRescue-AI/
├── config/
│   └── default_config.yaml        # UAV specs, camera FOV, and algorithm thresholds
├── perception/
│   ├── thermal_fusion.py          # Thermal radiometric to RGB fusion & hotspot extraction
│   ├── detector.py                # Edge detector for high-vis clothing, gear & thermal anomalies
│   └── vlm_analyst.py             # Multimodal VLM SitRep analyst (OpenRouter/Gemini + local fallback)
├── navigation_planning/
│   ├── path_planner.py            # Coverage Path Planning (Boustrophedon / Expanding Square / Sector)
│   ├── search_grid.py             # Bayesian Search & Rescue probability grid
│   └── obstacle_avoidance.py      # 3D Artificial Potential Field reactive avoidance
├── telemetry_geotagging/
│   └── geotagger.py               # Pixel-to-ground WGS-84 ray casting & incident alerts
├── dashboard/
│   ├── app.py                     # FastAPI & WebSockets tactical server
│   └── static/
│       └── index.html             # High-contrast Leaflet tactical command station UI
├── simulation/
│   ├── synthetic_data.py          # Synthetic RGB & thermal aerial imagery generator
│   ├── drone_simulator.py         # Autonomous flight kinematics & mission orchestrator
│   └── run_mission.py             # Main entry point to run mission or launch server
├── tests/                         # Pytest test suite (11 unit/integration tests)
├── docs/                          # README preview visuals
├── requirements.txt               # Dependencies
└── mission_summary.json           # Sample incident log output from simulation run
```

---

## Getting Started

### 1. Clone & Install
```bash
git clone https://github.com/anushka-n2204/AeroRescue-AI.git
cd AeroRescue-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run All Unit & Integration Tests
```bash
pytest tests/
```

### 3. Run Autonomous Simulation Mission
To simulate the drone autonomously planning the flight path, dodging obstacles, locating a missing hiker, and generating an emergency SitRep:
```bash
python simulation/run_mission.py
```

### 4. Launch the Interactive Tactical Web Dashboard
Start the Ground Control Station web dashboard:
```bash
python simulation/run_mission.py --server
```
Open your browser at: **[http://localhost:8080](http://localhost:8080)**

---

## Generative AI Configuration

The VLM analyst supports both cloud-grade Multimodal AI and local onboard inference:
- **Google Gemini Multimodal API**: Export your API key to enable zero-shot reasoning via Gemini:
  ```bash
  export GEMINI_API_KEY="your-api-key-here"
  ```
- **Local Onboard Heuristic VLM**: Automatically activated when running offline or without an API key. Evaluates spatial aspect ratios, color entropy, and thermal alignment to generate structured SitReps.
