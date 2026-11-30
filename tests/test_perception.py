"""
Unit tests for Perception and GenAI VLM analyst module.
"""

import pytest
import numpy as np
import cv2
from perception.thermal_fusion import ThermalRGBFusion, ThermalSensorSimulator
from perception.detector import EdgeSARDetector, DetectionCandidate
from perception.vlm_analyst import VLMAnalyst


def test_thermal_fusion_and_hotspot_extraction():
    fusion = ThermalRGBFusion(human_temp_min=32.0, human_temp_max=40.0)
    
    # 400x400 RGB test image (dark green forest background)
    rgb_frame = np.full((400, 400, 3), (34, 139, 34), dtype=np.uint8)
    
    # Ambient forest temperature: 18°C
    thermal_celsius = np.full((400, 400), 18.0, dtype=np.float32)
    # Add a human body heat signature (36.5°C) at (150, 150, 40, 40)
    thermal_celsius[150:190, 150:190] = 36.5
    
    fused_frame, hotspots = fusion.fuse(rgb_frame, thermal_celsius)
    
    assert fused_frame.shape == (400, 400, 3)
    assert len(hotspots) >= 1
    spot = hotspots[0]
    assert spot["max_temp_c"] >= 36.0
    assert spot["type"] == "thermal_hotspot"


def test_edge_detector_with_clothing_and_thermal():
    detector = EdgeSARDetector(confidence_threshold=0.35)
    
    # Create green forest frame
    rgb_frame = np.full((400, 400, 3), (34, 139, 34), dtype=np.uint8)
    # Draw a hiker wearing bright red clothing at (100, 100)
    cv2.rectangle(rgb_frame, (100, 100), (130, 160), (0, 0, 220), -1)
    
    hotspots = [{
        "bbox": [98, 98, 132, 162],
        "area": 900.0,
        "max_temp_c": 36.8,
        "mean_temp_c": 35.5,
        "confidence": 0.88,
        "type": "thermal_hotspot"
    }]
    
    candidates = detector.detect(rgb_frame, hotspots)
    assert len(candidates) >= 1
    cand = candidates[0]
    assert cand.thermal_temp_c is not None
    assert cand.confidence >= 0.40
    assert cand.crop is not None
    assert cand.crop.shape[0] > 0 and cand.crop.shape[1] > 0


def test_vlm_analyst_situation_report():
    analyst = VLMAnalyst(provider="heuristic_vlm")
    
    # Create a test crop of a prone hiker in bright red outerwear
    crop = np.full((60, 120, 3), (0, 0, 230), dtype=np.uint8)
    
    sitrep = analyst.analyze_candidate(
        crop_image=crop,
        thermal_temp_c=36.4,
        search_query="missing hiker in red jacket"
    )
    
    assert sitrep.human_verified is True
    assert sitrep.confidence >= 0.70
    assert sitrep.urgency_level in ("CRITICAL", "HIGH")
    assert "red" in sitrep.clothing_and_gear
    assert len(sitrep.recommended_rescue_gear) > 0
    assert len(sitrep.dispatch_summary) > 0
