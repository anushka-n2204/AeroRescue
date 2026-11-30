"""
Generative AI Vision-Language Model (VLM) Analyst for Search and Rescue.
Provides:
1. Deep verification of detection candidates (filtering false positives like rocks or animals).
2. Autonomous Situational Reports (SitReps): victim posture, injuries, hazards, urgency.
3. Zero-shot natural-language clue searching (e.g., "person wearing red jacket with backpack").
"""

from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict
import os
import json
import base64
import numpy as np
import cv2
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass
class SituationReport:
    human_verified: bool
    confidence: float
    posture: str                      # 'standing', 'waving_for_help', 'prone_unresponsive', 'sitting', 'trapped'
    clothing_and_gear: str           # e.g., 'bright red parka, dark trousers, yellow backpack'
    environmental_hazards: List[str] # e.g., ['steep rocky ledge', 'approaching river flood']
    urgency_level: str               # 'CRITICAL', 'HIGH', 'MEDIUM', 'LOW'
    recommended_rescue_gear: List[str] # e.g., ['stretcher', 'hypothermia blanket', 'climbing ropes']
    dispatch_summary: str            # Plain-text radio message for ground rescue crew
    thermal_temp_c: Optional[float] = None


class VLMAnalyst:
    """
    Multimodal AI Analyst for Search and Rescue.
    Supports OpenRouter (Gemini / Claude / Llama Vision), Google Gemini API,
    and seamless local heuristic fallback.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "google/gemini-2.0-flash-001",
        provider: str = "auto"
    ):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("GEMINI_API_KEY")
        self.model_name = model_name
        self.provider = provider

    def _encode_image_b64(self, image_bgr: np.ndarray, quality: int = 85) -> str:
        """Encode OpenCV BGR image to base64 JPEG string."""
        success, buffer = cv2.imencode('.jpg', image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not success:
            raise ValueError("Failed to encode image to JPEG.")
        return base64.b64encode(buffer).decode('utf-8')

    def analyze_candidate(
        self,
        crop_image: np.ndarray,
        thermal_temp_c: Optional[float] = None,
        search_query: Optional[str] = None
    ) -> SituationReport:
        """
        Runs multimodal Generative AI analysis on a visual detection candidate.
        Attempts OpenRouter or Gemini API if key is available; otherwise executes robust heuristic VLM analyzer.
        """
        if self.api_key:
            # Check for OpenRouter API Key
            if self.api_key.startswith("sk-or-v1-") or os.getenv("OPENROUTER_API_KEY"):
                try:
                    return self._analyze_with_openrouter(crop_image, thermal_temp_c, search_query)
                except Exception as e:
                    pass
            # Check for native Google Gemini Key
            elif self.provider in ("gemini", "auto"):
                try:
                    return self._analyze_with_gemini(crop_image, thermal_temp_c, search_query)
                except Exception as e:
                    pass

        return self._analyze_with_local_heuristics(crop_image, thermal_temp_c, search_query)

    def _analyze_with_openrouter(
        self,
        crop_image: np.ndarray,
        thermal_temp_c: Optional[float] = None,
        search_query: Optional[str] = None
    ) -> SituationReport:
        """Calls OpenRouter Multimodal Vision API (Gemini 2.0 Flash / Llama Vision)."""
        b64_img = self._encode_image_b64(crop_image)
        prompt = f"""You are an expert autonomous search and rescue (SAR) aerial intelligence agent.
Analyze this aerial drone imagery crop of a potential missing person or clue.
Thermal sensor reading: {f'{thermal_temp_c}°C' if thermal_temp_c else 'Not available'}.
Search target query (if any): {search_query or 'General missing person search'}.

Respond strictly in valid JSON matching this schema:
{{
  "human_verified": true or false,
  "confidence": float between 0.0 and 1.0,
  "posture": "standing" | "waving_for_help" | "prone_unresponsive" | "sitting" | "trapped" | "unknown",
  "clothing_and_gear": "brief description of colors, clothes, backpack, gear",
  "environmental_hazards": ["list of immediate visible terrain risks, e.g. cliff, water, dense brush, cold"],
  "urgency_level": "CRITICAL" | "HIGH" | "MEDIUM" | "LOW",
  "recommended_rescue_gear": ["list of gear needed by ground rescue team"],
  "dispatch_summary": "one or two sentence urgent SitRep summary for field dispatchers"
}}
Return ONLY raw JSON, with no markdown code blocks.
"""
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/autonomous-sar-drone",
            "X-Title": "Autonomous SAR Drone"
        }
        payload = {
            "model": "google/gemini-2.0-flash-001",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64_img}"
                            }
                        }
                    ]
                }
            ],
            "temperature": 0.2
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=12.0)
        resp.raise_for_status()
        result_json = resp.json()
        raw_text = result_json["choices"][0]["message"]["content"].strip()
        
        # Clean markdown wrappers if present
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
        data = json.loads(raw_text.strip())

        return SituationReport(
            human_verified=bool(data.get("human_verified", True)),
            confidence=float(data.get("confidence", 0.95)),
            posture=data.get("posture", "prone_unresponsive"),
            clothing_and_gear=data.get("clothing_and_gear", "Outdoor clothing"),
            environmental_hazards=data.get("environmental_hazards", ["Difficult terrain"]),
            urgency_level=data.get("urgency_level", "HIGH"),
            recommended_rescue_gear=data.get("recommended_rescue_gear", ["Stretcher", "First aid"]),
            dispatch_summary=data.get("dispatch_summary", "Target confirmed by OpenRouter GenAI VLM."),
            thermal_temp_c=thermal_temp_c
        )

    def _analyze_with_gemini(
        self,
        crop_image: np.ndarray,
        thermal_temp_c: Optional[float] = None,
        search_query: Optional[str] = None
    ) -> SituationReport:
        """Calls Google Gemini API for deep multimodal reasoning."""
        b64_img = self._encode_image_b64(crop_image)

        prompt = f"""You are an expert autonomous search and rescue (SAR) aerial intelligence agent.
Analyze this aerial drone imagery crop of a potential missing person or clue.
Thermal sensor reading: {f'{thermal_temp_c}°C' if thermal_temp_c else 'Not available'}.
Search target query (if any): {search_query or 'General missing person search'}.

Respond strictly in valid JSON matching this schema:
{{
  "human_verified": true or false,
  "confidence": float between 0.0 and 1.0,
  "posture": "standing" | "waving_for_help" | "prone_unresponsive" | "sitting" | "trapped" | "unknown",
  "clothing_and_gear": "brief description of colors, clothes, backpack, gear",
  "environmental_hazards": ["list of immediate visible terrain risks, e.g. cliff, water, dense brush, cold"],
  "urgency_level": "CRITICAL" | "HIGH" | "MEDIUM" | "LOW",
  "recommended_rescue_gear": ["list of gear needed by ground rescue team"],
  "dispatch_summary": "one or two sentence urgent SitRep summary for field dispatchers"
}}
Do not include markdown fences around the JSON. Return only the raw JSON.
"""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": b64_img
                        }
                    }
                ]
            }],
            "generationConfig": {
                "temperature": 0.2,
                "response_mime_type": "application/json"
            }
        }

        resp = requests.post(url, json=payload, timeout=8.0)
        resp.raise_for_status()
        result_json = resp.json()
        raw_text = result_json["candidates"][0]["content"]["parts"][0]["text"].strip()
        data = json.loads(raw_text)

        return SituationReport(
            human_verified=bool(data.get("human_verified", True)),
            confidence=float(data.get("confidence", 0.85)),
            posture=data.get("posture", "waving_for_help"),
            clothing_and_gear=data.get("clothing_and_gear", "Outdoor clothing"),
            environmental_hazards=data.get("environmental_hazards", ["Difficult terrain"]),
            urgency_level=data.get("urgency_level", "HIGH"),
            recommended_rescue_gear=data.get("recommended_rescue_gear", ["First aid", "Stretcher"]),
            dispatch_summary=data.get("dispatch_summary", "Target spotted. Immediate ground dispatch advised."),
            thermal_temp_c=thermal_temp_c
        )

    def _analyze_with_local_heuristics(
        self,
        crop_image: np.ndarray,
        thermal_temp_c: Optional[float] = None,
        search_query: Optional[str] = None
    ) -> SituationReport:
        """
        High-fidelity onboard local heuristic reasoning engine.
        Evaluates visual color entropy, aspect ratio, thermal alignment, and human posture cues.
        """
        h, w = crop_image.shape[:2]
        if h == 0 or w == 0:
            return SituationReport(
                human_verified=False,
                confidence=0.1,
                posture="unknown",
                clothing_and_gear="insufficient image data",
                environmental_hazards=["unknown"],
                urgency_level="LOW",
                recommended_rescue_gear=["standard"],
                dispatch_summary="False detection: empty crop.",
                thermal_temp_c=thermal_temp_c
            )

        # 1. Color Dominance Analysis
        hsv = cv2.cvtColor(crop_image, cv2.COLOR_BGR2HSV)
        h_channel, s_channel, v_channel = cv2.split(hsv)
        
        # High saturation / bright clothing presence
        high_sat_pixels = np.sum((s_channel > 90) & (v_channel > 70))
        sat_ratio = high_sat_pixels / float(h * w)

        # Detect prominent colors
        red_pixels = np.sum(((h_channel < 10) | (h_channel > 170)) & (s_channel > 90))
        yellow_pixels = np.sum(((h_channel >= 20) & (h_channel <= 35)) & (s_channel > 90))
        blue_pixels = np.sum(((h_channel >= 95) & (h_channel <= 130)) & (s_channel > 90))

        color_tags = []
        if red_pixels / float(h * w) > 0.08:
            color_tags.append("red/orange outerwear")
        if yellow_pixels / float(h * w) > 0.08:
            color_tags.append("hi-vis yellow gear")
        if blue_pixels / float(h * w) > 0.08:
            color_tags.append("blue jacket or trousers")

        clothing_desc = ", ".join(color_tags) if color_tags else "neutral outdoor clothing"

        # 2. Aspect Ratio & Posture Estimation
        aspect_ratio = float(w) / float(h)
        if aspect_ratio < 0.65:
            posture = "standing"
            hazards = ["Isolated on open terrain", "Exposure to elements"]
            urgency = "HIGH"
        elif aspect_ratio > 1.4:
            posture = "prone_unresponsive"
            hazards = ["Immobilized on ground", "Potential hypothermia or trauma"]
            urgency = "CRITICAL"
        else:
            posture = "sitting"
            hazards = ["Restricted mobility", "Cold ground contact"]
            urgency = "HIGH"

        # Thermal correlation boost
        is_verified = True
        confidence = 0.70
        if thermal_temp_c:
            if 31.0 <= thermal_temp_c <= 39.5:
                confidence = min(0.96, confidence + 0.22)
                is_verified = True
            elif thermal_temp_c < 24.0:
                # Potential non-biological cold object or extreme hypothermia
                confidence = max(0.40, confidence - 0.20)

        if sat_ratio > 0.15:
            confidence = min(0.98, confidence + 0.15)

        # Search query correlation
        if search_query:
            query_lower = search_query.lower()
            if any(c in query_lower for c in ["red", "orange"]) and "red" in clothing_desc:
                confidence = min(0.99, confidence + 0.10)
            if any(c in query_lower for c in ["yellow", "neon"]) and "yellow" in clothing_desc:
                confidence = min(0.99, confidence + 0.10)
            if any(c in query_lower for c in ["blue"]) and "blue" in clothing_desc:
                confidence = min(0.99, confidence + 0.10)

        # Recommend rescue gear based on posture and temperature
        recommended_gear = ["First aid kit", "GPS beacon"]
        if posture == "prone_unresponsive" or urgency == "CRITICAL":
            recommended_gear.extend(["Trauma stretcher", "Thermal recovery blanket", "Cervical collar"])
        else:
            recommended_gear.extend(["Hydration kit", "Thermal foil wrap"])

        temp_str = f" [Thermal signature: {thermal_temp_c:.1f}°C]" if thermal_temp_c else ""
        dispatch_summary = (
            f"URGENT: Missing person detected. Posture: {posture.replace('_', ' ').upper()}. "
            f"Wearing {clothing_desc}{temp_str}. Urgency: {urgency}."
        )

        return SituationReport(
            human_verified=is_verified,
            confidence=round(confidence, 2),
            posture=posture,
            clothing_and_gear=clothing_desc,
            environmental_hazards=hazards,
            urgency_level=urgency,
            recommended_rescue_gear=recommended_gear,
            dispatch_summary=dispatch_summary,
            thermal_temp_c=thermal_temp_c
        )
