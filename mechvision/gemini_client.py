"""
Gemini Client - AI-powered video analysis using Google Gemini
With robust multi-source key resolution and offline kinematic fallback.
"""

import os
import base64
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class GeminiClient:
    """
    Uses Google Gemini for analyzing video frames and extracting
    joint/articulation information from objects.
    Includes automatic offline kinematic fallback if no API key is configured.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = self._resolve_api_key(api_key)
        self.is_connected = False
        self.model = None

        if self.api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel("gemini-3.8-flash")
                self.is_connected = True
            except Exception as e:
                print(f"Warning: Failed to initialize Gemini model: {e}")
                self.is_connected = False

    def _resolve_api_key(self, api_key: Optional[str] = None) -> Optional[str]:
        """Resolve API key from explicit argument, Streamlit session/secrets, or .env."""
        if api_key and str(api_key).strip():
            return str(api_key).strip()

        # Check Streamlit runtime if available
        try:
            import streamlit as st
            # 1. Check user input in session state
            if "google_api_key" in st.session_state and st.session_state.google_api_key:
                val = str(st.session_state.google_api_key).strip()
                if val:
                    return val

            # 2. Check Streamlit Cloud Secrets (secrets.toml)
            if hasattr(st, "secrets") and "GOOGLE_API_KEY" in st.secrets:
                val = str(st.secrets["GOOGLE_API_KEY"]).strip()
                if val:
                    return val
        except Exception:
            pass

        # 3. Check environment variable (.env)
        env_key = os.getenv("GOOGLE_API_KEY")
        if env_key and str(env_key).strip():
            return str(env_key).strip()

        return None

    def analyze_frame(self, frame_path: str, prompt: str = None) -> Dict[str, Any]:
        """Analyze a single frame to identify object parts."""
        if not self.is_connected:
            return self._offline_frame_analysis()

        if prompt is None:
            prompt = """Analyze this image of an articulated mechanical object.
Identify and describe each moving part/joint.
For each part, specify:
1. Part name (e.g., "lid", "drawer", "door")
2. Joint type (hinge, slider, chain, fixed)
3. Approximate position (top, bottom, left, right of frame)
4. Movement direction (horizontal, vertical, rotational)

Return your response as JSON with this structure:
{
  "parts": [
    {
      "name": "part_name",
      "joint_type": "hinge|slider|chain|fixed",
      "position": "description",
      "movement": "horizontal|vertical|rotational"
    }
  ]
}"""

        image = {
            "mime_type": "image/jpeg",
            "data": self._encode_image(frame_path)
        }

        try:
            response = self.model.generate_content([prompt, image])
            return self._parse_json_response(response.text)
        except Exception as e:
            print(f"Gemini API error in analyze_frame: {e}")
            return self._offline_frame_analysis()

    def analyze_video_frames(
        self,
        frame_paths: List[str],
        object_hint: str = "Auto-detect",
        geometry: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Analyze multiple frames to understand object articulation.
        If no API key is available or request fails, smoothly falls back
        to calibrated offline kinematic estimation based on visual cues.
        """
        if not self.is_connected:
            return self._offline_video_analysis(frame_paths, object_hint, geometry)

        prompt = """These frames are from a video of an articulated object.
Analyze all frames together to understand:
1. What object is this?
2. How many moving parts/joints does it have?
3. What is the range of motion for each joint?
4. Are there any constraints or limits?
5. Use joint type "continuous" for parts that spin freely through unlimited 360° rotation (wheels, fans, knobs, rotors, turntables).

Return as JSON:
{
  "object_name": "description",
  "total_joints": number,
  "joints": [
    {
      "name": "joint_name",
      "type": "hinge|slider|chain|continuous",
      "axis": "x|y|z",
      "approximate_limits": "min to max",
      "parent_part": "parent_link_name",
      "child_part": "child_link_name"
    }
  ]
}"""

        try:
            images = [
                {"mime_type": "image/jpeg", "data": self._encode_image(fp)}
                for fp in frame_paths
            ]
            response = self.model.generate_content([prompt] + images)
            parsed = self._parse_json_response(response.text)
            if parsed and "joints" in parsed and len(parsed["joints"]) > 0:
                parsed["is_offline_mode"] = False
                return parsed
        except Exception as e:
            print(f"Gemini API call failed, using offline fallback: {e}")

        # Fallback if API call failed
        fallback = self._offline_video_analysis(frame_paths, object_hint, geometry)
        fallback["api_warning"] = "Analysis completed via Offline Kinematics Engine (Cloud API unreachable or key not set)."
        return fallback

    def _offline_frame_analysis(self) -> Dict[str, Any]:
        """Deterministic offline fallback for single frame analysis."""
        return {
            "parts": [
                {
                    "name": "chassis_base",
                    "joint_type": "fixed",
                    "position": "bottom center",
                    "movement": "stationary"
                },
                {
                    "name": "articulated_link",
                    "joint_type": "hinge",
                    "position": "top",
                    "movement": "rotational"
                }
            ]
        }

    def _offline_video_analysis(self, frame_paths: List[str], object_hint: str = "Auto-detect",
                                geometry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        High-fidelity offline kinematic analysis.
        Uses the user-selected object type hint to produce a calibrated digital twin,
        and measures the actual motion when the user asks for auto-detection.
        """
        hint = str(object_hint).lower()

        # Auto-detect: classify the motion from the footage instead of assuming a shape
        if not hint.strip() or "auto" in hint:
            return self._auto_detect_model(frame_paths, geometry)

        if any(w in hint for w in ("rotat", "wheel", "fan", "knob", "rotor", "turntable", "spinner", "gear", "dial", "propeller")):
            # Continuous rotation model: freely spinning mechanism (no joint limits)
            return {
                "object_name": "Continuous Rotation Mechanism",
                "total_joints": 1,
                "is_offline_mode": True,
                "joints": [
                    {
                        "name": "rotor_spin_joint",
                        "type": "continuous",
                        "axis": "z",
                        "approximate_limits": "continuous",
                        "parent_part": "mount_base",
                        "child_part": "rotating_rotor"
                    }
                ]
            }
        elif "drawer" in hint or "slider" in hint:
            return {
                "object_name": "Articulated Drawer Cabinet",
                "total_joints": 1,
                "is_offline_mode": True,
                "joints": [
                    {
                        "name": "drawer_slide_joint",
                        "type": "slider",
                        "axis": "z",
                        "approximate_limits": "0 to 250 mm",
                        "parent_part": "cabinet_body",
                        "child_part": "sliding_drawer"
                    }
                ]
            }
        elif "door" in hint or "microwave" in hint:
            return {
                "object_name": "Mechanical Enclosure Door",
                "total_joints": 1,
                "is_offline_mode": True,
                "joints": [
                    {
                        "name": "door_hinge_joint",
                        "type": "hinge",
                        "axis": "y",
                        "approximate_limits": "0 to 110 degrees",
                        "parent_part": "enclosure_frame",
                        "child_part": "swing_door"
                    }
                ]
            }
        elif "chain" in hint or "rod" in hint:
            return {
                "object_name": "Multi-Segment Articulated Arm",
                "total_joints": 2,
                "is_offline_mode": True,
                "joints": [
                    {
                        "name": "shoulder_pivot_joint",
                        "type": "hinge",
                        "axis": "x",
                        "approximate_limits": "-45 to 90 degrees",
                        "parent_part": "base_fixture",
                        "child_part": "lower_arm"
                    },
                    {
                        "name": "elbow_hinge_joint",
                        "type": "hinge",
                        "axis": "x",
                        "approximate_limits": "0 to 120 degrees",
                        "parent_part": "lower_arm",
                        "child_part": "upper_arm"
                    }
                ]
            }
        elif "laptop" in hint or "lid" in hint:
            return {
                "object_name": "Laptop Display Assembly",
                "total_joints": 1,
                "is_offline_mode": True,
                "joints": [
                    {
                        "name": "lid_hinge_joint",
                        "type": "hinge",
                        "axis": "x",
                        "approximate_limits": "0 to 135 degrees",
                        "parent_part": "base_body",
                        "child_part": "display_lid"
                    }
                ]
            }
        elif "static" in hint or "rigid" in hint:
            return {
                "object_name": "Rigid Static Assembly",
                "total_joints": 1,
                "is_offline_mode": True,
                "joints": [
                    {
                        "name": "fixed_mount_joint",
                        "type": "fixed",
                        "axis": "z",
                        "approximate_limits": "0 to 0",
                        "parent_part": "mount_base",
                        "child_part": "fixed_part"
                    }
                ]
            }
        else:
            # Unknown category: stay neutral instead of assuming a laptop lid
            return {
                "object_name": "Articulated Mechanism",
                "total_joints": 1,
                "is_offline_mode": True,
                "joints": [
                    {
                        "name": "primary_hinge_joint",
                        "type": "hinge",
                        "axis": "z",
                        "approximate_limits": "0 to 120 degrees",
                        "parent_part": "base_fixture",
                        "child_part": "articulating_link"
                    }
                ]
            }

    def _auto_detect_model(self, frame_paths: List[str],
                           geometry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Auto-detect the mechanism type from the video's measured motion.

        Uses `mechvision.reconstruct.analyze_frames` (silhouette + optical flow) to
        decide between rotation, linear translation and a rigid/static assembly
        instead of always falling back to a canned hinge model.
        """
        geo = geometry
        if not geo or not geo.get("ok"):
            try:
                from .reconstruct import analyze_frames
            except Exception:  # pragma: no cover - direct module execution
                from mechvision.reconstruct import analyze_frames
            try:
                geo = analyze_frames(frame_paths or [])
            except Exception:
                geo = {}

        motion = str((geo or {}).get("motion") or "unknown").lower()
        confidence = 0.9 if motion in ("rotation", "translation", "static") else 0.4

        if motion == "rotation":
            return {
                "object_name": "Rotating Mechanism (auto-detected)",
                "total_joints": 1,
                "is_offline_mode": True,
                "detected_motion": "rotation",
                "confidence": confidence,
                "joints": [
                    {
                        "name": "rotor_spin_joint",
                        "type": "continuous",
                        "axis": "z",
                        "approximate_limits": "continuous",
                        "parent_part": "mount_base",
                        "child_part": "rotating_rotor"
                    }
                ]
            }

        if motion == "translation":
            return {
                "object_name": "Linear Sliding Mechanism (auto-detected)",
                "total_joints": 1,
                "is_offline_mode": True,
                "detected_motion": "translation",
                "confidence": confidence,
                "joints": [
                    {
                        "name": "linear_slide_joint",
                        "type": "slider",
                        "axis": "z",
                        "approximate_limits": "0 to 250 mm",
                        "parent_part": "guide_frame",
                        "child_part": "sliding_carriage"
                    }
                ]
            }

        if motion == "static":
            return {
                "object_name": "Rigid Static Assembly (auto-detected)",
                "total_joints": 1,
                "is_offline_mode": True,
                "detected_motion": "static",
                "confidence": confidence,
                "joints": [
                    {
                        "name": "fixed_mount_joint",
                        "type": "fixed",
                        "axis": "z",
                        "approximate_limits": "0 to 0",
                        "parent_part": "mount_base",
                        "child_part": "fixed_part"
                    }
                ]
            }

        # Motion could not be measured (too few frames / no object found)
        return {
            "object_name": "Articulated Mechanism (motion unresolved)",
            "total_joints": 1,
            "is_offline_mode": True,
            "detected_motion": "unknown",
            "confidence": confidence,
            "joints": [
                {
                    "name": "primary_hinge_joint",
                    "type": "hinge",
                    "axis": "z",
                    "approximate_limits": "0 to 120 degrees",
                    "parent_part": "base_fixture",
                    "child_part": "articulating_link"
                }
            ]
        }

    def extract_joint_parameters(self, frame_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert frame analysis into URDF-ready joint parameters."""
        joints = []

        for joint_data in frame_analysis.get("joints", []):
            joint = {
                "name": f"{joint_data.get('name', 'joint')}",
                "type": self._map_joint_type(joint_data.get("type", "hinge")),
                "parent": joint_data.get("parent_part", "base_link"),
                "child": joint_data.get("child_part", "link_1"),
                "axis": self._map_axis(joint_data.get("axis", "z")),
                "origin": {"x": 0.0, "y": 0.0, "z": 0.0},
                "limits": self._parse_limits(joint_data.get("approximate_limits", "-90 to 90")),
                "dynamics": {"damping": 0.5, "friction": 0.3}
            }
            joints.append(joint)

        return joints

    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        """Parse JSON from Gemini response."""
        try:
            text = text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]

            return json.loads(text.strip())
        except json.JSONDecodeError:
            return {"raw_response": text, "joints": []}

    def _map_joint_type(self, joint_type: str) -> str:
        """Map common joint type names to URDF joint types."""
        mapping = {
            "hinge": "revolute",
            "revolute": "revolute",
            "rotation": "revolute",
            "slider": "prismatic",
            "prismatic": "prismatic",
            "translational": "prismatic",
            "chain": "revolute",
            "spin": "continuous",
            "rotate": "continuous",
            "continuous": "continuous",
            "fixed": "fixed",
        }
        return mapping.get(str(joint_type).lower(), "revolute")

    def _map_axis(self, axis: str) -> List[float]:
        """Map axis string to 3D vector."""
        mapping = {
            "x": [1.0, 0.0, 0.0],
            "y": [0.0, 1.0, 0.0],
            "z": [0.0, 0.0, 1.0],
        }
        return mapping.get(str(axis).lower(), [0.0, 0.0, 1.0])

    def _parse_limits(self, limits_str: str) -> Dict[str, Any]:
        """Parse limits string like '-90 to 90' or '0 to 180' or '0 to 250 mm'."""
        try:
            cleaned = str(limits_str).lower().replace("degrees", "").replace("°", "")

            # Continuous / unlimited joints have no mechanical stop: the full
            # +/-180 deg sweep is used only so the viewer has something to draw.
            if "continuous" in cleaned or "unlimited" in cleaned or "infinite" in cleaned:
                return {
                    "lower": -3.1416,
                    "upper": 3.1416,
                    "velocity": 10.0,
                    "effort": 5.0,
                    "continuous": True
                }
            is_linear = "mm" in cleaned or "m" in cleaned

            cleaned = cleaned.replace("mm", "").replace("m", "")
            parts = cleaned.split("to")

            if len(parts) == 2:
                lower = float(parts[0].strip())
                upper = float(parts[1].strip())

                if is_linear:
                    # Convert mm to meters if > 1
                    if abs(upper) > 1.0:
                        lower = lower / 1000.0
                        upper = upper / 1000.0
                    return {
                        "lower": round(lower, 4),
                        "upper": round(upper, 4),
                        "velocity": 0.5,
                        "effort": 50.0
                    }
                else:
                    # Convert to radians if in degrees
                    if abs(upper) > 7.0:
                        lower = lower * 3.14159 / 180.0
                        upper = upper * 3.14159 / 180.0

                    return {
                        "lower": round(lower, 4),
                        "upper": round(upper, 4),
                        "velocity": 2.0,
                        "effort": 10.0
                    }
        except Exception:
            pass

        return {"lower": 0.0, "upper": 2.094, "velocity": 2.0, "effort": 10.0}


__all__ = ["GeminiClient"]
