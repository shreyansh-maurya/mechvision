"""
Gemini Client - AI-powered video analysis using Google Gemini
"""

import os
import base64
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()


class GeminiClient:
    """
    Uses Google Gemini for analyzing video frames and extracting
    joint/articulation information from objects.
    """

    def __init__(self, api_key: Optional[str] = None):
        if api_key is None:
            # Check Streamlit secrets first (for cloud deployment)
            try:
                import streamlit as st
                if "GOOGLE_API_KEY" in st.secrets:
                    api_key = st.secrets["GOOGLE_API_KEY"]
            except Exception:
                pass

            # Fall back to environment variable
            if not api_key:
                api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found. Set it in .env file or Streamlit Secrets.")

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("gemini-3.8-flash")

    def analyze_frame(self, frame_path: str, prompt: str = None) -> Dict[str, Any]:
        """
        Analyze a single frame to identify object parts.

        Args:
            frame_path: Path to frame image
            prompt: Custom prompt (optional)

        Returns:
            Analysis result as JSON
        """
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

        response = self.model.generate_content([prompt, image])
        return self._parse_json_response(response.text)

    def analyze_video_frames(self, frame_paths: List[str]) -> Dict[str, Any]:
        """
        Analyze multiple frames to understand object articulation.

        Args:
            frame_paths: List of paths to key frames from video

        Returns:
            Comprehensive analysis of object structure
        """
        prompt = """These frames are from a video of an articulated object.
Analyze all frames together to understand:
1. What object is this?
2. How many moving parts/joints does it have?
3. What is the range of motion for each joint?
4. Are there any constraints or limits?

Return as JSON:
{
  "object_name": "description",
  "total_joints": number,
  "joints": [
    {
      "name": "joint_name",
      "type": "hinge|slider|chain",
      "axis": "x|y|z",
      "approximate_limits": "min to max",
      "parent_part": "parent_link_name",
      "child_part": "child_link_name"
    }
  ]
}"""

        images = [
            {"mime_type": "image/jpeg", "data": self._encode_image(fp)}
            for fp in frame_paths
        ]

        response = self.model.generate_content([prompt] + images)
        return self._parse_json_response(response.text)

    def extract_joint_parameters(self, frame_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Convert frame analysis into URDF-ready joint parameters.

        Args:
            frame_analysis: Result from analyze_video_frames

        Returns:
            List of joint parameters ready for URDF export
        """
        joints = []

        for joint_data in frame_analysis.get("joints", []):
            joint = {
                "name": f"{joint_data.get('name', 'joint')}_joint",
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
            # Try to find JSON in the response
            text = text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]

            return json.loads(text.strip())
        except json.JSONDecodeError:
            # Return raw text if JSON parsing fails
            return {"raw_response": text, "parts": []}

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
            "fixed": "fixed",
        }
        return mapping.get(joint_type.lower(), "revolute")

    def _map_axis(self, axis: str) -> List[float]:
        """Map axis string to 3D vector."""
        mapping = {
            "x": [1.0, 0.0, 0.0],
            "y": [0.0, 1.0, 0.0],
            "z": [0.0, 0.0, 1.0],
        }
        return mapping.get(axis.lower(), [0.0, 0.0, 1.0])

    def _parse_limits(self, limits_str: str) -> Dict[str, float]:
        """Parse limits string like '-90 to 90' or '0 to 180'."""
        try:
            # Handle various formats
            limits_str = limits_str.lower().replace("degrees", "").replace("°", "")
            parts = limits_str.split("to")

            if len(parts) == 2:
                lower = float(parts[0].strip())
                upper = float(parts[1].strip())

                # Convert to radians if degrees
                if abs(upper) > 10:  # Likely degrees
                    lower = lower * 3.14159 / 180
                    upper = upper * 3.14159 / 180

                return {
                    "lower": lower,
                    "upper": upper,
                    "velocity": 2.0,
                    "effort": 10.0
                }
        except:
            pass

        # Default limits
        return {"lower": -1.57, "upper": 1.57, "velocity": 2.0, "effort": 10.0}


__all__ = ["GeminiClient"]