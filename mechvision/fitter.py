"""
Joint Fitter - Extract joint parameters from tracked parts
"""

import numpy as np
from typing import List, Dict, Any, Optional


class JointFitter:
    """
    Fits joint parameters (axis, position, limits) from tracked part motions.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.joint_types = ["hinge", "slider", "prismatic", "fixed", "rotation", "spin"]

    def fit(self, tracks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Fit joint parameters from tracked part movements.

        Args:
            tracks: List of part tracks from tracking stage

        Returns:
            List of fitted joint parameters
        """
        joints = []

        for i, track in enumerate(tracks):
            joint = self._fit_single_joint(track, index=i)
            if joint:
                joints.append(joint)

        return joints

    def _fit_single_joint(self, track: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
        """
        Fit a single joint from track data.
        Uses least-squares fitting for joint parameters.
        """
        positions = track.get("positions", [])
        if len(positions) < 2:
            return None

        # Analyze motion pattern to determine joint type
        motion_vectors = self._analyze_motion(positions)

        # Fit joint parameters based on motion type
        joint_type = self._classify_joint(motion_vectors)

        joint = {
            "id": index,
            "name": f"joint_{index}",
            "type": joint_type,
            "parent": "base_link",
            "child": f"link_{index}",
            "axis": self._fit_axis(motion_vectors),
            "origin": self._fit_origin(positions),
            "limits": self._fit_limits(positions, joint_type),
            "dynamics": {
                "damping": 0.5,
                "friction": 0.3
            }
        }

        return joint

    def _analyze_motion(self, positions: List[Dict[str, Any]]) -> np.ndarray:
        """Analyze motion patterns in track."""
        motion = []
        for i in range(1, len(positions)):
            prev = positions[i-1]["centroid"]
            curr = positions[i]["centroid"]
            motion.append([curr[0] - prev[0], curr[1] - prev[1]])
        return np.array(motion)

    def _classify_joint(self, motion: np.ndarray) -> str:
        """Classify joint type based on motion pattern."""
        if len(motion) == 0:
            return "fixed"

        # Check if motion is primarily rotational or linear
        motion_magnitude = np.linalg.norm(motion, axis=1)
        variance = np.var(motion_magnitude)

        if variance < 10:
            return "fixed"
        elif variance < 100:
            return "prismatic"
        else:
            return "hinge"

    def _fit_axis(self, motion: np.ndarray) -> List[float]:
        """Fit rotation axis from motion."""
        # Simplified: return default axis
        return [0.0, 0.0, 1.0]

    def _fit_origin(self, positions: List[Dict[str, Any]]) -> Dict[str, float]:
        """Fit joint origin from positions."""
        # Use first position as origin
        first = positions[0]["centroid"]
        return {
            "x": float(first[0]) / 1000,  # Convert to meters
            "y": float(first[1]) / 1000,
            "z": 0.0
        }

    def _fit_limits(self, positions: List[Dict[str, Any]], joint_type: str) -> Dict[str, float]:
        """Fit joint limits from motion range."""
        centroids = np.array([p["centroid"] for p in positions])

        if joint_type == "hinge":
            # Angular limits (radians)
            return {
                "lower": -np.pi / 2,
                "upper": np.pi / 2,
                "velocity": 2.0,
                "effort": 10.0
            }
        elif joint_type == "prismatic":
            # Linear limits (meters)
            extent = np.max(centroids) - np.min(centroids)
            return {
                "lower": 0.0,
                "upper": float(extent) / 1000,
                "velocity": 0.5,
                "effort": 50.0
            }
        elif joint_type in ["rotation", "spin"]:
            # Continuous rotation limits (radians) - full 360 degrees
            return {
                "lower": 0.0,
                "upper": 2 * np.pi,  # 360 degrees in radians
                "velocity": 2.0,
                "effort": 10.0
            }
        else:
            return {"lower": 0, "upper": 0, "velocity": 0, "effort": 0}


__all__ = ["JointFitter"]