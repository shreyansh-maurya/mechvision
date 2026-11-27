"""
Part Tracker - Track segmented parts through video frames
"""

import numpy as np
from typing import List, Dict, Any, Optional


class PartTracker:
    """
    Tracks segmented parts through all frames in the video.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.max_tracks = self.config.get("max_tracks", 10)

    def track(self, frames: List[np.ndarray], segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Track parts through video frames.

        Args:
            frames: List of video frames
            segments: Segmentation results from key frames

        Returns:
            List of track data for each part
        """
        tracks = []

        # For each segmented part, track through all frames
        for seg in segments:
            frame_idx = seg["frame_index"]
            masks = seg.get("masks", [])

            for mask_data in masks:
                track = self._create_track(mask_data, frames, frame_idx)
                if track:
                    tracks.append(track)

        return tracks

    def _create_track(self, mask_data: Dict[str, Any], frames: List[np.ndarray], start_idx: int) -> Optional[Dict[str, Any]]:
        """
        Create a track for a single part across frames.
        """
        label = mask_data.get("label", "unknown")

        # Track positions across frames
        positions = []
        for i, frame in enumerate(frames):
            # Placeholder: calculate centroid of mask in each frame
            # In production, this would use actual tracking (e.g., SORT, DeepSort)
            height, width = frame.shape[:2]
            centroid = (width // 2, height // 2)  # Mock position
            positions.append({
                "frame": i,
                "centroid": centroid,
                "bbox": self._get_bbox(centroid, width, height)
            })

        return {
            "label": label,
            "start_frame": start_idx,
            "positions": positions,
            "num_frames": len(frames)
        }

    def _get_bbox(self, centroid: tuple, width: int, height: int, size: int = 100) -> Dict[str, int]:
        """Calculate bounding box around centroid."""
        cx, cy = centroid
        return {
            "x1": max(0, cx - size // 2),
            "y1": max(0, cy - size // 2),
            "x2": min(width, cx + size // 2),
            "y2": min(height, cy + size // 2)
        }


__all__ = ["PartTracker"]