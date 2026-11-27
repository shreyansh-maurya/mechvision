"""
Test suite for MechVision
"""

import pytest
import numpy as np
from mechvision import (
    VideoProcessor,
    Segmentor,
    PartTracker,
    JointFitter,
    URDFExporter
)


class TestSegmentor:
    def test_segmentor_init(self):
        segmentor = Segmentor()
        assert segmentor.model_type == "sam3.1"

    def test_segment_returns_list(self):
        segmentor = Segmentor()
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(3)]
        result = segmentor.segment(frames)
        assert isinstance(result, list)


class TestPartTracker:
    def test_tracker_init(self):
        tracker = PartTracker()
        assert tracker.max_tracks == 10

    def test_track_returns_list(self):
        tracker = PartTracker()
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)]
        segments = [{"frame_index": 0, "masks": [{"label": "test"}]}]
        result = tracker.track(frames, segments)
        assert isinstance(result, list)


class TestJointFitter:
    def test_fitter_init(self):
        fitter = JointFitter()
        assert "hinge" in fitter.joint_types

    def test_fit_returns_list(self):
        fitter = JointFitter()
        tracks = [
            {
                "label": "test_part",
                "positions": [
                    {"centroid": (100, 100), "frame": 0},
                    {"centroid": (110, 100), "frame": 1}
                ]
            }
        ]
        result = fitter.fit(tracks)
        assert isinstance(result, list)


class TestURDFExporter:
    def test_exporter_init(self):
        exporter = URDFExporter()
        assert exporter.precision == 4

    def test_export_creates_files(self, tmp_path):
        exporter = URDFExporter()
        joints = [
            {
                "id": 0,
                "name": "joint_0",
                "type": "hinge",
                "parent": "base_link",
                "child": "link_0",
                "axis": [0, 0, 1],
                "origin": {"x": 0.1, "y": 0.0, "z": 0.0},
                "limits": {"lower": -1.57, "upper": 1.57, "velocity": 2.0, "effort": 10.0}
            }
        ]
        result = exporter.export(joints, tmp_path)
        assert result.exists()


class TestVideoProcessor:
    def test_processor_init(self):
        processor = VideoProcessor()
        assert processor.segmentor is not None
        assert processor.tracker is not None
        assert processor.fitter is not None
        assert processor.exporter is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])