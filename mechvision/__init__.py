"""
MechVision - Core Library
Generate robot-ready URDF models from object videos
"""

__version__ = "0.1.0"
__author__ = "Shreyansh Maurya"

from .processor import VideoProcessor
from .segment import Segmentor
from .tracker import PartTracker
from .fitter import JointFitter
from .exporter import URDFExporter
from .gemini_client import GeminiClient
from .visualizer import create_3d_viewer_html

__all__ = [
    "VideoProcessor",
    "Segmentor",
    "PartTracker",
    "JointFitter",
    "URDFExporter",
    "GeminiClient",
    "create_3d_viewer_html",
]

# --- Simulation module (Manosij) ---
from .identifier import identify_components
from .layout import explode
from .kinematics import validate_model
from .export import to_urdf, to_mjcf
from .viewer import build_viewer_html
