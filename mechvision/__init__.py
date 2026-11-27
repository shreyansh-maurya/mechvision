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

__all__ = [
    "VideoProcessor",
    "Segmentor",
    "PartTracker",
    "JointFitter",
    "URDFExporter",
    "GeminiClient",
]