"""Core modules for Game of Life pattern discovery."""

from .detector import Component, ComponentTracker, PatternDetector
from .engine import LifeEngine, LifeGrid, Snapshot
from .geometry import GeometryAnalyzer, GeometryFeatures

__all__ = [
    "Component",
    "ComponentTracker",
    "GeometryAnalyzer",
    "GeometryFeatures",
    "LifeEngine",
    "LifeGrid",
    "PatternDetector",
    "Snapshot",
]

