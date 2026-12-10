"""Banana2Mesh: Multi-view orthographic generation + deterministic C++20 3D mesh reconstruction."""
from __future__ import annotations

__version__ = "0.2.0"

from banana2mesh.presets import DEFAULT_PRESET, PRESETS, Preset, get_preset
from banana2mesh.providers import get_provider, list_providers
from banana2mesh.reconstruct import build_cpp, find_cpp_binary, reconstruct_mesh

__all__ = [
    "__version__",
    "DEFAULT_PRESET",
    "PRESETS",
    "Preset",
    "get_preset",
    "get_provider",
    "list_providers",
    "build_cpp",
    "find_cpp_binary",
    "reconstruct_mesh",
]
