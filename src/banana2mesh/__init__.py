"""Banana2Mesh v1.0: Hybrid Procedural CAD, Parametric Character & Gemini Nano Banana 3D Asset Studio."""
from __future__ import annotations

__version__ = "1.0.0"

from banana2mesh import cad, character, character_param, hybrid
from banana2mesh.character_param import BodyParams
from banana2mesh.native import find_native_core, is_native_core_available
from banana2mesh.presets import DEFAULT_PRESET, PRESETS, Preset, get_preset
from banana2mesh.providers import get_provider, list_providers
from banana2mesh.reconstruct import build_cpp, find_cpp_binary, reconstruct_mesh
from banana2mesh.sdk import Mesh, Scene, Studio

__all__ = [
    "__version__",
    "BodyParams",
    "DEFAULT_PRESET",
    "Mesh",
    "PRESETS",
    "Preset",
    "Scene",
    "Studio",
    "build_cpp",
    "cad",
    "character",
    "find_cpp_binary",
    "find_native_core",
    "get_preset",
    "get_provider",
    "hybrid",
    "is_native_core_available",
    "list_providers",
    "reconstruct_mesh",
]
