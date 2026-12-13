"""Banana2Mesh v1.3: Hybrid Procedural CAD, Parametric Character, 50-Bone 3-Phalanx Rigging, Combat IK, Anti-Penetration XPBD & AI Keyframe Motion Studio."""
from __future__ import annotations

__version__ = "1.3.0"

from banana2mesh import cad, character, character_param, combat, hybrid, motion, physics, rig
from banana2mesh.character_param import BodyParams
from banana2mesh.combat import CombatMoveSpec, WeaponAnalysis, WeaponProfile
from banana2mesh.mesh_toolkit.glb_io import AnimationClip, SkeletonData
from banana2mesh.motion import FittedKeyframePose, KeyframeLandmarks
from banana2mesh.native import find_native_core, is_native_core_available
from banana2mesh.physics import MaterialPreset
from banana2mesh.presets import DEFAULT_PRESET, PRESETS, Preset, get_preset
from banana2mesh.providers import get_provider, list_providers
from banana2mesh.reconstruct import build_cpp, find_cpp_binary, reconstruct_mesh
from banana2mesh.sdk import Mesh, Scene, Studio

__all__ = [
    "__version__",
    "AnimationClip",
    "BodyParams",
    "CombatMoveSpec",
    "DEFAULT_PRESET",
    "FittedKeyframePose",
    "KeyframeLandmarks",
    "MaterialPreset",
    "Mesh",
    "PRESETS",
    "Preset",
    "Scene",
    "SkeletonData",
    "Studio",
    "WeaponAnalysis",
    "WeaponProfile",
    "build_cpp",
    "cad",
    "character",
    "combat",
    "find_cpp_binary",
    "find_native_core",
    "get_preset",
    "get_provider",
    "hybrid",
    "is_native_core_available",
    "list_providers",
    "motion",
    "physics",
    "reconstruct_mesh",
    "rig",
]
