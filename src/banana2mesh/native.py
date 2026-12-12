"""Zero-dependency ctypes loader for the Banana2Mesh C++20 native core library (CAD + Character)."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional

from banana2mesh.reconstruct import find_repo_root

_CACHED_LIB: Optional[ctypes.CDLL] = None
_CACHED_PATH: Optional[Path] = None


def native_lib_filename() -> str:
    if os.name == "nt":
        return "banana2mesh_core.dll"
    if sys.platform == "darwin":
        return "libbanana2mesh_core.dylib"
    return "libbanana2mesh_core.so"


def find_native_core(explicit: Optional[Path | str] = None, repo_root: Optional[Path] = None) -> Optional[Path]:
    """Locate the compiled banana2mesh_core shared library."""
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p

    env_lib = os.environ.get("BANANA2MESH_CORE_LIB")
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p

    root = repo_root or find_repo_root()
    fname = native_lib_filename()
    candidates = [
        root / "cpp" / fname,
        root / "cpp" / "core" / fname,
        root / "build" / fname,
        root / "build" / "Release" / fname,
        Path(__file__).resolve().parent / fname,
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_native_core(explicit: Optional[Path | str] = None) -> ctypes.CDLL:
    """Load and cache the compiled banana2mesh_core C11 ABI shared library."""
    global _CACHED_LIB, _CACHED_PATH
    lib_path = find_native_core(explicit=explicit)
    if lib_path is None:
        raise RuntimeError(
            f"Native C++20 library '{native_lib_filename()}' not found. "
            "Run `banana2mesh build-cpp` to compile both the reconstructor and core library."
        )
    if _CACHED_LIB is not None and _CACHED_PATH == lib_path:
        return _CACHED_LIB

    # On Windows + MinGW g++, ensure compiler runtime dir (libstdc++-6.dll, libgcc_s_seh-1.dll) is searchable
    if os.name == "nt":
        extra_dirs = [lib_path.parent]
        for env_k in ("BANANA2MESH_COMPILER_BIN",):
            v = os.environ.get(env_k)
            if v and Path(v).is_dir():
                extra_dirs.append(Path(v))
        for p_entry in os.environ.get("PATH", "").split(os.pathsep):
            if p_entry and Path(p_entry).is_dir() and (Path(p_entry) / "libstdc++-6.dll").is_file():
                extra_dirs.append(Path(p_entry))
        for d in extra_dirs:
            try:
                os.add_dll_directory(str(d))
            except (AttributeError, OSError):
                pass

    lib = ctypes.CDLL(str(lib_path))
    _CACHED_LIB = lib
    _CACHED_PATH = lib_path
    return lib


def is_native_core_available() -> bool:
    return find_native_core() is not None
