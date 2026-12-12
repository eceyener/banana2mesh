"""C++20 Surface Nets reconstructor locator, runner, and compiler helper."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def find_repo_root() -> Path:
    """Locate the banana2mesh repository root (containing cpp/ or pyproject.toml)."""
    candidates = [
        Path(__file__).resolve().parents[2],
        Path.cwd().resolve(),
    ]
    for base in candidates:
        for parent in (base, *base.parents):
            if (parent / "cpp" / "banana2mesh.cpp").exists() or (parent / "pyproject.toml").exists():
                return parent
    return Path.cwd().resolve()


def find_cpp_binary(explicit: Optional[Path | str] = None, repo_root: Optional[Path] = None) -> Optional[Path]:
    """Locate the compiled banana2mesh C++ binary in repo dirs or PATH."""
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p

    env_bin = os.environ.get("BANANA2MESH_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p

    root = repo_root or find_repo_root()
    exe_names = ("banana2mesh.exe", "banana2mesh") if os.name == "nt" else ("banana2mesh", "banana2mesh.exe")
    search_dirs = [
        root / "cpp",
        root / "build",
        root / "build" / "Release",
        root / "build" / "RelWithDebInfo",
    ]
    for d in search_dirs:
        for name in exe_names:
            candidate = d / name
            if candidate.is_file():
                return candidate

    for name in ("banana2mesh", "banana2mesh.exe"):
        found = shutil.which(name)
        if found:
            found_path = Path(found).resolve()
            # Avoid picking up the Python console script entrypoint itself
            if found_path.suffix.lower() not in (".py", ".cmd", ".bat") and "scripts" not in str(found_path.parent).lower():
                return found_path
    return None


def reconstruct_mesh(
    albedo: Path | str,
    out_prefix: Path | str,
    normal: Optional[Path | str] = None,
    depth: Optional[Path | str] = None,
    grid: int = 224,
    depth_carve: float = 0.35,
    layout: str = "auto",
    calib_ref: Optional[Path | str] = None,
    skip_views: Optional[str] = None,
    sdf_offset: float = 0.0,
    tex_size: Optional[int] = None,
    json_output: bool = True,
    binary: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Invoke the C++20 banana2mesh reconstructor with named CLI flags."""
    exe = find_cpp_binary(explicit=binary)
    if exe is None:
        raise RuntimeError(
            "C++ banana2mesh binary not found in cpp/, build/, or PATH. "
            "Run `banana2mesh build-cpp` to compile it."
        )

    albedo_path = Path(albedo)
    if not albedo_path.is_file():
        raise FileNotFoundError(f"Albedo image not found: {albedo_path}")

    out_path = Path(out_prefix)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd: List[str] = [str(exe), "--albedo", str(albedo_path)]
    if normal is not None:
        normal_path = Path(normal)
        if not normal_path.is_file():
            raise FileNotFoundError(f"Normal image not found: {normal_path}")
        cmd.extend(["--normal", str(normal_path)])
    if depth is not None:
        depth_path = Path(depth)
        if not depth_path.is_file():
            raise FileNotFoundError(f"Depth image not found: {depth_path}")
        cmd.extend(["--depth", str(depth_path)])
    if calib_ref is not None:
        calib_path = Path(calib_ref)
        if not calib_path.is_file():
            raise FileNotFoundError(f"Calibration reference image not found: {calib_path}")
        cmd.extend(["--calib-ref", str(calib_path)])

    normalized_skip_views = str(skip_views).strip() if skip_views is not None else ""
    if normalized_skip_views:
        cmd.extend(["--skip-views", normalized_skip_views])
    if abs(float(sdf_offset)) > 1e-6:
        cmd.extend(["--sdf-offset", str(float(sdf_offset))])
    if tex_size is not None:
        cmd.extend(["--tex-size", str(int(tex_size))])

    cmd.extend(
        [
            "--out",
            str(out_path),
            "--grid",
            str(int(grid)),
            "--depth-carve",
            str(float(depth_carve)),
            "--layout",
            str(layout),
        ]
    )
    if json_output:
        cmd.append("--json")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 3)

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"C++ reconstructor failed (exit {proc.returncode}): {detail}"
        )

    metrics: Optional[Dict[str, Any]] = None
    stdout_text = proc.stdout.strip()
    if json_output and stdout_text:
        try:
            parsed = json.loads(stdout_text)
            if isinstance(parsed, dict):
                metrics = parsed
        except json.JSONDecodeError:
            # Try parsing the last JSON line if any diagnostic text preceded it
            for line in reversed(stdout_text.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        parsed = json.loads(line)
                        if isinstance(parsed, dict):
                            metrics = parsed
                            break
                    except json.JSONDecodeError:
                        pass

    glb_path = Path(f"{out_path}.glb")
    obj_path = Path(f"{out_path}.obj")
    return {
        "ok": True,
        "binary": str(exe),
        "glb": str(glb_path),
        "obj": str(obj_path),
        "grid": int(grid),
        "depth_carve": float(depth_carve),
        "layout": layout,
        "calib_ref": str(calib_ref) if calib_ref is not None else None,
        "skip_views": normalized_skip_views or None,
        "elapsed_sec": elapsed,
        "metrics": metrics,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "command": cmd,
    }


def _find_compiler(preferred: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
    """Return (kind, executable_path) for g++, clang++, or cmake."""
    extra_dirs: List[Path] = []
    if os.name == "nt":
        for d in (Path.home() / "compiler-bin", Path(r"C:\msys64\ucrt64\bin"), Path(r"C:\msys64\mingw64\bin")):
            if d.is_dir():
                extra_dirs.append(d)

    def _locate(exe_name: str) -> Optional[str]:
        found = shutil.which(exe_name)
        if found:
            return found
        for d in extra_dirs:
            for suffix in (".exe", ""):
                cand = d / f"{exe_name}{suffix}"
                if cand.is_file():
                    return str(cand)
        return None

    order = [preferred.lower()] if preferred else ["g++", "clang++", "cmake"]
    for kind in order:
        if kind in ("g++", "gcc"):
            exe = _locate("g++")
            if exe:
                return ("g++", exe)
        elif kind in ("clang++", "clang"):
            exe = _locate("clang++")
            if exe:
                return ("clang++", exe)
        elif kind == "cmake":
            exe = _locate("cmake")
            if exe:
                return ("cmake", exe)
    return (None, None)


def build_cpp(
    repo_root: Optional[Path] = None,
    compiler: Optional[str] = None,
) -> Dict[str, Any]:
    """Compile cpp/banana2mesh.cpp using g++, clang++, or CMake."""
    root = repo_root or find_repo_root()
    src = root / "cpp" / "banana2mesh.cpp"
    if not src.is_file():
        raise FileNotFoundError(f"C++ source not found at {src}")

    kind, exe = _find_compiler(compiler)
    if not kind or not exe:
        raise RuntimeError(
            "No supported C++20 compiler found (tried g++, clang++, cmake). "
            "Install GCC/Clang/CMake or pass `--compiler`."
        )

    t0 = time.perf_counter()
    out_name = "banana2mesh.exe" if os.name == "nt" else "banana2mesh"

    if kind in ("g++", "clang++"):
        out_bin = root / "cpp" / out_name
        base_cmd = [
            exe,
            "-O3",
            "-std=c++20",
            "-fopenmp",
            str(src),
            "-I",
            str(root / "cpp" / "third_party"),
            "-o",
            str(out_bin),
        ]
        proc = subprocess.run(base_cmd, capture_output=True, text=True)
        used_cmd = base_cmd
        if proc.returncode != 0 and "fopenmp" in (proc.stderr or "").lower():
            # Retry without OpenMP on toolchains without libomp (e.g. Apple Clang)
            fallback_cmd = [arg for arg in base_cmd if arg != "-fopenmp"]
            proc = subprocess.run(fallback_cmd, capture_output=True, text=True)
            used_cmd = fallback_cmd

        elapsed = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Compilation with {kind} failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}"
            )
        return {
            "ok": True,
            "compiler": kind,
            "compiler_path": exe,
            "binary": str(out_bin),
            "elapsed_sec": elapsed,
            "command": used_cmd,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    # CMake build path
    cmake_lists = root / "CMakeLists.txt"
    if not cmake_lists.is_file():
        raise FileNotFoundError(
            f"CMake selected, but {cmake_lists} does not exist. Use g++ or clang++ instead."
        )
    build_dir = root / "build"
    cfg_cmd = [exe, "-S", str(root), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
    cfg_proc = subprocess.run(cfg_cmd, capture_output=True, text=True)
    if cfg_proc.returncode != 0:
        raise RuntimeError(f"CMake configure failed:\n{cfg_proc.stderr or cfg_proc.stdout}")

    bld_cmd = [exe, "--build", str(build_dir), "--config", "Release"]
    bld_proc = subprocess.run(bld_cmd, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 3)
    if bld_proc.returncode != 0:
        raise RuntimeError(f"CMake build failed:\n{bld_proc.stderr or bld_proc.stdout}")

    binary = find_cpp_binary(repo_root=root)
    return {
        "ok": True,
        "compiler": "cmake",
        "compiler_path": exe,
        "binary": str(binary) if binary else str(build_dir / out_name),
        "elapsed_sec": elapsed,
        "command": bld_cmd,
        "stdout": bld_proc.stdout,
        "stderr": bld_proc.stderr,
    }
