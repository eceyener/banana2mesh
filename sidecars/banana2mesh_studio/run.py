"""Antigravity Sidecar launcher for Banana2Mesh Studio (zero MCP server required)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _venv_python() -> Path | None:
    candidates = [
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        REPO_ROOT / ".venv" / "bin" / "python",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def main() -> int:
    # Ensure we run under the project's own .venv interpreter (matching Python ABI & deps)
    if os.environ.get("BANANA2MESH_REEXEC") != "1":
        vpy = _venv_python()
        if vpy and Path(sys.executable).resolve() != vpy.resolve():
            env = os.environ.copy()
            env["BANANA2MESH_REEXEC"] = "1"
            return subprocess.call([str(vpy), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)

    src_dir = REPO_ROOT / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from banana2mesh.web_server import serve

    port = int(os.environ.get("ANTIGRAVITY_SIDECAR_WEB_PORT", "0") or "0")
    serve(host="127.0.0.1", port=port, repo_root=REPO_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
