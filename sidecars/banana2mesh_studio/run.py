"""Antigravity Sidecar launcher for Banana2Mesh Studio (zero MCP server required)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VENV_SITE = REPO_ROOT / ".venv" / "Lib" / "site-packages"
if VENV_SITE.exists():
    sys.path.insert(0, str(VENV_SITE))
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from banana2mesh.web_server import serve  # noqa: E402

if __name__ == "__main__":
    port = int(os.environ.get("ANTIGRAVITY_SIDECAR_WEB_PORT", "0") or "0")
    serve(host="127.0.0.1", port=port, repo_root=REPO_ROOT)
