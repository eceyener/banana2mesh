"""Banana2Mesh Studio — Local Web App Backend (ThreadingHTTPServer, zero extra deps)."""
from __future__ import annotations

import json
import mimetypes
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from banana2mesh.cli import run_generation, slugify_subject
from banana2mesh.presets import DEFAULT_PRESET, get_preset, list_presets
from banana2mesh.prompts import build_albedo_prompt, build_depth_prompt, build_normal_prompt
from banana2mesh.providers import DEFAULT_PROVIDER, list_providers
from banana2mesh.reconstruct import find_repo_root, reconstruct_mesh

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def scan_existing_assets(repo_root: Path) -> List[Dict[str, Any]]:
    """Scan output/ for generated 3D assets."""
    output_dir = repo_root / "output"
    items: List[Dict[str, Any]] = []
    if not output_dir.exists():
        return items

    for d in sorted(output_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if d.is_dir() and (d / "asset.glb").exists():
            meta_file = d / "meta.json"
            meta: Dict[str, Any] = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            mode = meta.get("mode", "prop")
            raw_parts = meta.get("parts", [])
            parts = list(raw_parts.keys()) if isinstance(raw_parts, dict) else (list(raw_parts) if isinstance(raw_parts, list) else [])
            has_albedo = (d / "albedo.png").exists()
            has_normal = (d / "normal.png").exists()
            has_depth = (d / "depth.png").exists()
            has_obj = (d / "asset.obj").exists()
            base_albedo = (d / "parts" / "base" / "albedo.png").exists()
            base_normal = (d / "parts" / "base" / "normal.png").exists()
            base_depth = (d / "parts" / "base" / "depth.png").exists()
            items.append(
                {
                    "id": d.name,
                    "subject": meta.get("subject", d.name),
                    "preset": meta.get("preset", "high"),
                    "provider": meta.get("provider", "gemini"),
                    "layout": meta.get("layout", "6view" if "6view" in d.name else "4view"),
                    "mode": mode,
                    "parts": parts,
                    "glb_url": f"/files/output/{d.name}/asset.glb",
                    "obj_url": f"/files/output/{d.name}/asset.obj" if has_obj else None,
                    "albedo_url": (
                        f"/files/output/{d.name}/albedo.png"
                        if has_albedo
                        else (f"/files/output/{d.name}/parts/base/albedo.png" if base_albedo else None)
                    ),
                    "normal_url": (
                        f"/files/output/{d.name}/normal.png"
                        if has_normal
                        else (f"/files/output/{d.name}/parts/base/normal.png" if base_normal else None)
                    ),
                    "depth_url": (
                        f"/files/output/{d.name}/depth.png"
                        if has_depth
                        else (f"/files/output/{d.name}/parts/base/depth.png" if base_depth else None)
                    ),
                    "can_recarve": has_albedo and mode != "character",
                }
            )

    if (output_dir / "teapot_nb3.glb").exists():
        items.append(
            {
                "id": "teapot_4view_init",
                "subject": "Teapot (Initial 4-View Benchmark)",
                "preset": "standard",
                "provider": "gemini",
                "layout": "4view",
                "mode": "prop",
                "parts": [],
                "glb_url": "/files/output/teapot_nb3.glb",
                "obj_url": "/files/output/teapot_nb3.obj",
                "albedo_url": "/files/experiments/api/teapot_4view_albedo_nb3.png",
                "normal_url": "/files/experiments/api/teapot_4view_normal_nb3.png",
                "depth_url": "/files/experiments/api/teapot_4view_depth_nb3.png",
                "can_recarve": False,
            }
        )
    return items


def make_handler(repo_root: Path) -> type[BaseHTTPRequestHandler]:
    web_dir = repo_root / "web"
    output_dir = repo_root / "output"
    resolved_root = repo_root.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: Any, code: int = 200) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self.send_error(404)
                return
            ext = path.suffix.lower()
            mime = {
                ".html": "text/html; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".svg": "image/svg+xml",
                ".glb": "model/gltf-binary",
                ".obj": "text/plain; charset=utf-8",
            }.get(ext) or (mimetypes.guess_type(str(path))[0] or "application/octet-stream")
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html", "/ui.html"):
                self._send_file(web_dir / "index.html")
                return

            if path == "/healthz":
                self._send_json({"ok": True})
                return

            if path == "/api/assets":
                self._send_json({"assets": scan_existing_assets(repo_root)})
                return

            if path == "/api/presets":
                self._send_json({"default": DEFAULT_PRESET, "presets": list_presets()})
                return

            if path == "/api/providers":
                self._send_json({"default": DEFAULT_PROVIDER, "providers": list_providers()})
                return

            if path == "/api/prompt-preview":
                qs = urllib.parse.parse_qs(parsed.query)
                subject = (qs.get("subject") or ["a stylized copper teapot"])[0]
                preset_q = (qs.get("preset") or [None])[0]
                if preset_q:
                    try:
                        layout = get_preset(preset_q).layout
                    except ValueError:
                        layout = "6view"
                else:
                    layout = (qs.get("layout") or ["6view"])[0]
                self._send_json(
                    {
                        "layout": layout,
                        "albedo_prompt": build_albedo_prompt(subject, layout),
                        "normal_prompt": build_normal_prompt(layout),
                        "depth_prompt": build_depth_prompt(layout),
                    }
                )
                return

            if path.startswith("/api/status/"):
                job_id = path.split("/api/status/", 1)[1]
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                if not job:
                    self._send_json({"error": "Job not found"}, 404)
                    return
                self._send_json(job)
                return

            if path.startswith("/files/"):
                rel = urllib.parse.unquote(path[len("/files/") :])
                target = (resolved_root / rel).resolve()
                try:
                    target.relative_to(resolved_root)
                except ValueError:
                    self.send_error(403)
                    return
                self._send_file(target)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON body."}, 400)
                return

            if parsed.path == "/api/generate":
                subject = str(body.get("subject", "")).strip()
                if not subject:
                    self._send_json({"error": "Prompt cannot be empty."}, 400)
                    return

                preset_name = str(body.get("preset", DEFAULT_PRESET))
                provider_name = str(body.get("provider", DEFAULT_PROVIDER))
                mode = str(body.get("mode", "prop")).strip().lower()
                if mode not in ("prop", "character"):
                    self._send_json({"error": f"Invalid mode '{mode}'. Expected 'prop' or 'character'."}, 400)
                    return

                raw_parts = body.get("parts")
                if raw_parts is None:
                    parts: List[str] = ["base", "hair", "outfit"] if mode == "character" else []
                elif isinstance(raw_parts, list):
                    parts = [str(p).strip().lower() for p in raw_parts if str(p).strip()]
                    if mode == "character" and not parts:
                        parts = ["base", "hair", "outfit"]
                else:
                    self._send_json({"error": "'parts' must be a list of part names."}, 400)
                    return

                model = body.get("model") or None
                layout = body.get("layout") or None
                image_size = body.get("image_size") or None
                grid_res = int(body["grid_res"]) if body.get("grid_res") is not None else None
                depth_carve = float(body["depth_carve"]) if body.get("depth_carve") is not None else None

                try:
                    preset = get_preset(preset_name)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
                    return

                job_id = slugify_subject(subject)
                out_dir = output_dir / job_id

                with JOBS_LOCK:
                    JOBS[job_id] = {
                        "id": job_id,
                        "status": "running",
                        "progress": 5,
                        "message": (
                            f"Starting {provider_name} ({preset.name}, 3-part character) pipeline..."
                            if mode == "character"
                            else f"Starting {provider_name} ({preset.name}) pipeline..."
                        ),
                        "subject": subject,
                        "preset": preset.name,
                        "provider": provider_name,
                        "layout": layout or preset.layout,
                        "mode": mode,
                        "parts": parts,
                    }

                def worker() -> None:
                    def on_prog(msg: str, pct: int) -> None:
                        with JOBS_LOCK:
                            JOBS[job_id]["message"] = msg
                            JOBS[job_id]["progress"] = pct

                    try:
                        if mode == "character":
                            from banana2mesh.character import run_character_generation

                            res = run_character_generation(
                                subject=subject,
                                out_dir=out_dir,
                                preset_name=preset.name,
                                provider_name=provider_name,
                                parts=parts,
                                model=model,
                                grid_res=grid_res,
                                depth_carve=depth_carve,
                                skip_views="top,bottom",
                                quiet=True,
                                progress_cb=on_prog,
                            )
                            ts = int(time.time())
                            resolved_parts = list(res.get("parts") or parts)
                            with JOBS_LOCK:
                                JOBS[job_id].update(
                                    {
                                        "status": "done",
                                        "progress": 100,
                                        "message": f"Completed 3-part character in {res['elapsed_sec']}s",
                                        "mode": "character",
                                        "parts": resolved_parts,
                                        "glb_url": f"/files/output/{job_id}/asset.glb?t={ts}",
                                        "obj_url": (
                                            f"/files/output/{job_id}/asset.obj"
                                            if res.get("obj")
                                            else None
                                        ),
                                        "albedo_url": f"/files/output/{job_id}/albedo.png" if res.get("albedo") else None,
                                        "normal_url": f"/files/output/{job_id}/normal.png" if res.get("normal") else None,
                                        "depth_url": f"/files/output/{job_id}/depth.png" if res.get("depth") else None,
                                        "metrics": res.get("merge"),
                                    }
                                )
                        else:
                            res = run_generation(
                                subject=subject,
                                out_dir=out_dir,
                                preset_name=preset.name,
                                provider_name=provider_name,
                                model=model,
                                layout=layout,
                                image_size=image_size,
                                grid_res=grid_res,
                                depth_carve=depth_carve,
                                quiet=True,
                                progress_cb=on_prog,
                            )
                            ts = int(time.time())
                            with JOBS_LOCK:
                                JOBS[job_id].update(
                                    {
                                        "status": "done",
                                        "progress": 100,
                                        "message": f"Completed in {res['elapsed_sec']}s",
                                        "mode": "prop",
                                        "parts": [],
                                        "glb_url": f"/files/output/{job_id}/asset.glb?t={ts}",
                                        "obj_url": f"/files/output/{job_id}/asset.obj",
                                        "albedo_url": f"/files/output/{job_id}/albedo.png",
                                        "normal_url": f"/files/output/{job_id}/normal.png" if res.get("normal") else None,
                                        "depth_url": f"/files/output/{job_id}/depth.png" if res.get("depth") else None,
                                        "cpp_log": res.get("cpp_log", ""),
                                        "metrics": res.get("metrics"),
                                    }
                                )
                    except Exception as exc:
                        with JOBS_LOCK:
                            JOBS[job_id].update(
                                {
                                    "status": "error",
                                    "message": str(exc),
                                }
                            )

                threading.Thread(target=worker, daemon=True).start()
                self._send_json({"job_id": job_id})
                return

            if parsed.path.startswith("/api/recarve/"):
                asset_id = parsed.path.split("/api/recarve/", 1)[1]
                d = (output_dir / asset_id).resolve()
                try:
                    d.relative_to(output_dir.resolve())
                except ValueError:
                    self._send_json({"error": "Invalid asset id."}, 400)
                    return

                albedo_path = d / "albedo.png"
                if not albedo_path.is_file():
                    self._send_json({"error": "Asset directory does not support instant re-carve."}, 400)
                    return

                normal_path = d / "normal.png" if (d / "normal.png").is_file() else None
                depth_path = d / "depth.png" if (d / "depth.png").is_file() else None
                grid_res = int(body.get("grid_res", 224))
                depth_carve = float(body.get("depth_carve", 0.35))
                layout = str(body.get("layout", "auto"))

                try:
                    recon = reconstruct_mesh(
                        albedo=albedo_path,
                        normal=normal_path,
                        depth=depth_path,
                        out_prefix=d / "asset",
                        grid=grid_res,
                        depth_carve=depth_carve,
                        layout=layout,
                        json_output=True,
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 500)
                    return

                self._send_json(
                    {
                        "status": "done",
                        "elapsed_sec": recon["elapsed_sec"],
                        "glb_url": f"/files/output/{asset_id}/asset.glb?t={int(time.time() * 1000)}",
                        "cpp_log": recon["stdout"],
                        "metrics": recon["metrics"],
                    }
                )
                return

            self.send_error(404)

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8765, repo_root: Path | None = None) -> None:
    """Run the Banana2Mesh Studio HTTP server (supports both standalone and Antigravity Sidecar mode)."""
    import os

    root = repo_root or find_repo_root()
    sidecar_port = os.environ.get("ANTIGRAVITY_SIDECAR_WEB_PORT")
    effective_port = int(sidecar_port) if (sidecar_port and sidecar_port.isdigit()) else port
    server = ThreadingHTTPServer((host, effective_port), make_handler(root))
    actual_port = server.server_address[1]

    data_dir = os.environ.get("ANTIGRAVITY_EXECUTABLE_DATA_DIR")
    if data_dir:
        try:
            d = Path(data_dir)
            d.mkdir(parents=True, exist_ok=True)
            (d / "server_info.json").write_text(
                json.dumps(
                    {
                        "host": host,
                        "port": actual_port,
                        "token": os.environ.get("ANTIGRAVITY_SIDECAR_UI_TOKEN") or None,
                        "pid": os.getpid(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    mode = "sidecar" if sidecar_port or data_dir else "standalone"
    print(f"Banana2Mesh Studio running at http://{host}:{actual_port}/ui.html (mode={mode})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    serve()
