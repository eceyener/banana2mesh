"""Agent-first CLI and unified generation orchestrator for Banana2Mesh."""
from __future__ import annotations

import argparse
import getpass
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from banana2mesh import __version__
from banana2mesh.auth import auth_status, delete_api_key, set_api_key
from banana2mesh.character import run_character_generation
from banana2mesh.cli_studio import register_studio_subparsers
from banana2mesh.mesh_toolkit.cli_mesh import register_mesh_subparser
from banana2mesh.presets import DEFAULT_PRESET, PRESETS, get_preset, list_presets
from banana2mesh.prompts import aspect_for_layout, build_prompt_bundle
from banana2mesh.providers import DEFAULT_PROVIDER, PROVIDER_REGISTRY, get_provider
from banana2mesh.reconstruct import build_cpp, find_repo_root, reconstruct_mesh


def slugify_subject(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (s[:36] or "asset") + "_" + str(int(time.time()))[-5:]


def run_generation(
    subject: str,
    out_dir: Path | str,
    preset_name: str = DEFAULT_PRESET,
    provider_name: str = DEFAULT_PROVIDER,
    model: Optional[str] = None,
    layout: Optional[str] = None,
    image_size: Optional[str] = None,
    grid_res: Optional[int] = None,
    depth_carve: Optional[float] = None,
    albedo_file: Optional[Path | str] = None,
    normal_file: Optional[Path | str] = None,
    depth_file: Optional[Path | str] = None,
    dry_run: bool = False,
    quiet: bool = False,
    progress_cb: Optional[Callable[[str, int], None]] = None,
) -> Dict[str, Any]:
    """Run (or dry-run) the full Banana2Mesh Text -> Multi-View -> C++20 3D pipeline."""
    preset = get_preset(preset_name)
    resolved_layout = layout or preset.layout
    resolved_size = image_size or preset.image_size
    resolved_grid = int(grid_res) if grid_res is not None else preset.grid_res
    resolved_carve = float(depth_carve) if depth_carve is not None else preset.depth_carve
    resolved_aspect = aspect_for_layout(resolved_layout)
    gen_normal = preset.generate_normal
    gen_depth = preset.generate_depth

    prompts = build_prompt_bundle(
        subject=subject,
        layout=resolved_layout,
        include_normal=gen_normal,
        include_depth=gen_depth,
    )

    out_path = Path(out_dir)
    provider_cls = PROVIDER_REGISTRY.get(provider_name.strip().lower())
    if provider_cls is None:
        valid = ", ".join(PROVIDER_REGISTRY.keys())
        raise ValueError(f"Unknown provider '{provider_name}'. Available: {valid}")
    resolved_model = model or provider_cls.default_model

    plan: Dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "subject": subject,
        "preset": preset.name,
        "provider": provider_name.strip().lower(),
        "model": resolved_model,
        "layout": resolved_layout,
        "aspect_ratio": resolved_aspect,
        "image_size": resolved_size,
        "api_calls": 0 if provider_name.strip().lower() == "local" else preset.api_calls,
        "est_cost_usd": 0.0 if provider_name.strip().lower() == "local" else preset.est_cost_usd,
        "est_cost_label": "$0.000 / asset" if provider_name.strip().lower() == "local" else preset.est_cost_label,
        "generate_normal": gen_normal,
        "generate_depth": gen_depth,
        "grid_res": resolved_grid,
        "depth_carve": resolved_carve,
        "out_dir": str(out_path),
        "prompts": prompts,
    }

    if dry_run:
        return plan

    t0 = time.perf_counter()
    out_path.mkdir(parents=True, exist_ok=True)

    def notify(msg: str, pct: int) -> None:
        if progress_cb:
            progress_cb(msg, pct)
        if not quiet:
            print(f"[{pct:3d}%] {msg}", file=sys.stderr, flush=True)

    provider_kwargs: Dict[str, Any] = {}
    if provider_name.strip().lower() == "local":
        provider_kwargs = {
            "albedo_path": albedo_file,
            "normal_path": normal_file,
            "depth_path": depth_file,
        }
    elif model:
        provider_kwargs["model"] = model

    provider = get_provider(provider_name, **provider_kwargs)

    # Step 1: Albedo RGBA turnaround
    notify(
        f"Generating {resolved_layout} RGBA Albedo ({resolved_size}) via {provider.name} ({resolved_model})...",
        10,
    )
    albedo_bytes = provider.generate_albedo(
        prompt=prompts["albedo_prompt"] or "",
        aspect=resolved_aspect,
        image_size=resolved_size,
        transparent=True,
        thinking_level=preset.thinking_level,
    )
    albedo_path = out_path / "albedo.png"
    albedo_path.write_bytes(albedo_bytes)

    normal_path: Optional[Path] = None
    depth_path: Optional[Path] = None

    # Step 2: Conditioned Normal & Depth passes (if enabled by preset)
    if gen_normal or gen_depth:
        notify(f"Generating pixel-aligned {resolved_layout} Normal & Depth passes in parallel...", 45)
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_nrm = (
                pool.submit(
                    provider.generate_conditioned,
                    albedo_bytes,
                    prompts["normal_prompt"] or "",
                    resolved_aspect,
                    resolved_size,
                    preset.thinking_level,
                )
                if gen_normal
                else None
            )
            f_dep = (
                pool.submit(
                    provider.generate_conditioned,
                    albedo_bytes,
                    prompts["depth_prompt"] or "",
                    resolved_aspect,
                    resolved_size,
                    preset.thinking_level,
                )
                if gen_depth
                else None
            )
            if f_nrm is not None:
                normal_path = out_path / "normal.png"
                normal_path.write_bytes(f_nrm.result())
            if f_dep is not None:
                depth_path = out_path / "depth.png"
                depth_path.write_bytes(f_dep.result())

    # Step 3: Deterministic C++20 Surface Nets reconstruction
    notify(f"Reconstructing 3D mesh in C++20 ({resolved_grid}^3 Surface Nets)...", 80)
    mesh_prefix = out_path / "asset"
    recon = reconstruct_mesh(
        albedo=albedo_path,
        normal=normal_path,
        depth=depth_path,
        out_prefix=mesh_prefix,
        grid=resolved_grid,
        depth_carve=resolved_carve,
        layout=resolved_layout,
        json_output=True,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    notify(f"Done in {elapsed}s!", 100)

    meta = {
        "subject": subject,
        "preset": preset.name,
        "provider": provider.name,
        "model": resolved_model,
        "layout": resolved_layout,
        "image_size": resolved_size,
        "grid_res": resolved_grid,
        "depth_carve": resolved_carve,
        "est_cost_usd": plan["est_cost_usd"],
        "elapsed_sec": elapsed,
    }
    (out_path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "dry_run": False,
        "subject": subject,
        "preset": preset.name,
        "provider": provider.name,
        "model": resolved_model,
        "layout": resolved_layout,
        "image_size": resolved_size,
        "grid_res": resolved_grid,
        "depth_carve": resolved_carve,
        "est_cost_usd": plan["est_cost_usd"],
        "out_dir": str(out_path),
        "albedo": str(albedo_path),
        "normal": str(normal_path) if normal_path else None,
        "depth": str(depth_path) if depth_path else None,
        "glb": recon["glb"],
        "obj": recon["obj"],
        "metrics": recon["metrics"],
        "cpp_log": recon["stdout"],
        "elapsed_sec": elapsed,
    }


def _emit_json(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _cmd_gen(args: argparse.Namespace) -> int:
    out_dir = Path(args.out) if args.out else (find_repo_root() / "output" / slugify_subject(args.prompt))
    if getattr(args, "guide_mesh", None):
        from banana2mesh.hybrid import run_hybrid_guided_generation

        res = run_hybrid_guided_generation(
            guide_mesh_path=Path(args.guide_mesh),
            prompt=args.prompt,
            out_dir=out_dir,
            mode=args.hybrid_mode,
            preset_name=args.preset,
            provider_name=args.provider,
            model=args.model,
            layout=args.layout,
            image_size=args.size,
            tex_size=int(args.tex_size),
            grid_res=args.grid,
            depth_carve=args.depth_carve,
            dry_run=args.dry_run,
            quiet=args.json,
        )
        if args.json:
            _emit_json(res)
            return 0
        if args.dry_run:
            cost_lbl = res.get("est_cost_label") or f"${float(res.get('est_cost_usd', 0.0)):.3f} / asset"
            print(f"Dry-run hybrid guided plan ({res['mode']}) for: {res['subject']}")
            print(f"  Guide Mesh: {res['guide_mesh']}")
            print(f"  Preset:     {res['preset']} ({cost_lbl}, {res['api_calls']} API call(s))")
            print(f"  Output Dir: {res['out_dir']}")
            return 0
        print(f"Generated hybrid guided 3D asset ({res['mode']}) in {res['elapsed_sec']}s:")
        print(f"  GLB:    {res['glb']}")
        print(f"  OBJ:    {res['obj']}")
        return 0

    res = run_generation(
        subject=args.prompt,
        out_dir=out_dir,
        preset_name=args.preset,
        provider_name=args.provider,
        model=args.model,
        layout=args.layout,
        image_size=args.size,
        grid_res=args.grid,
        depth_carve=args.depth_carve,
        albedo_file=args.albedo,
        normal_file=args.normal,
        depth_file=args.depth,
        dry_run=args.dry_run,
        quiet=args.json,
    )
    if args.json:
        _emit_json(res)
        return 0

    if args.dry_run:
        print(f"Dry-run plan for: {res['subject']}")
        print(f"  Preset:     {res['preset']} ({res['est_cost_label']}, {res['api_calls']} API call(s))")
        print(f"  Provider:   {res['provider']} (model: {res['model']})")
        print(f"  Images:     {res['layout']} @ {res['image_size']} ({res['aspect_ratio']})")
        print(f"  Passes:     albedo=yes, normal={'yes' if res['generate_normal'] else 'no'}, depth={'yes' if res['generate_depth'] else 'no'}")
        print(f"  C++ Grid:   {res['grid_res']}^3, depth_carve={res['depth_carve']}")
        print(f"  Output Dir: {res['out_dir']}")
        return 0

    print(f"Generated 3D asset in {res['elapsed_sec']}s:")
    print(f"  GLB:    {res['glb']}")
    print(f"  OBJ:    {res['obj']}")
    print(f"  Albedo: {res['albedo']}")
    if res.get("normal"):
        print(f"  Normal: {res['normal']}")
    if res.get("depth"):
        print(f"  Depth:  {res['depth']}")
    return 0


def _cmd_gen_character(args: argparse.Namespace) -> int:
    out_dir = Path(args.out) if args.out else (find_repo_root() / "output" / slugify_subject(args.prompt))
    parts = tuple(p.strip().lower() for p in args.parts.split(",") if p.strip())
    res = run_character_generation(
        subject=args.prompt,
        out_dir=out_dir,
        preset_name=args.preset,
        provider_name=args.provider,
        parts=parts,
        model=args.model,
        grid_res=args.grid,
        depth_carve=args.depth_carve,
        skip_views=args.skip_views,
        dry_run=args.dry_run,
        quiet=args.json,
    )
    if args.json:
        _emit_json(res)
        return 0

    if args.dry_run:
        print(f"Dry-run modular character plan for: {res['subject']}")
        print(f"  Parts:      {', '.join(res['parts'])}")
        print(f"  Preset:     {res['preset']} ({res['est_cost_label']}, {res['api_calls']} API call(s))")
        print(f"  Provider:   {res['provider']} (model: {res['model']})")
        print(f"  Images:     {res['layout']} @ {res['image_size']} ({res['aspect_ratio']})")
        print(f"  Passes:     albedo=yes, normal={'yes' if res['generate_normal'] else 'no'}, depth={'yes' if res['generate_depth'] else 'no'}")
        print(f"  C++ Grid:   {res['grid_res']}^3, depth_carve={res['depth_carve']}, skip_views={res['skip_views'] or 'none'}")
        print(f"  Output Dir: {res['out_dir']}")
        return 0

    merge_info = res.get("merge") or {}
    print(f"Generated modular 3D character in {res['elapsed_sec']}s:")
    print(f"  GLB:    {res['glb']} (nodes: {', '.join(merge_info.get('nodes', res['parts']))})")
    if res.get("obj"):
        print(f"  OBJ:    {res['obj']}")
    if merge_info:
        print(
            f"  Mesh:   {merge_info.get('total_vertices', 0):,} vertices, "
            f"{merge_info.get('total_triangles', 0):,} triangles"
        )
    print(f"  Albedo: {res['albedo']}")
    for name, detail in (res.get("part_details") or {}).items():
        print(f"  Part [{name}]: {detail['glb']}")
    return 0


def _cmd_reconstruct(args: argparse.Namespace) -> int:
    res = reconstruct_mesh(
        albedo=args.albedo,
        normal=args.normal,
        depth=args.depth,
        out_prefix=args.out,
        grid=args.grid,
        depth_carve=args.depth_carve,
        layout=args.layout,
        calib_ref=args.calib_ref,
        skip_views=args.skip_views,
        tex_size=args.tex_size,
        json_output=True,
    )
    if args.json:
        _emit_json(res)
        return 0
    print(f"Reconstructed mesh in {res['elapsed_sec']}s:")
    print(f"  GLB: {res['glb']}")
    print(f"  OBJ: {res['obj']}")
    if res.get("stdout"):
        print(res["stdout"].strip())
    return 0


def _cmd_presets(args: argparse.Namespace) -> int:
    presets = list_presets()
    if args.json:
        _emit_json({"ok": True, "default": DEFAULT_PRESET, "presets": presets})
        return 0
    print(f"{'PRESET':<11} {'CALLS':<6} {'SIZE':<5} {'THINK':<7} {'LAYOUT':<7} {'GRID':<5} {'CARVE':<6} {'EST. COST':<16} DESCRIPTION")
    print("-" * 112)
    for p in presets:
        marker = "*" if p["name"] == DEFAULT_PRESET else " "
        print(
            f"{p['name'] + marker:<11} {p['api_calls']:<6} {p['image_size']:<5} {p['thinking_level']:<7} "
            f"{p['layout']:<7} {p['grid_res']:<5} {p['depth_carve']:<6.2f} "
            f"{p['est_cost_label']:<16} {p['description']}"
        )
    print("\n* default preset")
    return 0


def _cmd_auth(args: argparse.Namespace) -> int:
    action = args.auth_action
    if action == "set":
        key = args.key
        if not key:
            key = getpass.getpass(f"Enter API key for '{args.provider}': ")
        masked = set_api_key(args.provider, key)
        payload = {"ok": True, "action": "set", "provider": args.provider, "masked_key": masked}
        if args.json:
            _emit_json(payload)
        else:
            print(f"Saved API key for '{args.provider}' in OS keyring ({masked}).")
        return 0

    if action == "delete":
        removed = delete_api_key(args.provider)
        payload = {"ok": True, "action": "delete", "provider": args.provider, "deleted": removed}
        if args.json:
            _emit_json(payload)
        else:
            if removed:
                print(f"Deleted API key for '{args.provider}' from OS keyring.")
            else:
                print(f"No keyring entry found for '{args.provider}'.")
        return 0

    if action == "status":
        status = auth_status()
        payload = {"ok": True, "providers": status}
        if args.json:
            _emit_json(payload)
        else:
            for prov, info in status.items():
                state = f"configured ({info['source']}: {info['masked_key']})" if info["configured"] else "not configured"
                print(f"  {prov:<12} {state}  [env: {info['env_var']}]")
        return 0

    raise ValueError(f"Unknown auth action: {action}")


def _cmd_serve(args: argparse.Namespace) -> int:
    from banana2mesh.web_server import serve

    serve(host=args.host, port=args.port)
    return 0


def _cmd_build_cpp(args: argparse.Namespace) -> int:
    res = build_cpp(compiler=args.compiler)
    if args.json:
        _emit_json(res)
        return 0
    print(f"Built C++20 targets in {res['elapsed_sec']}s using {res['compiler']}:")
    print(f"  Binary:   {res['binary']}")
    if res.get("core_library"):
        print(f"  Core Lib: {res['core_library']} ({res.get('core_sources', '?')} sources, {res.get('core_elapsed_sec', '?')}s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="banana2mesh",
        description="Banana2Mesh: Text-to-3D multi-view generation + deterministic C++20 mesh reconstruction.",
    )
    parser.add_argument("--version", action="version", version=f"banana2mesh {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # gen
    p_gen = sub.add_parser("gen", help="Generate a 3D mesh (.glb/.obj) from a text prompt.")
    p_gen.add_argument("prompt", help="Short 3D asset description.")
    p_gen.add_argument("--preset", default=DEFAULT_PRESET, help="Quality/budget preset (draft, standard, ultra-4k, ultra-8k).")
    p_gen.add_argument("--provider", choices=list(PROVIDER_REGISTRY.keys()), default=DEFAULT_PROVIDER, help="Image provider.")
    p_gen.add_argument("--model", default=None, help="Override provider model name.")
    p_gen.add_argument("--out", default=None, help="Output directory (default: ./output/<slug>).")
    p_gen.add_argument("--layout", choices=["4view", "6view"], default=None, help="Override preset layout.")
    p_gen.add_argument("--size", choices=["1K", "2K", "4K", "8K"], default=None, help="Override preset image size.")
    p_gen.add_argument("--grid", type=int, default=None, help="Override C++ voxel grid resolution.")
    p_gen.add_argument("--depth-carve", type=float, default=None, help="Override C++ depth carving strength.")
    p_gen.add_argument("--albedo", default=None, help="Local albedo PNG (for --provider local).")
    p_gen.add_argument("--normal", default=None, help="Local normal PNG (for --provider local).")
    p_gen.add_argument("--depth", default=None, help="Local depth PNG (for --provider local).")
    p_gen.add_argument("--guide-mesh", default=None, help="Optional CAD/mannequin .glb/.obj to condition Nano Banana 3 pixel-locked.")
    p_gen.add_argument("--hybrid-mode", choices=["project", "fuse"], default="project", help="Hybrid guide mode: 'project' (direct UV bake) or 'fuse' (Surface Nets carve).")
    p_gen.add_argument("--tex-size", type=int, default=2048, help="Projected UV atlas size for --guide-mesh project mode (default: 2048).")
    p_gen.add_argument("--dry-run", action="store_true", help="Print resolved plan & cost estimate without making API calls.")
    p_gen.add_argument("--json", action="store_true", help="Emit strictly valid single-object JSON to stdout.")
    p_gen.set_defaults(func=_cmd_gen)

    # gen-character
    char_providers = [p for p in PROVIDER_REGISTRY.keys() if p != "local"]
    p_genc = sub.add_parser(
        "gen-character",
        help="Generate a modular multi-part 3D character (base + hair + outfit) as a multi-node GLB/OBJ.",
    )
    p_genc.add_argument("prompt", help="3D character description (e.g. 'anime adventurer girl').")
    p_genc.add_argument(
        "--preset",
        default=DEFAULT_PRESET,
        help="Quality/budget preset (draft, standard, ultra-4k, ultra-8k).",
    )
    p_genc.add_argument(
        "--provider",
        choices=char_providers,
        default=DEFAULT_PROVIDER,
        help="Image provider.",
    )
    p_genc.add_argument("--model", default=None, help="Override provider model name.")
    p_genc.add_argument(
        "--parts",
        default="base,hair,outfit",
        help="Comma-separated character parts to generate (default: base,hair,outfit).",
    )
    p_genc.add_argument(
        "--skip-views",
        default="top,bottom",
        help="Comma-separated view names to skip in C++ reconstruction (default: top,bottom; use 'none' to disable).",
    )
    p_genc.add_argument("--grid", type=int, default=None, help="Override C++ voxel grid resolution.")
    p_genc.add_argument("--depth-carve", type=float, default=None, help="Override C++ depth carving strength.")
    p_genc.add_argument("--out", default=None, help="Output directory (default: ./output/<slug>).")
    p_genc.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved modular character plan & cost estimate without making API calls.",
    )
    p_genc.add_argument("--json", action="store_true", help="Emit strictly valid single-object JSON to stdout.")
    p_genc.set_defaults(func=_cmd_gen_character)

    # reconstruct
    p_rec = sub.add_parser("reconstruct", help="Run the C++20 reconstructor directly on local multi-view PNGs ($0).")
    p_rec.add_argument("--albedo", required=True, help="Path to orthographic Albedo RGBA PNG.")
    p_rec.add_argument("--normal", default=None, help="Optional path to Normal map PNG.")
    p_rec.add_argument("--depth", default=None, help="Optional path to Depth map PNG.")
    p_rec.add_argument("--calib-ref", default=None, help="Optional calibration reference Albedo PNG for shared world bounds.")
    p_rec.add_argument("--skip-views", default=None, help="Optional comma-separated views to skip (e.g. bottom).")
    p_rec.add_argument("--out", required=True, help="Output mesh path prefix (writes <out>.glb and <out>.obj).")
    p_rec.add_argument("--grid", type=int, default=224, help="Voxel grid resolution (default: 224).")
    p_rec.add_argument("--depth-carve", type=float, default=0.35, help="Depth carving strength (default: 0.35).")
    p_rec.add_argument("--layout", choices=["auto", "4view", "6view"], default="auto", help="Grid layout.")
    p_rec.add_argument("--tex-size", type=int, default=None, help="Baked UV albedo+normal atlas size (0 = vertex colors; default: auto 2048/3072).")
    p_rec.add_argument("--json", action="store_true", help="Emit strictly valid single-object JSON to stdout.")
    p_rec.set_defaults(func=_cmd_reconstruct)

    # mesh (agent-first 3D post-processing & visual diagnostics toolkit)
    register_mesh_subparser(sub)

    # cad, char, hybrid (v1.0 hybrid 3D studio kernels)
    register_studio_subparsers(sub)

    # presets
    p_pre = sub.add_parser("presets", help="List available budget/quality presets.")
    p_pre.add_argument("--json", action="store_true", help="Emit strictly valid single-object JSON to stdout.")
    p_pre.set_defaults(func=_cmd_presets)

    # auth
    p_auth = sub.add_parser("auth", help="Manage API keys in the cross-platform OS keyring.")
    auth_sub = p_auth.add_subparsers(dest="auth_action", required=True)

    p_auth_set = auth_sub.add_parser("set", help="Store an API key in the OS keyring.")
    p_auth_set.add_argument("provider", help="Provider name (e.g. gemini, openrouter).")
    p_auth_set.add_argument("--key", default=None, help="API key value (prompted securely if omitted).")
    p_auth_set.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_auth_set.set_defaults(func=_cmd_auth)

    p_auth_status = auth_sub.add_parser("status", help="Show masked credential status.")
    p_auth_status.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_auth_status.set_defaults(func=_cmd_auth)

    p_auth_del = auth_sub.add_parser("delete", help="Remove an API key from the OS keyring.")
    p_auth_del.add_argument("provider", help="Provider name (e.g. gemini, openrouter).")
    p_auth_del.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_auth_del.set_defaults(func=_cmd_auth)

    # serve
    p_srv = sub.add_parser("serve", help="Start the local Banana2Mesh Studio web UI server.")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_srv.set_defaults(func=_cmd_serve)

    # build-cpp
    p_bld = sub.add_parser("build-cpp", help="Compile the C++20 banana2mesh reconstructor binary.")
    p_bld.add_argument("--compiler", choices=["g++", "clang++", "cmake"], default=None, help="Preferred compiler/tool.")
    p_bld.add_argument("--json", action="store_true", help="Emit strictly valid single-object JSON to stdout.")
    p_bld.set_defaults(func=_cmd_build_cpp)

    return parser


_NEG_VALUE_FLAGS = frozenset({
    "--box", "--sphere", "--y-range", "--plane", "--delta", "--line",
    "--point", "--ray", "--translate", "--rotate", "--scale", "--angles",
    "--focus-point", "--slice-x", "--slice-y", "--slice-z", "--plane-offset",
    "--amount", "--mu",
})


def _normalize_negative_flag_args(argv: List[str]) -> List[str]:
    """Rewrite `--flag -0.5,0.5` as `--flag=-0.5,0.5` so argparse never misparses negative coordinates as flags."""
    out: List[str] = []
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok in _NEG_VALUE_FLAGS and i + 1 < n:
            nxt = argv[i + 1]
            if nxt.startswith("-") and len(nxt) >= 2 and (nxt[1].isdigit() or nxt[1] == "."):
                out.append(f"{tok}={nxt}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalize_negative_flag_args(raw_argv))
    want_json = bool(getattr(args, "json", False))
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        if want_json:
            _emit_json({"ok": False, "error": "Interrupted by user."})
        else:
            print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        if want_json:
            _emit_json({"ok": False, "error": str(exc)})
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
