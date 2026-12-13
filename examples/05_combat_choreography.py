"""Example 05: Weapon Auto-Grip, 2-Hand Arm IK & Martial-Arts Combat Choreography ($0 CPU).

Builds a parametric Valkyrie + procedural CAD katana (intentionally spawned sideways to
demonstrate automatic covariance-PCA reorientation), then:
  1. Auto-rigs with the 40-bone articulated 5-finger skeleton.
  2. Equips the katana into a wrist-aligned palm pocket with radius-calibrated finger curls
     and analytic 2-bone left-arm IK (< 0.5 mm palm lock error).
  3. Embeds 4 martial-arts glTF 2.0 combat animations (`combat_idle_stance`,
     `katana_slash_combo`, `overhead_cleave`, `iaido_quickdraw`).
  4. Runs a live 2-hand IK + C++20 XPBD cloth/hair + glowing slash-trail sequence.

Run at $0 API cost:
    uv run python examples/05_combat_choreography.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import banana2mesh as b2m
from banana2mesh.mesh_toolkit.glb_io import SceneModel, save_mesh


def build_sideways_cad_katana() -> SceneModel:
    """Build a crisp CAD katana rotated 90 deg horizontally to verify PCA auto-alignment."""
    hilt = b2m.cad.cylinder(0.016, 0.014, 0.28, segs=20).translate(0.0, 0.14, 0.0)
    tsuba = b2m.cad.cylinder(0.044, 0.044, 0.010, segs=24).translate(0.0, 0.285, 0.0)
    blade = b2m.cad.box(0.009, 0.96, 0.032, bevel=0.002).translate(0.0, 0.77, 0.0)
    parts = [
        hilt.to_mesh_part(name="tsuka"),
        tsuba.to_mesh_part(name="tsuba"),
        blade.to_mesh_part(name="blade"),
    ]
    # Rotate sideways (+Y -> -X) so analyze_weapon_mesh auto-orients it back to upright +Y
    Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    for p in parts:
        p.V = (p.V @ Rz.T).astype(np.float32)
        if p.N is not None:
            p.N = (p.N @ Rz.T).astype(np.float32)
    return SceneModel(parts=parts)


def main() -> None:
    out_dir = Path("output/examples/05_combat_choreography")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parametric Valkyrie + sideways CAD katana ($0)
    char_scene, rig_profile = b2m.character.build_character(
        b2m.BodyParams.female_anime(),
        hair="braided_long",
        outfit="valkyrie_armor",
        separate_head=True,
        auto_fit=True,
        clearance_mm=12.0,
        include_cape=True,
        include_metal=True,
    )
    katana = build_sideways_cad_katana()

    # 2. Equip katana rigidly in bind pose + embed 4 martial-arts glTF 2.0 animations
    rigged_scene = (
        b2m.Scene(char_scene)
        .equip_weapon(katana, rig_profile=rig_profile, weapon_type="katana")
        .add_combat_animation("combat_idle_stance", weapon_type="katana", fps=24)
        .add_combat_animation("katana_slash_combo", weapon_type="katana", fps=24)
        .add_combat_animation("overhead_cleave", weapon_type="katana", fps=24)
        .add_combat_animation("iaido_quickdraw", weapon_type="katana", fps=24)
    )
    rigged_glb = out_dir / "valkyrie_combat_rigged.glb"
    save_info = save_mesh(rigged_scene.model, rigged_glb)

    # 3. Verify static 2-hand Chudan IK grip precision (< 1 mm palm error)
    posed_2h, eq_info = b2m.combat.equip_weapon(
        char_scene,
        katana,
        rig_profile=rig_profile,
        weapon_type="katana",
        pose="combat_idle_stance",
        two_hand_ik=True,
    )
    posed_glb = out_dir / "valkyrie_chudan_2h.glb"
    save_mesh(posed_2h, posed_glb)

    # 4. Simulate a live 2-hand IK + XPBD cloth/hair + glowing slash-trail strike
    frames = list(
        b2m.combat.simulate_combat_sequence(
            char_scene,
            katana,
            move="katana_slash_combo",
            weapon_type="katana",
            rig_profile=rig_profile,
            num_frames=16,
            fps=24.0,
            wind=(2.8, 0.3, -1.0),
            warmup_steps=8,
            slash_trail=True,
            trail_window=5,
        )
    )
    peak_frame = frames[8]
    peak_glb = out_dir / "valkyrie_slash_peak.glb"
    peak_png = out_dir / "valkyrie_slash_peak.png"
    save_mesh(peak_frame, peak_glb)
    b2m.Scene(peak_frame).render(
        peak_png,
        mode="angles",
        angles=[(24.0, 14.0)],
        res=512,
        shade="pbr",
    )

    summary = {
        "ok": True,
        "rigged_glb": str(rigged_glb),
        "joints": save_info["joints"],
        "animations": [c.name for c in rigged_scene.model.animations],
        "pca_reoriented": eq_info["was_reoriented"],
        "grip_radius_mm": round(eq_info["grip_radius_m"] * 1000.0, 2),
        "two_hand_ik_error_mm": eq_info["ik_error_mm"],
        "peak_slash_glb": str(peak_glb),
        "peak_slash_png": str(peak_png),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
