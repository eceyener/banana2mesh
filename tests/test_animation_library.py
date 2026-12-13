"""Comprehensive $0 unit, C++20 ABI, SDK & CLI tests for Banana2Mesh v1.4 C++20 Animation Library (`b2m.animation`).

Run at $0 API cost:
    python -m unittest tests/test_animation_library.py -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict

import numpy as np

import banana2mesh as b2m
from banana2mesh.mesh_toolkit.glb_io import SceneModel, load_mesh, save_mesh


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "banana2mesh.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _build_rigged_valkyrie() -> tuple[SceneModel, Dict[str, Any]]:
    scene, rp = b2m.character.build_character(
        b2m.BodyParams.female_anime(),
        hair="braided_long",
        outfit="valkyrie_armor",
        separate_head=True,
        auto_fit=True,
        clearance_mm=12.0,
        include_cape=True,
        include_metal=True,
    )
    b2m.rig.auto_rig_scene(scene, rig_profile=rp)
    return scene, rp


def _build_cad_katana() -> SceneModel:
    hilt = b2m.cad.cylinder(0.016, 0.014, 0.28, segs=18).translate(0.0, 0.14, 0.0)
    tsuba = b2m.cad.cylinder(0.044, 0.044, 0.010, segs=22).translate(0.0, 0.285, 0.0)
    blade = b2m.cad.box(0.009, 0.96, 0.032, bevel=0.002).translate(0.0, 0.77, 0.0)
    return SceneModel(
        parts=[
            hilt.to_mesh_part(name="tsuka"),
            tsuba.to_mesh_part(name="tsuba"),
            blade.to_mesh_part(name="blade"),
        ]
    )


class TestCpp20AnimationKernelAndFluentBuilder(unittest.TestCase):
    """Verify C++20 batch FK, SQUAD/PCHIP keyframe builder, IK, Look-At, spring, grounding & metrics."""

    def test_cpp_batch_fk_matches_python_and_is_fast(self) -> None:
        scene, _ = _build_rigged_valkyrie()
        assert scene.skeleton is not None
        skel = scene.skeleton

        clip = b2m.animation.from_combat_move(skel, "katana_slash_combo", fps=24)
        times, rots, root_t = b2m.animation.clip_to_dense(skel, clip, fps=24)

        t0 = time.perf_counter()
        w_cpp, s_cpp = b2m.animation.eval_fk_batch(skel, rots, root_t, compute_skin_mats=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(w_cpp.shape, (len(times), 50, 4, 4))
        self.assertEqual(s_cpp.shape, (len(times), 50, 4, 4))
        self.assertLess(elapsed_ms, 50.0, f"C++20 batch FK unexpectedly slow: {elapsed_ms:.2f} ms")

        # Compare against rig.py reference on frame 0 and mid frame
        for fi in (0, len(times) // 2):
            q_ov = {j.name: tuple(float(v) for v in rots[fi, idx]) for idx, j in enumerate(skel.joints)}
            # compute_world_bone_matrices expects delta quats; pass via _sample_animation_clip helper
            q_delta, t_ov = b2m.physics._sample_animation_clip(skel, clip, float(times[fi]))
            w_py, s_py = b2m.rig.compute_world_bone_matrices(
                skel, pose=None, quat_overrides=q_delta, translation_overrides=t_ov
            )
            max_w_err = float(np.max(np.abs(w_cpp[fi] - w_py)))
            max_s_err = float(np.max(np.abs(s_cpp[fi] - s_py)))
            self.assertLess(max_w_err, 5e-4, f"FK world mismatch frame {fi}: {max_w_err}")
            self.assertLess(max_s_err, 5e-4, f"FK skin mismatch frame {fi}: {max_s_err}")

    def test_fluent_clip_builder_squad_ik_spring_grounding_and_glb_roundtrip(self) -> None:
        scene, _ = _build_rigged_valkyrie()
        assert scene.skeleton is not None
        skel = scene.skeleton

        ready = b2m.Pose.from_preset("combat_idle_stance").set_hand("r", "sword_grip")
        windup = (
            ready.set_bone("chest", -10.0, -24.0, 2.0)
            .set_bone("upper_arm_r", -138.0, -14.0, -24.0)
            .set_bone("forearm_r", -48.0, 8.0, 10.0)
            .set_root(0.0, 0.01, -0.04)
        )
        strike = (
            ready.set_bone("chest", 14.0, 26.0, -4.0)
            .set_bone("upper_arm_r", -32.0, 22.0, 16.0)
            .set_bone("forearm_r", -18.0, 16.0, 6.0)
            .set_root(0.0, -0.10, 0.12)
        )

        clip = (
            b2m.Clip("custom_valkyrie_strike", fps=24, loop=True)
            .at(0.00, ready, easing="squad")
            .at(0.55, windup, easing="squad")
            .at(1.05, strike, easing="ease_strike", hold=0.14)
            .at(1.85, ready, easing="squad")
            .with_two_hand_ik(weapon_type="katana")
            .with_look_at(target=(0.15, 1.55, 2.2), weight=0.65)
            .with_foot_grounding()
            .with_secondary_spring(mask="torso", freq_hz=4.5, damping_ratio=0.72)
            .with_smoothing(passes=1, strength=0.65)
            .bake(skel)
        )

        self.assertEqual(clip.name, "custom_valkyrie_strike")
        self.assertEqual(len(clip.tracks), 51)  # 50 rotation + 1 pelvis translation
        metrics = b2m.animation.clip_metrics(skel, clip, fps=24)
        self.assertLess(metrics["loop_seam_rot_deg"], 0.25)
        self.assertLess(metrics["max_floor_pen_mm"], 1.0)
        self.assertLess(metrics["max_joint_delta_deg"], 35.0)

        scene.animations.append(clip)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "custom_anim.glb"
            info = save_mesh(scene, p)
            self.assertEqual(info["joints"], 50)
            self.assertEqual(info["animations"], 1)
            reloaded = load_mesh(p)
            self.assertEqual(len(reloaded.animations), 1)
            self.assertEqual(reloaded.animations[0].name, "custom_valkyrie_strike")


class TestCpp20ClipAlgebraSdkAndCli(unittest.TestCase):
    """Verify masked blend, crossfade concat, additive layering, mirror involution, SDK & CLI."""

    def test_blend_concat_additive_and_mirror_involution(self) -> None:
        scene, _ = _build_rigged_valkyrie()
        assert scene.skeleton is not None
        skel = scene.skeleton

        walk = b2m.animation.from_rig_clip(skel, "walk_cycle", duration=2.0, fps=24)
        slash = b2m.animation.from_combat_move(skel, "katana_slash_combo", duration=2.0, fps=24)
        idle = b2m.animation.from_combat_move(skel, "combat_idle_stance", duration=1.5, fps=24)

        # 1. Masked blend: walk legs + slash upper body
        walk_slash = b2m.animation.blend_clips(skel, walk, slash, weight=1.0, mask="upper_body", fps=24, name="walk_slash")
        _, r_walk, _ = b2m.animation.clip_to_dense(skel, walk, fps=24)
        _, r_slash, _ = b2m.animation.clip_to_dense(skel, slash, fps=24)
        _, r_ws, _ = b2m.animation.clip_to_dense(skel, walk_slash, fps=24)
        jmap = {j.name: i for i, j in enumerate(skel.joints)}
        # Lower-body thigh_l must match walk; upper-body upper_arm_r must match slash
        dot_leg = float(np.min(np.abs(np.sum(r_ws[:, jmap["thigh_l"]] * r_walk[:, jmap["thigh_l"]], axis=-1))))
        dot_arm = float(np.min(np.abs(np.sum(r_ws[:, jmap["upper_arm_r"]] * r_slash[:, jmap["upper_arm_r"]], axis=-1))))
        self.assertGreater(dot_leg, 0.999)
        self.assertGreater(dot_arm, 0.999)

        # 2. Crossfade concat: idle -> slash -> idle
        combo = b2m.animation.concat_clips(skel, [idle, slash], crossfade_s=0.25, fps=24, loop=True, name="stitched_combo")
        m_combo = b2m.animation.clip_metrics(skel, combo, fps=24)
        self.assertLess(m_combo["loop_seam_rot_deg"], 0.25)

        # 3. Exact double-mirror involution: mirror(mirror(clip)) == clip
        mir1 = b2m.animation.mirror_clip(skel, slash, fps=24, name="slash_left")
        mir2 = b2m.animation.mirror_clip(skel, mir1, fps=24, name="slash_back")
        _, r_m2, t_m2 = b2m.animation.clip_to_dense(skel, mir2, fps=24)
        _, _, t_orig = b2m.animation.clip_to_dense(skel, slash, fps=24)
        min_dot = float(np.min(np.abs(np.sum(r_slash * r_m2, axis=-1))))
        self.assertGreater(min_dot, 0.9995, f"Double mirror drift detected: min_dot={min_dot}")
        self.assertLess(float(np.max(np.abs(t_orig - t_m2))), 1e-4)

        # 4. Additive layer: breathing delta over combat idle
        breathe = b2m.animation.from_rig_clip(skel, "idle_breathe", duration=1.5, fps=24)
        layered = b2m.animation.additive_layer(skel, idle, breathe, weight=0.6, mask="torso", fps=24, name="idle_breathing")
        self.assertEqual(layered.name, "idle_breathing")
        self.assertEqual(len(layered.tracks), 51)

    def test_sdk_methods_and_cli_animate_commands(self) -> None:
        scene_sm, rp = _build_rigged_valkyrie()
        sdk_scene = (
            b2m.Scene(scene_sm.clone())
            .blend_animations("walk_cycle", "katana_slash_combo", weight=1.0, mask="upper_body", name="walk_slash")
            .concat_animations(["combat_idle_stance", "overhead_cleave"], crossfade_s=0.22, name="idle_to_cleave")
            .mirror_animation("katana_slash_combo", name="slash_mirrored")
        )
        self.assertEqual([a.name for a in sdk_scene.model.animations], ["walk_slash", "idle_to_cleave", "slash_mirrored"])
        met = sdk_scene.animation_metrics("idle_to_cleave")
        self.assertIn("max_joint_delta_deg", met)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            char_glb = root / "valk.glb"
            blend_glb = root / "valk_blend.glb"
            concat_glb = root / "valk_concat.glb"
            polish_glb = root / "valk_polish.glb"
            save_mesh(scene_sm, char_glb)

            r_masks = _run_cli("animate", "masks", "--json")
            self.assertEqual(r_masks.returncode, 0, r_masks.stderr)
            d_masks = json.loads(r_masks.stdout)
            self.assertIn("upper_body", d_masks["masks"])
            self.assertIn("squad", d_masks["easings"])

            r_blend = _run_cli("animate", "blend", str(char_glb), "walk_cycle", "katana_slash_combo", "--mask", "upper_body", "-o", str(blend_glb), "--json")
            self.assertEqual(r_blend.returncode, 0, r_blend.stderr + r_blend.stdout)
            self.assertTrue(json.loads(r_blend.stdout)["ok"])

            r_concat = _run_cli("animate", "concat", str(char_glb), "--clips", "combat_idle_stance,overhead_cleave", "--crossfade", "0.22", "-o", str(concat_glb), "--json")
            self.assertEqual(r_concat.returncode, 0, r_concat.stderr + r_concat.stdout)
            self.assertTrue(json.loads(r_concat.stdout)["ok"])

            r_pol = _run_cli(
                "animate", "polish", str(concat_glb), "combo_sequence",
                "--look-at", "0.2,1.55,2.0", "--ground-feet", "--spring-mask", "torso",
                "--smooth-passes", "1", "-o", str(polish_glb), "--json",
            )
            self.assertEqual(r_pol.returncode, 0, r_pol.stderr + r_pol.stdout)
            d_pol = json.loads(r_pol.stdout)
            self.assertTrue(d_pol["ok"])
            self.assertLess(d_pol["metrics"]["max_floor_pen_mm"], 1.0)

            r_met = _run_cli("animate", "metrics", str(polish_glb), "--json")
            self.assertEqual(r_met.returncode, 0, r_met.stderr + r_met.stdout)
            self.assertTrue(json.loads(r_met.stdout)["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
