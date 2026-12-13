"""Comprehensive $0 unit & CLI integration tests for Banana2Mesh v1.3.0:
1. 50-Bone 3-Phalanx Sculpted Hands (`prox/mid/dist` MCP/PIP/DIP articulation).
2. C++20 Posed Garment & Weapon Anti-Penetration (`b2m_phys_resolve_penetration`,
   `build_weapon_capsules`, `resolve_scene_penetration`, tight body capsules).
3. Nano Banana 3 Master Keyframe -> 3D Skeletal Animation (`b2m.motion`,
   2-bone analytical limb IK, Squad cubic quaternion splines, dry-run & offline CLI).

Run at $0 API cost:
    python -m unittest tests/test_v13_motion.py -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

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


def _build_valkyrie() -> tuple[SceneModel, Dict[str, Any]]:
    return b2m.character.build_character(
        b2m.BodyParams.female_anime(),
        hair="braided_long",
        outfit="valkyrie_armor",
        separate_head=True,
        auto_fit=True,
        clearance_mm=12.0,
        include_cape=True,
        include_metal=True,
    )


def _sample_synthetic_keyframes() -> List[Dict[str, Any]]:
    """Return 4 clean synthetic master keyframe landmark sets (guard -> high kick -> crouch -> recover)."""
    base = {
        "pelvis": [0.50, 0.52, 0.0],
        "spine": [0.50, 0.44, 0.0],
        "chest": [0.50, 0.36, 0.0],
        "neck": [0.50, 0.30, 0.0],
        "head": [0.50, 0.22, 0.0],
        "shoulder_l": [0.56, 0.35, 0.0],
        "elbow_l": [0.60, 0.45, 0.15],
        "wrist_l": [0.57, 0.38, 0.30],
        "shoulder_r": [0.44, 0.35, 0.0],
        "elbow_r": [0.40, 0.45, 0.15],
        "wrist_r": [0.43, 0.38, 0.30],
        "hip_l": [0.54, 0.52, 0.0],
        "knee_l": [0.58, 0.70, 0.10],
        "ankle_l": [0.60, 0.88, 0.0],
        "hip_r": [0.46, 0.52, 0.0],
        "knee_r": [0.42, 0.70, 0.10],
        "ankle_r": [0.40, 0.88, 0.0],
    }
    kick = dict(base)
    kick.update({
        "elbow_l": [0.66, 0.34, 0.0],
        "wrist_l": [0.74, 0.33, 0.0],
        "elbow_r": [0.36, 0.38, 0.15],
        "wrist_r": [0.39, 0.34, 0.25],
        "knee_l": [0.66, 0.45, 0.15],
        "ankle_l": [0.80, 0.32, 0.10],
        "knee_r": [0.49, 0.71, 0.0],
        "ankle_r": [0.49, 0.90, 0.0],
    })
    crouch = dict(base)
    crouch.update({
        "pelvis": [0.50, 0.65, 0.0],
        "spine": [0.50, 0.57, 0.15],
        "chest": [0.50, 0.49, 0.30],
        "neck": [0.50, 0.43, 0.35],
        "head": [0.50, 0.36, 0.40],
        "shoulder_l": [0.56, 0.48, 0.25],
        "elbow_l": [0.64, 0.38, 0.10],
        "wrist_l": [0.72, 0.28, -0.05],
        "shoulder_r": [0.44, 0.48, 0.25],
        "elbow_r": [0.44, 0.66, 0.30],
        "wrist_r": [0.46, 0.86, 0.35],
        "hip_l": [0.55, 0.65, 0.0],
        "knee_l": [0.63, 0.68, 0.25],
        "ankle_l": [0.67, 0.88, 0.05],
        "hip_r": [0.45, 0.65, 0.0],
        "knee_r": [0.40, 0.78, 0.20],
        "ankle_r": [0.42, 0.88, -0.10],
    })
    return [
        {"index": 0, "t_norm": 0.0, "label": "guard", "hand_l_pose": "fist", "hand_r_pose": "fist", "landmarks": base},
        {"index": 1, "t_norm": 0.33, "label": "high kick", "hand_l_pose": "open", "hand_r_pose": "fist", "landmarks": kick},
        {"index": 2, "t_norm": 0.67, "label": "crouch land", "hand_l_pose": "open", "hand_r_pose": "open", "landmarks": crouch},
        {"index": 3, "t_norm": 1.0, "label": "recover", "hand_l_pose": "relaxed", "hand_r_pose": "relaxed", "landmarks": base},
    ]


class TestFiftyBoneSculptedHandsAndAntiPenetration(unittest.TestCase):
    """Verify 50-bone 3-phalanx hand skeleton and C++20 posed garment/weapon anti-penetration."""

    def test_50_bone_3phalanx_rig_and_hand_presets(self) -> None:
        self.assertEqual(len(b2m.rig.BONE_NAMES), 50)
        for sd in ("l", "r"):
            for fn in b2m.rig.FINGER_NAMES:
                for seg in ("prox", "mid", "dist"):
                    self.assertIn(f"{fn}_{seg}_{sd}", b2m.rig.BONE_NAMES)

        for preset_name in b2m.rig.HAND_POSE_PRESETS:
            hp = b2m.rig.build_hand_pose(preset_name, side="both")
            self.assertEqual(len(hp), 30)

        scene, rp = _build_valkyrie()
        b2m.rig.auto_rig_scene(scene, rig_profile=rp)
        assert scene.skeleton is not None
        self.assertEqual(len(scene.skeleton.joints), 50)

    def test_cpp_resolve_penetration_and_weapon_capsules(self) -> None:
        # Build a sphere mesh intentionally intersecting a thick capsule -> C++ must push every vertex outside!
        sph = b2m.cad.sphere(0.18, segs=24, rings=14).to_mesh_part(name="cloth_patch")
        cap = b2m.physics.make_capsule((0.0, -0.20, 0.0), (0.0, 0.20, 0.0), 0.22, 0.22)
        n_disp = b2m.physics.resolve_part_penetration(sph, [cap], clearance=0.005, relax_iters=6, stiffness=0.25)
        self.assertGreater(n_disp, 0)
        # Verify every vertex now lies outside the capsule radius (within numerical tolerance)
        radial = np.linalg.norm(sph.V[:, [0, 2]], axis=1)
        mid_mask = np.abs(sph.V[:, 1]) < 0.16
        self.assertGreaterEqual(float(np.min(radial[mid_mask])), 0.223)

        # Verify weapon capsules builder & tight body capsules
        wcaps = b2m.physics.build_weapon_capsules((0.0, 1.0, 0.0), (0.0, 2.0, 0.0), hilt_end_world=(0.0, 0.75, 0.0))
        self.assertEqual(len(wcaps), 2)

        scene, rp = _build_valkyrie()
        b2m.rig.auto_rig_scene(scene, rig_profile=rp)
        assert scene.skeleton is not None
        thrust_pose = b2m.combat.COMBAT_MOVES["valkyrie_thrust"].keyframes[2].pose
        w_m, _ = b2m.rig.compute_world_bone_matrices(scene.skeleton, pose=thrust_pose)
        posed = b2m.rig.pose_scene(scene, pose=thrust_pose, use_dqs=True)
        disp_map = b2m.physics.resolve_scene_penetration(posed, scene.skeleton, w_m, clearance=0.004, relax_iters=5)
        self.assertIn("outfit", disp_map)
        for p in posed.parts:
            self.assertTrue(np.all(np.isfinite(p.V)))


class TestAiKeyframeMotionPipeline(unittest.TestCase):
    """Verify Nano Banana 3 keyframe prompt builder, offline 3D IK fit, Squad splines, SDK & CLI."""

    def test_offline_keyframe_fit_squad_animation_and_glb_roundtrip(self) -> None:
        scene, rp = _build_valkyrie()
        b2m.rig.auto_rig_scene(scene, rig_profile=rp)
        assert scene.skeleton is not None

        kfs = [b2m.KeyframeLandmarks.from_dict(d) for d in _sample_synthetic_keyframes()]
        fitted = [b2m.motion.fit_skeleton_to_landmarks(scene.skeleton, kf) for kf in kfs]
        self.assertEqual(len(fitted), 4)
        for fp in fitted:
            self.assertLess(fp.reprojection_err_m, 0.15)
            # Standing upright keyframes (0 and 3) must not falsely pitch forward
            if fp.index in (0, 3):
                self.assertLess(abs(fp.diagnostics["torso_pitch_deg"]), 12.0)

        clip = b2m.motion.compile_keyframes_to_animation(
            scene.skeleton, fitted, name="kick_test", duration=2.0, fps=12, loop=True
        )
        self.assertEqual(clip.name, "kick_test")
        # 1 pelvis translation + 50 joint rotation tracks = 51
        self.assertEqual(len(clip.tracks), 51)
        for tr in clip.tracks:
            self.assertTrue(np.all(np.isfinite(tr.times)))
            self.assertTrue(np.all(np.isfinite(tr.values)))
            if tr.path == "rotation":
                norms = np.linalg.norm(tr.values, axis=1)
                self.assertTrue(np.allclose(norms, 1.0, atol=1e-4))

        scene.animations.append(clip)
        with tempfile.TemporaryDirectory() as td:
            glb_path = Path(td) / "valk_ai_motion.glb"
            info = save_mesh(scene, glb_path)
            self.assertEqual(info["joints"], 50)
            self.assertEqual(info["animations"], 1)
            reloaded = load_mesh(glb_path)
            self.assertEqual(len(reloaded.animations), 1)
            self.assertEqual(reloaded.animations[0].name, "kick_test")

    def test_dry_run_sdk_and_cli_motion_commands(self) -> None:
        scene, rp = _build_valkyrie()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            char_glb = root / "valkyrie.glb"
            lm_json = root / "landmarks.json"
            out_glb = root / "valkyrie_fitted.glb"
            save_mesh(scene, char_glb)
            lm_json.write_text(json.dumps({"keyframes": _sample_synthetic_keyframes()}), encoding="utf-8")

            # Fluent SDK dry-run ($0)
            sdk_dry = b2m.Scene(scene.clone()).animate_from_keyframes(
                "spinning kick", root / "sdk_dry", num_keyframes=4, dry_run=True
            )
            self.assertTrue(sdk_dry.last_report["ok"] and sdk_dry.last_report["dry_run"])

            # CLI keyframe-anim --dry-run ($0)
            r_dry = _run_cli(
                "motion", "keyframe-anim", str(char_glb), "spinning crescent kick",
                "--out-dir", str(root / "cli_dry"),
                "--frames", "6", "--dual-view", "--dry-run", "--json",
            )
            self.assertEqual(r_dry.returncode, 0, r_dry.stderr + r_dry.stdout)
            d_dry = json.loads(r_dry.stdout)
            self.assertTrue(d_dry["ok"] and d_dry["dry_run"])
            self.assertTrue(d_dry["sheet_plan"]["dual_view"])

            # CLI motion fit --landmarks ($0)
            r_fit = _run_cli(
                "motion", "fit", str(char_glb),
                "--landmarks", str(lm_json),
                "--duration", "2.0", "--fps", "12",
                "--clip-name", "cli_kick",
                "-o", str(out_glb), "--json",
            )
            self.assertEqual(r_fit.returncode, 0, r_fit.stderr + r_fit.stdout)
            d_fit = json.loads(r_fit.stdout)
            self.assertTrue(d_fit["ok"])
            self.assertEqual(d_fit["joints"], 50)
            self.assertEqual(d_fit["clip_name"], "cli_kick")
            self.assertTrue(out_glb.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
