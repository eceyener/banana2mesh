"""Comprehensive unit & CLI integration tests for Banana2Mesh v1.2.0:
Weapon Auto-Grip, PCA Reorientation, Wrist-Aligned Sockets, Analytic 2-Bone Arm IK,
and Martial-Arts Combat Animation + Slash-Trail + XPBD Choreography.

All tests run at $0 API cost using parametric characters and procedural CAD weapons:
    python -m unittest tests/test_combat.py -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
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


def _build_valkyrie_scene() -> tuple[SceneModel, Dict[str, Any]]:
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


def _build_cad_katana(*, horizontal: bool = False) -> SceneModel:
    """Build a crisp procedural CAD katana (hilt + tsuba + curved swept blade)."""
    hilt = b2m.cad.cylinder(0.017, 0.015, 0.28, segs=16).translate(0.0, 0.14, 0.0)
    tsuba = b2m.cad.cylinder(0.042, 0.042, 0.010, segs=20).translate(0.0, 0.285, 0.0)
    blade = b2m.cad.box(0.010, 0.92, 0.032, bevel=0.002).translate(0.0, 0.75, 0.0)
    parts = [
        hilt.to_mesh_part(name="hilt"),
        tsuba.to_mesh_part(name="tsuba"),
        blade.to_mesh_part(name="blade"),
    ]
    if horizontal:
        # Rotate 90 deg around Z so blade lies horizontally along -X
        Rz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        for p in parts:
            p.V = (p.V @ Rz.T).astype(np.float32)
            if p.N is not None:
                p.N = (p.N @ Rz.T).astype(np.float32)
    return SceneModel(parts=parts)


class TestWeaponAnalysisAndHandFit(unittest.TestCase):
    """Verify all 8 weapon profiles, PCA horizontal auto-reorientation, and radius-fitted finger curls."""

    def test_all_weapon_profiles_and_pca_reorientation(self) -> None:
        expected = {
            "katana",
            "broadsword",
            "greatsword",
            "rapier",
            "dagger",
            "dagger_reverse",
            "spear",
            "axe",
        }
        self.assertEqual(set(b2m.combat.WEAPON_PROFILES.keys()), expected)
        for name in expected:
            prof = b2m.combat.resolve_weapon_profile(name)
            self.assertEqual(prof.name, name)
            self.assertGreater(prof.blade_length, 0.0)
            self.assertGreater(prof.hilt_length, 0.0)

        upright = _build_cad_katana(horizontal=False)
        an_up = b2m.combat.analyze_weapon_mesh(upright, weapon_type="katana")
        self.assertFalse(an_up.was_reoriented)
        self.assertAlmostEqual(float(np.linalg.det(an_up.orientation_mat3)), 1.0, places=4)
        self.assertGreater(an_up.total_length, 1.0)
        self.assertGreater(an_up.grip_radius_m, 0.005)
        self.assertLess(an_up.grip_radius_m, 0.06)

        horiz = _build_cad_katana(horizontal=True)
        an_hz = b2m.combat.analyze_weapon_mesh(horiz, weapon_type="katana")
        self.assertTrue(an_hz.was_reoriented)
        self.assertAlmostEqual(float(np.linalg.det(an_hz.orientation_mat3)), 1.0, places=4)

        prepped, an_prep = b2m.combat.prepare_weapon_mesh(
            horiz, weapon_type="katana", refine_proportions=True, blade_length=1.10
        )
        all_v = np.vstack([p.V for p in prepped.parts if len(p.V) > 0])
        span = all_v.max(axis=0) - all_v.min(axis=0)
        # After preparation, dominant axis must be +Y
        self.assertGreater(float(span[1]), float(span[0]) * 3.0)
        self.assertGreater(float(span[1]), float(span[2]) * 3.0)
        self.assertGreater(an_prep.blade_tip_local[1], 0.95)

    def test_radius_calibrated_hand_pose_curl_monotonicity(self) -> None:
        thin = b2m.combat.compute_fitted_hand_pose(grip_radius_m=0.011, side="r", style="power")
        thick = b2m.combat.compute_fitted_hand_pose(grip_radius_m=0.025, side="r", style="power")

        # 5 fingers x 3 phalanges (prox/mid/dist) = 15 joints per hand
        self.assertEqual(len(thin), 15)
        self.assertEqual(len(thick), 15)
        for jn in thin:
            self.assertTrue(jn.endswith("_r"))

        # Thinner grip must curl fingers tighter (larger curl magnitude on middle proximal/distal)
        thin_curl = float(np.linalg.norm(thin["middle_prox_r"])) + float(np.linalg.norm(thin["middle_dist_r"]))
        thick_curl = float(np.linalg.norm(thick["middle_prox_r"])) + float(np.linalg.norm(thick["middle_dist_r"]))
        self.assertGreater(thin_curl, thick_curl)

        # Verify left-hand mirror and all grip styles produce finite 3-tuples
        for style in ("power", "precision", "reverse", "relaxed"):
            hp_l = b2m.combat.compute_fitted_hand_pose(grip_radius_m=0.016, side="l", style=style)
            self.assertEqual(len(hp_l), 15)
            for jn, ang in hp_l.items():
                self.assertTrue(jn.endswith("_l"))
                self.assertTrue(np.all(np.isfinite(ang)))


class TestWristAlignmentAndTwoHandIK(unittest.TestCase):
    """Verify wrist-aligned palm sockets, analytic 2-bone arm IK precision, and dual-wield equipping."""

    def test_wrist_socket_and_two_hand_ik_sub_2mm(self) -> None:
        scene, rig_profile = _build_valkyrie_scene()
        b2m.rig.auto_rig_scene(scene, rig_profile=rig_profile)
        assert scene.skeleton is not None
        katana = _build_cad_katana(horizontal=False)

        # Check socket orthonormality
        world_mats, _ = b2m.rig.compute_world_bone_matrices(scene.skeleton, pose="sword_ready")
        W_sock = b2m.combat.compute_wrist_aligned_socket(
            scene.skeleton, "hand_r", world_mats, weapon_type="katana", grip_radius_m=0.015
        )
        self.assertEqual(W_sock.shape, (4, 4))
        R = W_sock[:3, :3]
        self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-4))
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=4)

        # Equip with static 2-hand IK pose and verify palm lock precision < 2.0 mm
        equipped, info = b2m.combat.equip_weapon(
            scene,
            katana,
            rig_profile=rig_profile,
            weapon_type="katana",
            bone_name="hand_r",
            pose="combat_idle_stance",
            two_hand_ik=True,
        )
        self.assertTrue(info["two_hand_ik"])
        self.assertIsNotNone(info["ik_error_mm"])
        self.assertLess(float(info["ik_error_mm"]), 2.0)
        self.assertGreater(len(equipped.parts), len(scene.parts))

        # Bind-pose dual-wield rigid skinning (hand_r + hand_l)
        dagger = _build_cad_katana(horizontal=False)
        dual_scene, dual_info = b2m.combat.equip_weapon(
            scene,
            katana,
            rig_profile=rig_profile,
            weapon_type="katana",
            bone_name="hand_r",
            pose=None,
            offhand_weapon=dagger,
            offhand_type="dagger_reverse",
        )
        assert dual_scene.skeleton is not None
        hand_r_idx = dual_scene.skeleton.joint_index("hand_r")
        hand_l_idx = dual_scene.skeleton.joint_index("hand_l")
        weapon_parts = [p for p in dual_scene.parts if p.name.startswith("weapon_")]
        offhand_parts = [p for p in dual_scene.parts if p.name.startswith("offhand_")]
        self.assertGreater(len(weapon_parts), 0)
        self.assertGreater(len(offhand_parts), 0)
        self.assertEqual(len(dual_info["parts"]), len(weapon_parts) + len(offhand_parts))
        for p in weapon_parts:
            assert p.JOINTS is not None and p.WEIGHTS is not None
            self.assertTrue(np.all(p.JOINTS[:, 0] == hand_r_idx))
            self.assertTrue(np.allclose(p.WEIGHTS[:, 0], 1.0))
        for p in offhand_parts:
            assert p.JOINTS is not None and p.WEIGHTS is not None
            self.assertTrue(np.all(p.JOINTS[:, 0] == hand_l_idx))
            self.assertTrue(np.allclose(p.WEIGHTS[:, 0], 1.0))


class TestCombatMovesSlashTrailAndSequence(unittest.TestCase):
    """Verify all 7 martial-arts moves, glTF round-trip, slash-trail mesh, and live XPBD combat sequence."""

    def test_all_seven_combat_moves_and_glb_roundtrip(self) -> None:
        expected_moves = {
            "combat_idle_stance",
            "katana_slash_combo",
            "iaido_quickdraw",
            "overhead_cleave",
            "valkyrie_thrust",
            "guard_parry_riposte",
            "dual_blade_dance",
        }
        self.assertEqual(set(b2m.combat.COMBAT_MOVES.keys()), expected_moves)

        scene, rig_profile = _build_valkyrie_scene()
        b2m.rig.auto_rig_scene(scene, rig_profile=rig_profile)
        assert scene.skeleton is not None

        for move_name in sorted(expected_moves):
            clip = b2m.combat.build_combat_animation(
                scene.skeleton, move=move_name, weapon_type="katana", fps=12
            )
            self.assertEqual(clip.name, move_name)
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
            out_glb = Path(td) / "valkyrie_combat_7moves.glb"
            info = save_mesh(scene, out_glb)
            self.assertEqual(info["joints"], 50)
            self.assertEqual(info["animations"], 7)

            reloaded = load_mesh(out_glb)
            self.assertEqual(len(reloaded.animations), 7)
            self.assertEqual({c.name for c in reloaded.animations}, expected_moves)

    def test_slash_trail_ribbon_and_short_combat_sequence(self) -> None:
        # Synthetic curved blade sweep samples
        samples = []
        for i in range(6):
            ang = -0.8 + 0.32 * i
            base = np.array([0.2 * np.cos(ang), 1.0, 0.2 * np.sin(ang)], dtype=np.float64)
            tip = np.array([1.2 * np.cos(ang), 1.3 + 0.1 * i, 1.2 * np.sin(ang)], dtype=np.float64)
            samples.append((base, tip))

        trail = b2m.combat.build_slash_trail_part(samples, min_speed_m_s=0.5, name="slash_trail")
        self.assertIsNotNone(trail)
        assert trail is not None
        self.assertEqual(trail.material.alpha_mode, "BLEND")
        self.assertTrue(trail.material.double_sided)
        self.assertGreater(len(trail.V), 10)
        self.assertGreater(len(trail.F), 10)
        self.assertTrue(np.all(np.isfinite(trail.V)))

        # Short 6-frame live combat + XPBD sequence
        scene, rig_profile = _build_valkyrie_scene()
        katana = _build_cad_katana(horizontal=False)
        frames = list(
            b2m.combat.simulate_combat_sequence(
                scene,
                katana,
                move="katana_slash_combo",
                weapon_type="katana",
                rig_profile=rig_profile,
                num_frames=6,
                fps=12.0,
                warmup_steps=4,
                slash_trail=True,
                trail_window=4,
            )
        )
        self.assertEqual(len(frames), 6)
        for f_scene in frames:
            self.assertGreater(len(f_scene.parts), len(scene.parts))
            for p in f_scene.parts:
                self.assertTrue(np.all(np.isfinite(p.V)))


class TestCombatSdkAndCliJson(unittest.TestCase):
    """Verify fluent Scene.equip_weapon/add_combat_animation and `banana2mesh combat` CLI JSON."""

    def test_sdk_and_cli_combat_commands(self) -> None:
        r_moves = _run_cli("combat", "moves", "--json")
        self.assertEqual(r_moves.returncode, 0, r_moves.stderr + r_moves.stdout)
        d_moves = json.loads(r_moves.stdout)
        self.assertTrue(d_moves["ok"])
        self.assertEqual(len(d_moves["moves"]), 7)

        r_weap = _run_cli("combat", "weapons", "--json")
        self.assertEqual(r_weap.returncode, 0, r_weap.stderr + r_weap.stdout)
        d_weap = json.loads(r_weap.stdout)
        self.assertTrue(d_weap["ok"])
        self.assertEqual(len(d_weap["weapons"]), 8)

        char_sm, rig_profile = _build_valkyrie_scene()
        katana_sm = _build_cad_katana(horizontal=True)

        # Fluent SDK test
        sdk_scene = (
            b2m.Scene(char_sm.clone())
            .equip_weapon(katana_sm, rig_profile=rig_profile, weapon_type="katana")
            .add_combat_animation("katana_slash_combo", fps=12)
            .add_combat_animation("overhead_cleave", fps=12)
        )
        self.assertEqual(len(sdk_scene.model.animations), 2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            char_glb = root / "valkyrie.glb"
            katana_glb = root / "katana.glb"
            out_glb = root / "valkyrie_equipped.glb"
            save_mesh(char_sm, char_glb)
            save_mesh(katana_sm, katana_glb)

            r_eq = _run_cli(
                "combat",
                "equip",
                str(char_glb),
                str(katana_glb),
                "--weapon-type",
                "katana",
                "--anim",
                "combat_idle_stance,katana_slash_combo",
                "-o",
                str(out_glb),
                "--json",
            )
            self.assertEqual(r_eq.returncode, 0, r_eq.stderr + r_eq.stdout)
            d_eq = json.loads(r_eq.stdout)
            self.assertTrue(d_eq["ok"])
            self.assertEqual(d_eq["output"]["joints"], 50)
            self.assertEqual(d_eq["animations"], ["combat_idle_stance", "katana_slash_combo"])
            self.assertTrue(out_glb.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
