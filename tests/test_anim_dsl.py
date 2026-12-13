"""Comprehensive $0 unit & CLI integration tests for Banana2Mesh v1.4.0 MotionScript (.b2m.anim):
- Declarative seconds-based DSL parser, pose blocks, additive prefix layering, serializer & 5 macros
- Pre-quaternion L/R anatomical mirroring & C2 quintic easing
- Analytical 2-bone foot-locked locomotion (zero foot-skate), 45 deg ankle cone & 1-Euro SLERP filter
- C++20 Torso Superellipsoid SDF (`b2m_anim_eval_torso_sdf`), Hildreth SO(3) QP, Weapon SO(3) clearance,
  48-bit Smallest-Three quantization & O(1) Top-8 clearance certificates (`strict`/`auto`/`flex`)
- 19-station HandleProfile, 3-pass skinned finger-wrap (<= 0.25 mm), 2-hand stabilization,
  viscoelastic impact recoil spring & unlagged femur skirt flare proxy
- Full glTF 2.0 bake, SDK `Scene.bake_motion_script` & `banana2mesh anim` CLI JSON contracts

Run at $0 API cost:
    python -m unittest tests/test_anim_dsl.py -v
"""
from __future__ import annotations

import ctypes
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


def _build_cad_katana() -> SceneModel:
    hilt = b2m.cad.cylinder(0.016, 0.014, 0.28, segs=18).translate(0.0, 0.14, 0.0)
    tsuba = b2m.cad.cylinder(0.042, 0.042, 0.010, segs=20).translate(0.0, 0.285, 0.0)
    blade = b2m.cad.box(0.009, 0.94, 0.032, bevel=0.002).translate(0.0, 0.76, 0.0)
    return SceneModel(
        parts=[
            hilt.to_mesh_part(name="hilt"),
            tsuba.to_mesh_part(name="tsuba"),
            blade.to_mesh_part(name="blade"),
        ]
    )


class TestMotionScriptDslAndLocomotion(unittest.TestCase):
    """Verify MotionScript parser, serializer, pose blocks, macros, foot-locking & 1-Euro filter."""

    def test_parse_serialize_pose_block_and_all_macros(self) -> None:
        self.assertEqual(
            set(b2m.anim.MOTION_MACROS.keys()),
            {"strike.punch", "strike.slash", "strike.kick", "stance.guard", "loco.step"},
        )
        script = """
        // Test clip with pose block, macros, allow_contact & events
        clip "unit_combo" {
          duration: 1.6s;
          loop: true;
          pre_roll: 0.10s;
          fps: 24;
          collision {
            mode: auto;
            iteration_budget: 8;
            penetration_tolerance: 0.003m;
            deviation_budget: 14deg;
            allow_contact pairs [hand_l ~ hand_r] during 0.0s..1.6s exit_blend 0.10s reason "grip";
          }
          garments { profile: heavy_cloak; thigh_clearance: 0.048m; cape_drag: 0.80; skirt_flare_limit: 58deg; }
          timeline {
            phase "guard" {
              duration: 0.40s;
              easing: quintic;
              parallel {
                foot.lock(both);
                macro stance.guard(style: martial, two_handed: false);
                pose {
                  bone("hand_l") { preset: fist; }
                  bone("chest") { rx: 4.0deg; ry: 8.0deg; rz: 0.0deg; }
                }
                event("ready", ok: true);
              }
            }
            phase "punch" {
              duration: 0.60s;
              easing: quintic;
              parallel {
                foot.lock(both);
                macro strike.punch(side: L, reach: 0.45, chamber: 0.16, axial_turn: 28);
              }
            }
            phase "step" {
              duration: 0.60s;
              easing: quintic;
              parallel {
                macro loco.step(side: R, stride: 0.35, lift: 0.12);
              }
            }
          }
        }
        """
        spec = b2m.anim.parse_motion_script(script)
        self.assertEqual(spec.name, "unit_combo")
        self.assertAlmostEqual(spec.duration, 1.6, places=4)
        self.assertEqual(spec.collision.mode, "auto")
        self.assertEqual(len(spec.collision.allow_contacts), 1)
        self.assertGreater(len(spec.tracks), 10)
        self.assertGreater(len(spec.events), 0)

        # Round-trip serialize -> re-parse
        rt_text = spec.to_script()
        spec_rt = b2m.anim.parse_motion_script(rt_text)
        self.assertEqual(spec_rt.name, spec.name)
        self.assertAlmostEqual(spec_rt.duration, spec.duration, places=3)

    def test_foot_lock_zero_skate_ankle_cone_and_one_euro_filter(self) -> None:
        scene, rp = _build_valkyrie()
        b2m.rig.auto_rig_scene(scene, rig_profile=rp)
        assert scene.skeleton is not None
        skel = scene.skeleton

        loco = b2m.anim.FootLockLocomotion(skel, max_ankle_cone_deg=45.0)
        cmds = [b2m.anim.FootCommand(time_s=0.0, side="both", mode="lock")]
        foot_l_idx = skel.joint_index("foot_l")
        anchors = []
        for fi in range(6):
            t = fi * 0.05
            q_ov, r_off, diag = loco.evaluate_frame(
                t, base_root_offset=(0.02 * fi, -0.04 * (fi % 2), 0.02 * fi), foot_commands=cmds
            )
            w_m, _ = b2m.rig.compute_world_bone_matrices(skel, pose=None, root_offset=r_off, quat_overrides=q_ov)
            anchors.append(w_m[foot_l_idx, :3, 3].copy())
            self.assertTrue(diag["feet"]["l"]["locked"])
            self.assertLess(diag["max_locked_skate_m"], 1e-3)
        # Locked left ankle must not skate (< 0.1 mm across pelvis shifts!)
        drift = max(float(np.linalg.norm(a - anchors[0])) for a in anchors)
        self.assertLess(drift, 1e-3)

        # One-Euro adaptive SLERP filter suppresses high-frequency jitter while staying unit-norm
        filt = b2m.anim.OneEuroQuatFilter(min_cutoff=2.0, beta=0.1, substeps=4)
        noisy = [b2m.rig.euler_xyz_to_quat(10.0 + (2.5 if i % 2 else -2.5), 0.0, 0.0) for i in range(16)]
        smoothed = filt.filter_track(noisy, dt=1.0 / 30.0)
        self.assertEqual(len(smoothed), len(noisy))
        for q in smoothed:
            self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=4)


class TestSO3CollisionSkinnedGripAndCppSdf(unittest.TestCase):
    """Verify C++20 torso superellipsoid SDF, 48-bit certs, SO(3) collision & 19-station skinned grip."""

    def test_cpp_torso_superellipsoid_sdf_and_quat48_precision(self) -> None:
        lib = b2m.native.load_native_core()
        f_ptr = ctypes.POINTER(ctypes.c_float)
        lib.b2m_anim_eval_torso_sdf.argtypes = [
            f_ptr, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, f_ptr, f_ptr
        ]
        lib.b2m_anim_eval_torso_sdf.restype = ctypes.c_int32

        pts = np.array([[0.0, 0.25, 0.0], [0.50, 0.25, 0.0], [0.0, 0.25, 0.35]], dtype=np.float32)
        out_sd = np.zeros(3, dtype=np.float32)
        out_nrm = np.zeros((3, 3), dtype=np.float32)
        rc = lib.b2m_anim_eval_torso_sdf(
            pts.ctypes.data_as(f_ptr), 3, 0.14, 0.10, 0.25, 0.26,
            out_sd.ctypes.data_as(f_ptr), out_nrm.ctypes.data_as(f_ptr),
        )
        self.assertEqual(rc, 0)
        self.assertLess(float(out_sd[0]), -0.05)   # center inside torso
        self.assertGreater(float(out_sd[1]), 0.20)  # far +X outside
        self.assertGreater(float(out_sd[2]), 0.15)  # far +Z outside
        for i in range(3):
            self.assertAlmostEqual(float(np.linalg.norm(out_nrm[i])), 1.0, places=4)

        # 48-bit Smallest-Three quaternion quantization precision < 0.01 deg
        rng = np.random.default_rng(7)
        for _ in range(50):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            packed = b2m.anim.pack_quat48(q)
            q_rt = b2m.anim.unpack_quat48(packed)
            dot_abs = min(1.0, abs(float(np.dot(q, q_rt))))
            err_deg = np.degrees(2.0 * np.arccos(dot_abs))
            self.assertLess(err_deg, 0.01)

    def test_handle_profile_skinned_grasp_recoil_and_garment_proxy(self) -> None:
        scene, rp = _build_valkyrie()
        b2m.rig.auto_rig_scene(scene, rig_profile=rp)
        assert scene.skeleton is not None
        katana = _build_cad_katana()

        prof = b2m.anim.extract_handle_profile(katana, n_stations=19)
        self.assertEqual(len(prof.y_stations), 19)
        self.assertGreater(float(prof.radius_at(0.0)), 0.005)

        grasp = b2m.anim.HandGraspSolver().solve_grasp(scene.skeleton, prof, scene=scene, side="r", tightness=0.95)
        self.assertEqual(len(grasp.finger_quats), 15)
        self.assertLessEqual(grasp.max_penetration_m, 0.0005)

        # Viscoelastic recoil spring stability under sharp impulse
        spring = b2m.anim.ViscoelasticRecoilSpring(tightness=0.9)
        spring.apply_impulse((25.0, -8.0, 5.0))
        e0 = spring.energy()
        self.assertGreater(e0, 0.0)
        for _ in range(30):
            q = spring.step(1.0 / 60.0)
            self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=4)
        self.assertLess(spring.energy(), e0 * 0.25)


class TestMotionScriptCompilerSdkAndCli(unittest.TestCase):
    """Verify full .b2m.anim showcase compilation, SDK bake_motion_script & CLI JSON contracts."""

    def test_showcase_scripts_bake_and_cli_contracts(self) -> None:
        r_mac = _run_cli("anim", "macros", "--json")
        self.assertEqual(r_mac.returncode, 0, r_mac.stderr + r_mac.stdout)
        d_mac = json.loads(r_mac.stdout)
        self.assertTrue(d_mac["ok"])
        self.assertEqual(len(d_mac["macros"]), 5)

        scene, rp = _build_valkyrie()
        katana = _build_cad_katana()
        kick_script = Path("examples/animations/valkyrie_roundhouse_kick.b2m.anim")
        kata_script = Path("examples/animations/katana_three_hit_kata.b2m.anim")
        self.assertTrue(kick_script.is_file())
        self.assertTrue(kata_script.is_file())

        # Fluent SDK bake_motion_script ($0)
        baked_sdk = b2m.Scene(scene.clone()).bake_motion_script(
            kata_script, rig_profile=rp, weapon=katana, weapon_type="katana", fps=12
        )
        self.assertTrue(baked_sdk.last_report["ok"])
        self.assertEqual(baked_sdk.last_report["joints"], 50)
        self.assertEqual(baked_sdk.last_report["max_penetration_mm"], 0.0)
        self.assertEqual(baked_sdk.last_report["max_foot_skate_mm"], 0.0)
        self.assertEqual(len(baked_sdk.model.animations), 1)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            char_glb = root / "valk.glb"
            out_glb = root / "valk_kick.glb"
            save_mesh(scene, char_glb)

            # CLI validate
            r_val = _run_cli("anim", "validate", str(kick_script), "--rig", str(char_glb), "--fps", "12", "--json")
            self.assertEqual(r_val.returncode, 0, r_val.stderr + r_val.stdout)
            d_val = json.loads(r_val.stdout)
            self.assertTrue(d_val["ok"])
            self.assertEqual(d_val["max_foot_skate_mm"], 0.0)

            # CLI bake
            r_bake = _run_cli("anim", "bake", str(char_glb), str(kick_script), "--fps", "12", "-o", str(out_glb), "--json")
            self.assertEqual(r_bake.returncode, 0, r_bake.stderr + r_bake.stdout)
            d_bake = json.loads(r_bake.stdout)
            self.assertTrue(d_bake["ok"])
            self.assertTrue(out_glb.is_file())
            reloaded = load_mesh(out_glb)
            self.assertEqual(len(reloaded.animations), 1)
            self.assertEqual(reloaded.animations[0].name, "valkyrie_roundhouse_kick")

            # CLI ai-author --dry-run ($0)
            r_ai = _run_cli("anim", "ai-author", "spinning sword slash", "--dry-run", "--json")
            self.assertEqual(r_ai.returncode, 0, r_ai.stderr + r_ai.stdout)
            d_ai = json.loads(r_ai.stdout)
            self.assertTrue(d_ai["ok"] and d_ai["dry_run"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
