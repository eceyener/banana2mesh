"""Comprehensive unit & CLI integration tests for Banana2Mesh v1.1.0:
glTF 2.0 Skinning & Animations, DQS Posing, Prop Sockets, and C++20 XPBD Cloth/Hair Physics.

All tests run at $0 API cost using parametric characters and CAD solids:
    python -m unittest tests/test_rig_physics.py -v
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

import numpy as np

import banana2mesh as b2m
from banana2mesh.mesh_toolkit.glb_io import (
    CHUNK_JSON,
    GLB_MAGIC,
    GLB_VERSION,
    SceneModel,
    load_mesh,
    recompute_normals_and_tangents,
    save_mesh,
)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "banana2mesh.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _parse_glb_json(path: Path) -> Dict[str, Any]:
    """Read and parse the raw JSON chunk from a binary .glb file."""
    raw = path.read_bytes()
    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    assert magic == GLB_MAGIC and version == GLB_VERSION
    off = 12
    while off + 8 <= min(total_len, len(raw)):
        clen, ctype = struct.unpack_from("<II", raw, off)
        off += 8
        chunk = raw[off : off + clen]
        off += clen
        if ctype == CHUNK_JSON:
            return json.loads(chunk.decode("utf-8"))
    raise AssertionError(f"No JSON chunk found in {path}")


def _build_valkyrie_scene() -> tuple[SceneModel, Dict[str, Any]]:
    """Build a standard parametric Valkyrie with separate head, braid, and cape."""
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


class TestGltfSkinningAndAnimations(unittest.TestCase):
    """Verify 20-bone auto-rigging, glTF 2.0 skin/animation serialization, and spec invariants."""

    def test_auto_rig_animations_and_glb_spec_roundtrip(self) -> None:
        scene, rig_profile = _build_valkyrie_scene()
        b2m.rig.auto_rig_scene(scene, rig_profile=rig_profile)
        self.assertIsNotNone(scene.skeleton)
        assert scene.skeleton is not None

        clip_idle = b2m.rig.build_animation_clip(scene.skeleton, "idle_breathe")
        clip_walk = b2m.rig.build_animation_clip(scene.skeleton, "walk_cycle")
        scene.animations.extend([clip_idle, clip_walk])

        with tempfile.TemporaryDirectory() as td:
            glb_path = Path(td) / "valkyrie_rigged.glb"
            save_info = save_mesh(scene, glb_path)
            self.assertTrue(glb_path.is_file())
            self.assertEqual(save_info["joints"], 40)
            self.assertEqual(save_info["animations"], 2)

            # 1. Reload via load_mesh and validate skeleton, weights, and animations
            reloaded = load_mesh(glb_path)
            self.assertIsNotNone(reloaded.skeleton)
            assert reloaded.skeleton is not None
            self.assertEqual(len(reloaded.skeleton.joints), 40)
            self.assertEqual(reloaded.skeleton.inverse_bind_matrices.shape, (40, 4, 4))
            self.assertEqual([j.name for j in reloaded.skeleton.joints], list(b2m.rig.BONE_NAMES))

            for part in reloaded.parts:
                nv = len(part.V)
                self.assertGreater(nv, 0)
                self.assertIsNotNone(part.JOINTS, f"Part '{part.name}' missing JOINTS")
                self.assertIsNotNone(part.WEIGHTS, f"Part '{part.name}' missing WEIGHTS")
                assert part.JOINTS is not None and part.WEIGHTS is not None
                self.assertEqual(part.JOINTS.shape, (nv, 4))
                self.assertEqual(part.JOINTS.dtype, np.uint16)
                self.assertEqual(part.WEIGHTS.shape, (nv, 4))
                self.assertEqual(part.WEIGHTS.dtype, np.float32)
                self.assertTrue(np.all(part.JOINTS < 40))
                w_sums = np.sum(part.WEIGHTS, axis=1)
                self.assertTrue(
                    np.allclose(w_sums, 1.0, atol=1e-4),
                    f"Part '{part.name}' weights do not sum to 1.0 (min={w_sums.min()}, max={w_sums.max()})",
                )

            self.assertEqual(len(reloaded.animations), 2)
            clip_names = [c.name for c in reloaded.animations]
            self.assertEqual(clip_names, ["idle_breathe", "walk_cycle"])
            for clip in reloaded.animations:
                self.assertGreater(len(clip.tracks), 0)
                for tr in clip.tracks:
                    self.assertGreater(len(tr.times), 0)
                    self.assertEqual(len(tr.times), len(tr.values))

            # 2. Verify raw glTF 2.0 JSON structure & bufferView.target spec invariant
            gltf = _parse_glb_json(glb_path)
            self.assertIn("skins", gltf)
            self.assertEqual(len(gltf["skins"]), 1)
            self.assertIn("animations", gltf)
            self.assertEqual(len(gltf["animations"]), 2)

            for mesh_obj in gltf["meshes"]:
                for prim in mesh_obj["primitives"]:
                    attrs = prim["attributes"]
                    self.assertIn("JOINTS_0", attrs)
                    self.assertIn("WEIGHTS_0", attrs)

            accessors = gltf["accessors"]
            buffer_views = gltf["bufferViews"]

            # glTF 2.0 spec: inverseBindMatrices bufferView MUST NOT define "target"
            ibm_acc_idx = gltf["skins"][0]["inverseBindMatrices"]
            ibm_bv = buffer_views[accessors[ibm_acc_idx]["bufferView"]]
            self.assertNotIn("target", ibm_bv, "inverseBindMatrices bufferView must not have 'target'")

            # glTF 2.0 spec: animation sampler input/output bufferViews MUST NOT define "target"
            for anim in gltf["animations"]:
                for sampler in anim["samplers"]:
                    for key in ("input", "output"):
                        acc_idx = sampler[key]
                        bv = buffer_views[accessors[acc_idx]["bufferView"]]
                        self.assertNotIn(
                            "target",
                            bv,
                            f"Animation '{anim.get('name')}' sampler {key} bufferView must not have 'target'",
                        )


class TestPosingAndPropSockets(unittest.TestCase):
    """Verify DQS posing, smooth head normal preservation, and bone-socket prop attachment."""

    def test_dqs_posing_and_smooth_head_normal_preservation(self) -> None:
        scene, rig_profile = _build_valkyrie_scene()
        b2m.rig.auto_rig_scene(scene, rig_profile=rig_profile)
        assert scene.skeleton is not None

        # Apply explicit transferred smooth ellipsoid normals to bind head so we can verify preservation
        head_idx = next(i for i, p in enumerate(scene.parts) if p.name == "head")
        scene.parts[head_idx] = b2m.character.apply_transferred_face_normals(
            scene.parts[head_idx], blend=0.85, face_mask=True
        )
        bind_head = scene.parts[head_idx].clone()

        posed = b2m.rig.pose_scene(scene, pose="sword_ready", use_dqs=True)
        self.assertEqual(len(posed.parts), len(scene.parts))

        for b_part, p_part in zip(scene.parts, posed.parts):
            self.assertTrue(np.all(np.isfinite(p_part.V)), f"Non-finite posed vertices on '{p_part.name}'")
            self.assertIsNotNone(p_part.N)
            assert p_part.N is not None
            self.assertTrue(np.all(np.isfinite(p_part.N)), f"Non-finite posed normals on '{p_part.name}'")
            n_lens = np.linalg.norm(p_part.N, axis=1)
            self.assertTrue(
                np.allclose(n_lens, 1.0, atol=1e-3),
                f"Normals on '{p_part.name}' are not unit length",
            )
            max_delta = float(np.max(np.linalg.norm(p_part.V - b_part.V, axis=1)))
            self.assertGreater(max_delta, 1e-2, f"Part '{p_part.name}' did not deform in sword_ready pose")

        # Verify transferred smooth face normals on `head` were rotated rather than overwritten by raw face normals
        posed_head = posed.parts[head_idx]
        assert posed_head.N is not None and bind_head.N is not None
        raw_recomp = posed_head.clone()
        recompute_normals_and_tangents(raw_recomp, recompute_tangents=False)
        assert raw_recomp.N is not None
        diff_from_raw = float(np.max(np.abs(posed_head.N - raw_recomp.N)))
        self.assertGreater(
            diff_from_raw,
            1e-2,
            "Posed head normals appear overwritten by raw geometric normals instead of preserving transferred normals",
        )

        # Also check LBS mode produces finite deformed vertices
        posed_lbs = b2m.rig.pose_scene(scene, pose="sword_ready", use_dqs=False)
        self.assertTrue(np.all(np.isfinite(posed_lbs.parts[head_idx].V)))

    def test_attach_prop_to_bone_with_pivot_and_world_up_align(self) -> None:
        scene, rig_profile = _build_valkyrie_scene()
        b2m.rig.auto_rig_scene(scene, rig_profile=rig_profile)
        assert scene.skeleton is not None

        posed = b2m.rig.pose_scene(scene, pose="sword_ready", use_dqs=True)

        # Build a watertight CAD cylinder sword/hilt prop along +Y (y in [-0.40, +0.40])
        sword_cyl = b2m.cad.cylinder(0.018, 0.012, 0.80, segs=20)
        prop_part = sword_cyl.to_mesh_part(name="cad_sword")
        prop_scene = SceneModel(parts=[prop_part])
        pivot = (0.0, -0.25, 0.0)

        merged = b2m.rig.attach_prop_to_bone(
            posed,
            prop_scene,
            bone_name="hand_r",
            pose="sword_ready",
            prop_pivot=pivot,
            world_up_align=True,
        )
        prop_names = [p.name for p in merged.parts]
        self.assertIn("prop_cad_sword", prop_names)
        attached = next(p for p in merged.parts if p.name == "prop_cad_sword")
        self.assertTrue(np.all(np.isfinite(attached.V)))

        # Compute exact expected posed hand_r palm grip world coordinates
        bone_idx = scene.skeleton.joint_index("hand_r")
        world_mats, _ = b2m.rig.compute_world_bone_matrices(scene.skeleton, pose="sword_ready")
        jd = scene.skeleton.joints[bone_idx]
        bone_vec = np.array(jd.world_tail, dtype=np.float64) - np.array(jd.world_head, dtype=np.float64)
        palm_local = np.array([*(0.75 * bone_vec), 1.0], dtype=np.float64)
        expected_grip = (world_mats[bone_idx].astype(np.float64) @ palm_local)[:3]

        # Under world_up_align=True with identity local_euler_deg & scale=1.0,
        # every vertex shifts by (expected_grip - pivot), so original center (0,0,0) maps to expected_grip - pivot
        prop_center_orig = 0.5 * (prop_part.V.min(axis=0) + prop_part.V.max(axis=0))
        prop_center_attached = 0.5 * (attached.V.min(axis=0) + attached.V.max(axis=0))
        actual_grip = prop_center_attached - (prop_center_orig - np.array(pivot, dtype=np.float64))
        self.assertTrue(
            np.allclose(actual_grip, expected_grip, atol=1e-4),
            f"Attached prop grip {actual_grip} did not match posed hand_r palm {expected_grip}",
        )
        # Verify vertical +Y extent remained gravity-aligned (~0.80 m tall)
        extents = attached.V.max(axis=0) - attached.V.min(axis=0)
        self.assertAlmostEqual(float(extents[1]), 0.80, places=3)

        # Also verify bind-pose attachment grants 100% rigid skinning weights to hand_r
        bind_merged = b2m.rig.attach_prop_to_bone(
            scene,
            prop_scene,
            bone_name="hand_r",
            pose=None,
            prop_pivot=pivot,
        )
        bind_prop = next(p for p in bind_merged.parts if p.name == "prop_cad_sword")
        self.assertIsNotNone(bind_prop.JOINTS)
        self.assertIsNotNone(bind_prop.WEIGHTS)
        assert bind_prop.JOINTS is not None and bind_prop.WEIGHTS is not None
        self.assertTrue(np.all(bind_prop.JOINTS[:, 0] == bone_idx))
        self.assertTrue(np.allclose(bind_prop.WEIGHTS[:, 0], 1.0, atol=1e-6))


class TestXpbdClothAndHairPhysics(unittest.TestCase):
    """Verify XPBD material presets, anatomical pin weights, wind simulation, and stability."""

    def test_all_six_material_presets_exist(self) -> None:
        expected = {
            "silk_cape",
            "heavy_cloak",
            "pleated_skirt",
            "anime_hair",
            "ribbon",
            "leather_strap",
        }
        self.assertEqual(set(b2m.physics.MATERIAL_PRESETS.keys()), expected)
        for name in expected:
            preset = b2m.physics.resolve_material_preset(name)
            self.assertEqual(preset.name, name)
            c_cfg = preset.to_c_config(wind=(2.0, 0.0, 0.0))
            self.assertGreater(c_cfg.substeps, 0)
            self.assertGreater(c_cfg.constraint_iters, 0)

    def test_pin_weights_hair_scalp_and_lower_braid(self) -> None:
        scene, rig_profile = _build_valkyrie_scene()
        b2m.rig.auto_rig_scene(scene, rig_profile=rig_profile)
        assert scene.skeleton is not None

        hair_part = next(p for p in scene.parts if p.name == "hair")
        pins = b2m.physics.compute_pin_weights(hair_part, scene.skeleton, part_kind="hair")
        self.assertEqual(len(pins), len(hair_part.V))
        self.assertTrue(np.all((pins >= 0.0) & (pins <= 1.0)))

        # Locate scalp / frontal bangs vs lower braid vertices
        head_joint = scene.skeleton.joints[scene.skeleton.joint_index("head")]
        neck_joint = scene.skeleton.joints[scene.skeleton.joint_index("neck")]
        y = hair_part.V[:, 1]
        z = hair_part.V[:, 2]

        upper_front = (y >= head_joint.world_head[1]) & (z >= head_joint.world_head[2])
        self.assertTrue(np.any(upper_front), "Expected upper front scalp/bangs vertices on hair")
        self.assertTrue(
            np.allclose(pins[upper_front], 1.0, atol=1e-5),
            f"Upper front scalp/bangs must be pinned (min pin={pins[upper_front].min()})",
        )

        lower_braid = y < (neck_joint.world_head[1] - 0.12)
        self.assertTrue(np.any(lower_braid), "Expected lower braid vertices below neck")
        self.assertTrue(
            np.any(pins[lower_braid] < 0.5),
            f"Lower braid vertices should be free to move (min pin={pins[lower_braid].min()})",
        )

    def test_xpbd_wind_simulation_stability_and_pin_invariants(self) -> None:
        scene, rig_profile = _build_valkyrie_scene()
        b2m.rig.auto_rig_scene(scene, rig_profile=rig_profile)
        assert scene.skeleton is not None

        # Precompute reference posed scene and bind-space pin weights for exact pin check
        posed_ref = b2m.rig.pose_scene(scene, pose="sword_ready", use_dqs=True)
        pin_by_name = {
            p.name: b2m.physics.compute_pin_weights(p, scene.skeleton, part_kind=p.name)
            for p in scene.parts
            if p.name in ("hair", "outfit")
        }

        draped, metrics = b2m.physics.simulate_scene_physics(
            scene,
            rig_profile=rig_profile,
            pose="sword_ready",
            wind=(3.5, 0.3, -1.0),
            steps=30,
        )

        sim_parts = metrics["simulated_parts"]
        self.assertIn("hair", sim_parts)
        self.assertIn("outfit", sim_parts)

        for pname in ("hair", "outfit"):
            pm = sim_parts[pname]
            self.assertFalse(pm["has_nan"], f"NaN detected in simulated part '{pname}'")
            self.assertGreater(
                pm["max_displacement_m"],
                0.01,
                f"Expected physical wind displacement > 0.01 m on '{pname}', got {pm['max_displacement_m']}",
            )
            self.assertLess(
                pm["max_displacement_m"],
                1.5,
                f"Unstable displacement >= 1.5 m on '{pname}': {pm['max_displacement_m']}",
            )
            self.assertGreaterEqual(
                pm["min_y"],
                0.0,
                f"Simulated part '{pname}' fell below floor plane (min_y={pm['min_y']})",
            )

            # Verify pinned vertices (pin >= 0.999) stay within 1e-4 m of posed target positions
            pins = pin_by_name[pname]
            pinned_mask = pins >= 0.999
            self.assertTrue(np.any(pinned_mask), f"Expected pinned anchor vertices on '{pname}'")
            draped_part = next(p for p in draped.parts if p.name == pname)
            ref_part = next(p for p in posed_ref.parts if p.name == pname)
            pin_drift = np.linalg.norm(
                (draped_part.V[pinned_mask] - ref_part.V[pinned_mask]).astype(np.float64),
                axis=1,
            )
            self.assertLessEqual(
                float(np.max(pin_drift)),
                1e-4,
                f"Pinned vertices on '{pname}' drifted by {float(np.max(pin_drift)):.6f} m (> 1e-4 m)",
            )


class TestRigPhysicsCliAndSdk(unittest.TestCase):
    """Verify CLI --json commands (`rig`, `physics`) and fluent `b2m.Scene` methods."""

    def test_cli_rig_and_physics_json_commands(self) -> None:
        r_poses = _run_cli("rig", "poses", "--json")
        self.assertEqual(r_poses.returncode, 0, r_poses.stderr + r_poses.stdout)
        poses_data = json.loads(r_poses.stdout)
        self.assertTrue(poses_data["ok"])
        self.assertEqual(len(poses_data["poses"]), 6)
        self.assertEqual(len(poses_data["hand_poses"]), 8)
        self.assertEqual(len(poses_data["bones"]), 40)
        self.assertIn("sword_ready", poses_data["poses"])
        self.assertIn("sword_flourish", poses_data["animations"])
        self.assertIn("hand_gesture", poses_data["animations"])

        r_presets = _run_cli("physics", "presets", "--json")
        self.assertEqual(r_presets.returncode, 0, r_presets.stderr + r_presets.stdout)
        presets_data = json.loads(r_presets.stdout)
        self.assertTrue(presets_data["ok"])
        self.assertEqual(len(presets_data["presets"]), 6)
        self.assertIn("silk_cape", presets_data["presets"])
        self.assertIn("anime_hair", presets_data["presets"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            char_glb = root / "valkyrie.glb"
            rig_json = root / "rig_profile.json"
            rigged_glb = root / "valkyrie_rigged.glb"
            sim_glb = root / "valkyrie_sim.glb"

            scene_model, rig_profile = _build_valkyrie_scene()
            save_mesh(scene_model, char_glb)
            rig_json.write_text(json.dumps(rig_profile), encoding="utf-8")

            r_auto = _run_cli(
                "rig", "auto", str(char_glb),
                "--rig-profile", str(rig_json),
                "--anim", "idle_breathe",
                "-o", str(rigged_glb),
                "--json",
            )
            self.assertEqual(r_auto.returncode, 0, r_auto.stderr + r_auto.stdout)
            auto_data = json.loads(r_auto.stdout)
            self.assertTrue(auto_data["ok"])
            self.assertEqual(auto_data["joints"], 40)
            self.assertEqual(auto_data["animations"], ["idle_breathe"])
            self.assertTrue(rigged_glb.is_file())

            r_sim = _run_cli(
                "physics", "simulate", str(char_glb),
                "--rig-profile", str(rig_json),
                "--pose", "hero_idle",
                "--steps", "15",
                "-o", str(sim_glb),
                "--json",
            )
            self.assertEqual(r_sim.returncode, 0, r_sim.stderr + r_sim.stdout)
            sim_data = json.loads(r_sim.stdout)
            self.assertTrue(sim_data["ok"])
            self.assertEqual(sim_data["pose"], "hero_idle")
            self.assertEqual(sim_data["steps"], 15)
            self.assertIn("hair", sim_data["metrics"]["simulated_parts"])
            self.assertTrue(sim_glb.is_file())

    def test_fluent_scene_rig_and_physics_methods(self) -> None:
        scene_model, rig_profile = _build_valkyrie_scene()
        sword_mesh = b2m.Mesh(
            b2m.cad.cylinder(0.015, 0.010, 0.70, segs=16).to_mesh_part(name="test_blade")
        )

        scene = (
            b2m.Scene(scene_model)
            .auto_rig(rig_profile=rig_profile)
            .add_animation("idle_breathe")
            .add_animation("walk_cycle")
        )
        self.assertIsNotNone(scene.model.skeleton)
        self.assertEqual(len(scene.model.animations), 2)

        posed = scene.pose("sword_ready", use_dqs=True)
        posed.attach_prop(
            sword_mesh,
            bone_name="hand_r",
            pose="sword_ready",
            prop_pivot=(0.0, -0.22, 0.0),
            world_up_align=True,
        )
        self.assertIn("prop_test_blade", posed.part_names)

        draped = scene.simulate_physics(
            rig_profile=rig_profile,
            pose="hero_idle",
            wind=(2.5, 0.2, -0.8),
            steps=15,
        )
        self.assertIn("simulated_parts", draped.last_report)
        self.assertIn("hair", draped.last_report["simulated_parts"])
        self.assertFalse(draped.last_report["simulated_parts"]["hair"]["has_nan"])

    def test_40bone_finger_isolation_hand_gestures_and_sword_refine(self) -> None:
        scene_model, rig_profile = _build_valkyrie_scene()
        b2m.rig.auto_rig_scene(scene_model, rig_profile=rig_profile)
        assert scene_model.skeleton is not None

        # Verify zero leg/pelvis bleed onto finger-weighted vertices
        body = next(p for p in scene_model.parts if p.name == "body")
        assert body.JOINTS is not None and body.WEIGHTS is not None
        finger_mask = np.any((body.JOINTS >= 20) & (body.WEIGHTS > 0.25), axis=1)
        self.assertGreater(int(finger_mask.sum()), 50)
        leg_pelvis_ids = {0, 13, 14, 15, 16, 17, 18}
        for row_j, row_w in zip(body.JOINTS[finger_mask], body.WEIGHTS[finger_mask]):
            for j, w in zip(row_j.tolist(), row_w.tolist()):
                if w > 1e-4:
                    self.assertNotIn(j, leg_pelvis_ids, f"Finger vertex leaked weight {w} onto bone {j}")

        # Verify all 8 hand pose presets & new hand/sword animation clips
        self.assertEqual(len(b2m.rig.HAND_POSE_PRESETS), 8)
        for hp in b2m.rig.HAND_POSE_PRESETS:
            d = b2m.rig.build_hand_pose(hp, "both")
            self.assertEqual(len(d), 20)
        clip_sf = b2m.rig.build_animation_clip(scene_model.skeleton, "sword_flourish", duration=2.0, fps=12)
        clip_hg = b2m.rig.build_animation_clip(scene_model.skeleton, "hand_gesture", duration=2.0, fps=12)
        self.assertGreater(len(clip_sf.tracks), 25)
        self.assertGreater(len(clip_hg.tracks), 20)

        # Verify refine_sword_proportions + palm_blade socket attachment
        raw_sword = SceneModel(parts=[
            b2m.cad.box(0.24, 0.08, 0.20).translate(0.0, -0.40, 0.0).union(
                b2m.cad.cylinder(0.05, 0.04, 1.70, segs=16), method="exact_bsp"
            ).to_mesh_part(name="sword")
        ])
        refined = b2m.rig.refine_sword_proportions(raw_sword, blade_length=1.08)
        r_min, r_max = refined.bbox()
        self.assertGreater(float(r_max[1] - r_min[1]), 1.25)
        self.assertLess(float(r_max[1] - r_min[1]), 1.55)
        posed_sword = b2m.rig.attach_prop_to_bone(
            b2m.rig.pose_scene(scene_model, pose="sword_ready"),
            refined,
            bone_name="hand_r",
            pose="sword_ready",
            socket="palm_blade",
        )
        self.assertIn("prop_sword", [p.name for p in posed_sword.parts])


if __name__ == "__main__":
    unittest.main(verbosity=2)
