"""Unit tests for Banana2Mesh v1.3.0:
1. 50-Bone 3-Phalanx Sculpted Hands (`prox/mid/dist` MCP/PIP/DIP articulation).
2. C++20 Posed Garment & Weapon Anti-Penetration (`b2m_phys_resolve_penetration`,
   `build_weapon_capsules`, `resolve_scene_penetration`, tight body capsules).
3. Elevation-adaptive overhead pole-safe 2-bone Arm IK (`solve_arm_ik_2bone`).

Run at $0 API cost:
    python -m unittest tests/test_hands_antipen.py -v
"""
from __future__ import annotations

import math
import unittest
from typing import Any, Dict

import numpy as np

import banana2mesh as b2m
from banana2mesh.mesh_toolkit.glb_io import SceneModel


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


def _quat_angle_deg(q0: Any, q1: Any) -> float:
    d = abs(float(np.dot(np.asarray(q0, dtype=np.float64), np.asarray(q1, dtype=np.float64))))
    return math.degrees(2.0 * math.acos(max(0.0, min(1.0, d))))


class TestFiftyBoneSculptedHandsAndAntiPenetration(unittest.TestCase):
    """Verify 50-bone 3-phalanx hand skeleton, C++20 anti-penetration, and overhead pole-safe 2-bone Arm IK."""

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
        sph = b2m.cad.sphere(0.18, segs=24, rings=14).to_mesh_part(name="cloth_patch")
        cap = b2m.physics.make_capsule((0.0, -0.20, 0.0), (0.0, 0.20, 0.0), 0.22, 0.22)
        n_disp = b2m.physics.resolve_part_penetration(sph, [cap], clearance=0.005, relax_iters=6, stiffness=0.25)
        self.assertGreater(n_disp, 0)
        radial = np.linalg.norm(sph.V[:, [0, 2]], axis=1)
        mid_mask = np.abs(sph.V[:, 1]) < 0.16
        self.assertGreaterEqual(float(np.min(radial[mid_mask])), 0.223)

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

    def test_overhead_pole_safe_2bone_arm_ik_continuity(self) -> None:
        """Sweep a 2-handed hilt target smoothly from Chudan to overhead Jodan and verify zero elbow pole flips."""
        scene, rp = _build_valkyrie()
        b2m.rig.auto_rig_scene(scene, rig_profile=rp)
        assert scene.skeleton is not None
        w_bind, _ = b2m.rig.compute_world_bone_matrices(scene.skeleton, pose=None)

        prev_up = None
        max_step_deg = 0.0
        for u in np.linspace(0.0, 1.0, 24):
            tgt_palm = np.array([-0.06 - 0.08 * u, 1.15 + 0.52 * u, 0.36 - 0.14 * u], dtype=np.float64)
            tgt_axis = np.array([0.15 * u, 0.85, 0.50 - 0.35 * u], dtype=np.float64)
            tgt_axis /= np.linalg.norm(tgt_axis)
            res = b2m.combat.solve_arm_ik_2bone(
                scene.skeleton, w_bind, side="l", target_palm_world=tgt_palm, target_grip_axis_world=tgt_axis
            )
            q_up = res["upper_arm_l"]
            if prev_up is not None:
                max_step_deg = max(max_step_deg, _quat_angle_deg(prev_up, q_up))
            prev_up = q_up
        self.assertLess(max_step_deg, 18.0, f"Detected elbow pole-flip discontinuity: {max_step_deg:.2f} deg/step")


if __name__ == "__main__":
    unittest.main(verbosity=2)
