"""Comprehensive automated test suite for Banana2Mesh v1.0 Hybrid 3D Studio.

Runs cleanly with the Python standard library `unittest` runner (zero extra test dependencies):
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import banana2mesh as b2m
from banana2mesh.mesh_toolkit.regions import RegionSpec


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "banana2mesh.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


class TestNativeCoreDiscovery(unittest.TestCase):
    """Verify native C++20 core library discovery and loading."""

    def test_native_core_available_and_loads(self) -> None:
        self.assertTrue(
            b2m.is_native_core_available(),
            "banana2mesh_core shared library not found; run `banana2mesh build-cpp` first.",
        )
        core_path = b2m.find_native_core()
        self.assertIsNotNone(core_path)
        assert core_path is not None
        self.assertTrue(core_path.is_file())
        self.assertEqual(b2m.__version__, "1.0.0")


class TestCadKernel(unittest.TestCase):
    """Verify CAD primitives, sweeps, crystal, text, 5-mode CSG, 4 fillets, deformers & remesh_dc."""

    def _assert_watertight_solid(self, solid: b2m.cad.Solid, label: str = "solid") -> b2m.cad.SolidStats:
        st = solid.stats()
        self.assertTrue(st.is_closed, f"{label} expected is_closed=True, got {st}")
        self.assertEqual(st.defect_edges, 0, f"{label} expected defect_edges=0, got {st}")
        self.assertGreater(st.signed_volume, 0.0, f"{label} expected positive volume, got {st}")
        self.assertGreater(st.vertices, 0, f"{label} expected vertices > 0")
        self.assertGreater(st.triangles, 0, f"{label} expected triangles > 0")
        return st

    def test_primitives_watertight(self) -> None:
        self._assert_watertight_solid(b2m.cad.box(0.8, 0.5, 0.4), "box_sharp")
        self._assert_watertight_solid(b2m.cad.box(0.8, 0.5, 0.4, bevel=0.05), "box_bevel")
        self._assert_watertight_solid(b2m.cad.sphere(0.45, segs=24, rings=12), "sphere")
        self._assert_watertight_solid(b2m.cad.cylinder(0.3, 0.2, 0.9, segs=24), "cylinder_frustum")
        self._assert_watertight_solid(b2m.cad.capsule(0.2, 0.9, segs=20, rings=10), "capsule")
        self._assert_watertight_solid(b2m.cad.torus(0.45, 0.14, major_segs=28, minor_segs=14), "torus")

        poly = np.array([[0.0, 0.0], [0.4, 0.0], [0.4, 0.3], [0.1, 0.3], [0.0, 0.2]], dtype=np.float32)
        self._assert_watertight_solid(b2m.cad.extrude(poly, height=0.25, bevel=0.02), "extrude")

        rev_prof = np.array([[0.0, 0.0], [0.22, 0.0], [0.28, 0.25], [0.14, 0.55], [0.0, 0.55]], dtype=np.float32)
        self._assert_watertight_solid(b2m.cad.revolve(rev_prof, segs=24, arc_deg=360.0), "revolve")

    def test_sweep_blade_profiles_crystal_and_text(self) -> None:
        t = np.linspace(0.0, 1.0, 16, dtype=np.float32)
        path = np.column_stack([0.03 * t * t, 0.7 * t, np.zeros_like(t)]).astype(np.float32)
        scales = np.linspace(1.0, 0.15, len(t), dtype=np.float32)

        for kind in ("diamond", "lenticular", "hollow"):
            prof = b2m.cad.blade_profile(
                0.05, 0.01, kind=kind, fuller_width=0.014, fuller_depth=0.0015, n=16
            )
            sw = b2m.cad.sweep(path, prof, scales=scales, cap_ends=True)
            self._assert_watertight_solid(sw, f"sweep_{kind}")

        self._assert_watertight_solid(b2m.cad.crystal(0.4, seed=42, n_planes=0), "crystal_wulff")
        self._assert_watertight_solid(b2m.cad.crystal(0.4, seed=11, n_planes=14), "crystal_seeded")
        self._assert_watertight_solid(b2m.cad.text("B2M", height=0.2, depth=0.04, stroke_width=0.025), "text")

    def test_five_csg_boolean_modes(self) -> None:
        a = b2m.cad.box(0.6, 0.6, 0.6)
        b = b2m.cad.sphere(0.38, segs=24, rings=12).translate(0.18, 0.10, 0.0)

        for method in ("auto", "exact_bsp", "arrangements"):
            self._assert_watertight_solid(a.union(b, method=method), f"union_{method}")
            self._assert_watertight_solid(a.difference(b, method=method), f"diff_{method}")
            self._assert_watertight_solid(a.intersection(b, method=method), f"inter_{method}")

        self._assert_watertight_solid(a.union(b, method="dual_contour", resolution=48), "union_dual_contour")
        self._assert_watertight_solid(a.difference(b, method="dual_contour", resolution=48), "diff_dual_contour")
        self._assert_watertight_solid(
            a.boolean(b, op="union", method="sdf_blend", resolution=48, blend_radius=0.04, fillet="rolling_ball"),
            "union_sdf_blend",
        )

        # Operator shortcuts
        self._assert_watertight_solid(a | b, "op_or")
        self._assert_watertight_solid(a - b, "op_sub")
        self._assert_watertight_solid(a & b, "op_and")

    def test_all_four_fillet_kinds(self) -> None:
        a = b2m.cad.box(0.55, 0.55, 0.55)
        b = b2m.cad.cylinder(0.22, 0.22, 0.9, segs=24).rotate(0.0, 0.0, 90.0)

        for fillet in ("rolling_ball", "chamfer", "c2_quintic", "poly_smin"):
            res = a.smooth_union(b, radius=0.04, fillet=fillet, resolution=48)
            self._assert_watertight_solid(res, f"fillet_{fillet}")

    def test_deformers_displace_refine_remesh_and_arrays(self) -> None:
        bar = b2m.cad.box(0.24, 0.9, 0.24).refine(0.08)
        self._assert_watertight_solid(bar, "refined_bar")
        self._assert_watertight_solid(bar.twist(45.0, axis="y"), "twist")
        self._assert_watertight_solid(bar.taper(0.55, axis="y"), "taper")
        self._assert_watertight_solid(bar.bend(30.0, axis="y"), "bend")

        sph = b2m.cad.sphere(0.35, segs=24, rings=12)
        for kind in ("noise", "worley", "flutes", "tooling"):
            self._assert_watertight_solid(sph.displace(kind=kind, amplitude=0.012, freq=8.0, seed=7), f"disp_{kind}")

        self._assert_watertight_solid(sph.remesh_dc(resolution=40, offset=0.015), "remesh_dc")

        arm = b2m.cad.box(0.15, 0.15, 0.15).translate(0.35, 0.0, 0.0)
        self._assert_watertight_solid(arm.mirror(axis="x", merge_original=True), "mirror")
        self._assert_watertight_solid(arm.polar_array(4, axis="y", radius_offset=0.05), "polar_array")

        # Round-trip through MeshPart
        mp = sph.to_mesh_part(name="roundtrip")
        rt = b2m.cad.from_mesh_part(mp)
        self._assert_watertight_solid(rt, "from_mesh_part")


class TestParametricCharacter(unittest.TestCase):
    """Verify parametric character presets, full assembly, rig_profile, AutoFit, and face normals."""

    def test_list_presets_and_body_params(self) -> None:
        presets = b2m.character.list_presets()
        self.assertEqual(len(presets["hair_styles"]), 8)
        self.assertEqual(len(presets["outfit_sets"]), 7)
        self.assertEqual(len(presets["wing_styles"]), 5)
        self.assertIn("head", presets["body_parts"])
        self.assertIn("outfit_fabric", presets["garment_parts"])

        for bp in (
            b2m.BodyParams.female_anime(),
            b2m.BodyParams.male_heroic(),
            b2m.BodyParams.stylized_chibi(),
        ):
            rig = b2m.character.build_rig_profile(bp)
            for key in ("pelvisY", "neckY", "shoulderX", "shoulderY", "upperArmLen", "thighLen", "height"):
                self.assertIn(key, rig)
                self.assertGreater(float(rig[key]), 0.0)

    def test_full_character_assembly_and_autofit_clearance(self) -> None:
        bp = b2m.BodyParams.female_anime()
        scene_model, rig = b2m.character.build_character(
            bp,
            hair="high_ponytail",
            outfit="valkyrie_armor",
            wings="feathered_angel",
            auto_fit=True,
            clearance_mm=12.0,
        )
        names = [p.name for p in scene_model.parts]
        for expected in ("body", "hair", "outfit", "outfit_metal", "wings"):
            self.assertIn(expected, names)

        self.assertIn("autofit", rig)
        self.assertGreaterEqual(rig["autofit"]["min_clearance_mm"], 11.5)
        self.assertIn("joints_world", rig)
        for jname in ("pelvis", "neck", "shoulder_l", "elbow_l", "wrist_l", "hip_l", "knee_l"):
            self.assertIn(jname, rig["joints_world"])
            self.assertEqual(len(rig["joints_world"][jname]), 3)

    def test_standalone_autofit_garment_and_face_normals(self) -> None:
        bp = b2m.BodyParams.female_anime()
        torso = b2m.character.build_part(bp, "torso")
        garment = b2m.character.build_part(bp, "outfit_fabric", style="valkyrie_armor")

        fitted, metrics = b2m.character.auto_fit_garment(
            garment,
            torso,
            min_clearance_mm=12.0,
            relax_iters=8,
            stiffness=0.35,
            bust_bridge=True,
        )
        self.assertEqual(len(fitted.V), len(garment.V))
        self.assertGreaterEqual(metrics["min_clearance_mm"], 11.5)

        head = b2m.character.build_part(bp, "head")
        head_raw_n = head.N.copy() if head.N is not None else None
        smooth_head = b2m.character.apply_transferred_face_normals(head, blend=0.85, face_mask=True)
        self.assertIsNotNone(smooth_head.N)
        assert smooth_head.N is not None and head_raw_n is not None
        norms = np.linalg.norm(smooth_head.N, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-3))
        self.assertGreater(float(np.max(np.abs(smooth_head.N - head_raw_n))), 1e-3)


class TestHybridBridge(unittest.TestCase):
    """Verify orthographic guide rendering, calibration JSON round-trip, UV projection, and dry-runs."""

    def test_render_ortho_guides_calibration_and_projection(self) -> None:
        solid = b2m.cad.box(0.6, 0.5, 0.4, bevel=0.05).union(
            b2m.cad.sphere(0.32, segs=24, rings=12).translate(0.0, 0.28, 0.0),
            method="exact_bsp",
        )
        scene = b2m.Scene.from_parts(b2m.Mesh(solid.to_mesh_part(name="widget")))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 4view + 6view guide rendering
            g4 = b2m.hybrid.render_ortho_guides(scene.model, root / "g4", layout="4view", tile_res=128)
            self.assertTrue(g4["ok"])
            self.assertEqual(g4["sheet_size"], [256, 256])
            self.assertGreater(int(np.sum(g4["images"]["mask"] > 0)), 100)

            g6 = b2m.hybrid.render_ortho_guides(scene.model, root / "g6", layout="6view", tile_res=128)
            self.assertTrue(g6["ok"])
            self.assertEqual(g6["sheet_size"], [384, 256])
            for key in ("clay", "normal", "depth", "mask", "calibration"):
                self.assertTrue(Path(g6["paths"][key]).is_file())

            # GuideCalibration JSON round-trip
            cal_orig: b2m.hybrid.GuideCalibration = g6["calibration"]
            cal_raw = Path(g6["paths"]["calibration"]).read_text(encoding="utf-8")
            cal_rt = b2m.hybrid.GuideCalibration.from_dict(json.loads(cal_raw))
            self.assertEqual(cal_rt.layout, cal_orig.layout)
            self.assertEqual(cal_rt.sheet_size, cal_orig.sheet_size)
            self.assertAlmostEqual(cal_rt.px_per_world, cal_orig.px_per_world, places=4)
            self.assertEqual(len(cal_rt.view_specs), 6)

            # Direct multi-view UV projection (Albedo + Normal)
            proj_scene = scene.clone()
            proj = b2m.hybrid.project_multiview_to_mesh(
                proj_scene.model,
                cal_rt,
                albedo_sheet=g6["paths"]["clay"],
                normal_sheet=g6["paths"]["normal"],
                tex_size=256,
                unwrap_if_missing=True,
                force_unwrap=True,
            )
            self.assertTrue(proj["ok"])
            self.assertEqual(len(proj["parts"]), 1)
            self.assertGreater(proj["parts"][0]["projected_pct"], 50.0)
            self.assertTrue(proj["parts"][0]["has_normal_map"])
            mat = proj_scene.part(0).material_data
            self.assertIsNotNone(mat.albedo_png)
            self.assertIsNotNone(mat.normal_png)

            # Verify zero-fold orientation-preserving UV unwrap & cross-part occluder guard
            from banana2mesh.mesh_toolkit.glb_io import SceneModel
            from banana2mesh.mesh_toolkit.uv_ops import inspect_uv_part, unwrap_uv_scene

            head_part = b2m.character.build_part(b2m.BodyParams.female_anime(), "head")
            head_scene = SceneModel(parts=[head_part])
            unwrap_uv_scene(head_scene, tex_size=512, rebake=False)
            uv_stats = inspect_uv_part(head_scene.parts[0])
            self.assertEqual(uv_stats["flipped_uv_tris"], 0)
            self.assertEqual(uv_stats["out_of_bounds_verts"], 0)

            # 4view_horiz & 4view_head guide layouts + occluder_margin_px projection
            g_horiz = b2m.hybrid.render_ortho_guides(scene.model, root / "gh", layout="4view_horiz", tile_res=128)
            self.assertTrue(g_horiz["ok"])
            self.assertEqual(len(g_horiz["calibration"].view_specs), 4)
            g_head = b2m.hybrid.render_ortho_guides(scene.model, root / "ghead", layout="4view_head", tile_res=128)
            self.assertTrue(g_head["ok"])
            self.assertEqual(len(g_head["calibration"].view_specs), 4)

            proj_guard = b2m.hybrid.project_multiview_to_mesh(
                scene.clone().model,
                g_horiz["calibration"],
                albedo_sheet=g_horiz["paths"]["clay"],
                tex_size=128,
                occluder_margin_px=4,
            )
            self.assertTrue(proj_guard["ok"])

            # Dry-run hybrid guided generation for both modes
            for mode in ("project", "fuse"):
                plan = b2m.hybrid.run_hybrid_guided_generation(
                    guide_mesh_path=scene.model,
                    prompt="brushed steel relic",
                    out_dir=root / f"dry_{mode}",
                    mode=mode,
                    preset_name="standard",
                    dry_run=True,
                    quiet=True,
                )
                self.assertTrue(plan["ok"])
                self.assertTrue(plan["dry_run"])
                self.assertEqual(plan["mode"], mode)
                self.assertIn("albedo_prompt", plan["prompts"])
                self.assertEqual(plan["generate_depth"], mode == "fuse")


class TestFluentSdkAndMeshToolkit(unittest.TestCase):
    """Verify b2m.Mesh, b2m.Scene, b2m.Studio, and core mesh_toolkit operations."""

    def test_mesh_toolkit_full_chain(self) -> None:
        sph = b2m.cad.sphere(0.5, segs=24, rings=14)
        mesh = b2m.Mesh(sph.to_mesh_part(name="orb"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # Inspect, clean, smooth, sculpt, symmetry
            ins = mesh.inspect()
            self.assertTrue(ins["watertight"])
            mesh.clean(remove_floaters=True, fix_folds=True)
            mesh.smooth(iterations=2, mode="taubin", preserve_creases_deg=45.0)
            mesh.sculpt("push", sphere=(0.0, 0.45, 0.0, 0.25), falloff=0.05, amount=0.015)
            mesh.symmetry(axis="x", source="+", blend=1.0)

            # Clip + fill_holes
            clipped = mesh.clone(name="orb_clip")
            clipped.clip(y_range=(0.35, 1.0))
            self.assertFalse(clipped.inspect()["watertight"])
            clipped.fill_holes(max_edges=128)
            self.assertTrue(clipped.inspect()["watertight"])

            # Decimate
            dec = mesh.clone(name="orb_dec")
            before_tris = dec.triangles
            dec.decimate(target_tris=max(80, before_tris // 2), preserve_seams=True)
            self.assertLess(dec.triangles, before_tris)

            # All-quad retopo + quad OBJ export
            qobj = root / "orb_quads.obj"
            ret = mesh.clone(name="orb_quad")
            ret.retopo(target_quads=240, all_quad=True, quad_obj_path=qobj)
            self.assertTrue(qobj.is_file())
            self.assertGreater(ret.triangles, 0)

            # UV unwrap + texture harmonic inpainting + material + transform + probe + render + save/load
            ret.uv_unwrap(angle_threshold_deg=48.0, tex_size=256, margin_px=4, rebake=False)
            uv_info = ret.uv_inspect()
            self.assertTrue(uv_info["has_uv"])
            self.assertGreater(uv_info["uv_islands"], 0)

            # Seed an albedo PNG so texture grading & regional harmonic inpainting run end-to-end
            ret.material_data.set_albedo_rgb(np.full((128, 128, 3), (180, 120, 90), dtype=np.uint8))
            ret.material_data.set_normal_rgb(np.full((128, 128, 3), (128, 128, 255), dtype=np.uint8))
            ret.texture(
                brightness=1.05,
                contrast=1.02,
                inpaint_region=RegionSpec(sphere=(0.0, 0.0, 0.5, 0.22)),
                inpaint_iters=20,
            )
            ret.material(metallic=0.4, roughness=0.35, normal_scale=1.1)
            ret.transform(ground=True, center_xz=True, normalize_height=1.0)
            self.assertAlmostEqual(float(ret.bbox[0][1]), 0.0, places=3)

            prb = ret.probe(point=(0.0, 0.5, 0.8))
            self.assertTrue(prb["ok"])

            png_path = root / "orb_turn.png"
            glb_path = root / "orb_out.glb"
            ret.render(png_path, mode="turntable", res=192, shade="pbr")
            ret.save(glb_path)
            self.assertTrue(png_path.is_file())
            self.assertTrue(glb_path.is_file())

            reloaded = b2m.Scene.load(glb_path)
            self.assertEqual(len(reloaded), 1)
            self.assertEqual(reloaded.part(0).triangles, ret.triangles)

    def test_studio_dry_runs(self) -> None:
        studio = b2m.Studio(provider="gemini", preset="draft", quiet=True)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_gen = studio.generate("a bronze cube", root / "g", dry_run=True)
            self.assertTrue(p_gen["ok"] and p_gen["dry_run"])

            p_char = studio.generate_character("stylized hero", root / "c", dry_run=True)
            self.assertTrue(p_char["ok"] and p_char["dry_run"])

            box_mesh = b2m.Mesh(b2m.cad.box(0.5).to_mesh_part(name="cube"))
            p_paint = studio.paint_mesh(box_mesh, "painted iron cube", root / "p", mode="project", dry_run=True)
            self.assertTrue(p_paint["ok"] and p_paint["dry_run"])


class TestCliSmokeJson(unittest.TestCase):
    """Verify CLI --json contracts across version, cad, char, hybrid, and gen --guide-mesh."""

    def test_cli_version_and_char_presets(self) -> None:
        r_ver = _run_cli("--version")
        self.assertEqual(r_ver.returncode, 0, r_ver.stderr)
        self.assertIn("1.0.0", r_ver.stdout)

        r_pre = _run_cli("char", "presets", "--json")
        self.assertEqual(r_pre.returncode, 0, r_pre.stderr + r_pre.stdout)
        data = json.loads(r_pre.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["hair_styles"]), 8)
        self.assertEqual(len(data["outfit_sets"]), 7)
        self.assertEqual(len(data["wing_styles"]), 5)

    def test_cli_cad_hybrid_and_guided_gen(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            box_glb = root / "box.glb"

            r_box = _run_cli("cad", "box", "--sx", "0.6", "--sy", "0.6", "--sz", "0.6", "-o", str(box_glb), "--json")
            self.assertEqual(r_box.returncode, 0, r_box.stderr + r_box.stdout)
            box_data = json.loads(r_box.stdout)
            self.assertTrue(box_data["ok"])
            self.assertTrue(box_data["stats"]["is_closed"])
            self.assertTrue(box_glb.is_file())

            r_guides = _run_cli(
                "hybrid", "guides", str(box_glb),
                "--out", str(root / "guides"),
                "--layout", "4view",
                "--tile-res", "128",
                "--json",
            )
            self.assertEqual(r_guides.returncode, 0, r_guides.stderr + r_guides.stdout)
            g_data = json.loads(r_guides.stdout)
            self.assertTrue(g_data["ok"])
            self.assertIn("paths", g_data)

            r_hp = _run_cli(
                "hybrid", "paint", str(box_glb), "etched brass cube",
                "--out", str(root / "hp"),
                "--mode", "project",
                "--preset", "draft",
                "--dry-run", "--json",
            )
            self.assertEqual(r_hp.returncode, 0, r_hp.stderr + r_hp.stdout)
            hp_data = json.loads(r_hp.stdout)
            self.assertTrue(hp_data["ok"])
            self.assertTrue(hp_data["dry_run"])
            self.assertEqual(hp_data["mode"], "project")

            r_gen = _run_cli(
                "gen", "etched brass cube",
                "--guide-mesh", str(box_glb),
                "--hybrid-mode", "fuse",
                "--preset", "draft",
                "--out", str(root / "gen_guided"),
                "--dry-run", "--json",
            )
            self.assertEqual(r_gen.returncode, 0, r_gen.stderr + r_gen.stdout)
            gen_data = json.loads(r_gen.stdout)
            self.assertTrue(gen_data["ok"])
            self.assertTrue(gen_data["dry_run"])
            self.assertEqual(gen_data["mode"], "fuse")

            r_hc = _run_cli(
                "hybrid", "character",
                "stylized anime valkyrie knight girl",
                "--preset", "female_anime",
                "--hair", "braided_long",
                "--outfit", "valkyrie_armor",
                "--crown",
                "--quality", "ultra-4k",
                "--out", str(root / "hc"),
                "--dry-run", "--json",
            )
            self.assertEqual(r_hc.returncode, 0, r_hc.stderr + r_hc.stdout)
            hc_data = json.loads(r_hc.stdout)
            self.assertTrue(hc_data["ok"])
            self.assertTrue(hc_data["dry_run"])
            self.assertEqual(hc_data["mode"], "hybrid_character")
            self.assertEqual(hc_data["api_calls"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
