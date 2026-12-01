#!/usr/bin/env python3
"""Post-Bake CFD Verification & Showcase Renderer for the 120 m Curved Concrete Canal.

Runs via host Python (spawning one persistent-data Cycles OptiX Blender session to extract
curvilinear CFD telemetry from baked FLIP `fluid_surface` meshes and render showcase stills +
progression frames, then plotting the 2x2 flow progression montage and 4-panel hydraulic
validation chart with matplotlib/PIL, ensuring every image is < 1.8 MiB).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import bpy  # type: ignore
except ImportError:
    bpy = None

import bake_and_render  # noqa: E402
import design_curved_canal as dcc  # noqa: E402
import gpu_setup  # noqa: E402


MAX_PNG_BYTES = 1_750_000  # strictly < 1.8 MiB artifact guardrail


def _cli_argv() -> list[str]:
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return sys.argv[1:] if bpy is None else []


def _shrink_png_under_limit(png_path: Path, max_bytes: int = MAX_PNG_BYTES) -> int:
    if not png_path.is_file():
        return 0
    size = png_path.stat().st_size
    if size <= max_bytes:
        return size
    try:
        from PIL import Image  # type: ignore

        with Image.open(png_path) as im:
            im = im.convert("RGB")
            for scale in (0.90, 0.80, 0.70, 0.60):
                w = max(640, int(im.width * scale))
                h = max(360, int(im.height * scale))
                resized = im.resize((w, h), Image.Resampling.LANCZOS)
                resized.save(png_path, format="PNG", optimize=True, compress_level=9)
                if png_path.stat().st_size <= max_bytes:
                    break
    except Exception:
        pass
    return png_path.stat().st_size


# ---------------------------------------------------------------------------
# Blender-side CFD extraction + multi-camera GPU rendering
# ---------------------------------------------------------------------------

def _create_velocity_attribute_material() -> Any:
    """Create material coloring fluid_surface by FLIP Fluids `flip_speed` attribute (0..2.5 m/s)."""
    mat = bpy.data.materials.get("Canal_Water_Velocity")
    if mat is None:
        mat = bpy.data.materials.new(name="Canal_Water_Velocity")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new(type="ShaderNodeOutputMaterial")
    out.location = (620, 0)

    bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (340, 0)
    dcc._set_bsdf_input(bsdf, ("Roughness",), 0.30)

    attr = nt.nodes.new(type="ShaderNodeAttribute")
    attr.location = (-360, 0)
    attr.attribute_name = "flip_speed"

    map_r = nt.nodes.new(type="ShaderNodeMapRange")
    map_r.location = (-140, 0)
    map_r.clamp = True
    map_r.inputs["From Min"].default_value = 0.0
    map_r.inputs["From Max"].default_value = 2.5

    ramp = nt.nodes.new(type="ShaderNodeValToRGB")
    ramp.location = (80, 0)
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.08, 0.12, 0.45, 1.0)
    cr.elements[1].position = 1.0
    cr.elements[1].color = (0.95, 0.20, 0.08, 1.0)
    e1 = cr.elements.new(0.35)
    e1.color = (0.05, 0.58, 0.85, 1.0)
    e2 = cr.elements.new(0.68)
    e2.color = (0.20, 0.85, 0.42, 1.0)
    e3 = cr.elements.new(0.85)
    e3.color = (0.98, 0.84, 0.14, 1.0)

    nt.links.new(attr.outputs["Fac"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _find_fluid_surface_object() -> Optional[Any]:
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name.lower().startswith("fluid_surface"):
            return obj
    return None


def _extract_frame_mesh_arrays(
    depsgraph: Any,
    surf_obj: Any,
    design: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (s, n_lat, z_rel, speed) arrays for all vertices of fluid_surface."""
    obj_eval = surf_obj.evaluated_get(depsgraph)
    mesh = getattr(obj_eval, "data", None)
    if mesh is None or len(mesh.vertices) == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty

    n_v = len(mesh.vertices)
    coords = np.empty(n_v * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    pts = coords.reshape((-1, 3)).astype(np.float64)
    mat = np.array(obj_eval.matrix_world, dtype=np.float64)
    world_pts = pts @ mat[:3, :3].T + mat[:3, 3]

    s_arr, n_arr, z_rel = dcc.world_to_curvilinear(world_pts, design)

    speeds = np.full(n_v, np.nan, dtype=np.float64)
    attr_speed = mesh.attributes.get("flip_speed") if hasattr(mesh, "attributes") else None
    if attr_speed is not None and len(attr_speed.data) == n_v:
        sp_buf = np.empty(n_v, dtype=np.float32)
        attr_speed.data.foreach_get("value", sp_buf)
        speeds = sp_buf.astype(np.float64)
    else:
        attr_vel = mesh.attributes.get("flip_velocity") if hasattr(mesh, "attributes") else None
        if attr_vel is not None and len(attr_vel.data) == n_v:
            v_buf = np.empty(n_v * 3, dtype=np.float32)
            attr_vel.data.foreach_get("vector", v_buf)
            speeds = np.linalg.norm(v_buf.reshape((-1, 3)).astype(np.float64), axis=1)

    return s_arr, n_arr, z_rel, speeds


def _compute_longitudinal_profile(
    s_arr: np.ndarray,
    z_rel: np.ndarray,
    speeds: np.ndarray,
    length_m: float,
    bin_width_m: float = 4.0,
) -> list[dict[str, Any]]:
    edges = np.arange(0.0, length_m + 0.01, bin_width_m)
    profile: list[dict[str, Any]] = []
    valid_sp = np.isfinite(speeds)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (s_arr >= lo) & (s_arr < hi)
        cnt = int(mask.sum())
        if cnt < 20:
            profile.append(
                {
                    "s_mid_m": round(float(0.5 * (lo + hi)), 2),
                    "vertex_count": cnt,
                    "depth_p95_m": None,
                    "depth_median_m": None,
                    "speed_mean_m_s": None,
                }
            )
            continue
        sp_mask = mask & valid_sp
        profile.append(
            {
                "s_mid_m": round(float(0.5 * (lo + hi)), 2),
                "vertex_count": cnt,
                "depth_p95_m": round(float(np.percentile(z_rel[mask], 95.0)), 4),
                "depth_median_m": round(float(np.median(z_rel[mask])), 4),
                "speed_mean_m_s": round(float(np.mean(speeds[sp_mask])), 4) if sp_mask.any() else None,
            }
        )
    return profile


def _blender_internal_analyze_and_render(args: argparse.Namespace) -> int:
    design = json.loads(Path(args.design_json).read_text(encoding="utf-8"))
    gpu_setup.ensure_flip_fluids_enabled(verbose=True)
    scene = bpy.context.scene
    _, dprops = bake_and_render._get_domain_props(scene)
    if dprops is not None:
        if args.cache_dir:
            dprops.cache.cache_directory = os.path.abspath(args.cache_dir)
        if hasattr(dprops, "render") and hasattr(dprops.render, "viewport_display"):
            try:
                dprops.render.viewport_display = "DISPLAY_FINAL"
            except Exception:
                pass
        bake_and_render._initialize_flip_mesh_cache(dprops)

    bake_and_render.hide_flip_helper_objects(scene)
    gpu_setup.configure_render(
        scene,
        engine="CYCLES",
        compute_type="AUTO",
        include_cpu=False,
        persistent_data=True,
        use_denoising=True,
        denoiser="AUTO",
        use_adaptive_sampling=True,
        samples=int(args.samples),
        adaptive_threshold=0.02,
        use_texture_cache=True,
        verbose=True,
    )
    scene.render.resolution_x = int(args.res_x)
    scene.render.resolution_y = int(args.res_y)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    align = design["alignment"]
    sec = design["section"]
    hyd = design["hydraulics"]
    l_tot = float(align["total_length_m"])
    half_crest = 0.5 * float(sec["crest_inner_width_m"])
    fps_phys = float(dprops.simulation.frame_rate_custom) if dprops is not None else 2.0
    frame_end = int(args.frame_end if args.frame_end else scene.frame_end)
    steady_frame = int(args.steady_frame if args.steady_frame else max(1, frame_end - 5))

    water_mat = bpy.data.materials.get("Canal_Water") or bpy.data.materials.get("Water")

    def _ensure_surface_mat(target_mat: Any) -> None:
        so = _find_fluid_surface_object()
        if so is None or target_mat is None:
            return
        if len(so.data.materials) == 0:
            so.data.materials.append(target_mat)
        elif so.data.materials[0] != target_mat:
            so.data.materials[0] = target_mat
        so.data.update()

    def load_frame(f: int) -> None:
        scene.frame_set(int(f))
        if dprops is not None and hasattr(dprops, "mesh_cache"):
            sc = getattr(dprops.mesh_cache, "surface", None)
            if sc is not None and hasattr(sc, "load_frame"):
                try:
                    sc.load_frame(int(f), True)
                except Exception:
                    pass
        _ensure_surface_mat(water_mat)
        bake_and_render._tag_flip_meshes_updated(scene)
        bpy.context.view_layer.update()

    # 1. Sample frames across simulation for wetting front advance & leakage telemetry
    sample_frames = sorted(set(list(range(1, frame_end + 1, 5)) + [20, 60, 100, steady_frame, frame_end]))
    sample_frames = [f for f in sample_frames if 1 <= f <= frame_end]

    front_series: list[dict[str, Any]] = []
    steady_metrics: dict[str, Any] = {}
    steady_npz_saved = False

    for f in sample_frames:
        load_frame(f)
        surf_obj = _find_fluid_surface_object()
        t_phys = float(f) / max(fps_phys, 1e-6)
        if surf_obj is None or len(surf_obj.data.vertices) == 0:
            front_series.append(
                {
                    "frame": f,
                    "time_s": round(t_phys, 2),
                    "vertex_count": 0,
                    "s_front_p98_m": 0.0,
                    "s_analytical_manning_m": round(min(l_tot, hyd["manning_velocity_m_s"] * t_phys), 3),
                }
            )
            continue

        depsgraph = bpy.context.evaluated_depsgraph_get()
        s_arr, n_arr, z_rel, speeds = _extract_frame_mesh_arrays(depsgraph, surf_obj, design)
        in_canal = (s_arr >= -1.0) & (s_arr <= l_tot + 1.5)
        leaked = (np.abs(n_arr) > (half_crest + 0.6)) | (z_rel < -0.35)
        leak_pct = float(100.0 * leaked.sum() / max(1, len(s_arr)))
        s_front_p98 = float(np.percentile(s_arr[in_canal], 98.0)) if in_canal.any() else 0.0
        s_front_p95 = float(np.percentile(s_arr[in_canal], 95.0)) if in_canal.any() else 0.0
        valid_sp = speeds[np.isfinite(speeds)]

        front_series.append(
            {
                "frame": f,
                "time_s": round(t_phys, 2),
                "vertex_count": int(len(s_arr)),
                "s_front_p98_m": round(s_front_p98, 3),
                "s_front_p95_m": round(s_front_p95, 3),
                "s_analytical_manning_m": round(min(l_tot, hyd["manning_velocity_m_s"] * t_phys), 3),
                "mean_speed_m_s": round(float(valid_sp.mean()), 4) if len(valid_sp) else None,
                "leak_pct": round(leak_pct, 4),
            }
        )

        if f == steady_frame:
            apex_s = float(align["bend_apex_s_m"])
            apex_mask = (s_arr >= apex_s - 5.0) & (s_arr <= apex_s + 5.0) & (z_rel > 0.05)
            outer_mask = apex_mask & (n_arr > 1.2)
            inner_mask = apex_mask & (n_arr < -1.2)

            z_outer_p95 = float(np.percentile(z_rel[outer_mask], 95.0)) if outer_mask.sum() >= 20 else None
            z_inner_p95 = float(np.percentile(z_rel[inner_mask], 95.0)) if inner_mask.sum() >= 20 else None
            dh_sim = (
                round(z_outer_p95 - z_inner_p95, 4)
                if (z_outer_p95 is not None and z_inner_p95 is not None)
                else None
            )

            reach_mask = (s_arr >= 10.0) & (s_arr <= l_tot - 5.0) & (z_rel > 0.05)
            core_sp = speeds[reach_mask & np.isfinite(speeds)]
            long_profile = _compute_longitudinal_profile(s_arr, z_rel, speeds, l_tot, bin_width_m=4.0)
            depth_vals = [b["depth_p95_m"] for b in long_profile if b["depth_p95_m"] is not None and 10.0 <= b["s_mid_m"] <= l_tot - 8.0]

            # Cross-section profile bins at bend apex s in [55, 65]
            n_bins = np.linspace(-half_crest, half_crest, 25)
            bend_xsec: list[dict[str, Any]] = []
            for nlo, nhi in zip(n_bins[:-1], n_bins[1:]):
                bm = apex_mask & (n_arr >= nlo) & (n_arr < nhi)
                if bm.sum() >= 5:
                    sp_bm = speeds[bm & np.isfinite(speeds)]
                    bend_xsec.append(
                        {
                            "n_mid_m": round(float(0.5 * (nlo + nhi)), 3),
                            "z_p95_m": round(float(np.percentile(z_rel[bm], 95.0)), 4),
                            "speed_mean_m_s": round(float(sp_bm.mean()), 4) if len(sp_bm) else None,
                        }
                    )

            steady_metrics = {
                "frame": f,
                "time_s": round(t_phys, 2),
                "vertex_count": int(len(s_arr)),
                "leak_pct": round(leak_pct, 4),
                "reach_mean_depth_p95_m": round(float(np.mean(depth_vals)), 4) if depth_vals else None,
                "reach_median_depth_p95_m": round(float(np.median(depth_vals)), 4) if depth_vals else None,
                "core_mean_speed_m_s": round(float(np.mean(core_sp)), 4) if len(core_sp) else None,
                "core_p90_speed_m_s": round(float(np.percentile(core_sp, 90.0)), 4) if len(core_sp) else None,
                "bend_outer_depth_p95_m": round(z_outer_p95, 4) if z_outer_p95 is not None else None,
                "bend_inner_depth_p95_m": round(z_inner_p95, 4) if z_inner_p95 is not None else None,
                "bend_superelevation_sim_m": dh_sim,
                "bend_superelevation_theory_m": hyd["bend_superelevation_total_m"],
                "longitudinal_profile": long_profile,
                "bend_apex_cross_section": bend_xsec,
            }

            # Downsample world XY for lightweight plan footprint overlay
            step = max(1, len(s_arr) // 25000)
            obj_eval = surf_obj.evaluated_get(depsgraph)
            mesh_ev = obj_eval.data
            coords_ev = np.empty(len(mesh_ev.vertices) * 3, dtype=np.float32)
            mesh_ev.vertices.foreach_get("co", coords_ev)
            mat_w = np.array(obj_eval.matrix_world, dtype=np.float64)
            w_pts = coords_ev.reshape((-1, 3)).astype(np.float64) @ mat_w[:3, :3].T + mat_w[:3, 3]
            np.savez_compressed(
                out_dir / "steady_frame_samples.npz",
                x=w_pts[::step, 0].astype(np.float32),
                y=w_pts[::step, 1].astype(np.float32),
                z_rel=z_rel[::step].astype(np.float32),
                speed=speeds[::step].astype(np.float32),
            )
            steady_npz_saved = True

    # 2. Render 4 Progression Stills at frames [20, 60, 100, steady_frame] using Cam_Aerial_Overview
    cam_aerial = bpy.data.objects.get("Cam_Aerial_Overview")
    prog_frames = [20, 60, 100, steady_frame]
    prog_files: list[dict[str, Any]] = []
    if cam_aerial is not None:
        scene.camera = cam_aerial
        for pf in prog_frames:
            if pf > frame_end:
                continue
            load_frame(pf)
            out_p = out_dir / f"prog_f{pf:03d}.png"
            scene.render.filepath = str(out_p)
            bpy.ops.render.render(write_still=True)
            b = _shrink_png_under_limit(out_p)
            prog_files.append({"frame": pf, "time_s": round(pf / fps_phys, 2), "path": str(out_p), "bytes": b})
            print(f"[analyze] Rendered progression frame {pf} -> {out_p.name} ({b} B)", flush=True)

    # 3. Render 4 Showcase Stills at steady_frame
    load_frame(steady_frame)
    surf_obj = _find_fluid_surface_object()
    orig_water_mat = surf_obj.data.materials[0] if (surf_obj and len(surf_obj.data.materials) > 0) else bpy.data.materials.get("Canal_Water")
    vel_mat = _create_velocity_attribute_material()

    showcase_specs = [
        ("Cam_Aerial_Overview", "view_aerial_overview.png", False),
        ("Cam_Bend_Closeup", "view_bend_closeup.png", False),
        ("Cam_Upstream_Approach", "view_upstream_approach.png", False),
        ("Cam_Top_Plan", "view_top_plan_velocity.png", True),
    ]
    showcase_results: dict[str, Any] = {}
    for cam_name, fname, use_vel_shader in showcase_specs:
        cam_obj = bpy.data.objects.get(cam_name)
        if cam_obj is None:
            continue
        if surf_obj is not None:
            target_m = vel_mat if use_vel_shader else orig_water_mat
            if target_m is not None:
                if len(surf_obj.data.materials) == 0:
                    surf_obj.data.materials.append(target_m)
                else:
                    surf_obj.data.materials[0] = target_m
                surf_obj.data.update()
        scene.camera = cam_obj
        out_p = out_dir / fname
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        b = _shrink_png_under_limit(out_p)
        showcase_results[fname] = {"camera": cam_name, "velocity_shader": use_vel_shader, "path": str(out_p), "bytes": b}
        print(f"[analyze] Rendered {fname} ({cam_name}) -> {b} B", flush=True)

    # Restore original water shader before exiting
    if surf_obj is not None and orig_water_mat is not None and len(surf_obj.data.materials) > 0:
        surf_obj.data.materials[0] = orig_water_mat

    cfd_report = {
        "design_reference": {
            "total_length_m": align["total_length_m"],
            "bend_radius_m": align["bend_radius_m"],
            "bed_slope": align["bed_slope"],
            "manning_n": sec["manning_n"],
            "normal_depth_m": sec["normal_depth_m"],
            "critical_depth_m": hyd["critical_depth_m"],
            "manning_velocity_m_s": hyd["manning_velocity_m_s"],
            "design_discharge_m3_s": hyd["design_discharge_m3_s"],
            "bend_superelevation_theory_m": hyd["bend_superelevation_total_m"],
        },
        "steady_frame": steady_metrics,
        "wetting_front_series": front_series,
        "progression_stills": prog_files,
        "showcase_stills": showcase_results,
        "steady_npz_saved": steady_npz_saved,
    }
    cfd_path = out_dir / "canal_cfd_validation.json"
    cfd_path.write_text(json.dumps(cfd_report, indent=2), encoding="utf-8")
    print(f"[analyze] Wrote CFD validation report -> {cfd_path}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Host-side Charts & Progression Montage (< 1.8 MiB)
# ---------------------------------------------------------------------------

def build_progression_montage(out_dir: Path, cfd_report: dict[str, Any]) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    progs = cfd_report.get("progression_stills", [])
    front_map = {item["frame"]: item for item in cfd_report.get("wetting_front_series", [])}

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.0), dpi=140)
    fig.patch.set_facecolor("#11161f")
    fig.suptitle(
        "FLIP Fluids v1.8.9 — 120 m Curved Concrete Trapezoidal Canal Flow Progression (Rc = 20 m, S0 = 1:2000, n = 0.013)",
        fontsize=13.5,
        fontweight="bold",
        color="#f1f5f9",
        y=0.97,
    )

    for ax, item in zip(axes.flat, progs[:4]):
        p = Path(item["path"])
        if not p.is_file():
            p = out_dir / p.name
        if p.is_file():
            ax.imshow(mpimg.imread(str(p)))
        f = item["frame"]
        fm = front_map.get(f, {})
        sf = fm.get("s_front_p98_m", 0.0)
        ax.set_title(
            f"Frame {f:03d}  (t = {item['time_s']:.1f} s)  |  Front Station s = {sf:.1f} m / 120.0 m",
            fontsize=11,
            color="#e2e8f0",
            pad=7,
        )
        ax.axis("off")

    for ax in axes.flat[len(progs):]:
        ax.axis("off")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_png = out_dir / "canal_flow_progression.png"
    fig.savefig(str(out_png), dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    _shrink_png_under_limit(out_png)
    return out_png


def build_validation_chart(out_dir: Path, design: dict[str, Any], cfd_report: dict[str, Any]) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    align = design["alignment"]
    sec = design["section"]
    hyd = design["hydraulics"]
    steady = cfd_report.get("steady_frame", {})
    front_series = cfd_report.get("wetting_front_series", [])

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9.5)
        for spine in ax.spines.values():
            spine.set_color("#475569")

    fig.suptitle(
        "120 m Curved Concrete Trapezoidal Canal — Hydraulic Design (Manning) & FLIP Fluids v1.8.9 CFD Validation",
        fontsize=14,
        fontweight="bold",
        color="#f8fafc",
        y=0.98,
    )

    # Panel A: Plan Alignment + Steady Water Footprint
    ax_a = axes[0, 0]
    s_grid = np.linspace(0.0, float(align["total_length_m"]), 241)
    hw_crest = 0.5 * float(sec["crest_inner_width_m"])
    c_xy = []
    l_edge = []
    r_edge = []
    for s in s_grid:
        pos, _, n_left = dcc.eval_centerline(float(s), design)
        c_xy.append([pos[0], pos[1]])
        l_edge.append([pos[0] + hw_crest * n_left[0], pos[1] + hw_crest * n_left[1]])
        r_edge.append([pos[0] - hw_crest * n_left[0], pos[1] - hw_crest * n_left[1]])
    c_xy = np.asarray(c_xy)
    l_edge = np.asarray(l_edge)
    r_edge = np.asarray(r_edge)

    npz_path = out_dir / "steady_frame_samples.npz"
    if npz_path.is_file():
        npz = np.load(npz_path)
        sc = ax_a.scatter(
            npz["x"],
            npz["y"],
            c=np.clip(npz["speed"], 0.0, 2.5),
            cmap="turbo",
            s=1.0,
            alpha=0.55,
            vmin=0.0,
            vmax=2.5,
            label="Simulated fluid speed (m/s)",
        )
        cb = fig.colorbar(sc, ax=ax_a, fraction=0.046, pad=0.03)
        cb.set_label("FLIP Speed (m/s)", color="#cbd5e1", fontsize=9)
        cb.ax.tick_params(colors="#cbd5e1", labelsize=8)

    ax_a.plot(l_edge[:, 0], l_edge[:, 1], color="#e2e8f0", lw=1.6, label="Concrete crest (10.8 m)")
    ax_a.plot(r_edge[:, 0], r_edge[:, 1], color="#e2e8f0", lw=1.6)
    ax_a.plot(c_xy[:, 0], c_xy[:, 1], "--", color="#fbbf24", lw=1.2, label="Centerline (L=120 m)")
    ax_a.scatter([0.0], [0.0], color="#f43f5e", s=45, zorder=5)
    ax_a.plot([0.0, 0.0], [0.0, float(align["bend_radius_m"])], ":", color="#f43f5e", lw=1.6)
    ax_a.text(1.5, 10.0, f"Rc = {align['bend_radius_m']:.0f} m\n(90° central bend)", color="#fda4af", fontsize=9, fontweight="bold")
    ax_a.set_aspect("equal", adjustable="datalim")
    ax_a.set_title("A. Plan Alignment (L = 120 m, Rc = 20 m) & Steady Flow Footprint", color="#f1f5f9", fontsize=11, pad=8)
    ax_a.set_xlabel("X (m)", color="#cbd5e1")
    ax_a.set_ylabel("Y (m)", color="#cbd5e1")
    ax_a.grid(True, alpha=0.2, color="#94a3b8")
    ax_a.legend(loc="lower center", fontsize=8, framealpha=0.85, facecolor="#0f172a", labelcolor="#f1f5f9")

    # Panel B: Concrete Trapezoidal Cross-Section
    ax_b = axes[0, 1]
    b = float(sec["bottom_width_m"])
    z = float(sec["side_slope_h_to_1v"])
    yn = float(sec["normal_depth_m"])
    ht = float(sec["total_inner_depth_m"])
    tl = float(sec["lining_thickness_m"])
    wb = float(sec["berm_width_m"])
    hb = 0.5 * b
    hc = hb + z * ht
    ho = hc + wb
    tw = 0.5 * float(sec["water_top_width_m"])
    t_hor = tl * math.sqrt(1.0 + z * z)

    # Outer concrete polygon
    conc_x = [-ho, -hc, -hb, hb, hc, ho, ho, hc + t_hor, hb + t_hor - tl * z, -(hb + t_hor - tl * z), -hc - t_hor, -ho, -ho]
    conc_z = [ht, ht, 0.0, 0.0, ht, ht, ht - 0.25, ht - 0.25, -tl, -tl, ht - 0.25, ht - 0.25, ht]
    ax_b.fill([-tw, tw, hb, -hb], [yn, yn, 0.0, 0.0], color="#0ea5e9", alpha=0.45, label=f"Water prism (yn={yn:.2f} m, Q={hyd['design_discharge_m3_s']:.2f} m³/s)")
    ax_b.plot([-tw, tw], [yn, yn], color="#38bdf8", lw=2.0)
    ax_b.fill(conc_x, conc_z, color="#94a3b8", edgecolor="#e2e8f0", lw=1.4, label=f"M15 Concrete lining ({tl*1000:.0f} mm, n={sec['manning_n']})")
    ax_b.axhline(hyd["critical_depth_m"], color="#f59e0b", ls="--", lw=1.4, label=f"Critical depth yc={hyd['critical_depth_m']:.2f} m (Fr={hyd['froude_number']:.2f})")
    ax_b.annotate("", xy=(0, yn), xytext=(0, ht), arrowprops=dict(arrowstyle="<->", color="#a7f3d0", lw=1.4))
    ax_b.text(0.25, 0.5 * (yn + ht), f"Freeboard\nFb={sec['freeboard_m']:.2f} m", color="#a7f3d0", fontsize=8.5, va="center")
    ax_b.text(-1.2, 0.45, f"B = {b:.1f} m\nz = {z:.1f}H:1V\nS0 = {align['bed_slope_ratio']}", color="#f8fafc", fontsize=9, fontweight="bold")
    ax_b.set_xlim(-ho - 0.5, ho + 0.5)
    ax_b.set_ylim(-0.45, ht + 0.65)
    ax_b.set_title("B. Trapezoidal Concrete Cross-Section (IS 3873 / IS 7112)", color="#f1f5f9", fontsize=11, pad=8)
    ax_b.set_xlabel("Lateral Offset n (m)", color="#cbd5e1")
    ax_b.set_ylabel("Height Above Invert (m)", color="#cbd5e1")
    ax_b.grid(True, alpha=0.2, color="#94a3b8")
    ax_b.legend(loc="upper right", fontsize=8, framealpha=0.85, facecolor="#0f172a", labelcolor="#f1f5f9")

    # Panel C: Longitudinal Depth Profile & Wetting Front
    ax_c = axes[1, 0]
    prof = [p for p in steady.get("longitudinal_profile", []) if p["depth_p95_m"] is not None]
    if prof:
        s_p = [p["s_mid_m"] for p in prof]
        d_p95 = [p["depth_p95_m"] for p in prof]
        d_med = [p["depth_median_m"] for p in prof]
        ax_c.plot(s_p, d_p95, "o-", color="#38bdf8", lw=2.0, ms=4, label="FLIP steady depth (95th pct)")
        ax_c.plot(s_p, d_med, "s--", color="#818cf8", lw=1.3, ms=3, alpha=0.85, label="FLIP median mesh height")
    ax_c.axhline(hyd["critical_depth_m"], color="#f59e0b", ls="--", lw=1.5, label=f"Critical depth yc = {hyd['critical_depth_m']:.2f} m")
    ax_c.axhline(sec["normal_depth_m"], color="#22c55e", ls="-.", lw=1.6, label=f"Manning normal depth yn = {sec['normal_depth_m']:.2f} m")
    ax_c.axvspan(align["bend_start_s_m"], align["bend_end_s_m"], color="#f43f5e", alpha=0.14, label="Rc = 20 m bend reach")
    ax_c.set_xlim(0.0, float(align["total_length_m"]))
    ax_c.set_ylim(0.0, float(sec["total_inner_depth_m"]))
    ax_c.set_title(f"C. Steady Longitudinal Depth Profile & Wetting Front (t = {steady.get('time_s', 0):.1f} s)", color="#f1f5f9", fontsize=11, pad=8)
    ax_c.set_xlabel("Chainage s (m)", color="#cbd5e1")
    ax_c.set_ylabel("Flow Depth Above Bed (m)", color="#cbd5e1")
    ax_c.grid(True, alpha=0.2, color="#94a3b8")
    ax_c.legend(loc="upper left", fontsize=7.8, framealpha=0.85, facecolor="#0f172a", labelcolor="#f1f5f9")

    if front_series:
        ax_ins = ax_c.inset_axes([0.55, 0.13, 0.42, 0.36])
        ax_ins.set_facecolor("#0f172a")
        t_vals = [item["time_s"] for item in front_series]
        s_sim_vals = [item["s_front_p98_m"] for item in front_series]
        s_ana_vals = [item["s_analytical_manning_m"] for item in front_series]
        ax_ins.plot(t_vals, s_sim_vals, "o-", color="#38bdf8", lw=1.6, ms=2.5, label="FLIP front")
        ax_ins.plot(t_vals, s_ana_vals, "--", color="#fbbf24", lw=1.3, label="Manning Vn*t")
        ax_ins.set_title("Wetting Front s(t)", color="#e2e8f0", fontsize=8.0, pad=3)
        ax_ins.set_xlabel("t (s)", color="#cbd5e1", fontsize=7.5)
        ax_ins.set_ylabel("s (m)", color="#cbd5e1", fontsize=7.5)
        ax_ins.tick_params(colors="#cbd5e1", labelsize=7)
        for sp in ax_ins.spines.values():
            sp.set_color("#64748b")
        ax_ins.grid(True, alpha=0.2, color="#94a3b8")
        ax_ins.legend(loc="lower right", fontsize=6.8, framealpha=0.85, facecolor="#0f172a", labelcolor="#f1f5f9")

    # Panel D: Bend Superelevation Cross-Section + Wetting Front Summary
    ax_d = axes[1, 1]
    xsec = steady.get("bend_apex_cross_section", [])
    if xsec:
        nx = [item["n_mid_m"] for item in xsec]
        nz = [item["z_p95_m"] for item in xsec]
        ax_d.plot(nx, nz, "o-", color="#22d3ee", lw=2.2, ms=4.5, label="FLIP surface @ bend apex (s=55..65 m)")
        # Linear fit showing transverse water slope
        if len(nx) >= 4:
            slope_fit, intercept = np.polyfit(nx, nz, 1)
            n_fit = np.linspace(min(nx), max(nx), 20)
            ax_d.plot(n_fit, slope_fit * n_fit + intercept, "--", color="#fb7185", lw=1.6, label="Transverse free-surface trend")

    ax_d.axhline(sec["normal_depth_m"], color="#22c55e", ls="-.", lw=1.3, label=f"Flat yn = {sec['normal_depth_m']:.2f} m")
    dh_sim = steady.get("bend_superelevation_sim_m")
    dh_th = hyd["bend_superelevation_total_m"]
    sp_core = steady.get("core_mean_speed_m_s")
    leak_pct = steady.get("leak_pct", 0.0)
    info_txt = (
        f"Manning Vn = {hyd['manning_velocity_m_s']:.3f} m/s\n"
        f"FLIP mean speed = {sp_core if sp_core is not None else 'n/a'} m/s\n"
        f"Bend Δh (theory) = {dh_th:.3f} m\n"
        f"Bend Δh (FLIP)   = {dh_sim if dh_sim is not None else 'n/a'} m\n"
        f"Wall leakage     = {leak_pct:.3f}%"
    )
    ax_d.text(
        0.03,
        0.95,
        info_txt,
        transform=ax_d.transAxes,
        va="top",
        fontsize=8.5,
        color="#f8fafc",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor="#475569", alpha=0.9),
    )
    ax_d.set_title("D. Bend Apex (Rc = 20 m) Transverse Surface & Superelevation", color="#f1f5f9", fontsize=11, pad=8)
    ax_d.set_xlabel("Lateral Offset n (m)  [Inner Bank < 0 | Outer Bank > 0]", color="#cbd5e1")
    ax_d.set_ylabel("Water Surface Height Above Invert (m)", color="#cbd5e1")
    ax_d.set_ylim(0.0, float(sec["total_inner_depth_m"]))
    ax_d.grid(True, alpha=0.2, color="#94a3b8")
    ax_d.legend(loc="lower right", fontsize=8, framealpha=0.85, facecolor="#0f172a", labelcolor="#f1f5f9")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_png = out_dir / "canal_hydraulics_validation.png"
    fig.savefig(str(out_png), dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    _shrink_png_under_limit(out_png)
    return out_png


def parse_args(argv: list[str]) -> argparse.Namespace:
    default_base = "/content/work/canal_120m" if os.path.isdir("/content") else os.path.abspath("./outputs/canal_120m")
    parser = argparse.ArgumentParser(description="Analyze baked canal FLIP flow and render showcase views.")
    parser.add_argument("--blender", default="")
    parser.add_argument("--blend", default=os.path.join(default_base, "canal_120m.blend"))
    parser.add_argument("--cache-dir", default=os.path.join(default_base, "flip_cache"))
    parser.add_argument("--design-json", default=os.path.join(default_base, "canal_hydraulic_design.json"))
    parser.add_argument("--out-dir", default=default_base)
    parser.add_argument("--frame-end", type=int, default=0)
    parser.add_argument("--steady-frame", type=int, default=0)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--res-x", type=int, default=1600)
    parser.add_argument("--res-y", type=int, default=900)
    parser.add_argument("--charts-only", action="store_true", help="Skip Blender and regenerate charts from JSON/PNGs")
    parser.add_argument("--internal-action", default="", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args(_cli_argv())
    if bpy is not None and args.internal_action == "analyze_and_render":
        return _blender_internal_analyze_and_render(args)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    design = json.loads(Path(args.design_json).read_text(encoding="utf-8"))

    if not args.charts_only:
        blender_bin = bake_and_render.find_blender_executable(args.blender)
        cmd = [
            blender_bin,
            "-b",
            "--python-exit-code",
            "1",
            str(Path(args.blend).resolve()),
            "-P",
            str(Path(__file__).resolve()),
            "--",
            "--internal-action",
            "analyze_and_render",
            "--cache-dir",
            str(Path(args.cache_dir).resolve()),
            "--design-json",
            str(Path(args.design_json).resolve()),
            "--out-dir",
            str(out_dir),
            "--frame-end",
            str(args.frame_end),
            "--steady-frame",
            str(args.steady_frame),
            "--samples",
            str(args.samples),
            "--res-x",
            str(args.res_x),
            "--res-y",
            str(args.res_y),
        ]
        print(f"[analyze] Launching Blender CFD analysis & showcase render: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    cfd_report = json.loads((out_dir / "canal_cfd_validation.json").read_text(encoding="utf-8"))
    montage_png = build_progression_montage(out_dir, cfd_report)
    chart_png = build_validation_chart(out_dir, design, cfd_report)
    print(f"[analyze] Generated montage: {montage_png} ({montage_png.stat().st_size} B)", flush=True)
    print(f"[analyze] Generated validation chart: {chart_png} ({chart_png.stat().st_size} B)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
