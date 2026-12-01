#!/usr/bin/env python3
"""Parametric 120 m Curved Concrete Trapezoidal Canal Designer & Blender 5.3 FLIP Fluids Scene Builder.

Computes steady uniform open-channel hydraulics (Modi & Seth Ch. 15 / IS 10430 / IS 3873 / IS 7112)
with Manning's formula for a concrete-lined trapezoidal canal (L = 120 m, central curve Rc = 20 m,
longitudinal bed slope S0 = 1:2000), and when invoked inside Blender 5.3 builds watertight manifold
canal geometry, FLIP Fluids v1.8.9 simulation objects, Cycles OptiX lighting, and 4 showcase cameras.

Usage:
  Pure Python hydraulic verification:
      python3 scripts/design_curved_canal.py --json-out outputs/canal_120m/canal_hydraulic_design.json
  Inside Blender 5.3:
      blender -b -P scripts/design_curved_canal.py -- \
          --blend-out /content/work/canal_120m/canal_120m.blend \
          --json-out /content/work/canal_120m/canal_hydraulic_design.json \
          --cache-dir /content/work/canal_120m/flip_cache
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import bmesh  # type: ignore
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore
except ImportError:
    bmesh = None
    bpy = None
    Vector = None


GRAVITY = 9.81
WATER_DENSITY = 1000.0
KINEMATIC_VISCOSITY_20C = 1.004e-6  # m^2/s


def _cli_argv() -> list[str]:
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return sys.argv[1:] if bpy is None else []


# ---------------------------------------------------------------------------
# 1. Open-Channel Hydraulic Design & Curvilinear Centerline Math
# ---------------------------------------------------------------------------

def trapezoidal_geometry(depth: float, bottom_width: float, side_slope: float) -> dict[str, float]:
    """Return area, wetted perimeter, hydraulic radius, top width, and hydraulic depth."""
    y = max(float(depth), 1e-9)
    b = float(bottom_width)
    z = float(side_slope)
    area = (b + z * y) * y
    wetted_p = b + 2.0 * y * math.sqrt(1.0 + z * z)
    hyd_r = area / wetted_p
    top_w = b + 2.0 * z * y
    hyd_d = area / top_w
    return {
        "area_m2": area,
        "wetted_perimeter_m": wetted_p,
        "hydraulic_radius_m": hyd_r,
        "top_width_m": top_w,
        "hydraulic_depth_m": hyd_d,
    }


def solve_critical_depth(discharge: float, bottom_width: float, side_slope: float) -> float:
    """Solve Q^2 / g = A(y)^3 / T(y) for critical depth yc using root-finding."""
    target = (float(discharge) ** 2) / GRAVITY

    def residual(y: float) -> float:
        g = trapezoidal_geometry(y, bottom_width, side_slope)
        return (g["area_m2"] ** 3) / g["top_width_m"] - target

    try:
        from scipy.optimize import brentq  # type: ignore

        return float(brentq(residual, 1e-4, 20.0, xtol=1e-12))
    except Exception:
        lo, hi = 1e-4, 20.0
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            if residual(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def compute_canal_hydraulics(
    *,
    length_m: float = 120.0,
    bend_radius_m: float = 20.0,
    bend_angle_deg: float = 90.0,
    bed_slope: float = 1.0 / 2000.0,
    manning_n: float = 0.013,
    bottom_width_m: float = 3.0,
    side_slope: float = 1.5,
    normal_depth_m: float = 1.80,
    lining_thickness_m: float = 0.10,
    berm_width_m: float = 1.50,
    bed_start_elev_m: float = 1.26,
) -> dict[str, Any]:
    """Compute complete open-channel hydraulic design & alignment parameters."""
    theta_rad = math.radians(float(bend_angle_deg))
    arc_len = float(bend_radius_m) * theta_rad
    if arc_len >= float(length_m):
        raise ValueError(
            f"Arc length ({arc_len:.2f} m) must be smaller than total canal length ({length_m:.2f} m)."
        )
    l_straight_1 = 0.5 * (float(length_m) - arc_len)
    l_straight_2 = l_straight_1

    sec = trapezoidal_geometry(normal_depth_m, bottom_width_m, side_slope)
    area = sec["area_m2"]
    wetted_p = sec["wetted_perimeter_m"]
    hyd_r = sec["hydraulic_radius_m"]
    top_w = sec["top_width_m"]
    hyd_d = sec["hydraulic_depth_m"]

    v_manning = (1.0 / manning_n) * (hyd_r ** (2.0 / 3.0)) * (bed_slope ** 0.5)
    discharge = area * v_manning
    chezy_c = (1.0 / manning_n) * (hyd_r ** (1.0 / 6.0))
    darcy_f = (8.0 * GRAVITY) / (chezy_c ** 2)
    froude = v_manning / math.sqrt(GRAVITY * hyd_d)
    y_crit = solve_critical_depth(discharge, bottom_width_m, side_slope)
    specific_energy = normal_depth_m + (v_manning ** 2) / (2.0 * GRAVITY)
    tau_0 = WATER_DENSITY * GRAVITY * hyd_r * bed_slope
    reynolds = v_manning * (4.0 * hyd_r) / KINEMATIC_VISCOSITY_20C

    freeboard = max(0.75, math.sqrt(0.2 * normal_depth_m) + 0.2)
    total_depth = normal_depth_m + freeboard
    crest_inner_width = bottom_width_m + 2.0 * side_slope * total_depth
    half_crest = 0.5 * crest_inner_width
    inner_berm_radius = bend_radius_m - half_crest - berm_width_m

    delta_h_bend = (v_manning ** 2) * top_w / (GRAVITY * bend_radius_m)
    outer_superelev = 0.5 * delta_h_bend
    superelev_safety_ratio = freeboard / max(outer_superelev, 1e-9)

    transit_time_s = length_m / max(v_manning, 1e-9)
    total_drop_m = length_m * bed_slope
    bed_end_elev_m = bed_start_elev_m - total_drop_m

    # Concrete M15 lining BoQ (per 120 m reach + 2 coping berms)
    inner_lined_perimeter = bottom_width_m + 2.0 * total_depth * math.sqrt(1.0 + side_slope ** 2)
    concrete_area_m2 = (inner_lined_perimeter + 2.0 * berm_width_m) * lining_thickness_m
    concrete_volume_m3 = concrete_area_m2 * length_m

    checks = {
        "velocity_non_silting_ge_0_60": v_manning >= 0.60,
        "velocity_non_scouring_concrete_le_2_00": v_manning <= 2.00,
        "subcritical_froude_lt_0_80": froude < 0.80,
        "normal_depth_gt_critical_depth": normal_depth_m > y_crit,
        "inner_curve_positive_clearance": inner_berm_radius > 0.0,
        "freeboard_covers_superelevation": freeboard > outer_superelev,
    }

    return {
        "alignment": {
            "total_length_m": round(float(length_m), 6),
            "bend_radius_m": round(float(bend_radius_m), 6),
            "bend_angle_deg": round(float(bend_angle_deg), 6),
            "bend_arc_length_m": round(arc_len, 6),
            "upstream_straight_m": round(l_straight_1, 6),
            "downstream_straight_m": round(l_straight_2, 6),
            "bend_start_s_m": round(l_straight_1, 6),
            "bend_apex_s_m": round(0.5 * float(length_m), 6),
            "bend_end_s_m": round(l_straight_1 + arc_len, 6),
            "bed_slope": float(bed_slope),
            "bed_slope_ratio": f"1:{round(1.0 / bed_slope):.0f}" if bed_slope > 0 else "flat",
            "total_elevation_drop_m": round(total_drop_m, 6),
            "bed_start_elev_m": round(bed_start_elev_m, 6),
            "bed_mid_elev_m": round(bed_start_elev_m - 0.5 * total_drop_m, 6),
            "bed_end_elev_m": round(bed_end_elev_m, 6),
        },
        "section": {
            "shape": "Trapezoidal",
            "lining_material": "M15 Cement Concrete",
            "manning_n": float(manning_n),
            "bottom_width_m": round(float(bottom_width_m), 6),
            "side_slope_h_to_1v": round(float(side_slope), 6),
            "normal_depth_m": round(float(normal_depth_m), 6),
            "freeboard_m": round(freeboard, 6),
            "total_inner_depth_m": round(total_depth, 6),
            "water_top_width_m": round(top_w, 6),
            "crest_inner_width_m": round(crest_inner_width, 6),
            "lining_thickness_m": round(float(lining_thickness_m), 6),
            "berm_width_m": round(float(berm_width_m), 6),
            "inner_berm_curve_radius_m": round(inner_berm_radius, 6),
        },
        "hydraulics": {
            "wetted_area_m2": round(area, 6),
            "wetted_perimeter_m": round(wetted_p, 6),
            "hydraulic_radius_m": round(hyd_r, 6),
            "hydraulic_depth_m": round(hyd_d, 6),
            "manning_velocity_m_s": round(v_manning, 6),
            "design_discharge_m3_s": round(discharge, 6),
            "chezy_c": round(chezy_c, 6),
            "darcy_weisbach_f": round(darcy_f, 6),
            "froude_number": round(froude, 6),
            "flow_regime": "Subcritical" if froude < 1.0 else "Supercritical",
            "critical_depth_m": round(y_crit, 6),
            "specific_energy_m": round(specific_energy, 6),
            "boundary_shear_stress_pa": round(tau_0, 6),
            "reynolds_number": round(reynolds, 1),
            "bend_superelevation_total_m": round(delta_h_bend, 6),
            "bend_outer_rise_m": round(outer_superelev, 6),
            "freeboard_to_superelevation_ratio": round(superelev_safety_ratio, 3),
            "mean_transit_time_s": round(transit_time_s, 4),
        },
        "boq_120m_reach": {
            "concrete_lining_perimeter_m": round(inner_lined_perimeter, 4),
            "concrete_cross_section_area_m2": round(concrete_area_m2, 4),
            "concrete_volume_m3": round(concrete_volume_m3, 3),
        },
        "compliance_checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def eval_centerline(
    s: float,
    design: dict[str, Any],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Evaluate (position, unit_forward_tangent, unit_left_normal) at station s in meters.

    Chord-aligned symmetric 90-deg curve centered around O_c = (0, 0) with apex at (0, +R_c).
    +n_L points toward the outer bank on the circular curve (left bank looking downstream).
    """
    align = design["alignment"]
    rc = float(align["bend_radius_m"])
    phi = 0.5 * math.radians(float(align["bend_angle_deg"]))
    l1 = float(align["upstream_straight_m"])
    lc = float(align["bend_arc_length_m"])
    s0 = float(align["bed_slope"])
    z0 = float(align["bed_start_elev_m"])

    t1_x = -rc * math.sin(phi)
    t1_y = rc * math.cos(phi)
    t2_x = rc * math.sin(phi)
    t2_y = rc * math.cos(phi)

    if s <= l1:
        alpha = phi
        ds = s - l1
        x = t1_x + ds * math.cos(alpha)
        y = t1_y + ds * math.sin(alpha)
    elif s <= l1 + lc:
        alpha = phi - (s - l1) / rc
        x = -rc * math.sin(alpha)
        y = rc * math.cos(alpha)
    else:
        alpha = -phi
        ds = s - (l1 + lc)
        x = t2_x + ds * math.cos(alpha)
        y = t2_y + ds * math.sin(alpha)

    z = z0 - s0 * float(s)
    tx, ty = math.cos(alpha), math.sin(alpha)
    nx, ny = -math.sin(alpha), math.cos(alpha)
    return (x, y, z), (tx, ty, 0.0), (nx, ny, 0.0)


def world_to_curvilinear(
    pts_xyz: np.ndarray,
    design: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world (N, 3) points onto the 3-segment canal centerline.

    Returns (s_station, lateral_offset_n, z_above_bed) where lateral_offset_n > 0 is
    left/outer bank and lateral_offset_n < 0 is right/inner bank.
    """
    pts = np.asarray(pts_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) points, got shape {pts.shape}")
    if len(pts) == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    align = design["alignment"]
    rc = float(align["bend_radius_m"])
    phi = 0.5 * math.radians(float(align["bend_angle_deg"]))
    l1 = float(align["upstream_straight_m"])
    lc = float(align["bend_arc_length_m"])
    l_tot = float(align["total_length_m"])
    s0 = float(align["bed_slope"])
    z0 = float(align["bed_start_elev_m"])

    px = pts[:, 0]
    py = pts[:, 1]
    pz = pts[:, 2]

    # Segment 1: s in (-inf, l1], heading +phi, through T1 = (-rc sin phi, rc cos phi)
    t1_x, t1_y = -rc * math.sin(phi), rc * math.cos(phi)
    tx1, ty1 = math.cos(phi), math.sin(phi)
    nx1, ny1 = -math.sin(phi), math.cos(phi)
    dx1, dy1 = px - t1_x, py - t1_y
    ds1 = dx1 * tx1 + dy1 * ty1
    s1_raw = l1 + ds1
    s1_clamped = np.clip(s1_raw, -10.0, l1)
    cx1 = t1_x + (s1_clamped - l1) * tx1
    cy1 = t1_y + (s1_clamped - l1) * ty1
    d2_1 = (px - cx1) ** 2 + (py - cy1) ** 2
    n1 = dx1 * nx1 + dy1 * ny1

    # Segment 2: circular arc s in [l1, l1 + lc], center (0, 0), alpha = atan2(-x, y) in [-phi, phi]
    alpha_raw = np.arctan2(-px, py)
    alpha_clamped = np.clip(alpha_raw, -phi, phi)
    s2 = l1 + rc * (phi - alpha_clamped)
    cx2 = -rc * np.sin(alpha_clamped)
    cy2 = rc * np.cos(alpha_clamped)
    d2_2 = (px - cx2) ** 2 + (py - cy2) ** 2
    n2 = (px - cx2) * (-np.sin(alpha_clamped)) + (py - cy2) * np.cos(alpha_clamped)

    # Segment 3: s in [l1 + lc, +inf), heading -phi, through T2 = (+rc sin phi, rc cos phi)
    t2_x, t2_y = rc * math.sin(phi), rc * math.cos(phi)
    tx3, ty3 = math.cos(-phi), math.sin(-phi)
    nx3, ny3 = -math.sin(-phi), math.cos(-phi)
    dx3, dy3 = px - t2_x, py - t2_y
    ds3 = dx3 * tx3 + dy3 * ty3
    s3_raw = (l1 + lc) + ds3
    s3_clamped = np.clip(s3_raw, l1 + lc, l_tot + 10.0)
    cx3 = t2_x + (s3_clamped - (l1 + lc)) * tx3
    cy3 = t2_y + (s3_clamped - (l1 + lc)) * ty3
    d2_3 = (px - cx3) ** 2 + (py - cy3) ** 2
    n3 = dx3 * nx3 + dy3 * ny3

    # Pick minimum squared distance across the 3 segments
    d2_stack = np.vstack([d2_1, d2_2, d2_3])
    best = np.argmin(d2_stack, axis=0)

    s_out = np.where(best == 0, s1_clamped, np.where(best == 1, s2, s3_clamped))
    n_out = np.where(best == 0, n1, np.where(best == 1, n2, n3))
    z_bed = z0 - s0 * s_out
    z_rel = pz - z_bed
    return s_out, n_out, z_rel


# ---------------------------------------------------------------------------
# 2. Procedural Manifold Geometry & Materials (Blender 5.3)
# ---------------------------------------------------------------------------

def _build_station_list(design: dict[str, Any], s_start: float, s_end: float, step_m: float = 0.50) -> list[float]:
    align = design["alignment"]
    l1 = float(align["upstream_straight_m"])
    l2_start = float(align["bend_end_s_m"])

    anchors = [s_start, s_end]
    for pt in (0.0, l1, l2_start, float(align["total_length_m"])):
        if s_start < pt < s_end:
            anchors.append(pt)
    anchors = sorted(set(round(a, 6) for a in anchors))

    stations: list[float] = []
    for a, b in zip(anchors[:-1], anchors[1:]):
        n_seg = max(1, int(math.ceil((b - a) / step_m)))
        for k in range(n_seg):
            stations.append(a + (b - a) * (k / n_seg))
    stations.append(anchors[-1])
    return stations


def _create_swept_closed_solid(
    name: str,
    design: dict[str, Any],
    s_values: list[float],
    profile_fn: Callable[[float, float], list[tuple[float, float]]],
    *,
    material: Optional[Any] = None,
    smooth_angles_less_than_deg: float = 35.0,
) -> Any:
    """Sweep a closed 2D cross-section loop along s_values into a watertight Blender mesh."""
    bm = bmesh.new()
    rings: list[list[Any]] = []

    for s in s_values:
        pos, _, n_left = eval_centerline(s, design)
        z_bed = pos[2]
        loop_2d = profile_fn(s, z_bed)
        ring: list[Any] = []
        for n_lat, dz in loop_2d:
            vx = pos[0] + n_lat * n_left[0]
            vy = pos[1] + n_lat * n_left[1]
            vz = z_bed + dz
            ring.append(bm.verts.new((vx, vy, vz)))
        rings.append(ring)

    bm.verts.ensure_lookup_table()
    k = len(rings[0])
    for i in range(len(rings) - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for j in range(k):
            jn = (j + 1) % k
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    # Watertight end caps
    bm.faces.new(tuple(reversed(rings[0])))
    bm.faces.new(tuple(rings[-1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if material is not None:
        mesh.materials.append(material)

    if smooth_angles_less_than_deg > 0:
        for poly in mesh.polygons:
            poly.use_smooth = False
    mesh.update()
    return obj


def _set_bsdf_input(bsdf: Any, names: tuple[str, ...], value: Any) -> None:
    for nm in names:
        sock = bsdf.inputs.get(nm)
        if sock is not None:
            sock.default_value = value
            return


def _create_concrete_material() -> Any:
    mat = bpy.data.materials.new(name="Canal_Concrete")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new(type="ShaderNodeOutputMaterial")
    out.location = (650, 0)

    bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (350, 0)
    _set_bsdf_input(bsdf, ("Roughness",), 0.78)
    _set_bsdf_input(bsdf, ("IOR",), 1.50)

    tex_coord = nt.nodes.new(type="ShaderNodeTexCoord")
    tex_coord.location = (-550, 0)

    noise = nt.nodes.new(type="ShaderNodeTexNoise")
    noise.location = (-300, 140)
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65

    fine_noise = nt.nodes.new(type="ShaderNodeTexNoise")
    fine_noise.location = (-300, -140)
    fine_noise.inputs["Scale"].default_value = 18.0
    fine_noise.inputs["Detail"].default_value = 6.0

    ramp = nt.nodes.new(type="ShaderNodeValToRGB")
    ramp.location = (-40, 140)
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.50, 0.49, 0.46, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.71, 0.70, 0.67, 1.0)

    bump = nt.nodes.new(type="ShaderNodeBump")
    bump.location = (100, -140)
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.02

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(tex_coord.outputs["Object"], fine_noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(fine_noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _create_terrain_material() -> Any:
    mat = bpy.data.materials.new(name="Canal_Terrain")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new(type="ShaderNodeOutputMaterial")
    out.location = (550, 0)
    bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (250, 0)
    _set_bsdf_input(bsdf, ("Roughness",), 0.92)

    tex_coord = nt.nodes.new(type="ShaderNodeTexCoord")
    tex_coord.location = (-450, 0)
    noise = nt.nodes.new(type="ShaderNodeTexNoise")
    noise.location = (-220, 40)
    noise.inputs["Scale"].default_value = 0.45
    noise.inputs["Detail"].default_value = 6.0

    ramp = nt.nodes.new(type="ShaderNodeValToRGB")
    ramp.location = (0, 40)
    ramp.color_ramp.elements[0].position = 0.30
    ramp.color_ramp.elements[0].color = (0.31, 0.34, 0.22, 1.0)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (0.43, 0.42, 0.28, 1.0)

    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _create_water_material() -> Any:
    mat = bpy.data.materials.new(name="Canal_Water")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new(type="ShaderNodeOutputMaterial")
    out.location = (420, 0)

    bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 60)
    _set_bsdf_input(bsdf, ("Base Color",), (0.36, 0.80, 0.94, 1.0))
    _set_bsdf_input(bsdf, ("Roughness",), 0.04)
    _set_bsdf_input(bsdf, ("IOR",), 1.333)
    _set_bsdf_input(bsdf, ("Transmission Weight", "Transmission"), 0.92)

    transp = nt.nodes.new(type="ShaderNodeBsdfTransparent")
    transp.location = (0, -200)
    transp.inputs["Color"].default_value = (0.85, 0.96, 1.0, 1.0)

    lp = nt.nodes.new(type="ShaderNodeLightPath")
    lp.location = (-240, 220)

    mix = nt.nodes.new(type="ShaderNodeMixShader")
    mix.location = (220, 0)

    nt.links.new(lp.outputs["Is Shadow Ray"], mix.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _create_whitewater_material(name: str, color_rgba: tuple[float, float, float, float], transmission: float = 0.0) -> Any:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new(type="ShaderNodeOutputMaterial")
    out.location = (280, 0)
    bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    _set_bsdf_input(bsdf, ("Base Color",), color_rgba)
    _set_bsdf_input(bsdf, ("Roughness",), 0.35 if transmission == 0.0 else 0.08)
    if transmission > 0.0:
        _set_bsdf_input(bsdf, ("IOR",), 1.333)
        _set_bsdf_input(bsdf, ("Transmission Weight", "Transmission"), transmission)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _configure_world_and_sun(scene: Any) -> None:
    if scene.world is None:
        scene.world = bpy.data.worlds.new("CanalDaylightWorld")
    scene.world.use_nodes = True
    nt = scene.world.node_tree
    nt.nodes.clear()

    w_out = nt.nodes.new(type="ShaderNodeOutputWorld")
    w_out.location = (420, 0)

    bg = nt.nodes.new(type="ShaderNodeBackground")
    bg.location = (180, 0)

    sky = nt.nodes.new(type="ShaderNodeTexSky")
    sky.location = (-120, 0)

    # Blender 5.0+ replaced 'NISHITA' with 'MULTIPLE_SCATTERING' / 'SINGLE_SCATTERING'
    sky_items = set()
    if hasattr(sky, "bl_rna") and "sky_type" in sky.bl_rna.properties:
        sky_items = {it.identifier for it in sky.bl_rna.properties["sky_type"].enum_items}
    for cand in ("MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "NISHITA"):
        if not sky_items or cand in sky_items:
            try:
                sky.sky_type = cand
                break
            except (TypeError, ValueError):
                continue

    if hasattr(sky, "sun_elevation"):
        sky.sun_elevation = math.radians(55.0)
    if hasattr(sky, "sun_rotation"):
        sky.sun_rotation = math.radians(0.0)
    if hasattr(sky, "sun_disc"):
        sky.sun_disc = False  # Separate AprilSun lamp gives crisp deterministic directional shadows
    if hasattr(sky, "air_density"):
        sky.air_density = 1.0
    if hasattr(sky, "dust_density"):
        sky.dust_density = 0.8

    bg.inputs["Strength"].default_value = 0.35
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    # Dedicated AprilSun lamp (elevation 55 deg, azimuth 180 deg)
    bpy.ops.object.light_add(type="SUN", location=(0.0, 0.0, 45.0))
    sun = bpy.context.object
    sun.name = "AprilSun"
    sun.data.energy = 4.2
    sun.data.angle = math.radians(0.8)
    el = math.radians(55.0)
    az = math.radians(180.0)
    sun.rotation_euler = (math.pi / 2.0 - el, 0.0, -az + math.pi)


def _look_at_camera(name: str, loc: tuple[float, float, float], target: tuple[float, float, float], *, lens: float = 28.0, ortho_scale: Optional[float] = None) -> Any:
    cam_data = bpy.data.cameras.new(f"{name}_Data")
    if ortho_scale is not None:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = float(ortho_scale)
    else:
        cam_data.type = "PERSP"
        cam_data.lens = float(lens)
    cam_data.clip_start = 0.1
    cam_data.clip_end = 1000.0

    cam_obj = bpy.data.objects.new(name, cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()
    return cam_obj


def _build_canal_blender_scene(
    design: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    import gpu_setup  # noqa: E402

    bpy.ops.wm.read_factory_settings(use_empty=True)
    gpu_setup.ensure_flip_fluids_enabled(verbose=True)

    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.use_gravity = True
    scene.gravity = (0.0, 0.0, -GRAVITY)

    align = design["alignment"]
    sec = design["section"]
    hyd = design["hydraulics"]

    l_tot = float(align["total_length_m"])
    b = float(sec["bottom_width_m"])
    z = float(sec["side_slope_h_to_1v"])
    y_n = float(sec["normal_depth_m"])
    h_tot = float(sec["total_inner_depth_m"])
    t_lin = float(sec["lining_thickness_m"])
    w_berm = float(sec["berm_width_m"])

    hb = 0.5 * b
    hc = hb + z * h_tot
    ho = hc + w_berm
    slope_fac = math.sqrt(1.0 + z * z)
    t_hor = t_lin * slope_fac
    h_coping = 0.25

    mat_concrete = _create_concrete_material()
    mat_terrain = _create_terrain_material()
    mat_water = _create_water_material()
    mat_foam = _create_whitewater_material("FF Foam", (0.95, 0.97, 0.99, 1.0), transmission=0.0)
    mat_bubble = _create_whitewater_material("FF Bubble", (0.92, 0.97, 1.0, 1.0), transmission=0.85)
    mat_spray = _create_whitewater_material("FF Spray", (0.90, 0.96, 1.0, 1.0), transmission=0.75)

    # 1. Canal_Concrete_Visual (exact 100 mm M15 concrete lining + coping berms)
    s_vis = _build_station_list(design, -0.4, l_tot + 0.4, step_m=0.50)

    def concrete_profile(_s: float, _zb: float) -> list[tuple[float, float]]:
        return [
            (-ho, h_tot),
            (-hc, h_tot),
            (-hb, 0.0),
            (hb, 0.0),
            (hc, h_tot),
            (ho, h_tot),
            (ho, h_tot - h_coping),
            (hc + t_hor, h_tot - h_coping),
            (hb + t_hor - t_lin * z, -t_lin),
            (-(hb + t_hor - t_lin * z), -t_lin),
            (-hc - t_hor, h_tot - h_coping),
            (-ho, h_tot - h_coping),
        ]

    conc_obj = _create_swept_closed_solid(
        "Canal_Concrete_Visual",
        design,
        s_vis,
        concrete_profile,
        material=mat_concrete,
    )

    # Upstream concrete headwall visual cap
    def headwall_vis_profile(_s: float, _zb: float) -> list[tuple[float, float]]:
        return [
            (-ho, -0.40),
            (ho, -0.40),
            (ho, h_tot),
            (-ho, h_tot),
        ]

    _create_swept_closed_solid(
        "Canal_Headwall_Visual",
        design,
        [-0.40, 0.05],
        headwall_vis_profile,
        material=mat_concrete,
    )

    # 2. Canal_Embankment (neatly skirted earthen shoulders along left & right berms)
    s_emb = _build_station_list(design, -0.8, l_tot + 0.8, step_m=1.0)
    toe_lat = ho + 3.40  # 10.30 m from centerline (stays well clear of Rc=20 m center!)
    toe_dz = -0.35

    def emb_left_profile(_s: float, _zb: float) -> list[tuple[float, float]]:
        return [
            (-toe_lat, toe_dz),
            (-ho + 0.05, h_tot - 0.02),
            (-hc - 0.15, h_tot - 0.02),
            (-hb - 0.25, -t_lin - 0.01),
            (-hb - 0.25, toe_dz),
        ]

    def emb_right_profile(_s: float, _zb: float) -> list[tuple[float, float]]:
        return [
            (hb + 0.25, toe_dz),
            (hb + 0.25, -t_lin - 0.01),
            (hc + 0.15, h_tot - 0.02),
            (ho - 0.05, h_tot - 0.02),
            (toe_lat, toe_dz),
        ]

    _create_swept_closed_solid("Canal_Embankment_Left", design, s_emb, emb_left_profile, material=mat_terrain)
    _create_swept_closed_solid("Canal_Embankment_Right", design, s_emb, emb_right_profile, material=mat_terrain)

    # 3. Canal_Collision_Shell (watertight >= 1.20 m thick manifold static FLIP obstacle)
    s_col = _build_station_list(design, -1.6, l_tot + 1.6, step_m=0.50)
    h_col = h_tot + 0.40  # 3.00 m inner wall height for obstacle containment
    hc_col = hb + z * h_col
    thick_col = 1.20
    thick_hor = thick_col * slope_fac

    def collision_profile(_s: float, _zb: float) -> list[tuple[float, float]]:
        return [
            (-hc_col - thick_hor, h_col),
            (-hc_col, h_col),
            (-hb, 0.0),
            (hb, 0.0),
            (hc_col, h_col),
            (hc_col + thick_hor, h_col),
            (hc_col + thick_hor, -thick_col),
            (-hc_col - thick_hor, -thick_col),
        ]

    col_obj = _create_swept_closed_solid("Canal_Collision_Shell", design, s_col, collision_profile)
    col_obj.hide_render = True
    col_obj.flip_fluid.is_active = True
    col_obj.flip_fluid.object_type = "TYPE_OBSTACLE"
    col_obj.flip_fluid.obstacle.is_enabled = True
    col_obj.flip_fluid.obstacle.friction = float(args.obstacle_friction)
    col_obj.flip_fluid.obstacle.mesh_expansion = 0.0

    # 4. Canal_Headwall (solid manifold obstacle closing upstream end s in [-1.6, 0.15])
    def headwall_col_profile(_s: float, _zb: float) -> list[tuple[float, float]]:
        return [
            (-hc_col - thick_hor, -thick_col),
            (hc_col + thick_hor, -thick_col),
            (hc_col + thick_hor, h_col),
            (-hc_col - thick_hor, h_col),
        ]

    hw_obj = _create_swept_closed_solid("Canal_Headwall", design, [-1.60, 0.15], headwall_col_profile)
    hw_obj.hide_render = True
    hw_obj.flip_fluid.is_active = True
    hw_obj.flip_fluid.object_type = "TYPE_OBSTACLE"
    hw_obj.flip_fluid.obstacle.is_enabled = True
    hw_obj.flip_fluid.obstacle.friction = float(args.obstacle_friction)

    # 5. Canal_Inflow (trapezoidal emitter prism at s in [0.45, 3.25], inset from walls)
    inset = 0.08
    dz_bot_in = inset
    dz_top_in = y_n
    hw_bot_in = hb + z * dz_bot_in - inset * slope_fac
    hw_top_in = hb + z * dz_top_in - inset * slope_fac

    def inflow_profile(_s: float, _zb: float) -> list[tuple[float, float]]:
        return [
            (-hw_bot_in, dz_bot_in),
            (hw_bot_in, dz_bot_in),
            (hw_top_in, dz_top_in),
            (-hw_top_in, dz_top_in),
        ]

    inflow_obj = _create_swept_closed_solid("Canal_Inflow", design, [0.45, 3.25], inflow_profile)
    inflow_obj.hide_render = True
    inflow_obj.flip_fluid.is_active = True
    inflow_obj.flip_fluid.object_type = "TYPE_INFLOW"
    inflow_props = inflow_obj.flip_fluid.inflow
    inflow_props.is_enabled = True
    inflow_props.inflow_velocity_mode = "INFLOW_VELOCITY_MANUAL"
    _, tan_start, _ = eval_centerline(1.85, design)
    v_n = float(hyd["manning_velocity_m_s"])
    s0 = float(align["bed_slope"])
    inflow_vel = (v_n * tan_start[0], v_n * tan_start[1], -v_n * s0)
    inflow_props.inflow_velocity = inflow_vel
    inflow_props.constrain_fluid_velocity = True
    inflow_props.substep_emissions = 1

    # 6. Canal_Outflow (oversized discharge box at s in [l_tot - 1.2, l_tot + 3.2])
    def outflow_profile(_s: float, _zb: float) -> list[tuple[float, float]]:
        return [
            (-hc_col - 0.5, -0.35),
            (hc_col + 0.5, -0.35),
            (hc_col + 0.5, h_col + 0.25),
            (-hc_col - 0.5, h_col + 0.25),
        ]

    s_out_vals = _build_station_list(design, l_tot - 1.2, l_tot + 3.2, step_m=1.0)
    outflow_obj = _create_swept_closed_solid("Canal_Outflow", design, s_out_vals, outflow_profile)
    outflow_obj.hide_render = True
    outflow_obj.flip_fluid.is_active = True
    outflow_obj.flip_fluid.object_type = "TYPE_OUTFLOW"
    outflow_obj.flip_fluid.outflow.is_enabled = True
    outflow_obj.flip_fluid.outflow.remove_fluid = True

    # 7. Canal_Domain (tight AABB enclosing Collision_Shell + Inflow + Outflow)
    coords_all = []
    for ob in (col_obj, hw_obj, inflow_obj, outflow_obj):
        for v in ob.data.vertices:
            coords_all.append([v.co.x, v.co.y, v.co.z])
    arr = np.asarray(coords_all, dtype=np.float64)
    dmin = arr.min(axis=0) - np.array([0.8, 0.8, 0.3])
    dmax = arr.max(axis=0) + np.array([0.8, 0.8, 0.8])
    dcenter = 0.5 * (dmin + dmax)
    dsize = dmax - dmin

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=tuple(dcenter.tolist()))
    domain_obj = bpy.context.object
    domain_obj.name = "Canal_Domain"
    domain_obj.scale = tuple(dsize.tolist())
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    domain_obj.hide_render = True
    domain_obj.flip_fluid.is_active = True
    domain_obj.flip_fluid.object_type = "TYPE_DOMAIN"

    dprops = domain_obj.flip_fluid.domain
    dprops.world.world_scale_mode = "WORLD_SCALE_MODE_RELATIVE"
    dprops.world.world_scale_relative = 1.0
    dprops.world.gravity_type = "GRAVITY_TYPE_CUSTOM"
    dprops.world.gravity = (0.0, 0.0, -GRAVITY)

    scene.frame_start = 1
    scene.frame_end = int(args.frame_end)
    scene.frame_current = 1
    dprops.simulation.frame_range_mode = "FRAME_RANGE_TIMELINE"
    dprops.simulation.frame_rate_mode = "FRAME_RATE_MODE_CUSTOM"
    dprops.simulation.frame_rate_custom = float(args.fps_physics)
    dprops.simulation.resolution = int(args.resolution)

    dprops.advanced.min_max_time_steps_per_frame.value_min = 2
    dprops.advanced.min_max_time_steps_per_frame.value_max = 12
    dprops.advanced.CFL_condition_number = 4
    dprops.advanced.PICFLIP_ratio = 0.05
    dprops.advanced.precompute_static_obstacles = True
    dprops.advanced.enable_asynchronous_meshing = True
    dprops.advanced.threading_mode = "THREADING_MODE_AUTO_DETECT"

    dprops.surface.enable_surface_mesh_generation = True
    dprops.surface.subdivisions = 1
    dprops.surface.smoothing_value = 0.5
    dprops.surface.smoothing_iterations = 2
    dprops.surface.enable_speed_attribute = True
    dprops.surface.enable_velocity_vector_attribute = True

    dprops.whitewater.enable_whitewater_simulation = bool(args.whitewater)
    if args.whitewater:
        dprops.whitewater.enable_foam = True
        dprops.whitewater.enable_bubbles = True
        dprops.whitewater.enable_spray = True
        dprops.whitewater.enable_dust = False
        dprops.whitewater.wavecrest_emission_rate = 120.0
        dprops.whitewater.turbulence_emission_rate = 120.0

    cache_dir = os.path.abspath(args.cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    dprops.cache.cache_directory = cache_dir

    # Materials (EnumProperty expects string material name)
    for attr, m_obj in (
        ("surface_material", mat_water),
        ("whitewater_foam_material", mat_foam),
        ("whitewater_bubble_material", mat_bubble),
        ("whitewater_spray_material", mat_spray),
    ):
        if hasattr(dprops.materials, attr):
            try:
                setattr(dprops.materials, attr, m_obj.name)
            except (TypeError, ValueError):
                pass

    # Lighting & Sky + Cycles OptiX Defaults
    _configure_world_and_sun(scene)
    gpu_setup.configure_render(
        scene,
        engine="CYCLES",
        compute_type="AUTO",
        include_cpu=False,
        persistent_data=True,
        use_denoising=True,
        denoiser="AUTO",
        use_adaptive_sampling=True,
        samples=32,
        adaptive_threshold=0.02,
        use_texture_cache=True,
        verbose=True,
    )
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium Contrast"
    except Exception:
        pass

    # 4 Showcase Cameras
    p_apex, _, _ = eval_centerline(float(align["bend_apex_s_m"]), design)
    p_start, tan0, _ = eval_centerline(0.0, design)
    p_approach_target, _, _ = eval_centerline(38.0, design)

    cam_aerial = _look_at_camera(
        "Cam_Aerial_Overview",
        (0.0, -78.0, 58.0),
        (0.0, 0.0, 1.5),
        lens=24.0,
    )
    _look_at_camera(
        "Cam_Bend_Closeup",
        (p_apex[0] + 15.0, p_apex[1] + 16.5, p_apex[2] + 9.8),
        (p_apex[0] - 2.0, p_apex[1] - 1.0, p_apex[2] + 1.8),
        lens=32.0,
    )
    _look_at_camera(
        "Cam_Upstream_Approach",
        (p_start[0] - 4.0 * tan0[0], p_start[1] - 4.0 * tan0[1], p_start[2] + 6.2),
        (p_approach_target[0], p_approach_target[1], p_approach_target[2] + 1.5),
        lens=28.0,
    )
    _look_at_camera(
        "Cam_Top_Plan",
        (float(dcenter[0]), float(dcenter[1]), 68.0),
        (float(dcenter[0]), float(dcenter[1]), 1.5),
        ortho_scale=max(float(dsize[0]), float(dsize[1]) * (16.0 / 9.0)) * 1.04,
    )
    scene.camera = cam_aerial

    out_blend = Path(args.blend_out).resolve()
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))

    max_dim = float(max(dsize))
    dx_est = max_dim / max(1, int(args.resolution))
    est_nx = int(round(dsize[0] / dx_est))
    est_ny = int(round(dsize[1] / dx_est))
    est_nz = int(round(dsize[2] / dx_est))

    return {
        "blend_path": str(out_blend),
        "cache_directory": cache_dir,
        "domain_bounds": {
            "min": [round(float(x), 4) for x in dmin.tolist()],
            "max": [round(float(x), 4) for x in dmax.tolist()],
            "size_m": [round(float(x), 4) for x in dsize.tolist()],
            "center_m": [round(float(x), 4) for x in dcenter.tolist()],
        },
        "simulation_grid": {
            "resolution": int(args.resolution),
            "dx_m": round(dx_est, 5),
            "approx_grid_cells": [est_nx, est_ny, est_nz],
            "approx_total_voxels": est_nx * est_ny * est_nz,
            "voxels_per_normal_depth": round(y_n / dx_est, 2),
            "frame_start": int(scene.frame_start),
            "frame_end": int(scene.frame_end),
            "fps_physics": float(args.fps_physics),
            "physical_duration_s": round(int(args.frame_end) / float(args.fps_physics), 2),
            "obstacle_friction": float(args.obstacle_friction),
            "inflow_velocity_m_s": [round(float(v), 6) for v in inflow_vel],
            "whitewater_enabled": bool(args.whitewater),
        },
        "visual_objects": [conc_obj.name, "Canal_Headwall_Visual", "Canal_Embankment_Left", "Canal_Embankment_Right"],
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Design 120 m curved concrete trapezoidal canal and generate Blender 5.3 FLIP Fluids scene."
    )
    parser.add_argument("--length", type=float, default=120.0)
    parser.add_argument("--bend-radius", type=float, default=20.0)
    parser.add_argument("--bend-angle-deg", type=float, default=90.0)
    parser.add_argument("--slope", type=float, default=1.0 / 2000.0)
    parser.add_argument("--manning-n", type=float, default=0.013)
    parser.add_argument("--bottom-width", type=float, default=3.0)
    parser.add_argument("--side-slope", type=float, default=1.5)
    parser.add_argument("--normal-depth", type=float, default=1.80)
    parser.add_argument("--lining-thickness", type=float, default=0.10)
    parser.add_argument("--berm-width", type=float, default=1.50)

    parser.add_argument("--resolution", type=int, default=440)
    parser.add_argument("--frame-end", type=int, default=150)
    parser.add_argument("--fps-physics", type=float, default=2.0)
    parser.add_argument("--obstacle-friction", type=float, default=0.12)
    parser.add_argument("--no-whitewater", dest="whitewater", action="store_false")
    parser.set_defaults(whitewater=True)

    default_base = "/content/work/canal_120m" if os.path.isdir("/content") else os.path.abspath("./outputs/canal_120m")
    parser.add_argument("--blend-out", default=os.path.join(default_base, "canal_120m.blend"))
    parser.add_argument("--cache-dir", default=os.path.join(default_base, "flip_cache"))
    parser.add_argument("--json-out", default=os.path.join(default_base, "canal_hydraulic_design.json"))
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args(_cli_argv())
    design = compute_canal_hydraulics(
        length_m=args.length,
        bend_radius_m=args.bend_radius,
        bend_angle_deg=args.bend_angle_deg,
        bed_slope=args.slope,
        manning_n=args.manning_n,
        bottom_width_m=args.bottom_width,
        side_slope=args.side_slope,
        normal_depth_m=args.normal_depth,
        lining_thickness_m=args.lining_thickness,
        berm_width_m=args.berm_width,
    )

    if bpy is not None:
        design["blender_scene"] = _build_canal_blender_scene(design, args)
    else:
        design["blender_scene"] = {"built": False, "note": "Run inside Blender (-P) to generate .blend"}

    out_json = Path(args.json_out).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(design, indent=2), encoding="utf-8")

    hyd = design["hydraulics"]
    sec = design["section"]
    alg = design["alignment"]
    print(
        f"[design_canal] L={alg['total_length_m']}m | Rc={alg['bend_radius_m']}m | "
        f"S0={alg['bed_slope_ratio']} (drop={alg['total_elevation_drop_m']:.3f}m) | "
        f"n={sec['manning_n']} | B={sec['bottom_width_m']}m z={sec['side_slope_h_to_1v']} "
        f"yn={sec['normal_depth_m']}m Fb={sec['freeboard_m']:.2f}m | "
        f"Vn={hyd['manning_velocity_m_s']:.3f} m/s Q={hyd['design_discharge_m3_s']:.3f} m3/s "
        f"Fr={hyd['froude_number']:.3f} yc={hyd['critical_depth_m']:.3f}m "
        f"dh_bend={hyd['bend_superelevation_total_m']:.4f}m | checks={design['all_checks_passed']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
