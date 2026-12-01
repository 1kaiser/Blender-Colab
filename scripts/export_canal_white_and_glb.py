#!/usr/bin/env python3
"""White-Background (#FFFFFF) Cycles Renderer & Animated glTF 2.0 (.glb) Exporter
for the 120 m Curved Concrete Trapezoidal Canal FLIP Fluids Simulation.

Runs inside Blender 5.3 (`blender -b <blend> --python-exit-code 1 -P ... -- ...`)
after a FLIP Fluids simulation cache has been baked:
  1. Renders pure #FFFFFF white-background Cycles OptiX progression frames
     (`cycles_frames/frame_0000.png` ..) and 3 high-res white-background
     showcase stills by rendering with `film_transparent = True` and compositing
     RGBA over pure RGB(255, 255, 255) white.
  2. Exports `canal_120m_animated.glb`: static architectural vertex-colored concrete
     canal + earthen embankments plus K cleanly decimated `fluid_surface` frames
     colored by `flip_speed`, animated via glTF 2.0 `STEP`-interpolated node
     scale tracks (`Canal_FLIP_Flow`) that play natively in Google `<model-viewer>`.
  3. Audits both white-background corner pixels and the binary `.glb` structure,
     writing `export_glb_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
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
STATIC_VISUAL_NAMES = (
    "Canal_Concrete_Visual",
    "Canal_Headwall_Visual",
    "Canal_Embankment_Left",
    "Canal_Embankment_Right",
)


def _cli_argv() -> list[str]:
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return sys.argv[1:] if bpy is None else []


def composite_rgba_batch_over_white(
    items: list[tuple[Path, Optional[int]]],
) -> dict[str, dict[str, Any]]:
    """Composite rendered RGBA PNGs onto exact #FFFFFF (255,255,255) and audit corners.

    Runs in-process if Pillow is importable inside Blender; otherwise delegates in one batch
    to host python3 (which has Pillow installed on Colab/Linux) so Blender never needs pip.
    """
    inline_code = r'''
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

items = json.loads(sys.argv[1])
out = {}
for item in items:
    p = Path(item["path"])
    max_bytes = item["max_bytes"]
    with Image.open(p) as im:
        rgba = im.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        comp = Image.alpha_composite(white_bg, rgba).convert("RGB")
        comp.save(p, format="PNG", optimize=True, compress_level=6)
        if max_bytes is not None and p.stat().st_size > max_bytes:
            for scale in (0.90, 0.80, 0.72, 0.64):
                nw = max(640, int(comp.width * scale))
                nh = max(360, int(comp.height * scale))
                resized = comp.resize((nw, nh), Image.Resampling.LANCZOS)
                resized.save(p, format="PNG", optimize=True, compress_level=9)
                if p.stat().st_size <= max_bytes:
                    break
    with Image.open(p) as chk:
        arr = np.asarray(chk.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    patch = min(16, h // 8, w // 8)
    corners = [arr[:patch, :patch], arr[:patch, -patch:], arr[-patch:, :patch], arr[-patch:, -patch:]]
    out[str(p)] = {
        "bytes": int(p.stat().st_size),
        "width": int(w),
        "height": int(h),
        "stddev_rgb": round(float(arr.std()), 3),
        "corner_min_rgb": int(min(c.min() for c in corners)),
        "corner_mean_rgb": round(float(np.mean([c.mean() for c in corners])), 3),
    }
print("__AUDIT_JSON_START__")
print(json.dumps(out))
print("__AUDIT_JSON_END__")
'''
    payload = json.dumps([{"path": str(p), "max_bytes": mb} for p, mb in items])
    py_bin = shutil.which("python3") or "/usr/bin/python3"
    res = subprocess.run(
        [py_bin, "-c", inline_code, payload],
        text=True,
        capture_output=True,
    )
    if res.returncode == 0:
        raw_out = res.stdout
    else:
        import contextlib
        import io

        buf = io.StringIO()
        ns: dict[str, Any] = {}
        old_argv = sys.argv
        sys.argv = ["_white_comp", payload]
        try:
            with contextlib.redirect_stdout(buf):
                exec(inline_code, ns)
        finally:
            sys.argv = old_argv
        raw_out = buf.getvalue()

    m = re.search(r"__AUDIT_JSON_START__\s*(\{.*\})\s*__AUDIT_JSON_END__", raw_out, re.DOTALL)
    if not m:
        raise RuntimeError(f"Failed to parse white-background audit JSON:\n{raw_out}")
    return json.loads(m.group(1))


def _find_fluid_surface_object() -> Optional[Any]:
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name.lower().startswith("fluid_surface"):
            return obj
    return None


def _load_flip_frame(
    scene: Any,
    dprops: Optional[Any],
    frame: int,
    target_mat: Optional[Any] = None,
) -> Optional[Any]:
    scene.frame_set(int(frame))
    if dprops is not None and hasattr(dprops, "mesh_cache"):
        sc = getattr(dprops.mesh_cache, "surface", None)
        if sc is not None and hasattr(sc, "load_frame"):
            try:
                sc.load_frame(int(frame), True)
            except Exception:
                pass
    surf_obj = _find_fluid_surface_object()
    if surf_obj is not None and target_mat is not None and surf_obj.data is not None:
        if len(surf_obj.data.materials) == 0:
            surf_obj.data.materials.append(target_mat)
        elif surf_obj.data.materials[0] != target_mat:
            surf_obj.data.materials[0] = target_mat
        surf_obj.data.update()
    bake_and_render._tag_flip_meshes_updated(scene)
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass
    return surf_obj


def _setup_white_studio_world(scene: Any) -> None:
    """Configure bright soft studio lighting while returning pure white to camera rays."""
    if scene.world is None:
        scene.world = bpy.data.worlds.new("CanalWhiteStudioWorld")
    scene.world.use_nodes = True
    nt = scene.world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new(type="ShaderNodeOutputWorld")
    out.location = (520, 0)

    lp = nt.nodes.new(type="ShaderNodeLightPath")
    lp.location = (-200, 180)

    cam_bg = nt.nodes.new(type="ShaderNodeBackground")
    cam_bg.location = (20, 140)
    cam_bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    cam_bg.inputs["Strength"].default_value = 1.0

    env_bg = nt.nodes.new(type="ShaderNodeBackground")
    env_bg.location = (20, -100)
    env_bg.inputs["Color"].default_value = (0.94, 0.97, 1.0, 1.0)
    env_bg.inputs["Strength"].default_value = 0.85

    mix = nt.nodes.new(type="ShaderNodeMixShader")
    mix.location = (280, 20)

    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(env_bg.outputs["Background"], mix.inputs[1])
    nt.links.new(cam_bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    sun = bpy.data.objects.get("AprilSun")
    if sun is not None and sun.data is not None:
        sun.data.energy = 3.8
        sun.data.angle = math.radians(1.5)


def _create_glb_vertex_color_material(
    name: str,
    *,
    roughness: float,
    metallic: float = 0.0,
    ior: float = 1.45,
    transmission: float = 0.0,
    coat: float = 0.0,
    coat_roughness: float = 0.08,
) -> Any:
    """Create a glTF 2.0-clean Principled BSDF material driven by POINT COLOR_0 ('Col')."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new(type="ShaderNodeOutputMaterial")
    out.location = (380, 0)

    bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (60, 0)
    dcc._set_bsdf_input(bsdf, ("Roughness",), float(roughness))
    dcc._set_bsdf_input(bsdf, ("Metallic",), float(metallic))
    dcc._set_bsdf_input(bsdf, ("IOR",), float(ior))
    dcc._set_bsdf_input(bsdf, ("Transmission Weight", "Transmission"), float(transmission))
    dcc._set_bsdf_input(bsdf, ("Coat Weight", "Clearcoat"), float(coat))
    dcc._set_bsdf_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), float(coat_roughness))

    vcol = nt.nodes.new(type="ShaderNodeVertexColor")
    vcol.location = (-240, 60)
    vcol.layer_name = "Col"

    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _set_point_color_attribute(mesh: Any, rgba_float: np.ndarray, name: str = "Col") -> None:
    """Assign an (N_verts, 4) linear/display-clean RGBA attribute on POINT domain."""
    rgba = np.clip(np.asarray(rgba_float, dtype=np.float32), 0.0, 1.0)
    for attr in list(mesh.color_attributes):
        mesh.color_attributes.remove(attr)
    # Use FLOAT_COLOR on POINT so Blender glTF exporter outputs normalized COLOR_0 cleanly
    # and DECIMATE preserves per-vertex colors across edge collapses.
    col_attr = mesh.color_attributes.new(name=name, type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", rgba.reshape(-1))
    try:
        mesh.color_attributes.active_color = col_attr
        mesh.color_attributes.render_color_index = 0
    except Exception:
        pass


def _speed_to_water_rgba(speeds: np.ndarray, world_z: np.ndarray) -> np.ndarray:
    """Map FLIP fluid speed (or local Z fallback) to rich cyan-blue PBR water albedo."""
    n_v = len(world_z)
    rgba = np.empty((n_v, 4), dtype=np.float32)
    valid = np.isfinite(speeds)
    if valid.any():
        sp = np.where(valid, speeds, float(np.median(speeds[valid])))
        t = np.clip(sp / 2.35, 0.0, 1.0)
    else:
        z_lo = float(np.percentile(world_z, 5.0)) if n_v > 0 else 0.0
        z_hi = float(np.percentile(world_z, 95.0)) if n_v > 0 else 1.0
        t = np.clip((world_z - z_lo) / max(z_hi - z_lo, 1e-3), 0.0, 1.0)

    # Low-speed deep cerulean (0.04, 0.30, 0.68) -> fast core crest aqua-cyan (0.20, 0.78, 0.94)
    rgba[:, 0] = 0.04 + 0.16 * (t ** 1.2)
    rgba[:, 1] = 0.30 + 0.48 * t
    rgba[:, 2] = 0.68 + 0.26 * (t ** 0.75)
    rgba[:, 3] = 1.0
    return rgba


def _bake_static_glb_meshes(
    design: dict[str, Any],
    offset_xyz: tuple[float, float, float],
    mat_concrete: Any,
    mat_terrain: Any,
) -> list[Any]:
    """Create translated static canal & embankment copies with baked POINT vertex colors."""
    ox, oy, oz = offset_xyz
    created: list[Any] = []
    h_tot = float(design["section"]["total_inner_depth_m"])

    for src_name in STATIC_VISUAL_NAMES:
        src = bpy.data.objects.get(src_name)
        if src is None or src.type != "MESH" or src.data is None:
            continue

        new_mesh = src.data.copy()
        new_mesh.name = f"GLB_{src_name}_Mesh"

        # Bake world coordinates minus centering offset directly into vertex coordinates
        mat_w = np.array(src.matrix_world, dtype=np.float64)
        n_v = len(new_mesh.vertices)
        co = np.empty(n_v * 3, dtype=np.float32)
        new_mesh.vertices.foreach_get("co", co)
        w_pts = co.reshape((-1, 3)).astype(np.float64) @ mat_w[:3, :3].T + mat_w[:3, 3]

        _, _, z_rel = dcc.world_to_curvilinear(w_pts, design)
        local_pts = w_pts - np.array([ox, oy, oz], dtype=np.float64)
        new_mesh.vertices.foreach_set("co", local_pts.astype(np.float32).reshape(-1))

        # Deterministic architectural concrete / earth vertex shading so glTF looks crisp
        ripple = 0.025 * np.sin(w_pts[:, 0] * 0.45) * np.cos(w_pts[:, 1] * 0.45)
        h_frac = np.clip(z_rel / max(h_tot, 1e-3), 0.0, 1.0)
        rgba = np.empty((n_v, 4), dtype=np.float32)

        if "Embankment" in src_name:
            rgba[:, 0] = 0.31 + 0.13 * h_frac + ripple
            rgba[:, 1] = 0.35 + 0.12 * h_frac + ripple
            rgba[:, 2] = 0.22 + 0.09 * h_frac + ripple * 0.5
            target_mat = mat_terrain
        else:
            # Darker concrete bed -> lighter coping berm concrete for sharp shadow contrast
            rgba[:, 0] = 0.48 + 0.24 * h_frac + ripple
            rgba[:, 1] = 0.48 + 0.23 * h_frac + ripple
            rgba[:, 2] = 0.45 + 0.22 * h_frac + ripple
            target_mat = mat_concrete
        rgba[:, 3] = 1.0

        _set_point_color_attribute(new_mesh, rgba, name="Col")
        new_mesh.materials.clear()
        new_mesh.materials.append(target_mat)
        for poly in new_mesh.polygons:
            poly.use_smooth = False
        new_mesh.update()

        obj = bpy.data.objects.new(f"GLB_{src_name}", new_mesh)
        bpy.context.collection.objects.link(obj)
        created.append(obj)

    return created


def _create_decimated_fluid_frame_object(
    idx: int,
    surf_obj: Any,
    offset_xyz: tuple[float, float, float],
    max_tris: int,
    water_mat: Any,
) -> tuple[Any, int, int]:
    """Snapshot, vertex-color, decimate, and center one FLIP fluid_surface frame."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj_eval = surf_obj.evaluated_get(depsgraph)
    tmp_mesh = obj_eval.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    work_mesh = tmp_mesh.copy()
    obj_eval.to_mesh_clear()

    ox, oy, oz = offset_xyz
    mat_w = np.array(obj_eval.matrix_world, dtype=np.float64)
    n_v = len(work_mesh.vertices)
    if n_v == 0:
        bpy.data.meshes.remove(work_mesh)
        raise RuntimeError(f"Empty fluid_surface snapshot at index {idx}")

    co = np.empty(n_v * 3, dtype=np.float32)
    work_mesh.vertices.foreach_get("co", co)
    w_pts = co.reshape((-1, 3)).astype(np.float64) @ mat_w[:3, :3].T + mat_w[:3, 3]

    speeds = np.full(n_v, np.nan, dtype=np.float64)
    attr_speed = work_mesh.attributes.get("flip_speed") if hasattr(work_mesh, "attributes") else None
    if attr_speed is not None and len(attr_speed.data) == n_v:
        sp_buf = np.empty(n_v, dtype=np.float32)
        attr_speed.data.foreach_get("value", sp_buf)
        speeds = sp_buf.astype(np.float64)
    else:
        attr_vel = work_mesh.attributes.get("flip_velocity") if hasattr(work_mesh, "attributes") else None
        if attr_vel is not None and len(attr_vel.data) == n_v:
            v_buf = np.empty(n_v * 3, dtype=np.float32)
            attr_vel.data.foreach_get("vector", v_buf)
            speeds = np.linalg.norm(v_buf.reshape((-1, 3)).astype(np.float64), axis=1)

    local_pts = (w_pts - np.array([ox, oy, oz], dtype=np.float64)).astype(np.float32)
    work_mesh.vertices.foreach_set("co", local_pts.reshape(-1))
    rgba = _speed_to_water_rgba(speeds, local_pts[:, 2])
    _set_point_color_attribute(work_mesh, rgba, name="Col")

    work_mesh.materials.clear()
    work_mesh.materials.append(water_mat)

    n_polys = max(1, len(work_mesh.polygons))
    work_obj = bpy.data.objects.new(f"_tmp_fluid_{idx:03d}", work_mesh)
    bpy.context.collection.objects.link(work_obj)

    target_tris = int(max(1200, max_tris))
    if n_polys > target_tris:
        dec = work_obj.modifiers.new(name="DecimateWater", type="DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(0.02, min(1.0, float(target_tris) / float(n_polys)))
        dec.use_collapse_triangulate = True
        bpy.context.view_layer.update()
        deps_dec = bpy.context.evaluated_depsgraph_get()
        eval_dec = work_obj.evaluated_get(deps_dec)
        dec_tmp = eval_dec.to_mesh(preserve_all_data_layers=True, depsgraph=deps_dec)
        final_mesh = dec_tmp.copy()
        eval_dec.to_mesh_clear()
        bpy.data.objects.remove(work_obj, do_unlink=True)
        bpy.data.meshes.remove(work_mesh)
    else:
        bpy.data.objects.remove(work_obj, do_unlink=True)
        final_mesh = work_mesh

    # Ensure vertex color attribute survives DECIMATE cleanly
    if "Col" not in final_mesh.color_attributes and len(final_mesh.vertices) > 0:
        f_co = np.empty(len(final_mesh.vertices) * 3, dtype=np.float32)
        final_mesh.vertices.foreach_get("co", f_co)
        f_pts = f_co.reshape((-1, 3))
        _set_point_color_attribute(
            final_mesh,
            _speed_to_water_rgba(np.full(len(f_pts), np.nan), f_pts[:, 2]),
            name="Col",
        )
    elif "Col" in final_mesh.color_attributes:
        try:
            final_mesh.color_attributes.active_color = final_mesh.color_attributes["Col"]
            final_mesh.color_attributes.render_color_index = list(final_mesh.color_attributes.keys()).index("Col")
        except Exception:
            pass

    final_mesh.name = f"Fluid_Frame_{idx:03d}_Mesh"
    if len(final_mesh.materials) == 0:
        final_mesh.materials.append(water_mat)
    if len(final_mesh.polygons) > 0:
        final_mesh.polygons.foreach_set("use_smooth", [True] * len(final_mesh.polygons))
    final_mesh.update()

    final_obj = bpy.data.objects.new(f"Fluid_Frame_{idx:03d}", final_mesh)
    bpy.context.collection.objects.link(final_obj)
    return final_obj, len(final_mesh.vertices), len(final_mesh.polygons)


def _export_glb_unanimated(objects_to_export: list[Any], glb_path: Path) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects_to_export:
        obj.hide_viewport = False
        obj.hide_render = False
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects_to_export[0]

    props_map = {p.identifier: p for p in bpy.ops.export_scene.gltf.get_rna_type().properties}
    cand_kwargs: dict[str, Any] = {
        "filepath": str(glb_path),
        "export_format": "GLB",
        "use_selection": True,
        "export_apply": True,
        "export_yup": True,
        "export_normals": True,
        "export_materials": "EXPORT",
        "export_attributes": True,
        "export_all_vertex_colors": True,
        "export_animations": False,
        "export_draco_mesh_compression_enable": False,
    }
    vc_prop = props_map.get("export_vertex_color")
    if vc_prop is not None:
        if getattr(vc_prop, "type", "") == "ENUM":
            enum_ids = [it.identifier for it in vc_prop.enum_items]
            for pref in ("MATERIAL", "ACTIVE", "ALL"):
                if pref in enum_ids:
                    cand_kwargs["export_vertex_color"] = pref
                    break
        elif getattr(vc_prop, "type", "") == "BOOLEAN":
            cand_kwargs["export_vertex_color"] = True

    filtered = {k: v for k, v in cand_kwargs.items() if k in props_map}
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(**filtered)


def _append_bin_accessor(
    gltf: dict[str, Any],
    bin_buf: bytearray,
    data_bytes: bytes,
    *,
    component_type: int,
    count: int,
    acc_type: str,
    min_vals: list[float],
    max_vals: list[float],
) -> int:
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    byte_offset = len(bin_buf)
    bin_buf.extend(data_bytes)
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    bv_idx = len(gltf.setdefault("bufferViews", []))
    gltf["bufferViews"].append(
        {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(data_bytes),
        }
    )
    acc_idx = len(gltf.setdefault("accessors", []))
    gltf["accessors"].append(
        {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": component_type,
            "count": count,
            "type": acc_type,
            "min": min_vals,
            "max": max_vals,
        }
    )
    return acc_idx


def patch_glb_step_animation(glb_path: Path, *, glb_fps: float, anim_name: str = "Canal_FLIP_Flow") -> dict[str, Any]:
    """Inject a spec-compliant glTF 2.0 STEP-interpolated node scale animation for Fluid_Frame_XXX."""
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        raise RuntimeError(f"GLB too short: {glb_path}")

    magic, version, total_len = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2:
        raise RuntimeError(f"Invalid glTF 2.0 header in {glb_path}")

    offset = 12
    json_chunk = None
    bin_chunk = bytearray()
    while offset < len(raw):
        c_len, c_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        c_data = raw[offset : offset + c_len]
        offset += c_len
        if c_type == 0x4E4F534A:  # JSON
            json_chunk = json.loads(c_data.decode("utf-8").rstrip(" \t\r\n\x00"))
        elif c_type == 0x004E4942:  # BIN
            bin_chunk = bytearray(c_data)

    if json_chunk is None:
        raise RuntimeError("Missing JSON chunk in exported GLB")

    nodes = json_chunk.get("nodes", [])
    fluid_nodes: list[tuple[int, int]] = []
    pat = re.compile(r"^Fluid_Frame_(\d+)$")
    for idx, node in enumerate(nodes):
        m = pat.match(str(node.get("name", "")))
        if m:
            fluid_nodes.append((int(m.group(1)), idx))
    fluid_nodes.sort(key=lambda item: item[0])

    k_frames = len(fluid_nodes)
    if k_frames < 2:
        raise RuntimeError(f"Expected >= 2 Fluid_Frame_XXX nodes, found {k_frames}")

    for mat in json_chunk.get("materials", []):
        if str(mat.get("name", "")).startswith("GLB_Water_Fluid"):
            mat["doubleSided"] = True

    dt = 1.0 / float(glb_fps)
    t_end = float(k_frames) * dt
    samplers: list[dict[str, Any]] = []
    channels: list[dict[str, Any]] = []

    for frame_ord, (_sim_idx, node_idx) in enumerate(fluid_nodes):
        node = nodes[node_idx]
        node.pop("matrix", None)
        node["scale"] = [1.0, 1.0, 1.0] if frame_ord == 0 else [0.0, 0.0, 0.0]

        if frame_ord == 0:
            t_arr = np.array([0.0, dt, t_end], dtype=np.float32)
            s_arr = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
        elif frame_ord == k_frames - 1:
            t_arr = np.array([0.0, frame_ord * dt, t_end], dtype=np.float32)
            s_arr = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float32)
        else:
            t_arr = np.array([0.0, frame_ord * dt, (frame_ord + 1) * dt, t_end], dtype=np.float32)
            s_arr = np.array(
                [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                dtype=np.float32,
            )

        t_acc = _append_bin_accessor(
            json_chunk,
            bin_chunk,
            t_arr.tobytes(),
            component_type=5126,
            count=int(len(t_arr)),
            acc_type="SCALAR",
            min_vals=[float(t_arr.min())],
            max_vals=[float(t_arr.max())],
        )
        s_acc = _append_bin_accessor(
            json_chunk,
            bin_chunk,
            s_arr.tobytes(),
            component_type=5126,
            count=int(len(s_arr)),
            acc_type="VEC3",
            min_vals=[0.0, 0.0, 0.0],
            max_vals=[1.0, 1.0, 1.0],
        )

        samp_idx = len(samplers)
        samplers.append({"input": t_acc, "interpolation": "STEP", "output": s_acc})
        channels.append({"sampler": samp_idx, "target": {"node": node_idx, "path": "scale"}})

    json_chunk["animations"] = [
        {
            "name": anim_name,
            "samplers": samplers,
            "channels": channels,
        }
    ]
    while len(bin_chunk) % 4 != 0:
        bin_chunk.append(0)
    json_chunk.setdefault("buffers", [{}])[0]["byteLength"] = len(bin_chunk)

    json_bytes = bytearray(json.dumps(json_chunk, separators=(",", ":")).encode("utf-8"))
    while len(json_bytes) % 4 != 0:
        json_bytes.append(0x20)

    out_total = 12 + 8 + len(json_bytes) + 8 + len(bin_chunk)
    header = struct.pack("<III", 0x46546C67, 2, out_total)
    j_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    b_hdr = struct.pack("<II", len(bin_chunk), 0x004E4942)
    glb_path.write_bytes(header + j_hdr + bytes(json_bytes) + b_hdr + bytes(bin_chunk))

    # Re-parse header and key fields to confirm integrity
    verify_raw = glb_path.read_bytes()
    vmagic, vver, vlen = struct.unpack_from("<III", verify_raw, 0)
    if vmagic != 0x46546C67 or vver != 2 or vlen != len(verify_raw):
        raise RuntimeError("Repacked GLB failed length verification")

    mesh_color_count = sum(
        1
        for m in json_chunk.get("meshes", [])
        if any("COLOR_0" in p.get("attributes", {}) for p in m.get("primitives", []))
    )

    return {
        "glb_bytes": int(len(verify_raw)),
        "glb_mb": round(len(verify_raw) / 1_048_576, 3),
        "animation_name": anim_name,
        "animated_fluid_nodes": k_frames,
        "duration_s": round(t_end, 4),
        "glb_fps": float(glb_fps),
        "step_samplers": len(samplers),
        "meshes_total": len(json_chunk.get("meshes", [])),
        "meshes_with_color0": mesh_color_count,
        "materials": [m.get("name") for m in json_chunk.get("materials", [])],
    }


def _select_sampled_frames(
    scene: Any,
    dprops: Optional[Any],
    water_mat: Optional[Any],
    frame_start: int,
    frame_end: int,
    target_count: int,
) -> list[int]:
    """Identify non-empty FLIP fluid frames in [frame_start, frame_end] and sample target_count."""
    non_empty: list[int] = []
    for f in range(int(frame_start), int(frame_end) + 1):
        surf_obj = _load_flip_frame(scene, dprops, f, water_mat)
        if surf_obj is None:
            continue
        depsgraph = bpy.context.evaluated_depsgraph_get()
        mesh_eval = getattr(surf_obj.evaluated_get(depsgraph), "data", None)
        if mesh_eval is not None and len(mesh_eval.vertices) >= 12:
            non_empty.append(f)

    if len(non_empty) == 0:
        raise RuntimeError(
            f"No non-empty FLIP fluid_surface frames found in [{frame_start}, {frame_end}]."
        )
    if len(non_empty) <= target_count:
        return non_empty

    idxs = np.linspace(0, len(non_empty) - 1, int(target_count))
    chosen: list[int] = []
    seen = set()
    for raw_i in idxs:
        f = non_empty[int(round(float(raw_i)))]
        if f not in seen:
            chosen.append(f)
            seen.add(f)
    # Fill any duplicate slot if rounding collided
    for f in non_empty:
        if len(chosen) >= target_count:
            break
        if f not in seen:
            chosen.append(f)
            seen.add(f)
    chosen.sort()
    return chosen


def run_export(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    if args.blend and os.path.isfile(args.blend) and bpy.data.filepath != os.path.abspath(args.blend):
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(args.blend))

    gpu_setup.ensure_flip_fluids_enabled(verbose=True)
    design = json.loads(Path(args.design_json).read_text(encoding="utf-8"))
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

    water_mat = bpy.data.materials.get("Canal_Water") or bpy.data.materials.get("Water")
    sampled_frames = _select_sampled_frames(
        scene,
        dprops,
        water_mat,
        args.frame_start,
        args.frame_end,
        args.target_frames,
    )
    print(
        f"[export_white_glb] Sampled {len(sampled_frames)} non-empty frames: "
        f"{sampled_frames[0]}..{sampled_frames[-1]}",
        flush=True,
    )

    out_dir = Path(args.out_dir).resolve()
    cycles_dir = out_dir / "cycles_frames"
    cycles_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Part A: Pure #FFFFFF White-Background Cycles OptiX Frames + Stills
    # ------------------------------------------------------------------
    _setup_white_studio_world(scene)
    gpu_info = gpu_setup.configure_render(
        scene,
        engine="CYCLES",
        compute_type="AUTO",
        include_cpu=False,
        persistent_data=True,
        use_denoising=True,
        denoiser="AUTO",
        use_adaptive_sampling=True,
        samples=int(args.cycles_samples),
        adaptive_threshold=0.025,
        use_texture_cache=True,
        verbose=True,
    )
    scene.render.film_transparent = True
    if hasattr(scene.cycles, "film_transparent_glass"):
        scene.cycles.film_transparent_glass = False
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    cam_aerial = bpy.data.objects.get("Cam_Aerial_Overview")
    if cam_aerial is not None:
        scene.camera = cam_aerial
    scene.render.resolution_x = int(args.res_x)
    scene.render.resolution_y = int(args.res_y)

    t_cycles0 = time.perf_counter()
    rendered_frames: list[tuple[int, int, Path]] = []
    for idx, sim_f in enumerate(sampled_frames):
        _load_flip_frame(scene, dprops, sim_f, water_mat)
        frame_png = cycles_dir / f"frame_{idx:04d}.png"
        scene.render.filepath = str(frame_png)
        bpy.ops.render.render(write_still=True)
        rendered_frames.append((idx, int(sim_f), frame_png))
        if idx % 10 == 0 or idx == len(sampled_frames) - 1:
            print(
                f"[cycles_white] rendered frame {idx + 1}/{len(sampled_frames)} (sim {sim_f}) -> {frame_png.name}",
                flush=True,
            )

    # 3 high-resolution showcase white-background stills at final sampled frame
    steady_f = sampled_frames[-1]
    _load_flip_frame(scene, dprops, steady_f, water_mat)
    scene.cycles.samples = int(args.still_samples)
    scene.render.resolution_x = int(args.still_res_x)
    scene.render.resolution_y = int(args.still_res_y)

    rendered_stills: list[tuple[str, Path]] = []
    for cam_name, fname in (
        ("Cam_Aerial_Overview", "view_aerial_white.png"),
        ("Cam_Bend_Closeup", "view_bend_closeup_white.png"),
        ("Cam_Top_Plan", "view_top_plan_white.png"),
    ):
        cam_obj = bpy.data.objects.get(cam_name)
        if cam_obj is None:
            continue
        scene.camera = cam_obj
        still_path = out_dir / fname
        scene.render.filepath = str(still_path)
        bpy.ops.render.render(write_still=True)
        rendered_stills.append((fname, still_path))

    batch_items: list[tuple[Path, Optional[int]]] = [(p, None) for _, _, p in rendered_frames] + [
        (p, MAX_PNG_BYTES) for _, p in rendered_stills
    ]
    batch_audits = composite_rgba_batch_over_white(batch_items)

    cycles_stats: list[dict[str, Any]] = []
    for idx, sim_f, p in rendered_frames:
        a = dict(batch_audits[str(p)])
        a["sim_frame"] = sim_f
        a["out_index"] = idx
        cycles_stats.append(a)

    stills_audit: dict[str, Any] = {}
    for fname, p in rendered_stills:
        st_audit = dict(batch_audits[str(p)])
        stills_audit[fname] = st_audit
        print(
            f"[cycles_white] still {fname} ({st_audit['width']}x{st_audit['height']}, "
            f"{st_audit['bytes']} B, corner_min={st_audit['corner_min_rgb']})",
            flush=True,
        )
    cycles_wall_s = time.perf_counter() - t_cycles0

    # ------------------------------------------------------------------
    # Part B: Animated glTF 2.0 (.glb) Export for Google <model-viewer>
    # ------------------------------------------------------------------
    t_glb0 = time.perf_counter()
    # Compute XY center and minimum Z across the 4 static visual meshes
    pts_bound = []
    for nm in STATIC_VISUAL_NAMES:
        ob = bpy.data.objects.get(nm)
        if ob is not None and ob.type == "MESH" and ob.data is not None:
            mw = np.array(ob.matrix_world, dtype=np.float64)
            co = np.empty(len(ob.data.vertices) * 3, dtype=np.float32)
            ob.data.vertices.foreach_get("co", co)
            w = co.reshape((-1, 3)).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
            pts_bound.append(w)
    all_static = np.vstack(pts_bound)
    min_b = all_static.min(axis=0)
    max_b = all_static.max(axis=0)
    center_offset = (
        float(0.5 * (min_b[0] + max_b[0])),
        float(0.5 * (min_b[1] + max_b[1])),
        float(min_b[2]),
    )

    glb_mat_concrete = _create_glb_vertex_color_material("GLB_Canal_Concrete_Mat", roughness=0.84, metallic=0.02, ior=1.50)
    glb_mat_terrain = _create_glb_vertex_color_material("GLB_Canal_Terrain_Mat", roughness=0.92, metallic=0.0, ior=1.45)
    glb_mat_water = _create_glb_vertex_color_material(
        "GLB_Water_Fluid",
        roughness=0.08,
        metallic=0.04,
        ior=1.333,
        transmission=0.28,
        coat=1.0,
        coat_roughness=0.06,
    )

    static_objs = _bake_static_glb_meshes(design, center_offset, glb_mat_concrete, glb_mat_terrain)

    fluid_objs: list[Any] = []
    tri_counts: list[int] = []
    vert_counts: list[int] = []
    for idx, sim_f in enumerate(sampled_frames):
        surf_obj = _load_flip_frame(scene, dprops, sim_f, water_mat)
        f_obj, n_v, n_t = _create_decimated_fluid_frame_object(
            idx,
            surf_obj,
            center_offset,
            args.max_tris_per_frame,
            glb_mat_water,
        )
        fluid_objs.append(f_obj)
        vert_counts.append(n_v)
        tri_counts.append(n_t)

    glb_path = out_dir / "canal_120m_animated.glb"
    _export_glb_unanimated(static_objs + fluid_objs, glb_path)
    glb_meta = patch_glb_step_animation(glb_path, glb_fps=float(args.glb_fps), anim_name="Canal_FLIP_Flow")
    glb_wall_s = time.perf_counter() - t_glb0

    summary = {
        "blend_source": str(Path(args.blend).resolve()) if args.blend else bpy.data.filepath,
        "out_dir": str(out_dir),
        "gpu_config": gpu_info,
        "center_offset_m": [round(v, 4) for v in center_offset],
        "sampled_sim_frames": [int(f) for f in sampled_frames],
        "cycles_white_render": {
            "frames_count": len(cycles_stats),
            "resolution": f"{args.res_x}x{args.res_y}",
            "samples": int(args.cycles_samples),
            "corner_min_rgb_across_all": int(min(s["corner_min_rgb"] for s in cycles_stats)),
            "min_stddev_rgb": round(float(min(s["stddev_rgb"] for s in cycles_stats)), 3),
            "stills": stills_audit,
            "wall_s": round(cycles_wall_s, 3),
        },
        "glb_export": {
            **glb_meta,
            "path": str(glb_path),
            "fluid_vertices_min": int(min(vert_counts)),
            "fluid_vertices_max": int(max(vert_counts)),
            "fluid_tris_min": int(min(tri_counts)),
            "fluid_tris_max": int(max(tri_counts)),
            "wall_s": round(glb_wall_s, 3),
        },
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    summary_path = out_dir / "export_glb_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[export_white_glb] DONE in {summary['total_wall_s']:.2f}s | GLB={glb_meta['glb_mb']} MiB "
        f"({glb_meta['animated_fluid_nodes']} nodes, anim={glb_meta['animation_name']}, "
        f"color0_meshes={glb_meta['meshes_with_color0']}/{glb_meta['meshes_total']})",
        flush=True,
    )
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export pure white Cycles renders + animated GLB from baked canal.")
    p.add_argument("--blend", default="")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--design-json", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--frame-start", type=int, default=1)
    p.add_argument("--frame-end", type=int, default=96)
    p.add_argument("--target-frames", type=int, default=48)
    p.add_argument("--max-tris-per-frame", type=int, default=9000)
    p.add_argument("--glb-fps", type=float, default=12.0)
    p.add_argument("--cycles-samples", type=int, default=24)
    p.add_argument("--res-x", type=int, default=960)
    p.add_argument("--res-y", type=int, default=540)
    p.add_argument("--still-res-x", type=int, default=1280)
    p.add_argument("--still-res-y", type=int, default=720)
    p.add_argument("--still-samples", type=int, default=36)
    return p.parse_args(argv)


if __name__ == "__main__":
    if bpy is None:
        raise SystemExit("Run inside Blender: blender -b <blend> --python-exit-code 1 -P export_canal_white_and_glb.py -- ...")
    raise SystemExit(run_export(parse_args(_cli_argv())))
