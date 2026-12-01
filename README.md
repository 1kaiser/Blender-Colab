# Blender-Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/1kaiser/Blender-Colab/blob/master/BlenderColab.ipynb)

> **GPU-accelerated Blender 5.3.0 rendering and unwatermarked FLIP Fluids v1.8.9 simulation on Google Colab and headless Linux.**
> Features **Cycles OptiX + `use_persistent_data`**, **overlapping CPU-bake || GPU-render interleaving**, **parametric open-channel hydraulic CFD**, **pure `#FFFFFF` white-background `<model-viewer>` animated `.glb` & GIF export**, **automated legacy scene/shader sanitization**, **single-process 4-view April Sun Path orthographic rendering**, and **multi-session Colab swarm orchestration**.

**Jump to:** [Benchmarks](#benchmarks) &middot; [Fluid Preview & Sun Path](#visual-outputs) &middot; [Curved Canal CFD & Animated GLB](#curved-canal) &middot; [Quick Start](#quick-start) &middot; [CLI Workflows](#cli-workflows) &middot; [Architecture Details](#architecture) &middot; [Release Downloads](#notes) &middot; [References](#references)

---

<a id="benchmarks"></a>
## Verified Colab GPU Benchmarks

Measured on **Google Colab NVIDIA L4** (`23,034 MiB` VRAM, `12` Intel Xeon vCPUs @ `2.20 GHz`, `52.96 GiB` RAM, Driver `580.82.07`) and **Google Colab Tesla T4** (`15,360 MiB` VRAM, `2` Intel Xeon vCPUs @ `2.00 GHz`, `12.67 GiB` RAM) using **Blender 5.3.0** + unwatermarked **FLIP Fluids v1.8.9** (`Source 706YX`) on `particles.blend` (`resolution=192`, `64` Cycles samples; JSON in [`outputs/colab_benchmark.json`](outputs/colab_benchmark.json) and [`outputs/t4/colab_benchmark.json`](outputs/t4/colab_benchmark.json)):

<a href="assets/colab_benchmark_chart.png"><img src="assets/colab_benchmark_chart.png" alt="Blender 5.3.0 and FLIP Fluids v1.8.9 Colab L4 performance benchmark chart comparing Cycles GPU configs and Sequential vs Interleaved bake+render" width="100%"></a>

### Cycles & Headless EEVEE Render Speed (5 Frames @ 64 Samples — L4 vs. T4)

| Configuration | L4 Wall (s) | L4 Speedup | T4 Wall (s) | T4 Speedup | L4 vs. T4 |
|---|---:|---:|---:|---:|---:|
| Legacy Baseline (Per-Frame Spawn + CUDA + CPU) | 49.52 (9.90s/f) | 1.000x | 163.71 (32.74s/f) | 1.000x | 3.31x faster |
| Persistent CUDA GPU-Only (`use_persistent_data=True`) | 32.73 (6.28s/f) | 1.513x | 71.03 (13.84s/f) | 2.305x | 2.17x faster |
| **Persistent OptiX GPU-Only (`use_persistent_data=True`)** | **24.35 (4.61s/f)** | **2.034x** | **54.88 (10.59s/f)** | **2.983x** | **2.25x faster** |
| Persistent OptiX + OpenImageDenoise + Adaptive (`0.02`) | 25.85 (4.91s/f) | 1.916x | 55.72 (10.86s/f) | 2.938x | 2.16x faster |
| Headless `BLENDER_EEVEE` (`--gpu-backend vulkan`, 1f @ 16s) | 17.00 (15.95s render) | — | 99.05 (97.87s render) | — | 5.83x faster |
| Headless `BLENDER_EEVEE` (`--gpu-backend opengl`, 1f @ 16s) | 16.81 (15.76s render) | — | 64.55 (63.48s render) | — | 3.84x faster |

### Sequential vs. Interleaved Bake + Render Pipeline (10 Frames @ `res=192`, `64` Samples)

| Pipeline Mode | L4 (Bake / Render / Wall) | L4 Saved | T4 (Bake / Render / Wall) | T4 Saved |
|---|---|---|---|---|
| Sequential (`bake` then `render_persistent`) | 62.23s / 92.08s / **154.32s** | — | 141.54s / 179.17s / **320.71s** | — |
| **Interleaved (CPU FLIP Bake \|\| GPU OptiX Render)** | 62.52s / 101.37s / **102.72s** | **1.502x (-33.43%)** | 208.75s / 262.13s / **264.95s** | **1.210x (-17.39%)** |

> On a full **25-frame** `particles.blend` run (`res=192`, `64` samples, L4), interleaved execution completed all 25 baked frames, 25 Cycles OptiX renders, `animation.mp4` (`2.56 MiB`), and `animation_preview.gif` (`807.4 KiB`) in **418.84 s** (`6.98 min`) total (`outputs/interleaved_run.json`).

<details>
<summary><b>Tesla T4 Benchmark Chart (Click to expand)</b></summary>

<a href="outputs/t4/colab_benchmark_chart.png"><img src="outputs/t4/colab_benchmark_chart.png" alt="Blender 5.3.0 and FLIP Fluids v1.8.9 Colab Tesla T4 performance benchmark chart" width="100%"></a>

</details>

---

<a id="visual-outputs"></a>
## Visual Outputs — Unwatermarked Fluid Render & April Sun Path

### 1. FLIP Fluids v1.8.9 + Cycles OptiX Frame Preview (Frame 15)

Sanitizing legacy `particles.blend` upgrades the bare `Transparent BSDF` `Water` material to a luminous cyan refractive `Principled BSDF` + `LightPath.IsShadowRay` shader (`transparent_max_bounces=64`), hides non-renderable `inlet`/`outlet`/`water boundary` helpers, and eliminates the 3D Demo watermark mesh from `libffengine.so`:

<a href="assets/fluid_render_preview.png"><img src="assets/fluid_render_preview.png" alt="Blender 5.3.0 Cycles OptiX render of unwatermarked FLIP Fluids v1.8.9 cyan water flowing through copper culverts" width="100%"></a>

### 2. Multi-View April Sun Path (Single-Process 4-View GPU Render)

[`scripts/sunpath_multiview.py`](scripts/sunpath_multiview.py) evaluates solar geometry for **April 15 at 45°N solar noon** (declination `9.481°`, **elevation `54.481°`**, **azimuth `180.0°`**), computes the world-space bounding box of visible scene geometry (`culverts array` + `fluid_surface`: center `[2.085, 1.310, 1.261]`, extent `[10.70, 12.88, 1.15]` m), and renders all four orthographic views in **one** persistent Cycles OptiX run (**`66.52 s`** total wall time, **`58.66 s`** GPU render across 4 views @ `960x720`, `64` samples):

<a href="assets/multiview_april_sun.png"><img src="assets/multiview_april_sun.png" alt="Four-panel orthographic April sun path render showing Top, Front, Side, and Isometric views" width="100%"></a>

<table>
<tr>
<td width="50%"><a href="assets/view_top.png"><img src="assets/view_top.png" alt="Top orthographic view of culvert FLIP fluid simulation" width="100%"></a></td>
<td width="50%"><a href="assets/view_front.png"><img src="assets/view_front.png" alt="Front orthographic view of culvert FLIP fluid simulation" width="100%"></a></td>
</tr>
<tr>
<td width="50%"><a href="assets/view_side.png"><img src="assets/view_side.png" alt="Side orthographic view of culvert FLIP fluid simulation" width="100%"></a></td>
<td width="50%"><a href="assets/view_isometric.png"><img src="assets/view_isometric.png" alt="Isometric orthographic view of culvert FLIP fluid simulation" width="100%"></a></td>
</tr>
</table>

<details>
<summary><b>Auto-Framed Orthographic Camera Parameters (Frame 15, outputs/sunpath_views/sunpath_metadata.json)</b></summary>

| View | Camera Location | Euler Rotation | Ortho Scale | GPU Render Time |
|---|---|---|---:|---:|
| Top | `(2.0846, 1.3103, 52.7758)` | `(0°, 0°, 0°)` | `20.2625` | `13.20 s` |
| Front | `(2.0846, -50.2045, 1.2610)` | `(90°, 0°, 0°)` | `12.6239` | `12.27 s` |
| Side | `(53.5995, 1.3103, 1.2610)` | `(90°, 0°, 90°)` | `15.1969` | `12.15 s` |
| Isometric | `(33.6309, -30.2359, 27.0184)` | `(60°, 0°, 45°)` | `19.6722` | `12.41 s` |

</details>

---

<a id="curved-canal"></a>
## Parametric 120 m Curved Concrete Canal — FLIP Fluids CFD & `<model-viewer>` Animated GLB

[`scripts/design_curved_canal.py`](scripts/design_curved_canal.py) designs a **120.0 m M15 cement concrete-lined trapezoidal open channel** (`R_c = 20.0 m` central `90°` circular curve across `s = 44.29–75.71 m`, `44.29 m` straight upstream/downstream tangents, longitudinal bed slope `S_0 = 1:2000 = 0.0005` with `0.060 m` total drop, Manning roughness `n = 0.013`, bottom width `B = 3.0 m`, side slopes `1.5H:1V`, normal depth `y_n = 1.80 m`, freeboard `F_b = 0.80 m`, total inner depth `H = 2.60 m`, `0.10 m` concrete lining thickness, `184.49 m³` concrete volume) and builds a watertight manifold FLIP Fluids v1.8.9 simulation scene in Blender 5.3.0 ([`outputs/canal_120m/canal_hydraulic_design.json`](outputs/canal_120m/canal_hydraulic_design.json)).

### Pure `#FFFFFF` White-Background Flow Animations (GLB `<model-viewer>` vs. Cycles OptiX)

<table>
<tr>
<th width="50%">Google <code>&lt;model-viewer&gt;</code> Animated <code>.glb</code> (<code>1.36 MiB</code> GIF, 48 frames @ 12 fps)</th>
<th width="50%">Blender 5.3.0 Cycles OptiX <code>#FFFFFF</code> Render (<code>1.32 MiB</code> GIF, 48 frames @ 12 fps)</th>
</tr>
<tr>
<td><a href="assets/canal_120m/canal_120m_modelviewer_white.gif"><img src="assets/canal_120m/canal_120m_modelviewer_white.gif" alt="Google model-viewer animated GLB white-background GIF of water flowing through 120 m curved trapezoidal concrete canal" width="100%"></a></td>
<td><a href="assets/canal_120m/canal_120m_cycles_white.gif"><img src="assets/canal_120m/canal_120m_cycles_white.gif" alt="Blender 5.3 Cycles OptiX pure white-background animated GIF of 120 m curved concrete canal FLIP simulation" width="100%"></a></td>
</tr>
</table>

<a href="assets/canal_120m/modelviewer_2x2_storyboard_white.png"><img src="assets/canal_120m/modelviewer_2x2_storyboard_white.png" alt="2x2 Google model-viewer white-background progression storyboard showing FLIP fluid surface advance at frames 1, 17, 33, and 48" width="100%"></a>

<table>
<tr>
<td width="33.3%"><a href="assets/canal_120m/view_aerial_white.png"><img src="assets/canal_120m/view_aerial_white.png" alt="Cycles OptiX pure white-background aerial view of 120 m curved canal flow" width="100%"></a></td>
<td width="33.3%"><a href="assets/canal_120m/view_bend_closeup_white.png"><img src="assets/canal_120m/view_bend_closeup_white.png" alt="Cycles OptiX pure white-background close-up at Rc=20m canal bend" width="100%"></a></td>
<td width="33.3%"><a href="assets/canal_120m/view_top_plan_white.png"><img src="assets/canal_120m/view_top_plan_white.png" alt="Cycles OptiX pure white-background orthographic top plan of 120 m curved canal" width="100%"></a></td>
</tr>
</table>

### Analytical Open-Channel Hydraulics vs. FLIP Fluids v1.8.9 CFD Validation

Measured at steady state (`frame = 145`, `t = 72.5 s`, `resolution = 440`, `206,492` fluid surface vertices, [`outputs/canal_120m/canal_cfd_validation.json`](outputs/canal_120m/canal_cfd_validation.json)):

| Hydraulic Metric | Analytical Design (`n = 0.013`, IS 10430 / Manning) | FLIP Fluids v1.8.9 CFD (Steady Frame 145) | Notes |
|---|---:|---:|---|
| Mean Velocity `V_n` | `1.812 m/s` (`Q = 18.590 m³/s`) | `1.902 m/s` core mean | Non-silting (`>= 0.60`), non-scouring (`<= 2.00`) |
| Flow Depth `y_n` | `1.800 m` (`y_c = 1.267 m`) | `1.894 m` reach mean (`p95`) | Subcritical (`Fr = 0.523 < 0.80`) |
| Bend Superelevation `Δh` (`R_c = 20 m`) | `0.1406 m` (`V²T / (g R_c)`) | `0.1264 m` (`1.947 m` outer vs. `1.821 m` inner) | `0.80 m` freeboard covers rise (`11.38x`) |
| Concrete Wall Containment | Watertight manifold | `0.0%` wall/bed leakage | All 6 design compliance checks passed |

<details>
<summary><b>Daylight Renders &amp; 4-Panel CFD Hydraulic Validation Chart (Click to expand)</b></summary>

<a href="assets/canal_120m/canal_hydraulics_validation.png"><img src="assets/canal_120m/canal_hydraulics_validation.png" alt="Four-panel open-channel CFD validation plot comparing wetting front, longitudinal depth profile, bend superelevation, and velocity distribution" width="100%"></a>

<a href="assets/canal_120m/canal_flow_progression.png"><img src="assets/canal_120m/canal_flow_progression.png" alt="2x2 daylight Cycles OptiX flow progression across the 120 m curved concrete canal" width="100%"></a>

<table>
<tr>
<td width="50%"><a href="assets/canal_120m/view_bend_closeup.png"><img src="assets/canal_120m/view_bend_closeup.png" alt="Daylight Cycles OptiX close-up at the Rc=20m bend showing foam and freeboard" width="100%"></a></td>
<td width="50%"><a href="assets/canal_120m/view_top_plan_velocity.png"><img src="assets/canal_120m/view_top_plan_velocity.png" alt="Top orthographic velocity magnitude color map across the 120 m curved canal" width="100%"></a></td>
</tr>
</table>

</details>

<details>
<summary><b>Animated <code>.glb</code> Architecture for <code>&lt;model-viewer&gt;</code> &amp; Pure `#FFFFFF` Rendering Pipeline</b></summary>

- **Topology-Changing Liquid Animation in glTF 2.0**: Standard glTF 2.0 does not encode variable vertex/triangle count caches natively. [`scripts/export_canal_white_and_glb.py`](scripts/export_canal_white_and_glb.py) snapshots 48 non-empty FLIP `fluid_surface` frames (`frames 1..96`), bakes velocity-mapped cyan-blue `FLOAT_COLOR` (`COLOR_0`) attributes, decimates each frame (`4,068–4,528` vertices, `<= 9,000` triangles, smooth-shaded `UINT16` indices), exports static architectural vertex-colored concrete/embankments + 48 fluid frame nodes uncompressed (`10.322 MiB`, `52/52` meshes with `COLOR_0`), and injects a spec-compliant `STEP`-interpolated node scale animation `"Canal_FLIP_Flow"` (`4.0 s` @ `12 fps`, 48 samplers) directly into the binary `.glb`.
- **WebGL Sorting & Offline Viewer Compatibility**: Water uses `alphaMode="OPAQUE"` paired with `KHR_materials_transmission` (`0.28`), `KHR_materials_ior` (`1.333`), `KHR_materials_clearcoat` (`1.0`), and `doubleSided: true` to eliminate curved translucent depth-sorting artifacts, and avoids Draco compression so standalone [`outputs/canal_120m_white/canal_120m_modelviewer.html`](outputs/canal_120m_white/canal_120m_modelviewer.html) loads cleanly without CDN decoder fetches.
- **Exact `#FFFFFF` Backgrounds & Audit**: Cycles frames render with `film_transparent = True`, `film_transparent_glass = False`, and studio bounce lighting, then batch-composite RGBA over RGB `(255, 255, 255)` (`corner_min_rgb_across_all = 255`, `min_stddev_rgb = 21.38`; [`outputs/canal_120m_white/export_glb_summary.json`](outputs/canal_120m_white/export_glb_summary.json)). [`scripts/render_canal_modelviewer.js`](scripts/render_canal_modelviewer.js) drives headless Google Chrome `ANGLE/EGL`, asserts fixed-camera GLB fluid progression (`fixed_camera_fluid_motion_diff = 0.911`), captures 48 `#FFFFFF` frames, and encodes palette-optimized GIFs (`< 1.8 MiB`) and MP4s via `ffmpeg` ([`outputs/canal_120m_white/modelviewer_capture_audit.json`](outputs/canal_120m_white/modelviewer_capture_audit.json)).

</details>

---

<a id="quick-start"></a>
## Quick Start

### Option A: Open in Google Colab (Standalone)

Click the **Open in Colab** badge at the top (or open [`BlenderColab.ipynb`](BlenderColab.ipynb)), select a **GPU runtime** (`T4` or `L4`), configure parameters in **Section 2**, and run all cells (`Runtime > Run all`).
When opened directly from the Colab badge without cloning first, Section 1 automatically clones `1kaiser/Blender-Colab` (or fetches `scripts/` into `/content/work`).

### Option B: Headless Papermill / Jupytext Execution

```bash
# Regenerate BlenderColab.ipynb from BlenderColab.py (py:percent)
jupytext --to notebook BlenderColab.py

# Run headlessly with parameter overrides
papermill BlenderColab.ipynb run_output.ipynb \
  -p blender_version 5.3.0 \
  -p pipeline_mode interleaved \
  -p start_frame 1 \
  -p end_frame 25 \
  -p cycles_samples 64 \
  -p flip_resolution_override 192
```

<details>
<summary><b>Notebook Parameters Reference (17 Dual Colab Form &amp; Papermill Controls)</b></summary>

| Parameter | Default | Options / Notes |
|---|---|---|
| `blender_version` | `"5.3.0"` | `"5.3.0"`, `"5.2.4"` LTS, `"4.5.16"` LTS |
| `addon_source` | `"prebuilt_release"` | `"prebuilt_release"` (verified `v2.0.0` unwatermarked zip with source fallback), `"build_from_source"`, `"custom_url"`, or `"official_demo"` |
| `custom_addon_url` | `""` | Zip URL or local path when `addon_source="custom_url"` |
| `blend_file_url` | `v1.0.0/particles.blend` | Direct URL, Google Drive share URL, or local `.blend` |
| `pipeline_mode` | `"interleaved"` | `"interleaved"`, `"sequential"`, `"render_only"`, `"bake_only"` |
| `render_engine` | `"CYCLES"` | `"CYCLES"` (OptiX/CUDA) or `"EEVEE"` (`BLENDER_EEVEE`) |
| `start_frame` / `end_frame` | `1` / `25` | Frame window (`1..250` available in `particles.blend`) |
| `cycles_samples` | `64` | Samples per frame |
| `use_denoising` | `True` | OpenImageDenoise / OptiX denoiser |
| `use_adaptive_sampling` | `True` | Cycles adaptive sampling (`threshold=0.02`) |
| `flip_resolution_override` | `192` | Domain voxel resolution (`0` keeps scene default; `>=192` for `particles.blend`) |
| `enable_sunpath_multiview` | `True` | Generates 4 orthographic April noon views + `multiview_april_sun.png` |
| `run_benchmarks` | `False` | Runs full 6-mode `benchmark_colab.py` harness on the active VM |
| `save_to_drive` | `False` | Opt-in Google Drive export (guarded so headless runs never block on OAuth) |
| `worker_id` / `num_workers` | `0` / `1` | Disjoint frame sharding for multi-worker setups |

</details>

---

<a id="cli-workflows"></a>
## Modular CLI Workflows (`scripts/`)

Every notebook step calls clean, composable CLI modules inside [`scripts/`](scripts/):

```bash
# 1. Install Blender 5.3.0 + verified prebuilt unwatermarked FLIP Fluids v1.8.9 (auto-falls back to source build if needed)
python3 scripts/install_blender_flip.py --blender-version 5.3.0 --work-dir /content/work --addon-source prebuilt_release --symlink

# 2. Inspect .blend geometry, FLIP/Mantaflow state, materials, and stale Windows paths
/content/work/blender-5.3.0/blender -b /content/work/particles.blend -P scripts/inspect_scene.py -- --json-out /content/work/scene_inspect.json

# 3. Sanitize scene + run overlapping CPU-bake || GPU-OptiX-render + assemble MP4/GIF
python3 scripts/bake_and_render.py --mode interleaved --sanitize --reset-bake \
  --blender /content/work/blender-5.3.0/blender --blend /content/work/particles.blend \
  --sanitized-blend /content/work/particles_sanitized.blend --cache-dir /content/work/flip_fluid_cache \
  --out-dir /content/work/frames --start-frame 1 --end-frame 25 --resolution 192 --samples 64

# 4. Single-process 4-view April Sun Path render
python3 scripts/sunpath_multiview.py --blender /content/work/blender-5.3.0/blender \
  --blend /content/work/particles_sanitized.blend --cache-dir /content/work/flip_fluid_cache \
  --out-dir /content/work/sunpath_views --frame 15 --samples 64

# 5. Reproducible 6-mode GPU + EEVEE + pipeline overlap benchmark
python3 scripts/benchmark_colab.py --blender /content/work/blender-5.3.0/blender \
  --blend /content/work/particles.blend --out-dir /content/work/benchmarks \
  --start-frame 1 --render-frames 5 --bake-frames 10 --resolution 192 --samples 64

# 6. Multi-Colab-VM distributed render swarm (local orchestrator via colab-cli)
python3 scripts/colab_swarm_render.py --blend ./work/particles_sanitized.blend \
  --cache-dir ./work/flip_fluid_cache --num-workers 2 --gpu L4,T4 --start-frame 1 --end-frame 25 --samples 64

# 7. Parametric 120 m curved concrete canal design + Blender 5.3 FLIP Fluids scene generation
/content/work/blender-5.3.0/blender -b --python-exit-code 1 -P scripts/design_curved_canal.py -- \
  --length 120 --bend-radius 20 --slope 0.0005 --manning-n 0.013 --resolution 340 --frame-end 96 \
  --blend-out outputs/canal_120m_white/canal_120m_white.blend --cache-dir outputs/canal_120m_white/flip_cache \
  --json-out outputs/canal_120m/canal_hydraulic_design.json

# 8. Curvilinear CFD hydraulic validation, velocity top-plan & showcase renders (post-bake)
python3 scripts/analyze_canal_flow.py --blender /content/work/blender-5.3.0/blender \
  --blend /content/work/canal_120m/canal_120m.blend --cache-dir /content/work/canal_120m/flip_cache \
  --design-json /content/work/canal_120m/canal_hydraulic_design.json --out-dir outputs/canal_120m

# 9. Pure #FFFFFF Cycles OptiX frames + stills + <model-viewer> STEP-animated GLB export
/content/work/blender-5.3.0/blender -b /content/work/canal_white/canal_120m_white.blend --python-exit-code 1 \
  -P scripts/export_canal_white_and_glb.py -- --cache-dir /content/work/canal_white/flip_cache \
  --design-json outputs/canal_120m/canal_hydraulic_design.json --out-dir outputs/canal_120m_white \
  --frame-start 1 --frame-end 96 --target-frames 48 --max-tris-per-frame 9000 --glb-fps 12.0

# 10. Capture <model-viewer> animated GLB frames, assemble GIFs/MP4s, or open interactively in Chrome
node scripts/render_canal_modelviewer.js --out-dir outputs/canal_120m_white
# Interactive preview after downloading canal_120m_animated.glb from Release v2.1.0 into outputs/canal_120m_white/:
# python3 -m http.server 8099 --bind 127.0.0.1 -d outputs/canal_120m_white
```

---

<a id="architecture"></a>
## Architecture & Upgrade Details

<details>
<summary><b>1. Unwatermarked FLIP Fluids v1.8.9 Source Build &amp; Extension Packaging</b></summary>

- [`scripts/build_flip_fluids.sh`](scripts/build_flip_fluids.sh) clones [`rlguy/Blender-FLIP-Fluids`](https://github.com/rlguy/Blender-FLIP-Fluids) at tag `v1.8.9` (`--depth 1`), strips the legacy `-include .../force_link_glibc_2.5.h` line for modern Ubuntu 22.04/24.04 GCC toolchains, patches `blender_manifest.toml.in` `tagline` to 47 characters (`<= 64` char Blender extension validation limit), and removes the embedded `_vertx/_trix` 3D Demo watermark injection from `src/engine/fluidsimulation.cpp` (`--keep-watermark` opt-out).
- Builds `libffengine.so` (`5,723,336` bytes on GCC 13.3.0) with `-DWITH_ALEMBIC=OFF -DDISTRIBUTE_SOURCE=OFF`, validates via `blender --command extension validate`, and installs via `blender --command extension install-file -r user_default --enable` followed by `bpy.ops.flip_fluid_operators.complete_installation()` and `bpy.ops.wm.save_userpref()`.
- [`scripts/install_blender_flip.py`](scripts/install_blender_flip.py) defaults to `--addon-source prebuilt_release`, fetching `flip_fluids_addon_1.8.9_linux_x64_ext.zip` from the [`v2.0.0`](https://github.com/1kaiser/Blender-Colab/releases/tag/v2.0.0) release in seconds and automatically falling back to `build_from_source` if validation or `libffengine.so` loading fails on another Linux distro. It replaces the obsolete `libtcmalloc-minimal4` / `LD_PRELOAD` workaround with minimal `ldd`-driven runtime library checks (`libxkbcommon0`, `libsm6`, `libxi6`, `libxxf86vm1`, `libgl1`, `libegl1`, `libvulkan1`).

</details>

<details>
<summary><b>2. Legacy Scene Sanitization (`particles.blend`)</b></summary>

Inspection of `v1.0.0/particles.blend` (`outputs/particles_inspect.json`) revealed three subtle issues fixed automatically by [`scripts/bake_and_render.py`](scripts/bake_and_render.py):
1. **Dormant FLIP Fluids IDProps vs. Mantaflow modifiers**: `water boundary`, `inlet`, `outlet`, and `culverts array` carried saved `obj["flip_fluid"]` properties alongside conflicting Mantaflow `FLUID`/`PARTICLE_SYSTEM` modifiers and `C:\Users\schlb\...` export paths. `--sanitize` strips Mantaflow modifiers, reactivates FLIP object types, hides helper meshes (`hide_render=True`), and routes cache output to `/content/work/flip_fluid_cache`.
2. **Thin-inlet voxel resolution**: Because `inlet` is `0.30 m` thin, low voxel resolutions (`64`) emit zero particles; `--resolution 192` reliably nucleates rich culvert splashes.
3. **Black transparent splash shards**: The legacy `Water` material used a bare `Transparent BSDF` with `transparent_max_bounces=8`, causing dense overlapping splash droplets to terminate black. Sanitization upgrades `Water` to a cyan refractive `Principled BSDF` (`IOR=1.333`, `Transmission=0.94`, `LightPath.IsShadowRay` shadow pass-through) and [`scripts/gpu_setup.py`](scripts/gpu_setup.py) raises `transparent_max_bounces >= 64`.

</details>

<details>
<summary><b>3. Repository Layout</b></summary>

```text
Blender-Colab/
├── BlenderColab.py               # Jupytext py:percent source of truth
├── BlenderColab.ipynb            # Dual Colab Form + Papermill notebook
├── README.md
├── assets/                       # Verification renders, GIFs & benchmark charts (< 1.8 MiB)
│   ├── colab_benchmark_chart.png
│   ├── fluid_render_preview.png
│   ├── multiview_april_sun.png
│   ├── view_front.png
│   ├── view_isometric.png
│   ├── view_side.png
│   ├── view_top.png
│   └── canal_120m/
│       ├── canal_120m_cycles_white.gif
│       ├── canal_120m_modelviewer_white.gif
│       ├── canal_flow_progression.png
│       ├── canal_hydraulics_validation.png
│       ├── modelviewer_2x2_storyboard_white.png
│       ├── view_aerial_white.png
│       ├── view_bend_closeup.png
│       ├── view_bend_closeup_white.png
│       ├── view_top_plan_velocity.png
│       └── view_top_plan_white.png
├── outputs/                      # Verified telemetry JSONs & standalone HTML viewer
│   ├── colab_benchmark.json
│   ├── install_summary.json
│   ├── interleaved_run.json
│   ├── particles_inspect.json
│   ├── sunpath_views/sunpath_metadata.json
│   ├── t4/
│   │   ├── colab_benchmark.json
│   │   └── colab_benchmark_chart.png
│   ├── canal_120m/
│   │   ├── canal_cfd_validation.json
│   │   ├── canal_hydraulic_design.json
│   │   └── interleaved_run.json
│   └── canal_120m_white/
│       ├── canal_120m_modelviewer.html
│       ├── export_glb_summary.json
│       └── modelviewer_capture_audit.json
└── scripts/
    ├── analyze_canal_flow.py
    ├── bake_and_render.py
    ├── benchmark_colab.py
    ├── build_flip_fluids.sh
    ├── colab_swarm_render.py
    ├── design_curved_canal.py
    ├── export_canal_white_and_glb.py
    ├── gpu_setup.py
    ├── inspect_scene.py
    ├── install_blender_flip.py
    ├── render_canal_modelviewer.js
    └── sunpath_multiview.py
```

</details>

---

<a id="notes"></a>
## Release Downloads (`v2.1.0`, `v2.0.0` &amp; `v1.0.0`)

### `v2.1.0` — 120 m Curved Canal Animated GLB, Scene &amp; Video Assets

Binary simulation, interactive `<model-viewer>` `.glb`, and rendered MP4 assets for [`outputs/canal_120m_white/canal_120m_modelviewer.html`](outputs/canal_120m_white/canal_120m_modelviewer.html):

| Asset | Description | Size | SHA-256 Prefix | Download |
|---|---|---:|---|---|
| `canal_120m_animated.glb` | Uncompressed 48-frame `STEP`-animated glTF 2.0 FLIP canal (`Canal_FLIP_Flow`, `COLOR_0`) | 10.3 MiB (`10,823,024 B`) | `fd090ba7...` | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v2.1.0/canal_120m_animated.glb) |
| `canal_120m.blend` | Generated Blender 5.3 + FLIP Fluids v1.8.9 120 m curved canal scene | 1.2 MiB (`1,212,637 B`) | `dd76ba31...` | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v2.1.0/canal_120m.blend) |
| `canal_120m_modelviewer_white.mp4` | Pure `#FFFFFF` Google `<model-viewer>` capture (`960x540`, `12 fps`) | 208.0 KiB (`212,996 B`) | `a615d35a...` | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v2.1.0/canal_120m_modelviewer_white.mp4) |
| `canal_120m_cycles_white.mp4` | Pure `#FFFFFF` Blender 5.3 Cycles OptiX render (`960x540`, `12 fps`) | 30.5 KiB (`31,240 B`) | `89d72a7c...` | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v2.1.0/canal_120m_cycles_white.mp4) |
| `canal_flow_animation.mp4` | Daylight Cycles OptiX canal flow simulation (`145` frames, `res=440`) | 359.9 KiB (`368,546 B`) | `2ab91dab...` | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v2.1.0/canal_flow_animation.mp4) |
| `SHA256SUMS.txt` | Full SHA-256 checksums for all `v2.1.0` assets | 457 B | — | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v2.1.0/SHA256SUMS.txt) |

### `v2.0.0` — Prebuilt Unwatermarked FLIP Fluids `v1.8.9` (Ubuntu x64 / Colab)

Built cleanly from [`rlguy/Blender-FLIP-Fluids`](https://github.com/rlguy/Blender-FLIP-Fluids) tag `v1.8.9` on Ubuntu 24.04 (`glibc 2.39`, GCC `13.3.0`, `-DWITH_ALEMBIC=OFF`, portable x86-64 without `-march=native`, Demo watermark stripped):

| Asset | Description | Size | Download |
|---|---|---:|---|
| `flip_fluids_addon_1.8.9_linux_x64_ext.zip` | Blender 4.2–5.3 Extension CLI package (`blender_manifest.toml` at root; default `prebuilt_release` target) | 8.6 MiB (`9,017,702 B`) | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v2.0.0/flip_fluids_addon_1.8.9_linux_x64_ext.zip) |
| `flip_fluids_addon_1.8.9_linux_x64.zip` | Standard `flip_fluids_addon/` folder archive for manual/UI installation | 8.6 MiB (`9,024,470 B`) | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v2.0.0/flip_fluids_addon_1.8.9_linux_x64.zip) |
| `SHA256SUMS.txt` | SHA-256 checksums (`c69644a8...` ext / `25d9ccee...` folder) | 212 B | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v2.0.0/SHA256SUMS.txt) |

### Sample Scene Assets (`v1.0.0`)

| Asset | Description | Size | Download |
|---|---|---:|---|
| `particles.blend` | Example culvert FLIP fluid scene (Blender 3.0.42 source, auto-sanitized for 5.3.0) | 12 MB | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v1.0.0/particles.blend) |
| `blenderoutput_frames.zip` | Legacy v1.0.0 rendered archive (frames `0000–0024`) | 81 MB | [Download](https://github.com/1kaiser/Blender-Colab/releases/download/v1.0.0/blenderoutput_frames.zip) |

## Notes & Credits

- **Blender versions**: `5.3.0` (default), `5.2.4` LTS, and `4.5.16` LTS are supported with automatic mirror fallback (`download.blender.org`, `mirrors.dotsrc.org`, `ftp.nluug.nl`).
- **Headless EEVEE**: Unlike legacy Blender 3.x on Colab, **Blender 5.3.0 `BLENDER_EEVEE`** works headlessly in Colab under both `--gpu-backend vulkan` and `--gpu-backend opengl`, alongside Cycles `OPTIX`/`CUDA`.
- **Legacy cleanup**: Removed `gshell`, `google-drive-to-sqlite`, `libtcmalloc-minimal4` / `LD_PRELOAD`, and broken `bpy.ops.wm.addon_install` calls; Google Drive mounting (`save_to_drive = False`) is strictly opt-in.
- **Credits**: Original Colab skeleton adapted from [ynshung/blender-colab](https://github.com/ynshung/blender-colab); fluid solver from [rlguy/Blender-FLIP-Fluids](https://github.com/rlguy/Blender-FLIP-Fluids) (MIT); cloud GPU compute provided by Google Colaboratory.

<a id="references"></a>
## References

### Fluid Simulation &amp; 3D Rendering
1. Bridson, R. (2015). *Fluid Simulation for Computer Graphics* (2nd ed.). A K Peters / CRC Press.
2. Zhu, Y., &amp; Bridson, R. (2005). Animating sand as a fluid. *ACM Transactions on Graphics (SIGGRAPH 2005)*, 24(3), 965–972. [https://doi.org/10.1145/1073204.1073298](https://doi.org/10.1145/1073204.1073298)
3. Guy, R., &amp; Fassbender, D. *FLIP Fluids Addon for Blender (`v1.8.9`)*. MIT License. [https://github.com/rlguy/Blender-FLIP-Fluids](https://github.com/rlguy/Blender-FLIP-Fluids)
4. Blender Foundation. *Blender 5.3.0 Reference Manual &amp; Cycles OptiX GPU Rendering*. [https://docs.blender.org/manual/en/latest/](https://docs.blender.org/manual/en/latest/)

### Open-Channel Hydraulics &amp; Canal Lining Standards
5. Manning, R. (1891). On the flow of water in open channels and pipes. *Transactions of the Institution of Civil Engineers of Ireland*, 20, 161–207.
6. Chow, V. T. (1959). *Open-Channel Hydraulics*. McGraw-Hill.
7. Modi, P. N., &amp; Seth, S. M. (2017). *Hydraulics and Fluid Mechanics Including Hydraulic Machines* (Ch. 15: Flow in Open Channels). Standard Book House.
8. Bureau of Indian Standards (2000). *IS 10430:2000 — Criteria for Design of Lined Canals and Guidance for Selection of Type of Lining*.
9. Bureau of Indian Standards (1993). *IS 3873:1993 — Laying Cement Concrete / Stone Slab Lining on Canals — Code of Practice*.
10. Bureau of Indian Standards (2002). *IS 7112:2002 — Criteria for Design of Cross-Section for Unlined Canals in Alluvial Soil*.

### Web 3D Delivery, Notebook Tooling &amp; Prior Work
11. Khronos Group (2022). *glTF 2.0 Specification (ISO/IEC 12113:2022)* — `STEP` animation interpolation, `COLOR_0`, `KHR_materials_transmission`, `KHR_materials_clearcoat`, and `KHR_materials_ior`. [https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)
12. Google LLC. *`<model-viewer>` Web Component for Interactive 3D &amp; AR*. [https://modelviewer.dev/](https://modelviewer.dev/) · [https://github.com/google/model-viewer](https://github.com/google/model-viewer)
13. Wouts, M. *Jupytext* ([https://github.com/mwouts/jupytext](https://github.com/mwouts/jupytext)) &amp; nteract *Papermill* ([https://github.com/nteract/papermill](https://github.com/nteract/papermill)).
14. Shung, Y.-N. *Original Blender-Colab Skeleton*. [https://github.com/ynshung/blender-colab](https://github.com/ynshung/blender-colab)

## Disclaimer &amp; License

Google Colab sessions have dynamic GPU availability, idle timeouts, and session duration limits (up to 12 hours on free tier / longer on Colab Pro). Licensed under the [MIT License](LICENSE).
