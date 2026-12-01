#!/usr/bin/env node
/**
 * render_canal_modelviewer.js
 * ============================================================================
 * Pure Node.js + Google <model-viewer> Animated GLB Frame Capture, GIF/MP4
 * Builder & Pixel Audit for the 120 m Curved Concrete Canal (#FFFFFF Output).
 *
 * Strictly uses /usr/bin/google-chrome (never firefox), bundles local
 * model-viewer.min.js + standalone canal_120m_modelviewer.html, serves over an
 * ephemeral 127.0.0.1 Range-enabled HTTP server, captures pure #FFFFFF PNG
 * frames across the GLB STEP animation ("Canal_FLIP_Flow"), assembles
 * palette-optimized GIFs (< 1.8 MiB) & H.264 MP4s for both <model-viewer> and
 * Cycles white-background frames, and tears down browser + server in finally{}.
 * ============================================================================
 */

"use strict";

const http = require("http");
const fs = require("fs");
const path = require("path");
const os = require("os");
const { execFileSync } = require("child_process");

const MAX_ARTIFACT_BYTES = 1_750_000; // strictly < 1.8 MiB / 2 MiB limit
const CDN_MV_SCRIPT_URL =
  "https://ajax.googleapis.com/ajax/libs/model-viewer/3.5.0/model-viewer.min.js";

function toRepoRel(p) {
  const rel = path.relative(process.cwd(), p);
  return (rel && !rel.startsWith("..") ? rel : p).replace(/\\/g, "/");
}

function resolveModelViewerJs(opts) {
  const candidates = [
    opts.modelViewerJs,
    process.env.MODEL_VIEWER_JS,
    path.join(opts.outDir, "model-viewer.min.js"),
    path.join(__dirname, "model-viewer.min.js"),
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return path.resolve(c);
  }
  return null;
}

function loadPlaywright() {
  const candidates = [
    process.env.PLAYWRIGHT_CORE_PATH,
    "playwright-core",
    "playwright",
    path.join(__dirname, "node_modules/playwright-core"),
    path.join(__dirname, "node_modules/playwright"),
    path.join(process.cwd(), "node_modules/playwright-core"),
    path.join(process.cwd(), "node_modules/playwright"),
  ].filter(Boolean);
  for (const c of candidates) {
    try {
      return require(c);
    } catch (_) {}
  }
  throw new Error(
    "Cannot locate playwright-core. Install locally or set PLAYWRIGHT_CORE_PATH."
  );
}

function findChromeBinary() {
  const home = os.homedir();
  const candidates = [
    process.env.CHROME_BIN,
    path.join(home, ".local/bin/google-chrome"),
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  const pwCache = path.join(home, ".cache/ms-playwright");
  if (fs.existsSync(pwCache)) {
    for (const sub of fs.readdirSync(pwCache).sort().reverse()) {
      const bin = path.join(pwCache, sub, "chrome-linux64", "chrome");
      if (fs.existsSync(bin)) return bin;
    }
  }
  throw new Error("Google Chrome binary not found.");
}

function findFfmpeg() {
  const home = os.homedir();
  const candidates = [
    process.env.FFMPEG_BIN,
    "/usr/bin/ffmpeg",
    path.join(home, ".miniforge/envs/num_python/bin/ffmpeg"),
    path.join(home, ".conda/envs/num_python/bin/ffmpeg"),
  ].filter(Boolean);
  for (const bin of candidates) {
    if (!fs.existsSync(bin)) continue;
    try {
      execFileSync(bin, ["-version"], { stdio: "ignore" });
      return bin;
    } catch (_) {}
  }
  throw new Error("Working ffmpeg binary not found.");
}

function parseArgs(argv) {
  const opts = {
    outDir: path.resolve(process.cwd(), "outputs/canal_120m_white"),
    glbName: "canal_120m_animated.glb",
    modelViewerJs: null,
    width: 960,
    height: 540,
    fps: 12,
    frames: 48,
    fixedCamera: false,
    orbitSpanDeg: 14,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--out-dir" && argv[i + 1]) opts.outDir = path.resolve(argv[++i]);
    else if (a === "--glb-name" && argv[i + 1]) opts.glbName = argv[++i];
    else if (a === "--model-viewer-js" && argv[i + 1])
      opts.modelViewerJs = path.resolve(argv[++i]);
    else if (a === "--width" && argv[i + 1]) opts.width = Number(argv[++i]);
    else if (a === "--height" && argv[i + 1]) opts.height = Number(argv[++i]);
    else if (a === "--fps" && argv[i + 1]) opts.fps = Number(argv[++i]);
    else if (a === "--frames" && argv[i + 1]) opts.frames = Number(argv[++i]);
    else if (a === "--fixed-camera") opts.fixedCamera = true;
    else if (a === "--orbit-span" && argv[i + 1]) opts.orbitSpanDeg = Number(argv[++i]);
  }
  return opts;
}

function buildStandaloneViewerHtml(glbFilename, mvScriptSrc = "./model-viewer.min.js") {
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>120 m Curved Concrete Canal — Animated FLIP Fluids GLB (&lt;model-viewer&gt;)</title>
<script type="module" src="${mvScriptSrc}"></script>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%; overflow: hidden;
    background: #ffffff !important;
    color: #0f172a;
    font-family: Inter, system-ui, -apple-system, sans-serif;
  }
  #stage {
    position: relative; width: 100vw; height: 100vh;
    background: #ffffff !important;
  }
  model-viewer {
    width: 100%; height: 100%;
    background-color: #ffffff !important;
    --poster-color: #ffffff;
  }
  body.kiosk #hud, body.kiosk #controls { display: none !important; }

  #hud {
    position: absolute; top: 14px; left: 14px; right: 14px;
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    pointer-events: none; z-index: 20;
  }
  .pill {
    background: rgba(255, 255, 255, 0.94);
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 8px 14px;
    font-size: 12.5px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    pointer-events: auto;
  }
  .pill strong { color: #0f172a; }
  .pill span { color: #475569; margin-left: 8px; }

  #controls {
    position: absolute; bottom: 16px; left: 50%; transform: translateX(-50%);
    background: rgba(255, 255, 255, 0.95);
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 10px 14px;
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.10);
    z-index: 20;
    max-width: calc(100vw - 28px);
  }
  button.btn {
    border: 1px solid #cbd5e1; background: #ffffff; color: #0f172a;
    border-radius: 7px; padding: 5px 10px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: 0.15s;
  }
  button.btn:hover { border-color: #2563eb; color: #2563eb; }
  button.btn.primary { background: #2563eb; border-color: #2563eb; color: #ffffff; }
  input[type="range"] { width: 170px; accent-color: #2563eb; cursor: pointer; }
  #time-readout {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; color: #334155; min-width: 96px; text-align: right;
  }
</style>
</head>
<body>
<div id="stage">
  <model-viewer
    id="mv"
    src="./${glbFilename}"
    autoplay
    animation-name="Canal_FLIP_Flow"
    camera-controls
    environment-image="neutral"
    tone-mapping="neutral"
    exposure="1.05"
    shadow-intensity="0.45"
    shadow-softness="0.90"
    camera-orbit="0deg 52deg 105%"
    field-of-view="34deg"
    min-camera-orbit="auto 0deg 20%"
    max-camera-orbit="auto 89deg 260%"
    interaction-prompt="none"
    alt="120 m Curved Concrete Trapezoidal Canal FLIP Fluids Simulation">
  </model-viewer>

  <div id="hud">
    <div class="pill">
      <strong>120 m Curved Concrete Canal — FLIP Fluids v1.8.9</strong>
      <span>L=120m | R_c=20m (90°) | S_0=1:2000 | n=0.013 | Q=18.59 m³/s</span>
    </div>
  </div>

  <div id="controls">
    <button class="btn primary" id="btn-play">Pause</button>
    <input id="scrubber" type="range" min="0" max="1" step="0.005" value="0" />
    <span id="time-readout">0.00 / 4.00 s</span>
    <button class="btn" id="btn-speed">1.0x</button>
    <button class="btn" data-orbit="0deg 52deg 105%" data-fov="34deg">Overview</button>
    <button class="btn" data-orbit="-28deg 56deg 62%" data-fov="32deg">Bend Close-Up</button>
    <button class="btn" data-orbit="0deg 2deg 108%" data-fov="32deg">Top Plan</button>
    <button class="btn" data-orbit="-128deg 65deg 86%" data-fov="35deg">Upstream</button>
  </div>
</div>

<script>
(function() {
  const params = new URLSearchParams(window.location.search);
  if (params.get("kiosk") === "1") {
    document.body.classList.add("kiosk");
  }

  const mv = document.getElementById("mv");
  const srcOverride = params.get("src");
  if (srcOverride) {
    mv.setAttribute("src", srcOverride);
  }
  const btnPlay = document.getElementById("btn-play");
  const btnSpeed = document.getElementById("btn-speed");
  const scrubber = document.getElementById("scrubber");
  const timeReadout = document.getElementById("time-readout");
  const speeds = [0.5, 1.0, 2.0];
  let speedIdx = 1;

  window.__mvLoaded = false;

  mv.addEventListener("load", () => {
    const anims = mv.availableAnimations || [];
    if (anims.length > 0 && !mv.animationName) {
      mv.animationName = anims[0];
    }
    mv.play();
    window.__mvLoaded = true;
  });

  btnPlay.addEventListener("click", () => {
    if (mv.paused) {
      mv.play();
      btnPlay.textContent = "Pause";
    } else {
      mv.pause();
      btnPlay.textContent = "Play";
    }
  });

  btnSpeed.addEventListener("click", () => {
    speedIdx = (speedIdx + 1) % speeds.length;
    const s = speeds[speedIdx];
    mv.timeScale = s;
    btnSpeed.textContent = s.toFixed(1) + "x";
  });

  scrubber.addEventListener("input", () => {
    const dur = mv.duration || 4.0;
    mv.pause();
    btnPlay.textContent = "Play";
    mv.currentTime = Number(scrubber.value) * dur;
  });

  document.querySelectorAll("button[data-orbit]").forEach((btn) => {
    btn.addEventListener("click", () => {
      mv.cameraOrbit = btn.dataset.orbit;
      if (btn.dataset.fov) mv.fieldOfView = btn.dataset.fov;
    });
  });

  function updateClock() {
    if (window.__mvLoaded && mv.duration > 0) {
      const dur = mv.duration;
      const cur = mv.currentTime || 0;
      if (!mv.paused) {
        scrubber.value = String((cur % dur) / dur);
      }
      timeReadout.textContent = (cur % dur).toFixed(2) + " / " + dur.toFixed(2) + " s";
    }
    requestAnimationFrame(updateClock);
  }
  requestAnimationFrame(updateClock);
})();
</script>
</body>
</html>
`;
}

function startStaticRangeServer(rootDir) {
  const mimeMap = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".png": "image/png",
    ".json": "application/json; charset=utf-8",
  };
  const server = http.createServer((req, res) => {
    const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
    if (urlPath === "/favicon.ico") {
      res.writeHead(204);
      res.end();
      return;
    }
    const rel = urlPath === "/" ? "/canal_120m_modelviewer.html" : urlPath;
    const safeRel = path.normalize(rel).replace(/^(\.\.(\/|\\|$))+/, "");
    const filePath = path.join(rootDir, safeRel);
    if (!filePath.startsWith(rootDir) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end("Not Found");
      return;
    }
    const ext = path.extname(filePath).toLowerCase();
    const mime = mimeMap[ext] || "application/octet-stream";
    const stat = fs.statSync(filePath);
    const total = stat.size;
    const rangeHdr = req.headers.range;

    if (rangeHdr) {
      const m = /bytes=(\d+)-(\d*)/.exec(rangeHdr);
      if (m) {
        const start = parseInt(m[1], 10);
        const end = m[2] ? Math.min(total - 1, parseInt(m[2], 10)) : total - 1;
        res.writeHead(206, {
          "Content-Range": `bytes ${start}-${end}/${total}`,
          "Accept-Ranges": "bytes",
          "Content-Length": end - start + 1,
          "Content-Type": mime,
          "Cache-Control": "no-store",
        });
        fs.createReadStream(filePath, { start, end }).pipe(res);
        return;
      }
    }

    res.writeHead(200, {
      "Content-Length": total,
      "Content-Type": mime,
      "Accept-Ranges": "bytes",
      "Cache-Control": "no-store",
    });
    fs.createReadStream(filePath).pipe(res);
  });

  return new Promise((resolve, reject) => {
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({
        url: `http://127.0.0.1:${addr.port}`,
        close: () => new Promise((r) => server.close(() => r())),
      });
    });
  });
}

async function probeHardwareWebGL2(chromium, executablePath) {
  let browser = null;
  try {
    browser = await chromium.launch({
      executablePath,
      headless: true,
      args: [
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--disable-extensions",
        "--disable-component-update",
        "--disable-background-networking",
        "--disable-sync",
        "--use-gl=angle",
        "--use-angle=gl-egl",
        "--ignore-gpu-blocklist",
      ],
    });
    const page = await browser.newPage();
    const ok = await page.evaluate(() => {
      const c = document.createElement("canvas");
      const gl = c.getContext("webgl2");
      if (!gl) return false;
      const r = String(gl.getParameter(gl.RENDERER) || "");
      return !/SwiftShader|llvmpipe/i.test(r);
    });
    return ok;
  } catch (_) {
    return false;
  } finally {
    if (browser) {
      try {
        await browser.close();
      } catch (_) {}
    }
  }
}

function encodeGifUnderLimit(ffmpegBin, framePattern, fpsIn, baseWidth, outGif) {
  const widths = [baseWidth, 760, 640, 540, 480];
  let chosenWidth = baseWidth;
  for (const w of widths) {
    const scaleW = w % 2 === 0 ? w : w - 1;
    execFileSync(
      ffmpegBin,
      [
        "-y",
        "-framerate",
        String(fpsIn),
        "-i",
        framePattern,
        "-vf",
        `fps=${Math.min(fpsIn, 15)},scale=${scaleW}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4`,
        "-loop",
        "0",
        outGif,
      ],
      { stdio: "ignore" }
    );
    chosenWidth = scaleW;
    if (fs.statSync(outGif).size <= MAX_ARTIFACT_BYTES) {
      break;
    }
  }
  return {
    path: outGif,
    bytes: fs.statSync(outGif).size,
    width: chosenWidth,
  };
}

function encodeMp4(ffmpegBin, framePattern, fpsIn, outMp4) {
  execFileSync(
    ffmpegBin,
    [
      "-y",
      "-framerate",
      String(fpsIn),
      "-i",
      framePattern,
      "-vf",
      "scale=trunc(iw/2)*2:trunc(ih/2)*2",
      "-c:v",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      "-crf",
      "20",
      outMp4,
    ],
    { stdio: "ignore" }
  );
  return {
    path: outMp4,
    bytes: fs.statSync(outMp4).size,
  };
}

async function run() {
  const opts = parseArgs(process.argv);
  const glbPath = path.join(opts.outDir, opts.glbName);
  if (!fs.existsSync(glbPath)) {
    throw new Error(`Animated GLB missing: ${glbPath}`);
  }

  // 1. Resolve local model-viewer.min.js (if available) or fall back to CDN, and write HTML
  fs.mkdirSync(opts.outDir, { recursive: true });
  const localMvSource = resolveModelViewerJs(opts);
  let mvScriptSrc = CDN_MV_SCRIPT_URL;
  if (localMvSource) {
    const localMvJs = path.join(opts.outDir, "model-viewer.min.js");
    if (path.resolve(localMvSource) !== path.resolve(localMvJs)) {
      fs.copyFileSync(localMvSource, localMvJs);
    }
    mvScriptSrc = "./model-viewer.min.js";
  }

  const htmlPath = path.join(opts.outDir, "canal_120m_modelviewer.html");
  fs.writeFileSync(htmlPath, buildStandaloneViewerHtml(opts.glbName, mvScriptSrc), "utf-8");

  const mvFramesDir = path.join(opts.outDir, "modelviewer_frames");
  fs.mkdirSync(mvFramesDir, { recursive: true });

  const { chromium } = loadPlaywright();
  const chromeBin = findChromeBinary();
  const ffmpegBin = findFfmpeg();

  let serverHandle = null;
  let browser = null;
  const consoleErrors = [];
  const pageErrors = [];

  try {
    serverHandle = await startStaticRangeServer(opts.outDir);
    const hasHw = await probeHardwareWebGL2(chromium, chromeBin);
    const launchArgs = [
      "--no-sandbox",
      "--disable-dev-shm-usage",
      "--disable-extensions",
      "--disable-component-update",
      "--disable-background-networking",
      "--disable-sync",
      "--enable-webgl",
      "--ignore-gpu-blocklist",
      ...(hasHw ? ["--use-gl=angle", "--use-angle=gl-egl"] : []),
    ];

    console.log(
      `[canal_mv] Server=${serverHandle.url} | Chrome=${chromeBin} | WebGL2=${hasHw ? "ANGLE/EGL" : "SwiftShader"}`
    );

    browser = await chromium.launch({
      executablePath: chromeBin,
      headless: true,
      args: launchArgs,
    });

    const context = await browser.newContext({
      viewport: { width: opts.width, height: opts.height },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => {
      pageErrors.push(String(err.message || err));
    });

    const viewerUrl = `${serverHandle.url}/canal_120m_modelviewer.html?kiosk=1`;
    await page.goto(viewerUrl, { waitUntil: "domcontentloaded", timeout: 60000 });
    await page.waitForFunction(() => window.__mvLoaded === true, { timeout: 120000 });
    await page.waitForTimeout(350);

    const mvMeta = await page.evaluate(() => {
      const mv = document.getElementById("mv");
      const c = document.createElement("canvas");
      const gl = c.getContext("webgl2");
      return {
        availableAnimations: mv.availableAnimations || [],
        animationName: mv.animationName,
        duration: mv.duration,
        dimensions: mv.getDimensions(),
        renderer: gl ? String(gl.getParameter(gl.RENDERER)) : "unknown",
      };
    });

    console.log(
      `[canal_mv] Loaded GLB: anims=${JSON.stringify(mvMeta.availableAnimations)}, ` +
        `duration=${mvMeta.duration.toFixed(3)}s, dims=${JSON.stringify(mvMeta.dimensions)}, GL=${mvMeta.renderer}`
    );

    if (!mvMeta.availableAnimations.includes("Canal_FLIP_Flow") || mvMeta.duration <= 0.1) {
      throw new Error(`Invalid <model-viewer> animation metadata: ${JSON.stringify(mvMeta)}`);
    }

    // Verify GLB water mesh animation advances at fixed camera (independent of orbit)
    const fixedCamMotionDiff = await page.evaluate(async (duration) => {
      const mv = document.getElementById("mv");
      async function grabAt(t) {
        mv.animationName = "Canal_FLIP_Flow";
        mv.pause();
        mv.currentTime = t;
        mv.cameraOrbit = "0deg 52deg 105%";
        mv.fieldOfView = "34deg";
        if (typeof mv.jumpCameraToGoal === "function") mv.jumpCameraToGoal();
        if (mv.updateComplete) await mv.updateComplete;
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const u = await mv.toDataURL("image/png");
        const im = new Image();
        await new Promise((res, rej) => {
          im.onload = res;
          im.onerror = rej;
          im.src = u;
        });
        const c = document.createElement("canvas");
        c.width = im.width;
        c.height = im.height;
        const ctx = c.getContext("2d");
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, c.width, c.height);
        ctx.drawImage(im, 0, 0);
        return ctx.getImageData(0, 0, c.width, c.height).data;
      }
      const d0 = await grabAt(0.02);
      const dMid = await grabAt(duration * 0.55);
      let diff = 0;
      const cnt = (d0.length / 4) * 3;
      for (let i = 0; i < d0.length; i += 4) {
        diff += Math.abs(d0[i] - dMid[i]) + Math.abs(d0[i + 1] - dMid[i + 1]) + Math.abs(d0[i + 2] - dMid[i + 2]);
      }
      return Number((diff / cnt).toFixed(3));
    }, mvMeta.duration);
    console.log(`[canal_mv] Fixed-camera GLB fluid animation diff (t=0.02s vs mid): ${fixedCamMotionDiff}`);
    if (fixedCamMotionDiff < 0.25) {
      throw new Error(`GLB water mesh did not visibly advance under fixed camera (diff=${fixedCamMotionDiff})`);
    }

    const totalFrames = opts.frames;
    const duration = mvMeta.duration;
    const dt = duration / totalFrames;
    const storyboardIndices = [
      0,
      Math.floor(totalFrames / 3),
      Math.floor((2 * totalFrames) / 3),
      totalFrames - 1,
    ];
    const storyboardDataUrls = [];

    for (let i = 0; i < totalFrames; i++) {
      const tCur = (i + 0.5) * dt;
      const u = totalFrames > 1 ? i / (totalFrames - 1) : 0;
      const theta = opts.fixedCamera
        ? 0
        : -opts.orbitSpanDeg + 2 * opts.orbitSpanDeg * u;
      const phi = opts.fixedCamera ? 52 : 53 - 5 * Math.sin(u * Math.PI);
      const tSimSec = (i + 1) * (48.0 / totalFrames);

      const dataUrl = await page.evaluate(
        async ({ tCur, theta, phi, width, height, caption }) => {
          const mv = document.getElementById("mv");
          mv.animationName = "Canal_FLIP_Flow";
          mv.pause();
          mv.currentTime = tCur;
          mv.cameraOrbit = `${theta.toFixed(2)}deg ${phi.toFixed(2)}deg 105%`;
          mv.fieldOfView = "34deg";
          if (typeof mv.jumpCameraToGoal === "function") mv.jumpCameraToGoal();
          if (mv.updateComplete) await mv.updateComplete;
          await new Promise((r) =>
            requestAnimationFrame(() => requestAnimationFrame(r))
          );

          const mvUrl = await mv.toDataURL("image/png");
          const img = new Image();
          await new Promise((res, rej) => {
            img.onload = res;
            img.onerror = rej;
            img.src = mvUrl;
          });

          const c = document.createElement("canvas");
          c.width = width;
          c.height = height;
          const ctx = c.getContext("2d");
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(0, 0, width, height);
          ctx.drawImage(img, 0, 0, width, height);

          // Crisp unobtrusive label on pure white canvas
          ctx.font = "600 13px Inter, system-ui, sans-serif";
          const tw = ctx.measureText(caption).width;
          ctx.fillStyle = "rgba(255, 255, 255, 0.90)";
          ctx.strokeStyle = "#cbd5e1";
          ctx.lineWidth = 1;
          ctx.fillRect(14, height - 38, tw + 22, 26);
          ctx.strokeRect(14, height - 38, tw + 22, 26);
          ctx.fillStyle = "#0f172a";
          ctx.textBaseline = "middle";
          ctx.fillText(caption, 25, height - 25);

          return c.toDataURL("image/png");
        },
        {
          tCur,
          theta,
          phi,
          width: opts.width,
          height: opts.height,
          caption: `120 m Concrete Canal (Rc=20m, S0=1:2000, n=0.013) | <model-viewer> GLB | Frame ${i + 1}/${totalFrames} (t=${tSimSec.toFixed(1)}s)`,
        }
      );

      const framePath = path.join(mvFramesDir, `frame_${String(i).padStart(4, "0")}.png`);
      fs.writeFileSync(
        framePath,
        Buffer.from(dataUrl.replace(/^data:image\/png;base64,/, ""), "base64")
      );

      if (storyboardIndices.includes(i)) {
        storyboardDataUrls.push({
          idx: i,
          tSimSec,
          dataUrl,
        });
      }
    }

    // Build 2x2 storyboard on pure #FFFFFF canvas
    const storyboardPath = path.join(opts.outDir, "modelviewer_2x2_storyboard_white.png");
    const sheetDataUrl = await page.evaluate(
      async ({ items, tileW, tileH }) => {
        const pad = 18;
        const headerH = 48;
        const W = tileW * 2 + pad * 3;
        const H = headerH + tileH * 2 + pad * 3;
        const c = document.createElement("canvas");
        c.width = W;
        c.height = H;
        const ctx = c.getContext("2d");
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, W, H);
        ctx.fillStyle = "#0f172a";
        ctx.font = "bold 20px Inter, system-ui, sans-serif";
        ctx.fillText(
          "Google <model-viewer> Animated GLB Progression (#FFFFFF) — 120 m Curved Canal",
          pad,
          32
        );
        for (let k = 0; k < 4; k++) {
          const col = k % 2;
          const row = Math.floor(k / 2);
          const x = pad + col * (tileW + pad);
          const y = headerH + pad + row * (tileH + pad);
          const im = new Image();
          await new Promise((res, rej) => {
            im.onload = res;
            im.onerror = rej;
            im.src = items[k].dataUrl;
          });
          ctx.drawImage(im, x, y, tileW, tileH);
          ctx.strokeStyle = "#cbd5e1";
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x, y, tileW, tileH);
        }
        return c.toDataURL("image/png");
      },
      {
        items: storyboardDataUrls,
        tileW: Math.round(opts.width * 0.72),
        tileH: Math.round(opts.height * 0.72),
      }
    );
    fs.writeFileSync(
      storyboardPath,
      Buffer.from(sheetDataUrl.replace(/^data:image\/png;base64,/, ""), "base64")
    );

    // Numeric pixel & animation motion audit on captured frames in browser Canvas
    const readFrameDataUrl = (idx) => {
      const b64 = fs
        .readFileSync(path.join(mvFramesDir, `frame_${String(idx).padStart(4, "0")}.png`))
        .toString("base64");
      return `data:image/png;base64,${b64}`;
    };

    const pixelAudit = await page.evaluate(
      async ({ urls }) => {
        async function loadPixels(dataUrl) {
          const img = new Image();
          await new Promise((res, rej) => {
            img.onload = res;
            img.onerror = rej;
            img.src = dataUrl;
          });
          const c = document.createElement("canvas");
          c.width = img.width;
          c.height = img.height;
          const ctx = c.getContext("2d");
          ctx.drawImage(img, 0, 0);
          return {
            w: img.width,
            h: img.height,
            data: ctx.getImageData(0, 0, img.width, img.height).data,
          };
        }
        function stats(imgObj) {
          const d = imgObj.data;
          let sum = 0;
          let sumSq = 0;
          const cnt = (d.length / 4) * 3;
          for (let i = 0; i < d.length; i += 4) {
            sum += d[i] + d[i + 1] + d[i + 2];
            sumSq += d[i] * d[i] + d[i + 1] * d[i + 1] + d[i + 2] * d[i + 2];
          }
          const mean = sum / cnt;
          const std = Math.sqrt(Math.max(0, sumSq / cnt - mean * mean));
          // Sample 12x12 top-left and top-right corners (unlabeled #FFFFFF sky region)
          let cMin = 255;
          let cSum = 0;
          let cCnt = 0;
          for (let y = 0; y < 12; y++) {
            for (const xStart of [0, imgObj.w - 12]) {
              for (let x = xStart; x < xStart + 12; x++) {
                const p = (y * imgObj.w + x) * 4;
                for (let ch = 0; ch < 3; ch++) {
                  const v = d[p + ch];
                  if (v < cMin) cMin = v;
                  cSum += v;
                  cCnt++;
                }
              }
            }
          }
          return {
            mean_rgb: Number(mean.toFixed(2)),
            stddev_rgb: Number(std.toFixed(2)),
            top_corner_min_rgb: cMin,
            top_corner_mean_rgb: Number((cSum / cCnt).toFixed(2)),
          };
        }
        function meanAbsDiff(a, b) {
          let diff = 0;
          const cnt = (a.data.length / 4) * 3;
          for (let i = 0; i < a.data.length; i += 4) {
            diff +=
              Math.abs(a.data[i] - b.data[i]) +
              Math.abs(a.data[i + 1] - b.data[i + 1]) +
              Math.abs(a.data[i + 2] - b.data[i + 2]);
          }
          return Number((diff / cnt).toFixed(3));
        }

        const imgs = [];
        for (const u of urls) imgs.push(await loadPixels(u));
        return {
          frame_first: stats(imgs[0]),
          frame_mid: stats(imgs[1]),
          frame_last: stats(imgs[2]),
          motion_diff_first_vs_mid: meanAbsDiff(imgs[0], imgs[1]),
          motion_diff_mid_vs_last: meanAbsDiff(imgs[1], imgs[2]),
        };
      },
      {
        urls: [
          readFrameDataUrl(0),
          readFrameDataUrl(Math.floor(totalFrames / 2)),
          readFrameDataUrl(totalFrames - 1),
        ],
      }
    );

    if (pixelAudit.frame_mid.stddev_rgb < 12.0) {
      throw new Error(`Blank render check failed: ${JSON.stringify(pixelAudit)}`);
    }
    if (pixelAudit.frame_mid.top_corner_min_rgb < 252) {
      throw new Error(`White background check failed: ${JSON.stringify(pixelAudit)}`);
    }
    if (pixelAudit.motion_diff_first_vs_mid < 0.8) {
      throw new Error(
        `Animated GLB did not advance across frames in <model-viewer>: ${JSON.stringify(pixelAudit)}`
      );
    }

    // Encode <model-viewer> MP4 + GIF (< 1.8 MiB)
    const mvPattern = path.join(mvFramesDir, "frame_%04d.png");
    const mvMp4 = encodeMp4(
      ffmpegBin,
      mvPattern,
      opts.fps,
      path.join(opts.outDir, "canal_120m_modelviewer_white.mp4")
    );
    const mvGif = encodeGifUnderLimit(
      ffmpegBin,
      mvPattern,
      opts.fps,
      opts.width,
      path.join(opts.outDir, "canal_120m_modelviewer_white.gif")
    );

    // Encode Cycles white-background MP4 + GIF (< 1.8 MiB) if frames exist
    const cyclesFramesDir = path.join(opts.outDir, "cycles_frames");
    let cyclesMedia = null;
    if (fs.existsSync(path.join(cyclesFramesDir, "frame_0000.png"))) {
      const cycPattern = path.join(cyclesFramesDir, "frame_%04d.png");
      const cycMp4 = encodeMp4(
        ffmpegBin,
        cycPattern,
        opts.fps,
        path.join(opts.outDir, "canal_120m_cycles_white.mp4")
      );
      const cycGif = encodeGifUnderLimit(
        ffmpegBin,
        cycPattern,
        opts.fps,
        opts.width,
        path.join(opts.outDir, "canal_120m_cycles_white.gif")
      );
      cyclesMedia = { mp4: cycMp4, gif: cycGif };
    }

    const auditReport = {
      engine: "Pure Node.js + Google <model-viewer> + Playwright Chrome",
      glb_path: toRepoRel(glbPath),
      viewer_html: toRepoRel(htmlPath),
      webgl_renderer: mvMeta.renderer,
      animation: {
        available: mvMeta.availableAnimations,
        active: mvMeta.animationName,
        duration_s: mvMeta.duration,
        captured_frames: totalFrames,
      },
      pixel_audit: {
        ...pixelAudit,
        fixed_camera_fluid_motion_diff: fixedCamMotionDiff,
      },
      console_errors: consoleErrors,
      page_errors: pageErrors,
      outputs: {
        storyboard_png: {
          path: toRepoRel(storyboardPath),
          bytes: fs.statSync(storyboardPath).size,
        },
        modelviewer_mp4: { ...mvMp4, path: toRepoRel(mvMp4.path) },
        modelviewer_gif: { ...mvGif, path: toRepoRel(mvGif.path) },
        cycles_media: cyclesMedia
          ? {
              mp4: { ...cyclesMedia.mp4, path: toRepoRel(cyclesMedia.mp4.path) },
              gif: { ...cyclesMedia.gif, path: toRepoRel(cyclesMedia.gif.path) },
            }
          : null,
      },
    };
    const auditPath = path.join(opts.outDir, "modelviewer_capture_audit.json");
    fs.writeFileSync(auditPath, JSON.stringify(auditReport, null, 2));
    console.log(`[canal_mv] Audit written -> ${auditPath}`);
    console.log(
      `[canal_mv] SUCCESS | MV GIF=${(mvGif.bytes / 1024).toFixed(1)} KiB ` +
        `(${cyclesMedia ? `Cycles GIF=${(cyclesMedia.gif.bytes / 1024).toFixed(1)} KiB` : "no cycles frames"}) | ` +
        `motion_diff=${pixelAudit.motion_diff_first_vs_mid}`
    );
  } finally {
    if (browser) {
      try {
        await browser.close();
      } catch (_) {}
    }
    if (serverHandle) {
      try {
        await serverHandle.close();
      } catch (_) {}
    }
    console.log("[canal_mv] Teardown complete: Chrome + Node HTTP server closed.");
  }
}

run().catch((err) => {
  console.error("[canal_mv] Fatal:", err.stack || err.message);
  process.exit(1);
});
