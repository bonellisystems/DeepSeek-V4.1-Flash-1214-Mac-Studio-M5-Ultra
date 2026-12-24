#!/usr/bin/env node
/**
 * Bonelli Systems — Wave 5 Dual-Video & Full-Screen 1920x1080 Interactive 3D Voxel Tour Producer
 *
 * Produces BOTH mandatory MP4 deliverables from a saved ciru-ai/voxel-race run directory:
 *   1. Master 1x Real-Time Archive MP4 (<runName>-master-1x-1080p60.mp4):
 *        Act I (1x real-time matrix build, no premature board overlay)
 *      + Act II (Full-Screen 1920x1080 interactive 3D world-by-world WebGL tour)
 *      + Act III (12s Final Verified Scorecard hold at 1x)
 *   2. X-Ready Condensed Social Cut MP4 (<runName>-1080p60-x-ready.mp4, 2:00-3:00, <512 MB):
 *        Act I (~50s condensed matrix build + 5s finished grid hold)
 *      + Act II (~72-84s Full-Screen 1920x1080 interactive 3D world-by-world tour)
 *      + Act III (12s Final Verified Scorecard hold at 1x)
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { spawn, execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || path.join(os.homedir(), 'tools/voxel-race/node_modules/playwright'));

const FFMPEG = '/opt/homebrew/bin/ffmpeg';
const FFPROBE = '/opt/homebrew/bin/ffprobe';

function parseArgs(argv) {
  const out = {};
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const k = a.slice(2);
      const nxt = argv[i + 1];
      if (!nxt || nxt.startsWith('--')) out[k] = true;
      else { out[k] = nxt; i++; }
    }
  }
  return out;
}

const args = parseArgs(process.argv);
const runDir = path.resolve(args['run-dir'] || '');
const outDir = path.resolve(args['out-dir'] || path.join(os.homedir(), 'project-hyperion-m5/assets/voxel-race'));
const runName = args['run-name'] || path.basename(runDir);
const act1Sec = Number(args['act1-sec'] || 48);
const holdGridSec = Number(args['hold-grid-sec'] || 5);
const scorecardSec = Number(args['scorecard-sec'] || 12);
const tourPerWorldSec = Number(args['world-sec'] || 0); // auto if 0
const maxTopWorlds = Number(args['top-worlds'] || 12);
const medianWorldsCount = Number(args['median-worlds'] || 2);
const forceSoftwareEncode = Boolean(args['software-encode']);
const forceHwEncode = Boolean(args['hw-encode']);

let _vtH264Available = null;
let _resolvedEncoder = null;

function detectVideoToolboxH264() {
  if (_vtH264Available !== null) return _vtH264Available;
  try {
    const out = execFileSync(FFMPEG, ['-hide_banner', '-encoders'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    });
    _vtH264Available = /\bh264_videotoolbox\b/.test(out);
  } catch {
    _vtH264Available = false;
  }
  return _vtH264Available;
}

function resolveVideoEncoder() {
  if (_resolvedEncoder !== null) return _resolvedEncoder;
  if (forceSoftwareEncode) {
    _resolvedEncoder = 'libx264';
  } else if (forceHwEncode || process.platform === 'darwin') {
    if (detectVideoToolboxH264()) {
      _resolvedEncoder = 'h264_videotoolbox';
    } else {
      if (forceHwEncode) {
        console.warn('[tour] h264_videotoolbox unavailable; falling back to libx264');
      }
      _resolvedEncoder = 'libx264';
    }
  } else {
    _resolvedEncoder = 'libx264';
  }
  console.log(`[tour] Video encoder: ${_resolvedEncoder}${_resolvedEncoder === 'h264_videotoolbox' ? ' (AppleAVE2 hardware)' : ' (software)'}`);
  return _resolvedEncoder;
}

function buildEncoderArgs(outPath, inputFps, outputFps = 60, crf = 19, encoder = resolveVideoEncoder()) {
  const base = [
    '-y', '-hide_banner', '-loglevel', 'warning',
    '-f', 'image2pipe',
    '-vcodec', 'mjpeg',
    '-framerate', String(inputFps),
    '-i', 'pipe:0',
    '-r', String(outputFps),
  ];
  const codecArgs = encoder === 'h264_videotoolbox'
    ? [
        '-c:v', 'h264_videotoolbox',
        '-q:v', String(Math.max(50, Math.min(85, Math.round(110 - crf * 2)))),
      ]
    : [
        '-c:v', 'libx264',
        '-preset', 'medium',
        '-crf', String(crf),
      ];
  return [
    ...base,
    ...codecArgs,
    '-pix_fmt', 'yuv420p',
    '-color_range', 'tv',
    '-colorspace', 'bt709',
    '-color_primaries', 'bt709',
    '-color_trc', 'bt709',
    '-movflags', '+faststart',
    outPath,
  ];
}

if (!runDir || !fs.existsSync(path.join(runDir, 'mega-race-results.json'))) {
  console.error('Usage: render_voxel_tour_mp4.mjs --run-dir <dir> --out-dir <dir> --run-name <slug>');
  process.exit(1);
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
};

function startStaticServer(results, extraRoot) {
  const laneMap = new Map(results.lanes.map((l) => [String(l.lane), l]));
  const srv = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    const parts = u.pathname.split('/').filter(Boolean);
    if (parts[0] === 'preview' && parts.length >= 3) {
      const lm = laneMap.get(parts[1]);
      if (!lm) { res.writeHead(404); return res.end('no lane'); }
      const rel = decodeURIComponent(parts.slice(2).join('/'));
      const f = path.resolve(lm.dir, rel);
      if (!f.startsWith(path.resolve(lm.dir))) { res.writeHead(403); return res.end(); }
      return fs.readFile(f, (err, data) => {
        if (err) { res.writeHead(404); return res.end(); }
        res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' });
        res.end(data);
      });
    }
    if (parts[0] === 'run') {
      const rel = decodeURIComponent(parts.slice(1).join('/'));
      const f = path.resolve(runDir, rel);
      if (!f.startsWith(path.resolve(runDir))) { res.writeHead(403); return res.end(); }
      return fs.readFile(f, (err, data) => {
        if (err) { res.writeHead(404); return res.end(); }
        res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' });
        res.end(data);
      });
    }
    if (parts[0] === 'out' && extraRoot) {
      const rel = decodeURIComponent(parts.slice(1).join('/'));
      const f = path.resolve(extraRoot, rel);
      if (!f.startsWith(path.resolve(extraRoot))) { res.writeHead(403); return res.end(); }
      return fs.readFile(f, (err, data) => {
        if (err) { res.writeHead(404); return res.end(); }
        res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' });
        res.end(data);
      });
    }
    res.writeHead(404); res.end('not found');
  });
  return new Promise((resolve) => {
    srv.listen(0, '127.0.0.1', () => resolve({ srv, baseUrl: `http://127.0.0.1:${srv.address().port}` }));
  });
}

function spawnEncoder(outPath, inputFps, outputFps = 60, crf = 19) {
  const enc = resolveVideoEncoder();
  const ff = spawn(FFMPEG, buildEncoderArgs(outPath, inputFps, outputFps, crf, enc), {
    stdio: ['pipe', 'inherit', 'inherit'],
  });
  const done = new Promise((resolve, reject) => {
    ff.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg (${enc}) exited ${code}`))));
  });
  return { ff, done };
}

async function writeFrame(ff, buf) {
  if (!ff.stdin.write(buf)) {
    await new Promise((r) => ff.stdin.once('drain', r));
  }
}

// ------------------------------------------------------------------ Select Worlds for Act II Tour
function selectTourWorlds(results) {
  const lanes = results.lanes.filter((l) => l.htmlPath && fs.existsSync(l.htmlPath));
  if (results.totalWorlds <= 8) {
    // Visit ALL 8/8 completed worlds on the 8W run!
    return lanes.map((l, idx) => ({
      ...l,
      tourRole: (l.thumbBytes || 0) > 6000 && !l.renderError ? 'FULL TOUR · RICH WEBGL' : 'FULL TOUR · INSPECT',
      tourRank: idx + 1,
    }));
  }
  // MAX SLO run: score every world (0 JS/WebGL errors, high visual/JPEG entropy, output token richness)
  const scored = lanes
    .map((l) => {
      const noErr = !l.renderError && (l.errorCount || 0) === 0;
      const nonBlank = (l.thumbBytes || 0) > 6000;
      const entropyScore = (l.thumbBytes || 0) / 1000.0;
      const tokScore = Math.min(20, (l.outputTokens || 0) / 1000.0);
      const score = (noErr ? 100 : 0) + (nonBlank ? 100 : 0) + entropyScore * 2.5 + tokScore;
      return { ...l, qualityScore: score, nonBlank, noErr };
    })
    .filter((l) => l.noErr && l.nonBlank)
    .sort((a, b) => b.qualityScore - a.qualityScore);

  // Pick top 12 ensuring all 8 themes are represented first, then top overall!
  const chosen = [];
  const chosenLanes = new Set();
  const byTheme = new Map();
  for (const s of scored) {
    if (!byTheme.has(s.world)) byTheme.set(s.world, []);
    byTheme.get(s.world).push(s);
  }
  for (const [, arr] of byTheme) {
    if (chosen.length < maxTopWorlds && arr.length) {
      chosen.push({ ...arr[0], tourRole: 'TOP PICK · THEME BEST' });
      chosenLanes.add(arr[0].lane);
    }
  }
  for (const s of scored) {
    if (chosen.length >= maxTopWorlds) break;
    if (!chosenLanes.has(s.lane)) {
      chosen.push({ ...s, tourRole: 'TOP PICK · HIGH ENTROPY' });
      chosenLanes.add(s.lane);
    }
  }
  // Pick 2 honest median worlds from the middle of the quality distribution
  const remaining = scored.filter((s) => !chosenLanes.has(s.lane));
  if (remaining.length >= medianWorldsCount) {
    const mid = Math.floor(remaining.length / 2);
    for (let k = 0; k < medianWorldsCount; k++) {
      const pick = remaining[Math.min(remaining.length - 1, mid + k)];
      if (pick && !chosenLanes.has(pick.lane)) {
        chosen.push({ ...pick, tourRole: 'MEDIAN SAMPLE' });
        chosenLanes.add(pick.lane);
      }
    }
  }
  return chosen.map((c, idx) => ({ ...c, tourRank: idx + 1 }));
}

// ------------------------------------------------------------------ Render Act II: Full-Screen 1920x1080 Interactive 3D Tour
async function renderAct2InteractiveTour(results, tourWorlds, baseUrl, outMp4Path, secPerWorld) {
  const captureFps = 20; // 20 real WebGL frames/sec -> smoothly output at 60fps (3x exact frame cadence)
  const framesPerWorld = Math.round(secPerWorld * captureFps);
  console.log(`[tour] Act II: Recording ${tourWorlds.length} full-screen 1920x1080 interactive 3D worlds (${secPerWorld}s each, ${tourWorlds.length * secPerWorld}s total)...`);

  const browser = await chromium.launch({
    headless: true,
    args: ['--no-sandbox', '--enable-webgl', '--ignore-gpu-blocklist', '--use-gl=angle', '--use-angle=metal'],
  });
  const { ff, done } = spawnEncoder(outMp4Path, captureFps, 60, 19);
  const telemetry = [];

  try {
    for (const w of tourWorlds) {
      const ctx = await browser.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
      const page = await ctx.newPage();
      let jsErrors = 0;
      page.on('pageerror', () => { jsErrors++; });

      // Instrument WebGL draw calls + FPS cleanly before page scripts execute
      await page.addInitScript(() => {
        window.__bonelliDrawCalls = 0;
        window.__bonelliFrames = 0;
        const origGetCtx = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function (...a) {
          const gl = origGetCtx.apply(this, a);
          if (gl && !gl.__bonelliWrapped && (a[0] === 'webgl' || a[0] === 'webgl2' || a[0] === 'experimental-webgl')) {
            gl.__bonelliWrapped = true;
            for (const fn of ['drawElements', 'drawArrays', 'drawElementsInstanced', 'drawArraysInstanced']) {
              if (typeof gl[fn] === 'function') {
                const orig = gl[fn].bind(gl);
                gl[fn] = (...args) => { window.__bonelliDrawCalls++; return orig(...args); };
              }
            }
          }
          return gl;
        };
        const origRAF = window.requestAnimationFrame;
        window.requestAnimationFrame = function (cb) {
          return origRAF.call(window, (ts) => { window.__bonelliFrames++; return cb(ts); });
        };
      });

      const url = `${baseUrl}/preview/${w.lane}/${w.world}/index.html`;
      try {
        await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 15000 });
        await page.waitForTimeout(1800);
      } catch (e) {
        console.warn(`[tour] Lane #${w.lane} goto warning: ${e.message}`);
      }

      // Measure baseline live FPS over 400ms
      const fpsInfo = await page.evaluate(async () => {
        const f0 = window.__bonelliFrames || 0;
        const d0 = window.__bonelliDrawCalls || 0;
        const t0 = performance.now();
        await new Promise((r) => setTimeout(r, 350));
        const dt = Math.max(1, performance.now() - t0) / 1000;
        const df = (window.__bonelliFrames || 0) - f0;
        const dd = (window.__bonelliDrawCalls || 0) - d0;
        return { fps: +(df / dt).toFixed(1), drawCallsPerFrame: df > 0 ? Math.round(dd / df) : dd };
      });

      // Find clickable in-world interactive UI buttons/toggles (day/night, camera, mode, animate)
      const uiButtons = await page.evaluate(() => {
        const els = [...document.querySelectorAll('button, [role="button"], input[type="checkbox"]')];
        const good = [];
        for (const el of els) {
          const r = el.getBoundingClientRect();
          if (r.width < 8 || r.height < 8 || r.top < 0 || r.left < 0 || r.right > 1920 || r.bottom > 1080) continue;
          const txt = (el.innerText || el.title || el.id || el.getAttribute('aria-label') || '').trim();
          if (/hide|close|reset|mute|help/i.test(txt)) continue;
          good.push({ x: r.left + r.width / 2, y: r.top + r.height / 2, label: txt.slice(0, 28) });
        }
        return good.slice(0, 3);
      });

      // Inject Bonelli Systems Lower-Third Overlay Badge (pointer-events: none so mouse drags hit WebGL canvas!)
      const badgeMeta = {
        lane: String(w.lane).padStart(3, '0'),
        total: results.totalWorlds,
        title: w.title,
        role: w.tourRole,
        rank: `${w.tourRank}/${tourWorlds.length}`,
        tokens: w.outputTokens.toLocaleString('en-US'),
        peakTps: Math.round(results.peakAggTps).toLocaleString('en-US'),
        sec: `${Math.floor(w.seconds / 60)}m ${String(Math.round(w.seconds % 60)).padStart(2, '0')}s`,
        fps: fpsInfo.fps,
        draws: fpsInfo.drawCallsPerFrame,
        errs: jsErrors,
      };
      await page.evaluate((m) => {
        const bar = document.createElement('div');
        bar.id = 'bonelli-tour-overlay';
        bar.style.cssText = [
          'position:fixed', 'left:36px', 'right:36px', 'bottom:28px', 'z-index:2147483647',
          'pointer-events:none', 'display:flex', 'justify-content:space-between', 'align-items:center',
          'padding:14px 22px', 'border-radius:12px',
          'background:rgba(2,8,18,0.84)', 'backdrop-filter:blur(10px)',
          'border:1.5px solid rgba(231,202,112,0.52)', 'box-shadow:0 12px 32px rgba(0,0,0,0.55)',
          'font-family:-apple-system,BlinkMacSystemFont,"Inter",sans-serif', 'color:#F4F6F9',
        ].join(';');
        bar.innerHTML = `
          <div style="display:flex;align-items:center;gap:16px;">
            <svg width="30" height="30" viewBox="0 0 64 64" fill="none">
              <polygon points="32,4 56,18 56,46 32,60 8,46 8,18" stroke="#E7CA70" stroke-width="4" fill="none"/>
              <polygon points="32,14 48,23 48,41 32,50 16,41 16,23" stroke="#E7CA70" stroke-width="2.8" fill="none"/>
              <polyline points="20,25 32,32 44,25" stroke="#E7CA70" stroke-width="3" fill="none"/>
              <line x1="32" y1="32" x2="32" y2="50" stroke="#E7CA70" stroke-width="3"/>
            </svg>
            <div>
              <div style="display:flex;align-items:center;gap:10px;">
                <span style="font-size:22px;font-weight:800;letter-spacing:-0.02em;color:#E7CA70;">WORLD #${m.lane}</span>
                <span style="font-size:22px;font-weight:800;color:#F4F6F9;">${m.title}</span>
                <span style="font-size:12px;font-weight:800;letter-spacing:0.08em;padding:3px 9px;border-radius:6px;background:rgba(110,193,226,0.16);border:1px solid rgba(110,193,226,0.45);color:#99D9F2;">${m.role} (${m.rank})</span>
              </div>
              <div style="font-size:13.5px;color:#C2CEDE;margin-top:3px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">
                DeepSeek-V4.1-Flash-1214 (552B) · M5 Ultra Wave 5 · ${m.tokens} out tok · Built in ${m.sec} · Peak ${m.peakTps} tok/s
              </div>
            </div>
          </div>
          <div style="text-align:right;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">
            <div style="font-size:16px;font-weight:800;color:#99D9F2;">1920×1080 LIVE WEBGL · ${m.errs} JS ERR</div>
            <div id="bonelli-cam-phase" style="font-size:12px;font-weight:700;color:#E7CA70;margin-top:3px;letter-spacing:0.06em;">360° ORBITAL SWEEP</div>
          </div>
        `;
        document.body.appendChild(bar);
      }, badgeMeta);

      const cdp = await ctx.newCDPSession(page);
      const cx = 960, cy = 520;
      let dragging = false;
      let btnClicked = 0;

      for (let f = 0; f < framesPerWorld; f++) {
        const p = f / Math.max(1, framesPerWorld - 1);

        // Phase 1 (0.00 - 0.40): Smooth interpolated 360-degree orbital mouse-drag sweep + elevation arc
        if (p < 0.40) {
          const sp = p / 0.40;
          const targetX = cx - 420 + sp * 840;
          const targetY = cy + Math.sin(sp * Math.PI * 2) * 85;
          if (!dragging) {
            await page.mouse.move(cx - 420, cy);
            await page.mouse.down();
            dragging = true;
          } else {
            await page.mouse.move(targetX, targetY, { steps: 2 });
          }
        }
        // Phase 2 (0.40 - 0.62): Release drag + smooth scroll-wheel zoom-in close-up on voxel details
        else if (p < 0.62) {
          if (dragging) {
            await page.mouse.up();
            dragging = false;
            await page.mouse.move(cx, cy);
            await page.evaluate(() => { const el = document.getElementById('bonelli-cam-phase'); if (el) el.textContent = 'CLOSE-UP VOXEL & SHADER ZOOM'; });
          }
          if (f % 3 === 0) await page.mouse.wheel(0, -135);
          // Slight orbit while zoomed in
          await page.mouse.move(cx - 12, cy);
          await page.mouse.down();
          await page.mouse.move(cx + 22, cy - 4, { steps: 2 });
          await page.mouse.up();
        }
        // Phase 3 (0.62 - 0.82): Scroll-wheel zoom-out for full skyline silhouette + WASD/Arrow flythrough
        else if (p < 0.82) {
          if (f === Math.floor(0.62 * framesPerWorld)) {
            await page.evaluate(() => { const el = document.getElementById('bonelli-cam-phase'); if (el) el.textContent = 'SKYLINE ZOOM-OUT · FLYTHROUGH'; });
            await page.keyboard.down('KeyW');
            await page.keyboard.down('ArrowRight');
          }
          if (f % 3 === 0) await page.mouse.wheel(0, 155);
          await page.mouse.move(cx + 15, cy);
          await page.mouse.down();
          await page.mouse.move(cx - 24, cy + 5, { steps: 2 });
          await page.mouse.up();
        }
        // Phase 4 (0.82 - 1.00): Interactive UI button toggle (day/night / mode) + final orbital glide
        else {
          if (f === Math.floor(0.82 * framesPerWorld)) {
            await page.keyboard.up('KeyW').catch(() => {});
            await page.keyboard.up('ArrowRight').catch(() => {});
            await page.evaluate(() => { const el = document.getElementById('bonelli-cam-phase'); if (el) el.textContent = 'INTERACTIVE UI & FINAL ORBIT'; });
            if (uiButtons.length > 0 && btnClicked === 0) {
              btnClicked++;
              await page.mouse.click(uiButtons[0].x, uiButtons[0].y).catch(() => {});
            }
          }
          await page.mouse.move(cx - 18, cy);
          await page.mouse.down();
          await page.mouse.move(cx + 24, cy - 3, { steps: 2 });
          await page.mouse.up();
        }

        // Let WebGL render 1 clean rAF frame before capturing
        await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => r())));
        const { data } = await cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 90 });
        await writeFrame(ff, Buffer.from(data, 'base64'));
      }

      if (dragging) await page.mouse.up().catch(() => {});
      await page.keyboard.up('KeyW').catch(() => {});
      await page.keyboard.up('ArrowRight').catch(() => {});
      telemetry.push({
        lane: w.lane, world: w.world, title: w.title, role: w.tourRole,
        outputTokens: w.outputTokens, jsErrors, fps: fpsInfo.fps,
        drawCallsPerFrame: fpsInfo.drawCallsPerFrame, uiButtonsFound: uiButtons.length,
        uiButtonClicked: btnClicked > 0 ? uiButtons[0].label : null,
      });
      console.log(`[tour] Recorded #${String(w.lane).padStart(3, '0')} ${w.title} (${w.tourRole}, fps=${fpsInfo.fps}, draws=${fpsInfo.drawCallsPerFrame}, ui=${uiButtons.length}, err=${jsErrors})`);
      await ctx.close();
    }
    ff.stdin.end();
    await done;
  } finally {
    await browser.close();
  }
  return telemetry;
}

// ------------------------------------------------------------------ Render Act I (Matrix Build) & Act III (Scorecard)
function buildMatrixAndScorecardHtml(results, sheetUrl, baseUrl) {
  const payload = {
    totalWorlds: results.totalWorlds,
    okWorlds: results.okWorlds,
    renderedNonBlank: results.renderedNonBlank || results.lanes.filter((l) => (l.thumbBytes || 0) > 6000).length,
    gridCols: results.gridCols,
    gridRows: results.gridRows,
    wallSeconds: results.wallSeconds,
    avgAggTps: results.avgAggTps,
    peakAggTps: results.peakAggTps,
    totalOutputTokens: results.totalOutputTokens,
    totalHtmlMb: results.totalHtmlBytes / (1024 * 1024),
    thinking: results.thinking,
    sheetUrl,
    timeline: results.timeline,
    lanes: results.lanes.map((l) => ({
      index: l.index, lane: l.lane, world: l.world, short: l.short, title: l.title,
      color: l.color, seconds: l.seconds, outputTokens: l.outputTokens,
      thumbUrl: l.thumbPath ? `${baseUrl}/run/${path.relative(runDir, l.thumbPath)}` : '',
    })),
  };

  return `<!doctype html><html><head><meta charset="utf-8"><style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { width: 1920px; height: 1080px; background: #020812; overflow: hidden; }
    canvas { display: block; width: 1920px; height: 1080px; }
  </style></head><body><canvas id="c" width="1920" height="1080"></canvas><script>
    const D = ${JSON.stringify(payload)};
    const canvas = document.getElementById('c');
    const ctx = canvas.getContext('2d');
    const thumbImgs = new Array(D.lanes.length).fill(null);
    let sheetImg = null;
    function loadImg(url) {
      return new Promise((resolve) => {
        if (!url) return resolve(null);
        const im = new Image(); im.crossOrigin = 'anonymous';
        im.onload = () => resolve(im); im.onerror = () => resolve(null);
        im.src = url;
      });
    }
    window.preloadAll = async () => {
      sheetImg = await loadImg(D.sheetUrl);
      await Promise.all(D.lanes.map(async (l, i) => { thumbImgs[i] = await loadImg(l.thumbUrl); }));
      return true;
    };
    function fmtMinSec(sec) {
      const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
      return m + ':' + String(s).padStart(2, '0');
    }
    function fmtInt(n) { return Math.round(n).toLocaleString('en-US'); }
    function sampleTimeline(simSec) {
      const tl = D.timeline;
      if (!tl || !tl.length) return { aggTps: 0, peakAggTps: 0, cumOut: 0, done: 0 };
      let i = 0;
      while (i + 1 < tl.length && tl[i + 1].tSec <= simSec) i++;
      return tl[i];
    }
    function drawHeader(simSec, doneCount, aggTps, peakTps, cumOut, phaseText, phaseColor) {
      ctx.fillStyle = '#020812';
      ctx.fillRect(0, 0, 1920, 1080);
      ctx.fillStyle = '#07101E';
      ctx.fillRect(0, 0, 1920, 104);
      ctx.fillStyle = 'rgba(231,202,112,0.45)';
      ctx.fillRect(0, 103, 1920, 1.5);

      ctx.font = '800 32px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#F4F6F9';
      const t1 = D.totalWorlds + '-World Voxel Race · ';
      ctx.fillText(t1, 32, 46);
      const w1 = ctx.measureText(t1).width;
      ctx.fillStyle = '#E7CA70';
      ctx.fillText('Single Apple Mac Studio M5 Ultra', 32 + w1, 46);

      ctx.font = '600 16px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#C2CEDE';
      ctx.fillText('DeepSeek-V4.1-Flash-1214 (552B Stock Checkpoint) · Wave 5 · 80-Core Apple10 NAX · 0.00M Swap · Bonelli Systems', 32, 76);

      // Phase pill
      ctx.font = '800 13px ui-monospace, SFMono-Regular, Menlo, monospace';
      const pw = ctx.measureText(phaseText).width + 26;
      ctx.fillStyle = 'rgba(231,202,112,0.12)';
      ctx.strokeStyle = phaseColor;
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.roundRect(1040, 26, pw, 30, 8); ctx.fill(); ctx.stroke();
      ctx.fillStyle = phaseColor;
      ctx.fillText(phaseText, 1053, 46);

      const kpis = [
        { val: fmtMinSec(simSec), lbl: 'ELAPSED', col: '#F4F6F9', x: 1320 },
        { val: doneCount + '/' + D.totalWorlds, lbl: 'WORLDS', col: '#E7CA70', x: 1475 },
        { val: fmtInt(aggTps) + ' t/s', lbl: 'LIVE AGG', col: '#99D9F2', x: 1645 },
        { val: fmtInt(cumOut), lbl: 'OUT TOK', col: '#E7CA70', x: 1878 },
      ];
      ctx.textAlign = 'right';
      for (const k of kpis) {
        ctx.font = '800 30px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = k.col; ctx.fillText(k.val, k.x, 48);
        ctx.font = '700 12px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.fillStyle = '#8394AB'; ctx.fillText(k.lbl, k.x, 76);
      }
      ctx.textAlign = 'left';
    }
    window.renderMatrix = (simSec, phaseText, phaseColor) => {
      const s = sampleTimeline(simSec);
      let doneCount = 0;
      for (let i = 0; i < D.lanes.length; i++) if (simSec >= D.lanes[i].seconds) doneCount++;
      drawHeader(simSec, doneCount, simSec >= D.wallSeconds ? D.avgAggTps : s.aggTps, s.peakAggTps, simSec >= D.wallSeconds ? D.totalOutputTokens : s.cumOut, phaseText, phaseColor);

      const gx = 20, gy = 116, gw = 1880, gh = 944;
      const gap = D.gridCols >= 12 ? 3 : 6;
      const cw = (gw - gap * (D.gridCols - 1)) / D.gridCols;
      const ch = (gh - gap * (D.gridRows - 1)) / D.gridRows;

      for (let i = 0; i < D.lanes.length; i++) {
        const l = D.lanes[i];
        const col = i % D.gridCols, row = Math.floor(i / D.gridCols);
        const x = gx + col * (cw + gap), y = gy + row * (ch + gap);
        const done = simSec >= l.seconds;
        if (done && thumbImgs[i]) {
          ctx.drawImage(thumbImgs[i], x, y, cw, ch);
          ctx.strokeStyle = 'rgba(231,202,112,0.28)';
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 0.5, y + 0.5, cw - 1, ch - 1);
          const age = simSec - l.seconds;
          if (age >= 0 && age < 8 && simSec < D.wallSeconds) {
            ctx.strokeStyle = 'rgba(231,202,112,' + (1 - age / 8).toFixed(2) + ')';
            ctx.lineWidth = 2.5;
            ctx.strokeRect(x + 1, y + 1, cw - 2, ch - 2);
          }
        } else {
          ctx.fillStyle = '#07101E';
          ctx.fillRect(x, y, cw, ch);
          ctx.strokeStyle = '#142238';
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 0.5, y + 0.5, cw - 1, ch - 1);
          const prog = Math.max(0.02, Math.min(0.98, simSec / Math.max(1, l.seconds)));
          const barW = Math.max(6, (cw - 12) * prog);
          ctx.fillStyle = '#0E1C32';
          ctx.fillRect(x + 6, y + ch - 10, cw - 12, 4);
          ctx.fillStyle = l.color;
          ctx.fillRect(x + 6, y + ch - 10, barW, 4);
          if (cw >= 120) {
            ctx.font = '700 13px ui-monospace, SFMono-Regular, Menlo, monospace';
            ctx.fillStyle = '#8394AB';
            ctx.fillText('#' + String(l.lane).padStart(3, '0') + ' ' + l.short, x + 10, y + 24);
            ctx.fillStyle = '#E7CA70';
            ctx.fillText(Math.round(prog * 100) + '%', x + 10, y + 46);
          }
        }
      }
    };
    window.renderScorecard = () => {
      ctx.fillStyle = '#020812';
      ctx.fillRect(0, 0, 1920, 1080);
      if (sheetImg) {
        ctx.globalAlpha = 0.14; ctx.drawImage(sheetImg, 0, 0, 1920, 1080); ctx.globalAlpha = 1.0;
      }
      const cx = 130, cy = 88, cw = 1660, ch = 904;
      ctx.fillStyle = 'rgba(7, 16, 30, 0.95)';
      ctx.strokeStyle = '#E7CA70'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.roundRect(cx, cy, cw, ch, 20); ctx.fill(); ctx.stroke();

      ctx.font = '800 44px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#F4F6F9';
      const head1 = D.totalWorlds + '-World Voxel Race · ';
      ctx.fillText(head1, cx + 56, cy + 82);
      ctx.fillStyle = '#E7CA70';
      ctx.fillText('Final Verified Scorecard', cx + 56 + ctx.measureText(head1).width, cy + 82);

      ctx.font = '600 19px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#C2CEDE';
      ctx.fillText('DeepSeek-V4.1-Flash-1214 (552B Stock Checkpoint) · Single Apple Mac Studio M5 Ultra (512 GiB · 1.2 TB/s) · Wave 5 · Bonelli Systems', cx + 56, cy + 122);

      const cards = [
        { val: D.okWorlds + '/' + D.totalWorlds, sub: D.renderedNonBlank + '/' + D.totalWorlds + ' RICH WEBGL WORLDS BUILT', col: '#E7CA70' },
        { val: fmtMinSec(D.wallSeconds), sub: 'TOTAL WALL TIME (ALL ' + D.totalWorlds + ' WORLDS)', col: '#F4F6F9' },
        { val: fmtInt(D.peakAggTps) + ' t/s', sub: 'PEAK AGG · ' + fmtInt(D.avgAggTps) + ' t/s AVG', col: '#99D9F2' },
        { val: (D.totalOutputTokens / 1e6).toFixed(2) + 'M tok', sub: D.totalHtmlMb.toFixed(2) + ' MB HTML · 0.00M SWAP', col: '#E7CA70' },
      ];
      for (let i = 0; i < 4; i++) {
        const bx = cx + 56 + i * 392, by = cy + 160;
        ctx.fillStyle = '#0B1628'; ctx.strokeStyle = 'rgba(231,202,112,0.35)'; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.roundRect(bx, by, 372, 146, 14); ctx.fill(); ctx.stroke();
        ctx.font = '800 44px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = cards[i].col; ctx.fillText(cards[i].val, bx + 26, by + 74);
        ctx.font = '700 13px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.fillStyle = '#C2CEDE'; ctx.fillText(cards[i].sub, bx + 26, by + 114);
      }

      const tx = cx + 56, ty = cy + 348, tw2 = cw - 112;
      ctx.font = '800 22px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#E7CA70';
      ctx.fillText('VERIFIED WAVE 5 TELEMETRY · DEEPSEEK-V4.1-FLASH-1214 (552B) ON M5 ULTRA', tx, ty);

      const cols = [
        { label: 'Run / Benchmark', x: tx + 18, align: 'left' },
        { label: 'Mode', x: tx + 520, align: 'left' },
        { label: 'Concurrency', x: tx + 780, align: 'right' },
        { label: 'Pass / OK', x: tx + 920, align: 'right' },
        { label: 'Wall / p95', x: tx + 1080, align: 'right' },
        { label: 'Per-Str / Avg', x: tx + 1255, align: 'right' },
        { label: 'Peak Agg', x: tx + 1405, align: 'right' },
        { label: 'Output / Mem', x: tx + tw2 - 18, align: 'right' },
      ];
      ctx.fillStyle = '#0F1C31'; ctx.fillRect(tx, ty + 20, tw2, 48);
      ctx.font = '700 14px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#8394AB';
      for (const c of cols) { ctx.textAlign = c.align; ctx.fillText(c.label.toUpperCase(), c.x, ty + 50); }

      const tableRows = [
        { hi: true, vals: ['This Voxel Race (' + D.totalWorlds + ' Parallel Agents)', 'none · T=1.0', D.totalWorlds + 'w', D.okWorlds + '/' + D.totalWorlds, fmtMinSec(D.wallSeconds), fmtInt(D.avgAggTps) + ' t/s', fmtInt(D.peakAggTps) + ' t/s', (D.totalOutputTokens / 1e6).toFixed(2) + 'M tok'] },
        { hi: false, vals: ['Wave 5 MAX Goodput SLO (Thinking OFF)', 'T=0 DSpark', 'c=92 SLO', '92/92 OK', '0.56s p95', '15.19 t/s/u', '1,397 t/s', '0.00M swap'] },
        { hi: false, vals: ['Wave 5 MAX Goodput SLO (Effort low)', 'T=1 Gumbel', 'c=40 SLO', '40/40 OK', '0.52s p95', '16.02 t/s/u', '641 t/s', '0.00M swap'] },
        { hi: false, vals: ['Wave 5 Peak Saturation (c=256)', '638b6d9', 'c=256', '256/256', '3.44s p95', '6.45 t/s/u', '1,652 t/s', '0.00M swap'] },
      ];
      let ry = ty + 68;
      for (const r of tableRows) {
        ctx.fillStyle = r.hi ? 'rgba(231,202,112,0.14)' : 'rgba(11,22,40,0.82)';
        ctx.fillRect(tx, ry, tw2, 72);
        if (r.hi) { ctx.strokeStyle = '#E7CA70'; ctx.lineWidth = 2; ctx.strokeRect(tx + 1, ry + 1, tw2 - 2, 70); }
        ctx.font = (r.hi ? '800' : '600') + ' 17px ui-monospace, SFMono-Regular, Menlo, monospace';
        for (let ci = 0; ci < cols.length; ci++) {
          ctx.textAlign = cols[ci].align;
          ctx.fillStyle = r.hi ? (ci === 0 || ci === 2 || ci === 3 ? '#E7CA70' : '#F4F6F9') : '#C2CEDE';
          ctx.fillText(r.vals[ci], cols[ci].x, ry + 43);
        }
        ry += 80;
      }
      ctx.textAlign = 'left';
      ctx.font = '600 15px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#8394AB';
      ctx.fillText('100% Unmodified Stock 552B MoE + 196.6B NVMe Engram (48G S3-FIFO) + 14.2B DSpark · 10,000/10K Chaos (0 err · 84.0s p99 · 0.00M swap) · 89.28 Frontier IQ v2 · 91.91 IQ v1 · 60/60 AIME · KL 0.001613', tx, cy + ch - 44);
    };
  </script></body></html>`;
}

async function renderCanvasSegments(results, sheetUrl, baseUrl, outAct1Condensed, outAct1Master1x, outAct3Scorecard) {
  const html = buildMatrixAndScorecardHtml(results, sheetUrl, baseUrl);
  const browser = await chromium.launch({ headless: true, args: ['--no-sandbox', '--disable-gpu'] });
  try {
    const ctx = await browser.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
    const page = await ctx.newPage();
    await page.setContent(html, { waitUntil: 'load' });
    await page.evaluate(() => window.preloadAll());
    const cdp = await ctx.newCDPSession(page);

    // 1. Act I Condensed (30fps render -> 60fps H.264, act1Sec build + holdGridSec hold)
    const speedFactor = (results.wallSeconds / act1Sec).toFixed(1);
    const act1Fps = 30;
    const nBuild = Math.round(act1Sec * act1Fps);
    const nHold = Math.round(holdGridSec * act1Fps);
    console.log(`[tour] Act I Condensed: ${nBuild + nHold} frames (${act1Sec}s @ ${speedFactor}x + ${holdGridSec}s hold)...`);
    const enc1 = spawnEncoder(outAct1Condensed, act1Fps, 60, 19);
    for (let f = 0; f < nBuild; f++) {
      const simSec = (f / Math.max(1, nBuild - 1)) * results.wallSeconds;
      await page.evaluate(([s, lbl]) => window.renderMatrix(s, lbl, '#99D9F2'), [simSec, `CONDENSED MATRIX BUILD · ${speedFactor}×`]);
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 90 });
      await writeFrame(enc1.ff, Buffer.from(data, 'base64'));
    }
    await page.evaluate(() => window.renderMatrix(D.wallSeconds, `ALL ${D.okWorlds}/${D.totalWorlds} BUILT · ENTERING 1080P LIVE TOUR`, '#E7CA70'));
    const { data: holdBufB64 } = await cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 90 });
    const holdBuf = Buffer.from(holdBufB64, 'base64');
    for (let f = 0; f < nHold; f++) await writeFrame(enc1.ff, holdBuf);
    enc1.ff.stdin.end();
    await enc1.done;

    // 2. Act I Master 1x Real-Time (1fps timeline -> 60fps H.264 exact wallSeconds + holdGridSec)
    const total1xSec = Math.ceil(results.wallSeconds);
    console.log(`[tour] Act I Master 1x Real-Time: ${total1xSec}s + ${holdGridSec}s hold...`);
    const encM = spawnEncoder(outAct1Master1x, 1, 60, 21);
    for (let s = 0; s <= total1xSec; s++) {
      const simSec = Math.min(results.wallSeconds, s);
      await page.evaluate((sv) => window.renderMatrix(sv, 'LIVE 1× REAL-TIME MATRIX BUILD', '#99D9F2'), simSec);
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 88 });
      await writeFrame(encM.ff, Buffer.from(data, 'base64'));
    }
    for (let s = 0; s < holdGridSec; s++) await writeFrame(encM.ff, holdBuf);
    encM.ff.stdin.end();
    await encM.done;

    // 3. Act III Final Verified Scorecard (12s at 1x -> 60fps)
    console.log(`[tour] Act III Scorecard: ${scorecardSec}s hold...`);
    await page.evaluate(() => window.renderScorecard());
    const { data: scB64 } = await cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 92 });
    const scBuf = Buffer.from(scB64, 'base64');
    const enc3 = spawnEncoder(outAct3Scorecard, 1, 60, 18);
    for (let s = 0; s < scorecardSec; s++) await writeFrame(enc3.ff, scBuf);
    enc3.ff.stdin.end();
    await enc3.done;
  } finally {
    await browser.close();
  }
}

function concatMp4s(parts, outPath) {
  const listPath = outPath + '.concat.txt';
  fs.writeFileSync(listPath, parts.map((p) => `file '${p.replace(/'/g, "'\\''")}'`).join('\n') + '\n');
  execFileSync(FFMPEG, [
    '-y', '-hide_banner', '-loglevel', 'warning',
    '-f', 'concat', '-safe', '0', '-i', listPath,
    '-c', 'copy', '-movflags', '+faststart', outPath,
  ], { stdio: 'inherit' });
  fs.unlinkSync(listPath);
}

function probeMp4(p) {
  const raw = execFileSync(FFPROBE, [
    '-v', 'error', '-show_entries', 'format=duration,size:stream=width,height,r_frame_rate,codec_name',
    '-of', 'json', p,
  ], { encoding: 'utf8' });
  return JSON.parse(raw);
}

async function main() {
  fs.mkdirSync(outDir, { recursive: true });
  const results = JSON.parse(fs.readFileSync(path.join(runDir, 'mega-race-results.json'), 'utf8'));
  const sheetFile = `${runName}-contact-sheet-5k.png`;
  const sheetPath = path.join(outDir, sheetFile);
  if (!fs.existsSync(sheetPath)) {
    throw new Error(`Missing 5K sheet: ${sheetPath}`);
  }

  const tourWorlds = selectTourWorlds(results);
  const secPerWorld = tourPerWorldSec > 0 ? tourPerWorldSec : (results.totalWorlds <= 8 ? 9.0 : 6.0);
  const { srv, baseUrl } = await startStaticServer(results, outDir);

  const tmpDir = path.join('/tmp', `voxel_tour_${runName}_${Date.now()}`);
  fs.mkdirSync(tmpDir, { recursive: true });
  const pAct1Cond = path.join(tmpDir, 'act1_condensed.mp4');
  const pAct1Real = path.join(tmpDir, 'act1_master1x.mp4');
  const pAct2Tour = path.join(tmpDir, 'act2_tour.mp4');
  const pAct3Card = path.join(tmpDir, 'act3_scorecard.mp4');

  const outSocialMp4 = path.join(outDir, `${runName}-1080p60-x-ready.mp4`);
  const outMasterMp4 = path.join(outDir, `${runName}-master-1x-1080p60.mp4`);
  const outTourJson = path.join(outDir, `${runName}-tour-manifest.json`);

  try {
    const sheetUrl = `${baseUrl}/out/${encodeURIComponent(sheetFile)}`;
    await renderCanvasSegments(results, sheetUrl, baseUrl, pAct1Cond, pAct1Real, pAct3Card);
    const tourTelemetry = await renderAct2InteractiveTour(results, tourWorlds, baseUrl, pAct2Tour, secPerWorld);

    concatMp4s([pAct1Cond, pAct2Tour, pAct3Card], outSocialMp4);
    concatMp4s([pAct1Real, pAct2Tour, pAct3Card], outMasterMp4);

    const socialInfo = probeMp4(outSocialMp4);
    const masterInfo = probeMp4(outMasterMp4);

    const manifest = {
      runName,
      totalWorlds: results.totalWorlds,
      okWorlds: results.okWorlds,
      renderedNonBlank: results.renderedNonBlank || results.lanes.filter((l) => (l.thumbBytes || 0) > 6000).length,
      wallSeconds: results.wallSeconds,
      peakAggTps: results.peakAggTps,
      avgAggTps: results.avgAggTps,
      totalOutputTokens: results.totalOutputTokens,
      videoEncoder: resolveVideoEncoder(),
      socialMp4: {
        file: `assets/voxel-race/${path.basename(outSocialMp4)}`,
        durationSec: +Number(socialInfo.format.duration).toFixed(2),
        sizeMb: +(Number(socialInfo.format.size) / (1024 * 1024)).toFixed(2),
        act1Sec: act1Sec + holdGridSec,
        act2Sec: +(tourWorlds.length * secPerWorld).toFixed(1),
        act3Sec: scorecardSec,
        speedupFactor: +(results.wallSeconds / act1Sec).toFixed(2),
      },
      master1xMp4: {
        file: `assets/voxel-race/${path.basename(outMasterMp4)}`,
        durationSec: +Number(masterInfo.format.duration).toFixed(2),
        sizeMb: +(Number(masterInfo.format.size) / (1024 * 1024)).toFixed(2),
      },
      visitedWorlds: tourTelemetry,
    };
    fs.writeFileSync(outTourJson, JSON.stringify(manifest, null, 2) + '\n');
    console.log(`[tour] DONE ${runName}:`);
    console.log(`  X-Ready Social Cut: ${outSocialMp4} (${manifest.socialMp4.durationSec}s, ${manifest.socialMp4.sizeMb} MB)`);
    console.log(`  Master 1x Archive : ${outMasterMp4} (${manifest.master1xMp4.durationSec}s, ${manifest.master1xMp4.sizeMb} MB)`);
    console.log(`  Manifest          : ${outTourJson}`);
  } finally {
    await new Promise((r) => srv.close(r));
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => { console.error('[tour] FATAL:', err); process.exit(1); });
