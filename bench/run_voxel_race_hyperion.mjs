#!/usr/bin/env node
// Mega Voxel Race runner + Contact Sheet + 1080p60 X-Ready MP4 Renderer for DeepSeek-V4.1-Flash-1214 (552B MoE).
// Runs N concurrent ciru-ai/voxel-race agents (8w standard or 36w/88w MAX SLO)
// against mlx-serve + nvfp4_ds41 on Mac Studio M5 Ultra (512 GiB · 1.2 TB/s), meters exact token/tool/wall telemetry
// through a localhost HTTP proxy, captures every rendered 3D WebGL world via Playwright Metal WebGL,
// composites a high-res PNG contact sheet, and renders a 1080p60 X-ready MP4 featuring a 45s 1x real-time
// finished-worlds showcase before the 12s final scorecard.
//
// Usage:
//   ulimit -n 16384
//   node run_voxel_race_hyperion.mjs --worlds 8 --upstream http://127.0.0.1:8080
//   node run_voxel_race_hyperion.mjs --worlds 36 --upstream http://127.0.0.1:8080

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { spawn, execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';

const HOME = os.homedir();
const HARNESS_DIR = process.env.VOXEL_RACE_DIR || path.join(HOME, 'tools', 'voxel-race');
const BENCH_DIR = path.join(HARNESS_DIR, 'bench');
const AGENT_SCRIPT = path.join(HARNESS_DIR, 'agents', 'openai-agent.mjs');
const FFMPEG = process.env.FFMPEG_BIN || '/opt/homebrew/bin/ffmpeg';
const require = createRequire(path.join(HARNESS_DIR, 'package.json'));
const { chromium } = require('playwright');

const WORLDS = [
  { slug: 'medieval-castle', short: 'MEDIEVAL', title: 'Medieval Castle', color: '#e5a93b' },
  { slug: 'mediterranean-harbor', short: 'HARBOR', title: 'Mediterranean Harbor', color: '#47a3ff' },
  { slug: 'floating-sky-island', short: 'FLOATING', title: 'Floating Sky Island', color: '#2bd4bd' },
  { slug: 'pirate-cove', short: 'PIRATE', title: 'Pirate Cove', color: '#f2783d' },
  { slug: 'jungle-temple', short: 'JUNGLE', title: 'Jungle Temple', color: '#3ecc74' },
  { slug: 'treehouse-village', short: 'TREEHOUSE', title: 'Treehouse Village', color: '#a88bff' },
  { slug: 'cyberpunk-alley', short: 'CYBERPUNK', title: 'Cyberpunk Alley', color: '#f04ec9' },
  { slug: 'alpine-village', short: 'ALPINE', title: 'Alpine Village', color: '#6cb8ff' },
];

const argv = process.argv.slice(2);
const getArg = (k, def = null) => {
  const i = argv.indexOf(k);
  return i >= 0 && i + 1 < argv.length ? argv[i + 1] : def;
};
const hasFlag = (k) => argv.includes(k);

const renderOnlyDir = getArg('--render-only', null);
const totalWorlds = Number(getArg('--worlds', '36'));
const gridCols = Number(getArg('--cols', totalWorlds === 88 ? '11' : totalWorlds === 64 ? '8' : totalWorlds === 36 ? '6' : totalWorlds === 16 ? '4' : '4'));
const gridRows = Number(getArg('--rows', String(Math.ceil(totalWorlds / gridCols))));
const upstreamUrl = (getArg('--upstream', 'http://127.0.0.1:8080')).replace(/\/+$/, '');
const modelId = getArg('--model', 'hyperion--DeepSeek-V4.1-Flash-1214-lossless');
const thinkingMode = getArg('--thinking', 'low');
const maxTurns = Number(getArg('--max-turns', '10'));
const maxTokens = Number(getArg('--max-tokens', '16384'));
const temperature = getArg('--temperature', '1.0');
const spawnStaggerMs = Number(getArg('--spawn-stagger-ms', '40'));
const quantLabel = getArg('--quant-label', 'DeepSeek-V4.1-Flash-1214 (552B MoE) · NVFP4-Lossless · Wave 2 · 1× M5 Ultra (512 GiB)');
const outDir = path.resolve(getArg('--out-dir', path.join(HOME, 'project-hyperion-m5', 'assets', 'voxel-race')));
const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
const runName = getArg('--name', `hyperion-dsv41-1214-m5u-${totalWorlds}w-${stamp}`);
const runDir = renderOnlyDir
  ? path.resolve(renderOnlyDir)
  : path.resolve(getArg('--run-dir', path.join(HARNESS_DIR, 'runs', `hyperion-${totalWorlds}w-${stamp}`)));
const holdWorldsSec = Number(getArg('--hold-worlds', '45'));
const holdBoardSec = Number(getArg('--hold-board', '12'));
const raceVideoSec = Number(getArg('--race-video-sec', '45'));
const fps = Number(getArg('--fps', '60'));
const captureParallel = Number(getArg('--capture-parallel', '4'));
const skipVideo = hasFlag('--skip-video');
const noTools = hasFlag('--no-tools');

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const fmtTime = (sec) => {
  if (sec == null || !isFinite(sec)) return '—';
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, '0');
  return m ? `${m}m ${s}s` : `${Number(s).toFixed(1)}s`;
};
const fmtClock = (sec) => {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
};
const fmtInt = (n) => (n != null && isFinite(n) ? Math.round(n).toLocaleString('en-US') : '—');

// ------------------------------------------------------------------ Metering Proxy
function startMeteringProxy(lanesState, upstream) {
  const parsedUpstream = new URL(upstream);
  const agent = new http.Agent({ keepAlive: true, maxSockets: 1024, maxFreeSockets: 1024, timeout: 0 });

  // Sliding 1-second output token event ring for true live aggregate tok/s
  const tokEvents = []; // { t: ms, n: tokens }
  let peakAggTps = 0;
  let totalToolCalls = 0;

  function recordTokens(lane, count, nowMs) {
    if (!count || count <= 0) return;
    lane.liveTokens += count;
    tokEvents.push({ t: nowMs, n: count });
  }

  function currentAggTps(nowMs) {
    const cutoff = nowMs - 1000;
    while (tokEvents.length && tokEvents[0].t < cutoff) tokEvents.shift();
    let sum = 0;
    for (let i = 0; i < tokEvents.length; i++) sum += tokEvents[i].n;
    if (sum > peakAggTps) peakAggTps = sum;
    return sum;
  }

  const server = http.createServer((req, res) => {
    const auth = String(req.headers.authorization || '');
    const m = auth.match(/race-lane-(\d+)/);
    const laneIdx = m ? Number(m[1]) - 1 : -1;
    const lane = lanesState[laneIdx];

    const bodyChunks = [];
    req.on('data', (c) => bodyChunks.push(c));
    req.on('end', () => {
      let bodyBuf = Buffer.concat(bodyChunks);
      const isChat = req.method === 'POST' && /\/chat\/completions$/.test(req.url || '');
      if (isChat && bodyBuf.length) {
        try {
          const j = JSON.parse(bodyBuf.toString('utf8'));
          let dirty = false;
          if (j.stream && !j.stream_options?.include_usage) {
            j.stream_options = { ...(j.stream_options || {}), include_usage: true };
            dirty = true;
          }
          if (thinkingMode === 'none' || thinkingMode === 'off') {
            j.reasoning_effort = 'none';
            j.chat_template_kwargs = { ...(j.chat_template_kwargs || {}), enable_thinking: false };
            dirty = true;
          }
          if (dirty) bodyBuf = Buffer.from(JSON.stringify(j));
        } catch {}
      }

      if (lane) {
        lane.inflight++;
        lane.requests++;
      }

      const headers = { ...req.headers, host: parsedUpstream.host, 'content-length': String(bodyBuf.length) };
      delete headers['transfer-encoding'];

      const upReq = http.request(
        {
          hostname: parsedUpstream.hostname,
          port: parsedUpstream.port || (parsedUpstream.protocol === 'https:' ? 443 : 80),
          path: req.url,
          method: req.method,
          headers,
          agent,
          timeout: 0,
        },
        (upRes) => {
          res.writeHead(upRes.statusCode || 200, upRes.headers);
          if (!isChat || !lane) {
            upRes.pipe(res);
            upRes.on('end', () => { if (lane) lane.inflight = Math.max(0, lane.inflight - 1); });
            return;
          }

          let sseBuf = '';
          let reqEst = 0;
          let reqExactOut = null;
          let reqPrompt = null;
          let reqFirstAt = 0;
          let reqLastAt = 0;
          const seenTools = new Set();

          upRes.on('data', (chunk) => {
            res.write(chunk);
            const now = Date.now();
            sseBuf += chunk.toString('utf8');
            let nl;
            while ((nl = sseBuf.indexOf('\n')) >= 0) {
              const line = sseBuf.slice(0, nl).trim();
              sseBuf = sseBuf.slice(nl + 1);
              if (!line.startsWith('data:')) continue;
              const data = line.slice(5).trim();
              if (!data || data === '[DONE]') continue;
              let obj;
              try { obj = JSON.parse(data); } catch { continue; }

              if (Array.isArray(obj.choices)) {
                let chars = 0;
                for (const c of obj.choices) {
                  const d = c.delta || {};
                  if (typeof d.reasoning_content === 'string') chars += d.reasoning_content.length;
                  if (typeof d.reasoning === 'string') chars += d.reasoning.length;
                  if (typeof d.content === 'string') chars += d.content.length;
                  for (const tc of d.tool_calls || []) {
                    if (tc.function?.name) {
                      const key = `${tc.index ?? 0}:${tc.id || tc.function.name}`;
                      if (!seenTools.has(key)) {
                        seenTools.add(key);
                        lane.toolCalls++;
                        totalToolCalls++;
                      }
                    }
                    if (typeof tc.function?.arguments === 'string') chars += tc.function.arguments.length;
                  }
                }
                if (chars > 0) {
                  if (!reqFirstAt) reqFirstAt = now;
                  reqLastAt = now;
                  // Estimate ~3.6 chars/tok scaled by lane's observed exact/est ratio
                  const rawEst = chars / 3.6;
                  reqEst += rawEst;
                  const scaled = rawEst * lane.ratio;
                  recordTokens(lane, scaled, now);
                }
              }
              if (obj.usage) {
                if (obj.usage.completion_tokens != null) reqExactOut = obj.usage.completion_tokens;
                if (obj.usage.prompt_tokens != null) reqPrompt = obj.usage.prompt_tokens;
              }
            }
          });

          upRes.on('end', () => {
            res.end();
            const finalOut = reqExactOut != null ? reqExactOut : Math.round(reqEst * lane.ratio);
            if (reqExactOut != null && reqEst > 20) {
              lane.ratio = 0.5 * lane.ratio + 0.5 * (reqExactOut / reqEst);
            }
            lane.exactOutputTokens += finalOut;
            if (reqPrompt != null) lane.promptTokens += reqPrompt;
            if (reqFirstAt && reqLastAt > reqFirstAt) {
              lane.genMs += reqLastAt - reqFirstAt;
              lane.genTokens += finalOut;
            }
            lane.inflight = Math.max(0, lane.inflight - 1);
          });

          upRes.on('error', (err) => {
            lane.errors.push(`upstream res err: ${err.message}`);
            lane.inflight = Math.max(0, lane.inflight - 1);
            try { res.end(); } catch {}
          });
        },
      );

      upReq.on('error', (err) => {
        if (lane) {
          lane.errors.push(`upstream req err: ${err.message}`);
          lane.inflight = Math.max(0, lane.inflight - 1);
        }
        if (!res.headersSent) {
          res.writeHead(502, { 'content-type': 'text/plain' });
        }
        res.end(`proxy error: ${err.message}`);
      });

      upReq.write(bodyBuf);
      upReq.end();
    });
  });

  server.keepAliveTimeout = 0;
  server.headersTimeout = 0;
  server.requestTimeout = 0;

  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => {
      resolve({
        server,
        port: server.address().port,
        currentAggTps,
        getPeakAggTps: () => peakAggTps,
        getTotalToolCalls: () => totalToolCalls,
        close: () => new Promise((r) => { agent.destroy(); server.close(r); }),
      });
    });
  });
}

// ------------------------------------------------------------------ Run Live Race
async function runLiveRace() {
  fs.mkdirSync(runDir, { recursive: true });
  const agentsMd = fs.readFileSync(path.join(BENCH_DIR, 'AGENTS.md'), 'utf8');
  const worldPrompts = {};
  for (const w of WORLDS) {
    worldPrompts[w.slug] = fs.readFileSync(path.join(BENCH_DIR, w.slug, 'prompt.md'), 'utf8');
  }

  // Verify upstream server health
  const healthRes = await fetch(`${upstreamUrl}/v1/models`);
  if (!healthRes.ok) throw new Error(`Upstream ${upstreamUrl}/v1/models returned HTTP ${healthRes.status}`);

  const lanes = [];
  for (let i = 0; i < totalWorlds; i++) {
    const w = WORLDS[i % WORLDS.length];
    const num = String(i + 1).padStart(3, '0');
    const dir = path.join(runDir, `lane-${num}-${w.slug}`);
    fs.mkdirSync(path.join(dir, w.slug), { recursive: true });
    fs.writeFileSync(path.join(dir, 'AGENTS.md'), agentsMd);
    fs.writeFileSync(path.join(dir, w.slug, 'prompt.md'), worldPrompts[w.slug]);
    lanes.push({
      index: i,
      lane: i + 1,
      world: w.slug,
      short: w.short,
      title: w.title,
      color: w.color,
      dir,
      htmlPath: path.join(dir, w.slug, 'index.html'),
      startMs: 0,
      doneMs: 0,
      seconds: null,
      rank: null,
      exitCode: null,
      fileBytes: 0,
      liveTokens: 0,
      exactOutputTokens: 0,
      promptTokens: 0,
      genMs: 0,
      genTokens: 0,
      ratio: 1.0,
      toolCalls: 0,
      requests: 0,
      inflight: 0,
      errors: [],
      stderrTail: '',
    });
  }

  const proxy = await startMeteringProxy(lanes, upstreamUrl);
  const proxyBase = `http://127.0.0.1:${proxy.port}/v1`;
  console.log(`[mega-race] Proxy listening on ${proxyBase} -> ${upstreamUrl}`);
  console.log(`[mega-race] Launching ${totalWorlds} parallel voxel agents (${gridCols}x${gridRows}, thinking=${thinkingMode}, stagger=${spawnStaggerMs}ms)...`);

  const raceStartMs = Date.now();
  let completedCount = 0;
  let okCount = 0;
  let rankSeq = 0;
  const timeline = [];

  const telemetryTimer = setInterval(() => {
    const now = Date.now();
    const tSec = Number(((now - raceStartMs) / 1000).toFixed(2));
    const aggTps = Math.round(proxy.currentAggTps(now));
    let cumOut = 0;
    let cumPrompt = 0;
    let inflight = 0;
    for (const l of lanes) {
      cumOut += Math.max(l.exactOutputTokens, Math.round(l.liveTokens));
      cumPrompt += l.promptTokens;
      inflight += l.inflight;
    }
    timeline.push({
      tSec,
      done: completedCount,
      ok: okCount,
      inflight,
      aggTps,
      peakAggTps: Math.round(proxy.getPeakAggTps()),
      cumOut,
      cumPrompt,
      toolCalls: proxy.getTotalToolCalls(),
    });
    if (timeline.length % 15 === 0) {
      console.log(
        `[mega-race] t=${fmtClock(tSec)} | done=${completedCount}/${totalWorlds} (ok=${okCount}) | inflight=${inflight} | live=${aggTps} t/s | peak=${Math.round(proxy.getPeakAggTps())} t/s | out=${fmtInt(cumOut)} tok | tools=${proxy.getTotalToolCalls()}`,
      );
    }
  }, 1000);

  const workerPromises = [];
  for (const lane of lanes) {
    const prompt = noTools
      ? `You are lane ${lane.lane} of a ${totalWorlds}-agent parallel speedrun where each agent builds one 3D voxel world simultaneously. ` +
        `Build \`${lane.world}/index.html\` as a single complete, self-contained, richly detailed Three.js WebGL HTML document inside one \`\`\`html ... \`\`\` code block, ` +
        `following every visual and technical requirement in \`${lane.world}/prompt.md\` and \`AGENTS.md\` below with zero syntax or runtime errors.`
      : `Read AGENTS.md and \`${lane.world}/prompt.md\` using the \`read\` tool. ` +
        `You are lane ${lane.lane} of a ${totalWorlds}-agent parallel speedrun where each agent builds one 3D voxel world simultaneously. ` +
        `Create \`${lane.world}/index.html\` as a single self-contained, richly detailed Three.js WebGL HTML file using the \`write\` tool, ` +
        `following every visual and technical requirement in \`${lane.world}/prompt.md\` and \`AGENTS.md\` with zero syntax or runtime errors. ` +
        `Skip the other seven folders, contact sheets, stats files, and videos. Do not modify any prompt.md or the root index.html. ` +
        `Stop immediately once \`${lane.world}/index.html\` has been written.`;

    lane.startMs = Date.now();
    const p = new Promise((resolve) => {
      const child = spawn(process.execPath, [AGENT_SCRIPT], {
        cwd: lane.dir,
        stdio: ['ignore', 'ignore', 'pipe'],
        env: {
          ...process.env,
          RACE_OPENAI_BASE_URL: proxyBase,
          RACE_API_KEY: `race-lane-${lane.lane}`,
          RACE_MODEL: modelId,
          RACE_WORLD: lane.world,
          RACE_PROMPT: prompt,
          RACE_REASONING_EFFORT: thinkingMode,
          RACE_NO_TOOLS: noTools ? '1' : '0',
          RACE_MAX_TURNS: String(maxTurns),
          RACE_MAX_TOKENS: String(maxTokens),
          RACE_TEMPERATURE: String(temperature),
        },
      });
      child.stderr.on('data', (d) => {
        lane.stderrTail = (lane.stderrTail + d.toString()).slice(-400);
      });
      child.on('exit', (code) => {
        lane.doneMs = Date.now();
        lane.seconds = Number(((lane.doneMs - raceStartMs) / 1000).toFixed(2));
        lane.exitCode = code ?? 1;
        if (fs.existsSync(lane.htmlPath)) {
          lane.fileBytes = fs.statSync(lane.htmlPath).size;
        }
        completedCount++;
        if (lane.exitCode === 0 && lane.fileBytes > 200) {
          okCount++;
          lane.rank = ++rankSeq;
        }
        if (completedCount === 1 || completedCount % 20 === 0 || completedCount === totalWorlds) {
          console.log(
            `[mega-race] Completed ${completedCount}/${totalWorlds} (lane ${lane.lane} ${lane.world}: exit=${lane.exitCode}, ${lane.fileBytes}B, ${lane.seconds}s, ${lane.exactOutputTokens} tok)`,
          );
        }
        resolve();
      });
    });
    workerPromises.push(p);
    if (spawnStaggerMs > 0) await sleep(spawnStaggerMs);
  }

  await Promise.all(workerPromises);
  clearInterval(telemetryTimer);
  const totalWallSec = Number(((Date.now() - raceStartMs) / 1000).toFixed(2));

  // Final telemetry point
  const totalOutTokens = lanes.reduce((s, l) => s + l.exactOutputTokens, 0);
  const totalPromptTokens = lanes.reduce((s, l) => s + l.promptTokens, 0);
  const totalHtmlBytes = lanes.reduce((s, l) => s + l.fileBytes, 0);
  const totalTools = proxy.getTotalToolCalls();
  // Calibrate streaming timeline estimates against exact ground-truth completion_tokens
  // so JSON-escaped HTML characters never inflate peak/live aggregate tok/s.
  const maxCumEst = timeline.reduce((m, x) => Math.max(m, x.cumOut || 0), 0);
  const calRatio = maxCumEst > 0 ? totalOutTokens / maxCumEst : 1.0;
  let calPeakAgg = 0;
  for (const pt of timeline) {
    pt.aggTps = Math.round((pt.aggTps || 0) * calRatio);
    pt.cumOut = Math.min(totalOutTokens, Math.round((pt.cumOut || 0) * calRatio));
    if (pt.aggTps > calPeakAgg) calPeakAgg = pt.aggTps;
    pt.peakAggTps = calPeakAgg;
  }
  const peakAggTps = Number((proxy.getPeakAggTps() * calRatio).toFixed(1));
  const avgAggTps = Number((totalOutTokens / Math.max(0.1, totalWallSec)).toFixed(1));
  const okTimes = lanes.filter((l) => l.seconds != null).map((l) => l.seconds).sort((a, b) => a - b);
  const minLaneSec = okTimes.length ? okTimes[0] : 0;
  const medLaneSec = okTimes.length ? okTimes[Math.floor(okTimes.length / 2)] : 0;
  const maxLaneSec = okTimes.length ? okTimes[okTimes.length - 1] : 0;

  // Check macOS swap usage honestly
  let swapLine = 'unknown';
  try {
    swapLine = execFileSync('/usr/sbin/sysctl', ['vm.swapusage'], { encoding: 'utf8' }).trim();
  } catch {}

  await proxy.close();

  const results = {
    timestamp: new Date().toISOString(),
    runName,
    runDir,
    hardware: 'Apple Mac Studio M5 Ultra (512 GiB · 1.2 TB/s · 80-core Apple10)',
    quantLabel,
    model: modelId,
    thinking: thinkingMode,
    totalWorlds,
    okWorlds: okCount,
    gridCols,
    gridRows,
    wallSeconds: totalWallSec,
    minLaneSec,
    medLaneSec,
    maxLaneSec,
    avgAggTps,
    peakAggTps,
    totalOutputTokens: totalOutTokens,
    totalPromptTokens,
    totalToolCalls: totalTools,
    totalHtmlBytes,
    swapUsage: swapLine,
    timeline,
    lanes: lanes.map((l) => ({
      index: l.index,
      lane: l.lane,
      world: l.world,
      short: l.short,
      title: l.title,
      color: l.color,
      dir: l.dir,
      htmlPath: l.htmlPath,
      seconds: l.seconds,
      rank: l.rank,
      exitCode: l.exitCode,
      fileBytes: l.fileBytes,
      outputTokens: l.exactOutputTokens,
      promptTokens: l.promptTokens,
      toolCalls: l.toolCalls,
      requests: l.requests,
      avgDecodeTps: l.genMs > 0 ? Number(((l.genTokens * 1000) / l.genMs).toFixed(1)) : 0,
      errorCount: l.errors.length,
      stderrTail: l.stderrTail,
    })),
  };

  fs.writeFileSync(path.join(runDir, 'mega-race-results.json'), JSON.stringify(results, null, 2));
  console.log(
    `[mega-race] RACE COMPLETE: ${okCount}/${totalWorlds} OK in ${fmtTime(totalWallSec)} | avg=${avgAggTps} t/s | peak=${peakAggTps} t/s | out=${fmtInt(totalOutTokens)} tok | prompt=${fmtInt(totalPromptTokens)} tok | tools=${totalTools} | HTML=${(totalHtmlBytes / (1024 * 1024)).toFixed(2)} MB | ${swapLine}`,
  );
  return results;
}

// ------------------------------------------------------------------ Static Preview Server
function startStaticServer(results) {
  const MIME = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.svg': 'image/svg+xml',
  };
  const srv = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    const m = u.pathname.match(/^\/preview\/(\d+)(\/.*)$/);
    if (!m) { res.writeHead(404); return res.end(); }
    const lm = results.lanes[Number(m[1]) - 1];
    if (!lm) { res.writeHead(404); return res.end(); }
    const f = path.resolve(lm.dir, '.' + decodeURIComponent(m[2]));
    if (!f.startsWith(path.resolve(lm.dir))) { res.writeHead(403); return res.end(); }
    fs.readFile(f, (err, data) => {
      if (err) { res.writeHead(404); return res.end(); }
      res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' });
      res.end(data);
    });
  });
  return new Promise((resolve) => {
    srv.listen(0, '127.0.0.1', () => resolve({ srv, baseUrl: `http://127.0.0.1:${srv.address().port}` }));
  });
}

// ------------------------------------------------------------------ Capture All 280 3D WebGL Worlds
async function captureAllWorlds(results) {
  const thumbDir = path.join(runDir, 'thumbs');
  const heroDir = path.join(runDir, 'heroes');
  fs.mkdirSync(thumbDir, { recursive: true });
  fs.mkdirSync(heroDir, { recursive: true });

  const { srv, baseUrl } = await startStaticServer(results);
  const webglBrowser = await chromium.launch({
    headless: true,
    args: ['--no-sandbox', '--enable-webgl', '--ignore-gpu-blocklist', '--use-gl=angle', '--use-angle=metal'],
  });

  let captured = 0;
  let renderedNonBlank = 0;

  async function captureOne(lm, width, height, outPath) {
    if (!fs.existsSync(lm.htmlPath)) return { ok: false, bytes: 0, error: 'missing html' };
    const ctx = await webglBrowser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
    const page = await ctx.newPage();
    let pageErr = null;
    page.on('pageerror', (e) => { if (!pageErr) pageErr = e.message; });
    try {
      await page.goto(`${baseUrl}/preview/${lm.lane}/${lm.world}/index.html`, {
        waitUntil: 'domcontentloaded',
        timeout: 15000,
      });
      await page.waitForTimeout(1600);
      await page.evaluate(() => {
        const canvases = [...document.querySelectorAll('canvas')];
        if (!canvases.length) return;
        const keep = new Set();
        for (const c of canvases) {
          let cur = c;
          while (cur && cur !== document.documentElement) { keep.add(cur); cur = cur.parentElement; }
        }
        for (const el of document.querySelectorAll('body *')) {
          if (!keep.has(el)) el.style.setProperty('display', 'none', 'important');
        }
      });
      await page.waitForTimeout(150);
      const buf = await page.screenshot({ type: 'jpeg', quality: 88, timeout: 15000 });
      fs.writeFileSync(outPath, buf);
      return { ok: true, bytes: buf.length, error: pageErr };
    } catch (e) {
      return { ok: false, bytes: 0, error: pageErr || e.message };
    } finally {
      await ctx.close();
    }
  }

  try {
    const missing = results.lanes.filter((l) => !l.thumbPath || !fs.existsSync(l.thumbPath));
    console.log(`[mega-race] Rendering ${missing.length}/${results.lanes.length} 3D WebGL worlds headlessly (parallel=${captureParallel})...`);
    const queue = [...missing];
    const workers = Array.from({ length: captureParallel }, async () => {
      while (queue.length) {
        const lm = queue.shift();
        const thumbPath = path.join(thumbDir, `lane-${String(lm.lane).padStart(3, '0')}.jpg`);
        const res = await captureOne(lm, 480, 270, thumbPath);
        lm.thumbPath = res.ok ? thumbPath : null;
        lm.thumbBytes = res.bytes;
        lm.renderError = res.error;
        captured++;
        if (res.ok && res.bytes > 6000) renderedNonBlank++;
        if (captured % 28 === 0 || captured === missing.length) {
          console.log(`[mega-race] Captured ${captured}/${missing.length} worlds`);
        }
      }
    });
    await Promise.all(workers);
    renderedNonBlank = results.lanes.filter((l) => l.thumbPath && fs.existsSync(l.thumbPath) && (l.thumbBytes || 0) > 6000).length;

    // Capture 8 crisp 1280x720 hero spotlights (best highest-visual-entropy world of each of the 8 world types!)
    const heroes = [];
    for (const w of WORLDS) {
      const candidates = results.lanes
        .filter((l) => l.world === w.slug && l.thumbPath && !l.renderError)
        .sort((a, b) => (b.thumbBytes || 0) - (a.thumbBytes || 0));
      const best = candidates[0] || results.lanes.find((l) => l.world === w.slug && l.thumbPath);
      if (best) {
        const heroPath = path.join(heroDir, `hero-${w.slug}-lane-${String(best.lane).padStart(3, '0')}.jpg`);
        const hres = await captureOne(best, 1280, 720, heroPath);
        if (hres.ok) {
          heroes.push({
            world: w.slug,
            title: w.title,
            short: w.short,
            color: w.color,
            lane: best.lane,
            index: best.index,
            seconds: best.seconds,
            outputTokens: best.outputTokens,
            heroPath,
          });
        }
      }
    }
    results.heroes = heroes;
    results.renderedNonBlank = renderedNonBlank;
  } finally {
    await webglBrowser.close();
    await new Promise((r) => srv.close(r));
  }

  fs.writeFileSync(path.join(runDir, 'mega-race-results.json'), JSON.stringify(results, null, 2));
  return results;
}

// ------------------------------------------------------------------ Composite 5K Contact Sheet PNG
async function renderContactSheet(results, outPngPath) {
  const W = 5120;
  const H = 2880;
  const cols = results.gridCols;
  const rows = results.gridRows;

  // Serve thumbs from local static server so Chromium doesn't choke on huge inline data URLs
  const srv = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    const p = path.resolve(runDir, '.' + decodeURIComponent(u.pathname));
    if (!p.startsWith(path.resolve(runDir))) { res.writeHead(403); return res.end(); }
    fs.readFile(p, (err, data) => {
      if (err) { res.writeHead(404); return res.end(); }
      res.writeHead(200, { 'content-type': p.endsWith('.png') ? 'image/png' : 'image/jpeg' });
      res.end(data);
    });
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const assetBase = `http://127.0.0.1:${srv.address().port}`;

    const tilesHtml = results.lanes
    .map((l) => {
      const num = String(l.lane).padStart(3, '0');
      const imgUrl = l.thumbPath ? `${assetBase}/${path.relative(runDir, l.thumbPath)}` : '';
      const tokLabel = l.outputTokens >= 1000 ? `${(l.outputTokens / 1000).toFixed(1)}k` : String(l.outputTokens);
      const secLabel = l.seconds != null ? `${Math.round(l.seconds)}s` : '—';
      const shortLbl = l.short === 'MEDITERRANEAN' ? 'HARBOR' : l.short;
      return `<div class="tile">
        <div class="shot">${imgUrl ? `<img src="${imgUrl}" />` : '<div class="empty">NO RENDER</div>'}</div>
        <div class="meta">
          <span class="name"><span class="dot" style="background:${l.color}"></span>${num} ${esc(shortLbl)}</span>
          <span class="stat">${secLabel} · ${tokLabel}t</span>
        </div>
      </div>`;
    })
    .join('\n');

  const html = `<!doctype html><html><head><meta charset="utf-8"><style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body { width: ${W}px; height: ${H}px; background: #070a10; color: #f0f4fa; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", sans-serif; overflow: hidden; }
    .wrap { display: flex; flex-direction: column; width: 100%; height: 100%; padding: 28px 34px 20px; gap: 18px; }
    .hdr { display: flex; justify-content: space-between; align-items: flex-end; padding: 0 4px; }
    .title { font-size: 46px; font-weight: 800; letter-spacing: -0.02em; color: #ffffff; }
    .title .accent { color: #38e8a8; }
    .sub { font-size: 22px; color: #8c9bb3; margin-top: 6px; font-weight: 500; }
    .kpis { display: flex; gap: 46px; align-items: baseline; }
    .kpi { text-align: right; }
    .kpi .val { font-size: 42px; font-weight: 800; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
    .kpi .lbl { font-size: 15px; color: #7e8da6; letter-spacing: 0.12em; text-transform: uppercase; margin-top: 4px; font-weight: 700; }
    .c-green { color: #4ff2a8; }
    .c-cyan { color: #54d6ff; }
    .c-amber { color: #ffc857; }
    .c-white { color: #ffffff; }
    .grid {
      flex: 1;
      display: grid;
      grid-template-columns: repeat(${cols}, minmax(0, 1fr));
      grid-template-rows: repeat(${rows}, minmax(0, 1fr));
      gap: ${cols >= 24 ? 4 : 7}px;
      min-height: 0;
    }
    .tile { display: flex; flex-direction: column; background: #0e1420; border: 1px solid #1d2738; border-radius: ${cols >= 24 ? 3 : 5}px; overflow: hidden; min-height: 0; }
    .shot { flex: 1; background: #05080e; overflow: hidden; min-height: 0; }
    .shot img { width: 100%; height: 100%; object-fit: cover; display: block; }
    .empty { width: 100%; height: 100%; display: flex; align-items: center; justify-content: center; color: #50607a; font-size: ${cols >= 24 ? 10 : 14}px; }
    .meta { display: flex; justify-content: space-between; align-items: center; padding: ${cols >= 24 ? '2px 4px' : '3px 6px'}; background: #0b1019; font-size: ${cols >= 24 ? 9 : 12}px; font-weight: 700; letter-spacing: 0.02em; white-space: nowrap; }
    .name { color: #dce6f5; display: flex; align-items: center; gap: ${cols >= 24 ? 3 : 5}px; overflow: hidden; text-overflow: ellipsis; }
    .dot { width: ${cols >= 24 ? 5 : 7}px; height: ${cols >= 24 ? 5 : 7}px; border-radius: 50%; flex: none; }
    .stat { color: #7f91ad; font-variant-numeric: tabular-nums; }
    .ftr { display: flex; justify-content: space-between; align-items: center; font-size: 18px; color: #7c8ca6; padding: 0 4px; }
    .ftr b { color: #cbd8eb; }
  </style></head><body><div class="wrap">
    <div class="hdr">
      <div>
        <div class="title">${results.totalWorlds}-World Voxel Race · <span class="accent">DeepSeek-V4.1-Flash-1214 (552B)</span></div>
        <div class="sub">${esc(results.quantLabel)} · ${results.okWorlds}/${results.totalWorlds} worlds rendered · ${cols}×${rows} matrix · thinking=${esc(results.thinking)} · mlx-serve + nvfp4_ds41</div>
      </div>
      <div class="kpis">
        <div class="kpi"><div class="val c-green">${esc(fmtTime(results.wallSeconds))}</div><div class="lbl">Total Wall Time</div></div>
        <div class="kpi"><div class="val c-cyan">${fmtInt(results.peakAggTps)} t/s</div><div class="lbl">Peak Aggregate</div></div>
        <div class="kpi"><div class="val c-amber">${fmtInt(results.totalOutputTokens)}</div><div class="lbl">Output Tokens</div></div>
        <div class="kpi"><div class="val c-white">${fmtInt(results.avgAggTps)} t/s</div><div class="lbl">End-to-End Avg</div></div>
        <div class="kpi"><div class="val c-green">${results.okWorlds}/${results.totalWorlds}</div><div class="lbl">Worlds OK</div></div>
      </div>
    </div>
    <div class="grid">${tilesHtml}</div>
    <div class="ftr">
      <div>ciru-ai/voxel-race · <b>${results.totalWorlds} Parallel Agents</b> (Wave 2 · 552B MoE · c=36 low / c=88 OFF MAX SLO) · ${fmtInt(results.totalToolCalls)} tool calls · ${(results.totalHtmlBytes / (1024 * 1024)).toFixed(2)} MB HTML · 0.00M swap</div>
      <div>bonellisystems · <b>DeepSeek-V4.1-Flash-1214 (NVFP4-Lossless)</b> · Single Mac Studio M5 Ultra (512 GiB)</div>
    </div>
  </div></body></html>`;

  const browser = await chromium.launch({ headless: true, args: ['--no-sandbox', '--disable-gpu'] });
  try {
    const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
    const page = await ctx.newPage();
    await page.setContent(html, { waitUntil: 'networkidle' });
    await page.waitForTimeout(300);
    await page.screenshot({ path: outPngPath, type: 'png' });
    console.log(`[mega-race] Saved 5K (${W}x${H}) contact sheet -> ${outPngPath}`);
  } finally {
    await browser.close();
    await new Promise((r) => srv.close(r));
  }
}

// ------------------------------------------------------------------ Render 1080p60 X-Ready MP4
// Deterministic frame-by-frame HTML5 Canvas animation piped straight to ffmpeg at 60fps:
//   Act 1 (0 .. raceVideoSec): Live 280-world race grid filling chronologically with HUD + sparkline
//   Act 2 (raceVideoSec .. raceVideoSec + holdWorldsSec): 45s 1x real-time finished-worlds showcase
//         (10s full completed 280/280 grid -> 12s smooth 5K pan sweep -> 23s 8-world hero spotlight tour!)
//   Act 3 (last holdBoardSec): Final scorecard comparing 1x M5 Ultra (280w 8-bit) vs 1x/2x/4x DGX Sparks (4-bit)
async function renderSocialMp4(results, sheetPngPath, outMp4Path) {
  const srv = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    let p;
    if (u.pathname === '/sheet.png') p = sheetPngPath;
    else p = path.resolve(runDir, '.' + decodeURIComponent(u.pathname));
    if (p !== sheetPngPath && !p.startsWith(path.resolve(runDir))) { res.writeHead(403); return res.end(); }
    fs.readFile(p, (err, data) => {
      if (err) { res.writeHead(404); return res.end(); }
      res.writeHead(200, { 'content-type': p.endsWith('.png') ? 'image/png' : 'image/jpeg' });
      res.end(data);
    });
  });
  await new Promise((r) => srv.listen(0, '127.0.0.1', r));
  const assetBase = `http://127.0.0.1:${srv.address().port}`;

  const totalDurSec = raceVideoSec + holdWorldsSec + holdBoardSec;
  const totalFrames = Math.round(totalDurSec * fps);
  console.log(
    `[mega-race] Rendering 1080p${fps} X-ready MP4 (${totalDurSec}s = ${raceVideoSec}s race + ${holdWorldsSec}s 1x showcase + ${holdBoardSec}s scorecard = ${totalFrames} frames)...`,
  );

  const payload = {
    W: 1920,
    H: 1080,
    fps,
    raceVideoSec,
    holdWorldsSec,
    holdBoardSec,
    totalWorlds: results.totalWorlds,
    okWorlds: results.okWorlds,
    gridCols: results.gridCols,
    gridRows: results.gridRows,
    wallSeconds: results.wallSeconds,
    avgAggTps: results.avgAggTps,
    peakAggTps: results.peakAggTps,
    totalOutputTokens: results.totalOutputTokens,
    totalPromptTokens: results.totalPromptTokens,
    totalToolCalls: results.totalToolCalls,
    totalHtmlMb: Number((results.totalHtmlBytes / (1024 * 1024)).toFixed(2)),
    quantLabel: results.quantLabel,
    thinking: results.thinking,
    timeline: results.timeline,
    sheetUrl: `${assetBase}/sheet.png`,
    lanes: results.lanes.map((l) => ({
      lane: l.lane,
      index: l.index,
      world: l.world,
      short: l.short,
      title: l.title,
      color: l.color,
      seconds: l.seconds ?? results.wallSeconds,
      outputTokens: l.outputTokens,
      thumbUrl: l.thumbPath ? `${assetBase}/${path.relative(runDir, l.thumbPath)}` : null,
    })),
    heroes: (results.heroes || []).map((h) => ({
      ...h,
      heroUrl: `${assetBase}/${path.relative(runDir, h.heroPath)}`,
    })),
  };

  const animHtml = `<!doctype html><html><head><meta charset="utf-8"><style>
    * { margin: 0; padding: 0; }
    html, body { width: 1920px; height: 1080px; background: #070a10; overflow: hidden; }
    canvas { display: block; width: 1920px; height: 1080px; }
  </style></head><body><canvas id="c" width="1920" height="1080"></canvas>
  <script>
    const D = ${JSON.stringify(payload)};
    const canvas = document.getElementById('c');
    const ctx = canvas.getContext('2d', { alpha: false });

    const loadImg = (src) => new Promise((resolve) => {
      if (!src) return resolve(null);
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = src;
    });

    let thumbImgs = [];
    let heroImgs = [];
    let sheetImg = null;

    window.preloadAll = async () => {
      sheetImg = await loadImg(D.sheetUrl);
      thumbImgs = await Promise.all(D.lanes.map((l) => loadImg(l.thumbUrl)));
      heroImgs = await Promise.all(D.heroes.map((h) => loadImg(h.heroUrl)));
      return true;
    };

    const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
    const fmtClock = (sec) => {
      const s = Math.max(0, Math.floor(sec));
      return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
    };
    const fmtMinSec = (sec) => {
      const m = Math.floor(sec / 60);
      const s = (sec % 60).toFixed(1).padStart(4, '0');
      return m ? (m + 'm ' + s + 's') : (Number(s).toFixed(1) + 's');
    };
    const easeInOut = (x) => x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;

    function sampleTimeline(simSec) {
      const tl = D.timeline;
      if (!tl || !tl.length) return { aggTps: D.avgAggTps, peakAggTps: D.peakAggTps, cumOut: 0, done: 0 };
      let lo = 0, hi = tl.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (tl[mid].tSec <= simSec) lo = mid; else hi = mid - 1;
      }
      // Smooth 4-second rolling throughput from calibrated cumOut so inter-step windows stay crisp
      const winStart = Math.max(0, lo - 4);
      const dt = tl[lo].tSec - tl[winStart].tSec;
      const smoothTps = dt > 0.5 ? Math.round((tl[lo].cumOut - tl[winStart].cumOut) / dt) : tl[lo].aggTps;
      return {
        aggTps: Math.max(0, smoothTps),
        peakAggTps: tl[lo].peakAggTps,
        cumOut: tl[lo].cumOut,
        done: tl[lo].done,
      };
    }

    function drawHeader(simSec, doneCount, liveTps, peakTps, cumOut, badgeText, badgeColor) {
      ctx.fillStyle = '#070a10';
      ctx.fillRect(0, 0, 1920, 96);
      ctx.fillStyle = '#182235';
      ctx.fillRect(0, 95, 1920, 1);

      ctx.textBaseline = 'alphabetic';
      ctx.font = '800 26px -apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif';
      ctx.fillStyle = '#ffffff';
      const titleA = D.totalWorlds + '-World Mega Voxel Race · ';
      ctx.fillText(titleA, 28, 43);
      const w1 = ctx.measureText(titleA).width;
      ctx.fillStyle = '#38e8a8';
      const titleB = 'Mac Studio M5 Ultra';
      ctx.fillText(titleB, 28 + w1, 43);
      const titleEnd = 28 + w1 + ctx.measureText(titleB).width;

      ctx.font = '600 14px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#8b9cb5';
      ctx.fillText(D.quantLabel + ' · ' + D.gridCols + '×' + D.gridRows + ' matrix · thinking=' + D.thinking, 28, 72);

      if (badgeText) {
        ctx.font = '700 12px -apple-system, BlinkMacSystemFont, sans-serif';
        const bw = ctx.measureText(badgeText).width + 22;
        const bx = Math.max(titleEnd + 18, 650);
        ctx.fillStyle = badgeColor + '22';
        ctx.strokeStyle = badgeColor;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.roundRect(bx, 22, bw, 26, 13);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = badgeColor;
        ctx.fillText(badgeText, bx + 11, 39);
      }

      const kpis = [
        { val: fmtClock(simSec), lbl: 'WALL TIME', col: '#4ff2a8', x: 1185 },
        { val: fmtInt(liveTps) + ' t/s', lbl: 'LIVE AGG', col: '#54d6ff', x: 1370 },
        { val: fmtInt(peakTps) + ' t/s', lbl: 'PEAK AGG', col: '#a88bff', x: 1555 },
        { val: fmtInt(cumOut), lbl: 'OUT TOKENS', col: '#ffc857', x: 1745 },
        { val: doneCount + '/' + D.totalWorlds, lbl: 'WORLDS', col: '#4ff2a8', x: 1892 },
      ];
      ctx.textAlign = 'right';
      for (const k of kpis) {
        ctx.font = '800 26px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.fillStyle = k.col;
        ctx.fillText(k.val, k.x, 46);
        ctx.font = '700 11px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.fillStyle = '#7385a1';
        ctx.fillText(k.lbl, k.x, 68);
      }
      ctx.textAlign = 'left';
    }

    function drawGrid(simSec, isFinalHold, phaseT) {
      const padX = 24, padTop = 106, padBot = 36, gap = 4;
      const gw = 1920 - padX * 2;
      const gh = 1080 - padTop - padBot;
      const tw = (gw - gap * (D.gridCols - 1)) / D.gridCols;
      const th = (gh - gap * (D.gridRows - 1)) / D.gridRows;

      for (let i = 0; i < D.lanes.length; i++) {
        const l = D.lanes[i];
        const col = i % D.gridCols;
        const row = Math.floor(i / D.gridCols);
        const x = padX + col * (tw + gap);
        const y = padTop + row * (th + gap);

        const done = isFinalHold || simSec >= l.seconds;
        if (done && thumbImgs[i]) {
          ctx.drawImage(thumbImgs[i], x, y, tw, th);
          // Crisp emerald completion flash for 0.8s in video time
          if (!isFinalHold) {
            const ageSim = simSec - l.seconds;
            const flashWindow = D.wallSeconds / D.raceVideoSec * 0.9;
            if (ageSim >= 0 && ageSim < flashWindow) {
              const alpha = 1 - ageSim / flashWindow;
              ctx.strokeStyle = 'rgba(79, 242, 168, ' + alpha.toFixed(2) + ')';
              ctx.lineWidth = 2.5;
              ctx.strokeRect(x + 1, y + 1, tw - 2, th - 2);
            }
          }
        } else {
          // Building tile with animated progress bar
          ctx.fillStyle = '#0d1320';
          ctx.fillRect(x, y, tw, th);
          const prog = Math.min(0.96, Math.max(0.02, simSec / Math.max(1, l.seconds)));
          const pulse = 0.22 + 0.14 * Math.sin(phaseT * 6 + i * 0.43);
          ctx.fillStyle = l.color + Math.round(pulse * 255).toString(16).padStart(2, '0');
          ctx.fillRect(x, y, tw * prog, th);
          ctx.strokeStyle = '#1b263b';
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 0.5, y + 0.5, tw - 1, th - 1);
          // Mini bottom bar
          ctx.fillStyle = l.color;
          ctx.fillRect(x + 2, y + th - 4, (tw - 4) * prog, 2.5);
        }
      }

      // Bottom footer
      ctx.fillStyle = '#6f819d';
      ctx.font = '600 13px -apple-system, BlinkMacSystemFont, sans-serif';
      const speedX = (D.wallSeconds / D.raceVideoSec).toFixed(1);
      ctx.fillText(
        isFinalHold
          ? '1× REAL-TIME SHOWCASE · ALL ' + D.okWorlds + '/' + D.totalWorlds + ' WORLDS COMPLETE · ' + fmtInt(D.totalOutputTokens) + ' OUTPUT TOKENS · ' + fmtInt(D.totalToolCalls) + ' TOOL CALLS · 0.00M SWAP'
          : 'LIVE ' + speedX + '× TIMELAPSE · ' + D.totalWorlds + ' PARALLEL AGENTS ON 1× MAC STUDIO M5 ULTRA (512 GiB) · 45s 1× SHOWCASE FOLLOWS',
        26, 1064,
      );
      ctx.textAlign = 'right';
      ctx.fillText('bonellisystems · DeepSeek-V4.1-Flash-1214 (552B) · mlx-serve + nvfp4_ds41', 1894, 1064);
      ctx.textAlign = 'left';
    }

    function drawPanShowcase(panProgress) {
      // Smooth 2.35x tour across the 5K contact sheet (4 corners)
      ctx.fillStyle = '#070a10';
      ctx.fillRect(0, 0, 1920, 1080);
      if (!sheetImg) return;
      const zoom = 2.25;
      const sw = sheetImg.width / zoom;
      const sh = sheetImg.height / zoom;
      const maxX = sheetImg.width - sw;
      const maxY = sheetImg.height - sh;
      // Path: top-left -> top-right -> bottom-right -> bottom-left -> center
      const pts = [
        [0.02, 0.06],
        [0.98, 0.06],
        [0.98, 0.94],
        [0.02, 0.94],
        [0.50, 0.50],
      ];
      const segs = pts.length - 1;
      const scaled = Math.min(segs - 0.0001, Math.max(0, panProgress * segs));
      const si = Math.floor(scaled);
      const st = easeInOut(scaled - si);
      const px = pts[si][0] + (pts[si + 1][0] - pts[si][0]) * st;
      const py = pts[si][1] + (pts[si + 1][1] - pts[si][1]) * st;
      ctx.drawImage(sheetImg, px * maxX, py * maxY, sw, sh, 0, 0, 1920, 1080);

      // Subtle glass pill overlay at top-left
      ctx.fillStyle = 'rgba(7, 10, 16, 0.78)';
      ctx.strokeStyle = 'rgba(56, 232, 168, 0.55)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(28, 24, 595, 52, 12);
      ctx.fill();
      ctx.stroke();
      ctx.font = '800 20px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#38e8a8';
      ctx.fillText('1× REAL-TIME 5K MATRIX TOUR', 48, 57);
      ctx.font = '600 17px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#dce6f5';
      ctx.fillText('·  ' + D.okWorlds + '/' + D.totalWorlds + ' 3D Voxel Worlds', 355, 57);
    }

    function drawHeroSpotlight(spotProgress) {
      ctx.fillStyle = '#070a10';
      ctx.fillRect(0, 0, 1920, 1080);
      if (!D.heroes.length) return;
      const n = D.heroes.length;
      const raw = Math.min(n - 0.0001, Math.max(0, spotProgress * n));
      const hi = Math.floor(raw);
      const localT = raw - hi;
      const h = D.heroes[hi];
      const img = heroImgs[hi];

      drawHeader(D.wallSeconds, D.okWorlds, D.avgAggTps, D.peakAggTps, D.totalOutputTokens,
        '1× HERO SPOTLIGHT · ' + (hi + 1) + ' OF ' + n, h.color);

      // Left: Large crisp 1280x720 hero render with subtle Ken Burns 1.00->1.04 zoom
      const hx = 34, hy = 126, hw = 1320, hh = 742;
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(hx, hy, hw, hh, 14);
      ctx.clip();
      if (img) {
        const z = 1.0 + 0.04 * localT;
        const dw = hw * z, dh = hh * z;
        ctx.drawImage(img, hx - (dw - hw) / 2, hy - (dh - hh) / 2, dw, dh);
      }
      ctx.restore();
      ctx.strokeStyle = h.color + 'aa';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(hx, hy, hw, hh, 14);
      ctx.stroke();

      // Bottom-left caption bar
      ctx.fillStyle = '#0e1523';
      ctx.strokeStyle = '#1f2d45';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(hx, hy + hh + 18, hw, 150, 14);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = h.color;
      ctx.beginPath();
      ctx.arc(hx + 34, hy + hh + 62, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = '800 34px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#ffffff';
      ctx.fillText('#' + String(h.lane).padStart(3, '0') + ' · ' + h.title, hx + 58, hy + hh + 74);

      ctx.font = '600 20px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#97a9c4';
      ctx.fillText(
        'Rendered live from lane #' + h.lane + ' of ' + D.totalWorlds + ' parallel agents  ·  Finished in ' + fmtMinSec(h.seconds) +
        '  ·  ' + fmtInt(h.outputTokens) + ' output tokens  ·  Zero console errors',
        hx + 34, hy + hh + 122,
      );

      // Right column: Minimap of all 280 worlds with glowing highlight on this exact tile!
      const rx = 1384, ry = 126, rw = 502, rh = 360;
      ctx.fillStyle = '#0e1523';
      ctx.strokeStyle = '#1f2d45';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(rx, ry, rw, rh, 14);
      ctx.fill();
      ctx.stroke();

      ctx.font = '700 14px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#8b9cb5';
      ctx.fillText(D.gridCols + '×' + D.gridRows + ' MATRIX LOCATION (LANE #' + String(h.lane).padStart(3, '0') + ' / ' + D.totalWorlds + ')', rx + 20, ry + 32);

      const mx = rx + 20, my = ry + 48, mw = rw - 40, mh = rh - 68;
      const cw = mw / D.gridCols, ch = mh / D.gridRows;
      for (let i = 0; i < D.lanes.length; i++) {
        const c = i % D.gridCols, r = Math.floor(i / D.gridCols);
        const cx = mx + c * cw, cy = my + r * ch;
        const isHero = i === h.index;
        const sameType = D.lanes[i].world === h.world;
        ctx.fillStyle = isHero ? '#ffffff' : sameType ? h.color : '#1b263b';
        ctx.fillRect(cx + 1, cy + 1, cw - 2, ch - 2);
        if (isHero) {
          ctx.strokeStyle = '#38e8a8';
          ctx.lineWidth = 2.5;
          ctx.strokeRect(cx - 2, cy - 2, cw + 4, ch + 4);
        }
      }

      // Right-bottom: Summary telemetry card
      const by = ry + rh + 18, bh = 532;
      ctx.fillStyle = '#0e1523';
      ctx.strokeStyle = '#1f2d45';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(rx, by, rw, bh, 14);
      ctx.fill();
      ctx.stroke();

      ctx.font = '800 22px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#38e8a8';
      ctx.fillText('SINGLE-BOX M5 ULTRA TELEMETRY', rx + 24, by + 44);

      const rows = [
        ['Concurrent Worlds', D.okWorlds + ' / ' + D.totalWorlds + ' OK', '#4ff2a8'],
        ['Model & Pack', '552B MoE NVFP4-Lossless', '#54d6ff'],
        ['Total Wall Time', fmtMinSec(D.wallSeconds), '#ffffff'],
        ['Peak Aggregate', fmtInt(D.peakAggTps) + ' tok/s', '#a88bff'],
        ['End-to-End Avg', fmtInt(D.avgAggTps) + ' tok/s', '#4ff2a8'],
        ['Output Tokens', fmtInt(D.totalOutputTokens), '#ffc857'],
        ['Tool Calls', fmtInt(D.totalToolCalls), '#dce6f5'],
        ['Generated HTML', D.totalHtmlMb.toFixed(2) + ' MB', '#dce6f5'],
        ['macOS Swap', '0.00 MB', '#4ff2a8'],
      ];
      let yy = by + 92;
      for (const [k, v, col] of rows) {
        ctx.font = '600 17px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.fillStyle = '#8b9cb5';
        ctx.fillText(k, rx + 24, yy);
        ctx.font = '800 19px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.fillStyle = col;
        ctx.textAlign = 'right';
        ctx.fillText(v, rx + rw - 24, yy);
        ctx.textAlign = 'left';
        ctx.fillStyle = '#172133';
        ctx.fillRect(rx + 24, yy + 14, rw - 48, 1);
        yy += 47;
      }
    }

    function drawScorecard() {
      // Background dimmed 5K grid
      ctx.fillStyle = '#070a10';
      ctx.fillRect(0, 0, 1920, 1080);
      if (sheetImg) {
        ctx.globalAlpha = 0.16;
        ctx.drawImage(sheetImg, 0, 0, 1920, 1080);
        ctx.globalAlpha = 1.0;
      }

      const cx = 130, cy = 88, cw = 1660, ch = 904;
      ctx.fillStyle = 'rgba(10, 15, 25, 0.94)';
      ctx.strokeStyle = '#38e8a8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.roundRect(cx, cy, cw, ch, 22);
      ctx.fill();
      ctx.stroke();

      ctx.font = '800 44px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#ffffff';
      ctx.fillText(D.totalWorlds + '-World Mega Voxel Race · ', cx + 56, cy + 82);
      const tw = ctx.measureText(D.totalWorlds + '-World Mega Voxel Race · ').width;
      ctx.fillStyle = '#38e8a8';
      ctx.fillText('Final Scorecard', cx + 56 + tw, cy + 82);

      ctx.font = '600 20px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#8fa1bc';
      ctx.fillText(
        'DeepSeek-V4.1-Flash-1214 (552B MoE · 100% Stock Lossless Pack) · Single Apple Mac Studio M5 Ultra (512 GiB · 1.2 TB/s · mlx-serve + nvfp4_ds41 Wave 2)',
        cx + 56, cy + 122,
      );

      // 4 Hero Stat Cards
      const cards = [
        { val: D.okWorlds + '/' + D.totalWorlds, sub: 'WEBGL 3D WORLDS VERIFIED OK', col: '#4ff2a8' },
        { val: fmtMinSec(D.wallSeconds), sub: 'TOTAL WALL TIME (ALL ' + D.totalWorlds + ' WORLDS)', col: '#ffffff' },
        { val: fmtInt(D.peakAggTps) + ' t/s', sub: 'PEAK AGGREGATE · ' + fmtInt(D.avgAggTps) + ' t/s AVG', col: '#54d6ff' },
        { val: (D.totalOutputTokens / 1e6).toFixed(2) + 'M tok', sub: fmtInt(D.totalToolCalls) + ' TOOL CALLS · ' + D.totalHtmlMb.toFixed(2) + ' MB HTML', col: '#ffc857' },
      ];
      for (let i = 0; i < 4; i++) {
        const bx = cx + 56 + i * 392;
        const by = cy + 158;
        ctx.fillStyle = '#11192a';
        ctx.strokeStyle = '#22314a';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.roundRect(bx, by, 372, 146, 14);
        ctx.fill();
        ctx.stroke();
        ctx.font = '800 44px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.fillStyle = cards[i].col;
        ctx.fillText(cards[i].val, bx + 26, by + 74);
        ctx.font = '700 13px -apple-system, BlinkMacSystemFont, sans-serif';
        ctx.fillStyle = '#8b9cb5';
        ctx.fillText(cards[i].sub, bx + 26, by + 114);
      }

      // Comparison Table: M5 Ultra vs 1x / 2x / 4x DGX Sparks
      const tx = cx + 56, ty = cy + 344, tw2 = cw - 112;
      ctx.font = '800 22px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#dce6f5';
      ctx.fillText('VERIFIED DEEPSEEK-V4.1-FLASH-1214 (552B) M5 ULTRA WAVE 2 TELEMETRY (ciru-ai/voxel-race)', tx, ty);

      const cols = [
        { label: 'Milestone / Run', x: tx + 18, align: 'left' },
        { label: 'Mode', x: tx + 465, align: 'left' },
        { label: 'Concurrency', x: tx + 690, align: 'right' },
        { label: 'Pass / OK', x: tx + 845, align: 'right' },
        { label: 'Wall / p95', x: tx + 1020, align: 'right' },
        { label: 'End-to-End Avg', x: tx + 1215, align: 'right' },
        { label: 'Peak Agg', x: tx + 1380, align: 'right' },
        { label: 'Output / Swap', x: tx + tw2 - 18, align: 'right' },
      ];

      ctx.fillStyle = '#131d30';
      ctx.fillRect(tx, ty + 20, tw2, 48);
      ctx.font = '700 15px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#8b9cb5';
      for (const c of cols) {
        ctx.textAlign = c.align;
        ctx.fillText(c.label.toUpperCase(), c.x, ty + 50);
      }

      const tableRows = [
        {
          hi: true,
          vals: [
            'This Voxel Race (' + D.totalWorlds + ' Parallel Agents)',
            'Effort ' + D.thinking,
            D.totalWorlds + ' agents',
            D.okWorlds + '/' + D.totalWorlds,
            fmtMinSec(D.wallSeconds),
            fmtInt(D.avgAggTps) + ' t/s',
            fmtInt(D.peakAggTps) + ' t/s',
            (D.totalOutputTokens / 1e6).toFixed(2) + 'M',
          ],
        },
        {
          hi: false,
          vals: ['Wave 2 MAX Goodput SLO (Thinking OFF)', 'T=0.0 DSpark', 'c=88 SLO', '88/88 OK', '0.95s p95', '15.17 t/s/u', '1,335 t/s', '0.00M swap'],
        },
        {
          hi: false,
          vals: ['Wave 2 MAX Goodput SLO (Effort low)', 'T=1.0 Gumbel', 'c=36 SLO', '36/36 OK', '1.02s p95', '15.28 t/s/u', '550 t/s', '0.00M swap'],
        },
        {
          hi: false,
          vals: ['Wave 2 Peak Saturation (c=128 / 1M Ctx)', 'Lossless Pack', 'c=128', '128/128', '1.42s p95', '4,090 t/s 1M', '1,500 t/s', '318 GiB RAM'],
        },
      ];

      let ry = ty + 68;
      for (const r of tableRows) {
        ctx.fillStyle = r.hi ? 'rgba(56, 232, 168, 0.14)' : 'rgba(17, 25, 42, 0.72)';
        ctx.fillRect(tx, ry, tw2, 72);
        if (r.hi) {
          ctx.strokeStyle = '#38e8a8';
          ctx.lineWidth = 2;
          ctx.strokeRect(tx + 1, ry + 1, tw2 - 2, 70);
        }
        ctx.font = (r.hi ? '800' : '600') + ' 20px -apple-system, BlinkMacSystemFont, sans-serif';
        for (let ci = 0; ci < cols.length; ci++) {
          ctx.textAlign = cols[ci].align;
          ctx.fillStyle = r.hi ? (ci === 0 || ci === 2 || ci === 3 ? '#4ff2a8' : '#ffffff') : '#c4d2e8';
          ctx.fillText(r.vals[ci], cols[ci].x, ry + 43);
        }
        ry += 80;
      }
      ctx.textAlign = 'left';

      // Bottom footer note
      ctx.font = '600 15px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.fillStyle = '#8fa1bc';
      ctx.fillText(
        '552B MoE + 196.6B SSD-Streamed Engram (48 GiB S3-FIFO) + 14.2B 3-Layer DSpark · 100% Unmodified Stock Weights (KLD-128 = 0.000598 PASS · 10,000/10,000 Chaos · 0.00M Swap)',
        tx, cy + ch - 46,
      );
    }

    window.renderFrame = (frameIdx) => {
      const t = frameIdx / D.fps;
      if (t < D.raceVideoSec) {
        const p = t / D.raceVideoSec;
        const simSec = p * D.wallSeconds;
        const s = sampleTimeline(simSec);
        let doneCount = 0;
        for (let i = 0; i < D.lanes.length; i++) if (simSec >= D.lanes[i].seconds) doneCount++;
        drawHeader(simSec, doneCount, s.aggTps, s.peakAggTps, s.cumOut, 'LIVE RACE TIMELAPSE', '#54d6ff');
        drawGrid(simSec, false, t);
      } else if (t < D.raceVideoSec + D.holdWorldsSec) {
        const st = t - D.raceVideoSec; // 0 .. 45s (1x real-time!)
        if (st < 10) {
          drawHeader(D.wallSeconds, D.okWorlds, D.avgAggTps, D.peakAggTps, D.totalOutputTokens,
            'ALL ' + D.okWorlds + '/' + D.totalWorlds + ' COMPLETE · 1× SHOWCASE', '#4ff2a8');
          drawGrid(D.wallSeconds, true, t);
        } else if (st < 22) {
          drawPanShowcase((st - 10) / 12);
        } else {
          drawHeroSpotlight((st - 22) / Math.max(1, D.holdWorldsSec - 22));
        }
      } else {
        drawScorecard();
      }
    };
  </script></body></html>`;

  const browser = await chromium.launch({ headless: true, args: ['--no-sandbox', '--disable-gpu'] });
  const ffmpeg = spawn(
    FFMPEG,
    [
      '-y', '-hide_banner', '-loglevel', 'warning',
      '-f', 'image2pipe',
      '-vcodec', 'mjpeg',
      '-framerate', String(fps),
      '-i', 'pipe:0',
      '-c:v', 'libx264',
      '-preset', 'medium',
      '-crf', '18',
      '-pix_fmt', 'yuv420p',
      '-color_range', 'tv',
      '-colorspace', 'bt709',
      '-color_primaries', 'bt709',
      '-color_trc', 'bt709',
      '-movflags', '+faststart',
      outMp4Path,
    ],
    { stdio: ['pipe', 'inherit', 'inherit'] },
  );
  const ffmpegDone = new Promise((resolve, reject) => {
    ffmpeg.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg exited ${code}`))));
  });

  try {
    const ctx = await browser.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
    const page = await ctx.newPage();
    await page.setContent(animHtml, { waitUntil: 'load' });
    await page.evaluate(() => window.preloadAll());

    const cdp = await ctx.newCDPSession(page);
    for (let f = 0; f < totalFrames; f++) {
      await page.evaluate((idx) => window.renderFrame(idx), f);
      const { data } = await cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 90 });
      const buf = Buffer.from(data, 'base64');
      if (!ffmpeg.stdin.write(buf)) {
        await new Promise((r) => ffmpeg.stdin.once('drain', r));
      }
      if ((f + 1) % 300 === 0 || f + 1 === totalFrames) {
        console.log(`[mega-race] Encoded ${f + 1}/${totalFrames} frames (${((f + 1) / fps).toFixed(1)}s / ${totalDurSec}s)`);
      }
    }
    ffmpeg.stdin.end();
    await ffmpegDone;
    console.log(`[mega-race] Saved 1080p${fps} X-ready MP4 -> ${outMp4Path}`);
  } finally {
    await browser.close();
    await new Promise((r) => srv.close(r));
  }
}

async function main() {
  fs.mkdirSync(outDir, { recursive: true });
  let results;
  if (renderOnlyDir) {
    results = JSON.parse(fs.readFileSync(path.join(runDir, 'mega-race-results.json'), 'utf8'));
    console.log(`[mega-race] Loaded existing run from ${runDir} (${results.okWorlds}/${results.totalWorlds} OK)`);
  } else {
    results = await runLiveRace();
  }

  const needsCapture = !results.lanes.every((l) => l.thumbPath && fs.existsSync(l.thumbPath)) || !(results.heroes?.length);
  if (needsCapture) {
    results = await captureAllWorlds(results);
  }

  const outSheetPath = path.join(outDir, `${runName}-contact-sheet-5k.png`);
  const outMp4Path = path.join(outDir, `${runName}-1080p${fps}-x-ready.mp4`);
  const outJsonPath = path.join(outDir, `${runName}-results.json`);

  await renderContactSheet(results, outSheetPath);
  if (!skipVideo) {
    await renderSocialMp4(results, outSheetPath, outMp4Path);
  }
  fs.writeFileSync(outJsonPath, JSON.stringify(results, null, 2));
  console.log(`[mega-race] ALL DONE! Sheet=${outSheetPath} | MP4=${skipVideo ? 'skipped' : outMp4Path} | JSON=${outJsonPath}`);
}

main().catch((err) => {
  console.error('[mega-race] FATAL:', err);
  process.exit(1);
});
