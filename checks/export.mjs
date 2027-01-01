import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const FPS = 50;
const WIDTH = 960;
const HEIGHT = 540;
const BATCH_SIZE = 10;
const JPEG_QUALITY = 0.9;
const TRAIL_PREROLL_S = 0.28;
const DATA_URL_PREFIX = 'data:image/jpeg;base64,';
const PNG_DATA_URL_PREFIX = 'data:image/png;base64,';
const USAGE =
  'Usage: node checks/export.mjs <combined.json> <near|far> <out.mp4> <start> <end> <source.mp4> [--side-by-side]';

function parseArgs(argv) {
  if (argv.length !== 6 && argv.length !== 7) {
    throw new Error(USAGE);
  }
  const [jsonPath, side, outPath, startRaw, endRaw, sourcePath, flag] = argv;
  if (flag !== undefined && flag !== '--side-by-side') {
    throw new Error(`Unknown option "${flag}".\n${USAGE}`);
  }
  if (side !== 'near' && side !== 'far') {
    throw new Error(`Invalid side "${side}"; expected "near" or "far".`);
  }
  const start = Number(startRaw);
  const end = Number(endRaw);
  if (!Number.isFinite(start) || start < 0) {
    throw new Error(`Invalid start time "${startRaw}".`);
  }
  if (!Number.isFinite(end) || end <= start) {
    throw new Error(`Invalid end time "${endRaw}"; must be > start (${start}).`);
  }
  const resolvedJson = path.resolve(jsonPath);
  const resolvedOut = path.resolve(outPath);
  const resolvedSource = path.resolve(sourcePath);
  if (!fs.existsSync(resolvedJson)) {
    throw new Error(`Input JSON not found: ${resolvedJson}`);
  }
  if (!fs.existsSync(resolvedSource)) {
    throw new Error(`Source video not found: ${resolvedSource}`);
  }
  return {
    jsonPath: resolvedJson,
    side,
    outPath: resolvedOut,
    start,
    end,
    sourcePath: resolvedSource,
    sideBySide: flag === '--side-by-side',
  };
}

function resolveFfmpegPath() {
  const envPath = process.env.FFMPEG;
  if (envPath) {
    if (!path.isAbsolute(envPath)) {
      throw new Error(`FFMPEG env var must be an absolute path, got: ${envPath}`);
    }
    if (!fs.existsSync(envPath)) {
      throw new Error(`FFMPEG binary not found at: ${envPath}`);
    }
    return envPath;
  }
  return 'ffmpeg';
}

function normalizeCombinedData(raw) {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Combined JSON must be an object.');
  }
  const asTrack = (v) => (Array.isArray(v) ? v : []);
  const hits = raw.hits && typeof raw.hits === 'object' ? raw.hits : {};
  return {
    strokes: asTrack(raw.strokes),
    racket: raw.racket,
    pairedCamera: raw.pairedCamera,
    arms: {near: asTrack(raw.arms?.near), far: asTrack(raw.arms?.far)},
    near: asTrack(raw.near),
    far: asTrack(raw.far),
    ball: asTrack(raw.ball),
    nearHead: asTrack(raw.nearHead),
    farHead: asTrack(raw.farHead),
    hits: {
      near: Array.isArray(hits.near) ? hits.near.filter(Number.isFinite) : [],
      far: Array.isArray(hits.far) ? hits.far.filter(Number.isFinite) : [],
    },
    spin: Number.isFinite(raw.spin) ? raw.spin : 0,
  };
}

function buildTimestamps(start, end) {
  const frameCount = Math.max(1, Math.round((end - start) * FPS));
  const times = new Array(frameCount);
  for (let i = 0; i < frameCount; i++) {
    times[i] = start + i / FPS;
  }
  const preroll = [];
  if (start > 0) {
    const steps = Math.min(Math.floor(start * FPS), Math.ceil(TRAIL_PREROLL_S * FPS));
    for (let k = steps; k >= 1; k--) {
      preroll.push(start - k / FPS);
    }
  }
  return { times, preroll, duration: frameCount / FPS, frameCount };
}

async function launchBrowserWithWebGL() {
  const candidates =
    process.platform === 'win32'
      ? [
          ['--use-gl=angle', '--use-angle=d3d11', '--ignore-gpu-blocklist'],
          ['--enable-unsafe-swiftshader'],
        ]
      : [['--ignore-gpu-blocklist'], ['--enable-unsafe-swiftshader']];

  for (const args of candidates) {
    const browser = await chromium.launch({ headless: true, args });
    const page = await browser.newPage({ viewport: { width: WIDTH, height: HEIGHT }, deviceScaleFactor: 1 });
    const hasWebGL = await page.evaluate(() => {
      const c = document.createElement('canvas');
      return Boolean(c.getContext('webgl2') || c.getContext('webgl'));
    });
    if (hasWebGL) {
      return { browser, page };
    }
    await browser.close();
  }
  throw new Error('Unable to initialize WebGL in headless Chromium.');
}

function startFfmpeg(ffmpegPath, sourcePath, outPath, start, duration, frameCount, options = {}) {
  const { sideBySide = false, labelPngPath = null } = options;
  fs.mkdirSync(path.dirname(outPath), { recursive: true });

  // Seek slightly ahead of start so fps=round=near keeps the exact frame active at start.
  const seekPreroll = Math.min(start, 0.2);
  const seekStart = start - seekPreroll;
  const seekDuration = duration + seekPreroll + 0.2;

  const srcSync =
    `[1:v]setpts=PTS-(${seekPreroll.toFixed(6)})/TB,` +
    `fps=fps=${FPS}:start_time=0:round=near,trim=start=0,setpts=PTS-STARTPTS,` +
    `trim=end_frame=${frameCount}[src]`;

  const filterComplex = sideBySide
    ? `${srcSync};` +
      `[src]scale=w='if(gt(dar\\,16/9)\\,${WIDTH}\\,-2)':h='if(gt(dar\\,16/9)\\,-2\\,${HEIGHT})':flags=lanczos,` +
      `pad=${WIDTH}:${HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=0x060b12,setsar=1,format=yuv420p[left_base];` +
      `[left_base][3:v]overlay=14:14:eof_action=repeat,format=yuv420p[left];` +
      `[0:v]setsar=1,format=yuv420p[right];` +
      `[left][right]hstack=inputs=2:shortest=1,format=yuv420p[vout]`
    : `${srcSync};` +
      `[src]scale=216:122:force_original_aspect_ratio=decrease:flags=lanczos,` +
      `setsar=1,pad=iw+4:ih+4:2:2:color=0x0a1018@0.85[inset];` +
      `[0:v][inset]overlay=W-w-14:H-h-14:eof_action=pass,format=yuv420p[vout]`;

  const args = [
    '-y',
    '-loglevel',
    'error',
    '-f',
    'image2pipe',
    '-vcodec',
    'mjpeg',
    '-framerate',
    String(FPS),
    '-i',
    'pipe:0',
    '-ss',
    seekStart.toFixed(6),
    '-t',
    seekDuration.toFixed(6),
    '-i',
    sourcePath,
    '-ss',
    start.toFixed(6),
    '-t',
    duration.toFixed(6),
    '-vn',
    '-i',
    sourcePath,
    ...(sideBySide ? ['-i', labelPngPath] : []),
    '-filter_complex',
    filterComplex,
    '-map',
    '[vout]',
    '-map',
    '2:a?',
    '-c:v',
    'libx264',
    '-preset',
    'veryfast',
    '-crf',
    '18',
    '-pix_fmt',
    'yuv420p',
    '-r',
    String(FPS),
    '-c:a',
    'aac',
    '-b:a',
    '128k',
    '-movflags',
    '+faststart',
    '-t',
    duration.toFixed(6),
    outPath,
  ];

  const proc = spawn(ffmpegPath, args, { stdio: ['pipe', 'ignore', 'pipe'] });
  const stderrChunks = [];
  proc.stderr.on('data', (chunk) => stderrChunks.push(chunk));
  const done = new Promise((resolve, reject) => {
    proc.on('error', (err) => reject(new Error(`Failed to launch ffmpeg (${ffmpegPath}): ${err.message}`)));
    proc.on('close', (code) => {
      if (code === 0) resolve();
      else {
        const msg = Buffer.concat(stderrChunks).toString('utf8').trim();
        reject(new Error(`ffmpeg exited with code ${code}${msg ? `: ${msg}` : ''}`));
      }
    });
  });
  return { proc, done };
}

async function writeChunk(stream, buf) {
  if (stream.write(buf)) return;
  await new Promise((resolve, reject) => {
    const onDrain = () => {
      cleanup();
      resolve();
    };
    const onError = (err) => {
      cleanup();
      reject(err);
    };
    const cleanup = () => {
      stream.off('drain', onDrain);
      stream.off('error', onError);
    };
    stream.once('drain', onDrain);
    stream.once('error', onError);
  });
}

async function run() {
  const tStart = performance.now();
  const cfg = parseArgs(process.argv.slice(2));
  const ffmpegPath = resolveFfmpegPath();
  const data = normalizeCombinedData(JSON.parse(fs.readFileSync(cfg.jsonPath, 'utf8')));
  const { times, preroll, duration, frameCount } = buildTimestamps(cfg.start, cfg.end);

  const viteServer = await createServer({
    server: { host: '127.0.0.1', port: 0 },
    logLevel: 'silent',
  });
  await viteServer.listen();

  let browser;
  let ffmpeg;
  let tempDir;
  try {
    const baseUrl = viteServer.resolvedUrls.local[0].replace(/\/$/, '');
    const launched = await launchBrowserWithWebGL();
    browser = launched.browser;
    const page = launched.page;

    const pageErrors = [];
    page.on('pageerror', (err) => pageErrors.push(err.message));

    await page.goto(`${baseUrl}/checks/export.html`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => typeof window.__exportInit === 'function');
    const initInfo = await page.evaluate(
      ({ data, side, sideBySide }) => window.__exportInit(data, side, { sideBySide }),
      { data, side: cfg.side, sideBySide: cfg.sideBySide }
    );

    let labelPngPath = null;
    if (cfg.sideBySide) {
      if (!initInfo?.leftLabelDataUrl?.startsWith(PNG_DATA_URL_PREFIX)) {
        throw new Error('Unexpected left panel label PNG format.');
      }
      tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tennis-pov-export-'));
      labelPngPath = path.join(tempDir, 'left-label.png');
      fs.writeFileSync(
        labelPngPath,
        Buffer.from(initInfo.leftLabelDataUrl.slice(PNG_DATA_URL_PREFIX.length), 'base64')
      );
    }

    if (preroll.length > 0) {
      await page.evaluate((tList) => window.__exportWarmup(tList), preroll);
    }

    ffmpeg = startFfmpeg(ffmpegPath, cfg.sourcePath, cfg.outPath, cfg.start, duration, frameCount, {
      sideBySide: cfg.sideBySide,
      labelPngPath,
    });

    const tRenderStart = performance.now();
    for (let i = 0; i < times.length; i += BATCH_SIZE) {
      const batch = times.slice(i, i + BATCH_SIZE);
      const dataUrls = await page.evaluate(
        ({ batch, q }) => window.__exportBatch(batch, q),
        { batch, q: JPEG_QUALITY }
      );
      for (let j = 0; j < dataUrls.length; j++) {
        const url = dataUrls[j];
        if (!url.startsWith(DATA_URL_PREFIX)) {
          throw new Error('Unexpected canvas.toDataURL output format.');
        }
        const buf = Buffer.from(url.slice(DATA_URL_PREFIX.length), 'base64');
        await writeChunk(ffmpeg.proc.stdin, buf);
      }
    }
    ffmpeg.proc.stdin.end();
    await ffmpeg.done;

    if (pageErrors.length > 0) {
      throw new Error(`Page errors during render: ${pageErrors.join('; ')}`);
    }

    const totalSec = (performance.now() - tStart) / 1000;
    const renderSec = (performance.now() - tRenderStart) / 1000;
    const fps = times.length / renderSec;
    console.log(
      `Exported ${times.length} frames (${duration.toFixed(2)} s @ ${FPS} fps) to ${cfg.outPath} ` +
        `in ${totalSec.toFixed(2)} s total (${renderSec.toFixed(2)} s render+encode, ${fps.toFixed(1)} fps)`
    );
  } catch (err) {
    if (ffmpeg?.proc && !ffmpeg.proc.killed) {
      ffmpeg.proc.stdin.destroy();
      ffmpeg.proc.kill('SIGKILL');
    }
    throw err;
  } finally {
    if (tempDir) fs.rmSync(tempDir, { recursive: true, force: true });
    if (browser) await browser.close();
    await viteServer.close();
  }
}

run().catch((err) => {
  console.error(err?.stack || String(err));
  process.exit(1);
});
