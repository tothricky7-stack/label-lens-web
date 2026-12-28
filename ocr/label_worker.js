// Reads the text on a label photo with PP-OCRv6 (PaddleOCR, Apache 2.0) on
// ONNX Runtime, in a worker so the page stays smooth. Started by label_ocr.js.
// Models: models/ (made by tools/ocr/models/make_models.py).
//
// Steps: find the text lines, cut each one out straightened, read it, then put
// the lines in reading order on a levelled page.
import * as ort from './ort/ort.wasm.min.mjs';

let det, rec, chars, loading;
function load(base) {
  return (loading ??= loadAll(base).catch((e) => { loading = null; throw e; }));
}

async function loadAll(base) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = base + 'ort/';
  const bytes = async (f) => {
    const r = await fetch(base + 'models/' + f);
    if (!r.ok) throw new Error(f + ' ' + r.status);
    return r.arrayBuffer();
  };
  const [d, r, c] = await Promise.all([bytes('det.onnx'), bytes('rec.onnx'), bytes('chars.json')]);
  const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all', enableMemPattern: false };
  rec = await ort.InferenceSession.create(r, opt);
  det = await ort.InferenceSession.create(d, opt);
  chars = JSON.parse(new TextDecoder().decode(c));
}

// ---- Pictures: {d: RGBA bytes, w, h} -------------------------------------

/// A quarter turn clockwise.
function turned(p) {
  const { d, w, h } = p;
  const s = new Uint32Array(d.buffer, d.byteOffset, w * h), o = new Uint32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) o[x * h + (h - 1 - y)] = s[y * w + x];
  return { d: new Uint8ClampedArray(o.buffer), w: h, h: w };
}

/// The finder's view: longest side [side] px, both sides a multiple of 32.
/// Averages the pixels it skips, so small print doesn't break up.
function detInput(p, side) {
  const k = Math.min(1, side / Math.max(p.w, p.h));
  const W = Math.max(32, Math.round((p.w * k) / 32) * 32), H = Math.max(32, Math.round((p.h * k) / 32) * 32);
  const n = W * H, t = new Float32Array(3 * n), sx = p.w / W, sy = p.h / H;
  const steps = Math.max(1, Math.ceil(Math.max(sx, sy) - 0.2));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let r = 0, g = 0, b = 0;
      for (let j = 0; j < steps; j++) {
        const yy = Math.min(p.h - 1, ((y + (j + 0.5) / steps) * sy) | 0) * p.w;
        for (let i = 0; i < steps; i++) {
          const q = (yy + Math.min(p.w - 1, ((x + (i + 0.5) / steps) * sx) | 0)) * 4;
          r += p.d[q]; g += p.d[q + 1]; b += p.d[q + 2];
        }
      }
      const c = 1 / (127.5 * steps * steps), m = y * W + x;
      t[m] = b * c - 1; t[n + m] = g * c - 1; t[2 * n + m] = r * c - 1;
    }
  }
  return { t, W, H, sx, sy };
}

// ---- Finding lines ---------------------------------------------------------

/// Smallest rectangle around a set of points: {x, y, w, h, a} (centre, angle).
function minRect(pts) {
  pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = (it) => {
    const s = [];
    for (const q of it) {
      while (s.length > 1 && cross(s[s.length - 2], s[s.length - 1], q) <= 0) s.pop();
      s.push(q);
    }
    s.pop();
    return s;
  };
  const hull = half(pts).concat(half([...pts].reverse()));
  let best = null;
  for (let i = 0; i < hull.length; i++) {
    const p = hull[i], q = hull[(i + 1) % hull.length];
    const l = Math.hypot(q[0] - p[0], q[1] - p[1]);
    if (!l) continue;
    const c = (q[0] - p[0]) / l, s = (q[1] - p[1]) / l;
    let u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
    for (const z of hull) {
      const u = z[0] * c + z[1] * s, v = z[1] * c - z[0] * s;
      if (u < u0) u0 = u; if (u > u1) u1 = u; if (v < v0) v0 = v; if (v > v1) v1 = v;
    }
    const w = u1 - u0, h = v1 - v0;
    if (!best || w * h < best.w * best.h) {
      const u = (u0 + u1) / 2, v = (v0 + v1) / 2;
      best = { x: u * c - v * s, y: u * s + v * c, w, h, a: Math.atan2(s, c) };
    }
  }
  if (!best) return null;
  // Angle between -45 and 45 degrees.
  while (best.a > Math.PI / 4 + 1e-6) { best.a -= Math.PI / 2; [best.w, best.h] = [best.h, best.w]; }
  while (best.a < -Math.PI / 4 - 1e-6) { best.a += Math.PI / 2; [best.w, best.h] = [best.h, best.w]; }
  return best;
}

async function findLines(p, side) {
  const { t, W, H, sx, sy } = detInput(p, side);
  const x = new ort.Tensor('float32', t, [1, 3, H, W]);
  const out = await det.run({ [det.inputNames[0]]: x });
  const m = out[det.outputNames[0]], pr = m.data;
  const seen = new Uint8Array(W * H), stack = new Int32Array(W * H), boxes = [];
  for (let s = 0; s < W * H; s++) {
    if (seen[s] || pr[s] <= 0.3) continue;
    let top = 0, sum = 0, cnt = 0;
    stack[top++] = s; seen[s] = 1;
    const rows = new Map();
    while (top) {
      const q = stack[--top], qx = q % W, qy = (q / W) | 0;
      sum += pr[q]; cnt++;
      const r = rows.get(qy);
      if (!r) rows.set(qy, [qx, qx]); else { if (qx < r[0]) r[0] = qx; if (qx > r[1]) r[1] = qx; }
      for (let dy = -1; dy <= 1; dy++) {
        const ny = qy + dy;
        if (ny < 0 || ny >= H) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = qx + dx, z = ny * W + nx;
          if (nx >= 0 && nx < W && !seen[z] && pr[z] > 0.3) { seen[z] = 1; stack[top++] = z; }
        }
      }
    }
    if (cnt < 8 || sum / cnt < 0.5) continue;
    const pts = [];
    for (const [y, [a, b]] of rows) pts.push([a, y], [b + 1, y], [a, y + 1], [b + 1, y + 1]);
    const r = minRect(pts);
    if (!r || Math.min(r.w, r.h) < 3) continue;
    const grow = (r.w * r.h * 1.6) / (2 * (r.w + r.h)) * 2;
    boxes.push({ x: r.x * sx, y: r.y * sy, w: (r.w + grow) * sx, h: (r.h + grow) * sy, a: r.a });
  }
  m.dispose?.(); x.dispose?.();
  return boxes;
}

// ---- Reading a line --------------------------------------------------------

/// Reads one box. Gives words with their place along the line (0 to 1).
async function readLine(p, b, flip) {
  const H = 48;
  const rw = Math.max(8, Math.min(3200, Math.ceil((b.w / b.h) * H)));
  const W = Math.max(MIN_W, Math.ceil(rw / 8) * 8), n = W * H;
  const t = new Float32Array(3 * n);
  const c = Math.cos(b.a) * (flip ? -1 : 1), s = Math.sin(b.a) * (flip ? -1 : 1);
  const ux = b.w / rw, vy = b.h / H, k = Math.max(1, Math.min(4, Math.round(Math.max(ux, vy))));
  const { d, w, h } = p;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < rw; x++) {
      let r = 0, g = 0, bl = 0;
      for (let j = 0; j < k; j++) {
        const v = (y + (j + 0.5) / k) * vy - b.h / 2;
        for (let i = 0; i < k; i++) {
          const u = (x + (i + 0.5) / k) * ux - b.w / 2;
          let px = b.x + u * c - v * s - 0.5, py = b.y + u * s + v * c - 0.5;
          px = px < 0 ? 0 : px > w - 1.001 ? w - 1.001 : px;
          py = py < 0 ? 0 : py > h - 1.001 ? h - 1.001 : py;
          const x0 = px | 0, y0 = py | 0, fx = px - x0, fy = py - y0;
          const q = (y0 * w + x0) * 4, q2 = q + w * 4;
          const a = (1 - fx) * (1 - fy), e = fx * (1 - fy), f = (1 - fx) * fy, z = fx * fy;
          r += d[q] * a + d[q + 4] * e + d[q2] * f + d[q2 + 4] * z;
          g += d[q + 1] * a + d[q + 5] * e + d[q2 + 1] * f + d[q2 + 5] * z;
          bl += d[q + 2] * a + d[q + 6] * e + d[q2 + 2] * f + d[q2 + 6] * z;
        }
      }
      const m = y * W + x, q = 1 / (127.5 * k * k);
      t[m] = bl * q - 1; t[n + m] = g * q - 1; t[2 * n + m] = r * q - 1;
    }
  }
  const x = new ort.Tensor('float32', t, [1, 3, H, W]);
  const out = await rec.run({ [rec.inputNames[0]]: x });
  const o = out[rec.outputNames[0]], [, T, C] = o.dims, pr = o.data;
  const got = [];
  let last = 0;
  for (let i = 0; i < T; i++) {
    let bi = 0, bv = -1;
    for (let j = 0, q = i * C; j < C; j++, q++) if (pr[q] > bv) { bv = pr[q]; bi = j; }
    if (bi !== 0 && bi !== last) got.push([chars[bi], bv, ((i + 0.5) / T) * (W / rw)]);
    last = bi;
  }
  o.dispose?.(); x.dispose?.();
  // Words: split at spaces, and at gaps wide enough to be the next column.
  const words = [], wide = (1.3 * b.h) / b.w, pad = (0.25 * b.h) / b.w;
  let cur = null, prev = null;
  for (const [ch, v, at] of got) {
    if (ch === ' ' || ch === '　') { cur = null; continue; }
    if (cur && at - prev > wide) cur = null;
    if (!cur) words.push(cur = { t: '', c: 0, n: 0, a: Math.max(0, at - pad), b: 0 });
    cur.t += ch; cur.c += v; cur.n++; cur.b = Math.min(1, at + pad);
    prev = at;
  }
  const conf = got.length ? got.reduce((q, z) => q + z[1], 0) / got.length : 0;
  return { words, conf, n: got.length };
}
let MIN_W = 320;

// ---- Page ------------------------------------------------------------------

const weight = (b) => Math.max(b.w, b.h);
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);

async function sample(p, boxes, flip) {
  const s = [...boxes].filter((b) => b.w > 2 * b.h).sort((a, b) => b.w - a.w).slice(2, 8);
  const r = [];
  for (const b of s) r.push((await readLine(p, { ...b, w: Math.min(b.w, b.h * 12) }, flip)).conf);
  return mean(r);
}

async function read(p, side, say) {
  let boxes = await findLines(p, side);
  say(0.2);
  // A photo taken sideways: most lines run up or down.
  const all = boxes.reduce((s, b) => s + weight(b), 0);
  const tall = boxes.reduce((s, b) => s + (b.h > 1.5 * b.w ? weight(b) : 0), 0);
  if (boxes.length > 2 && tall > all * 0.5) {
    p = turned(p);
    boxes = await findLines(p, side);
  }
  let flip = false;
  if (boxes.length) {
    const up = await sample(p, boxes, false);
    if (up < 0.8) flip = (await sample(p, boxes, true)) > up + 0.05;
  }
  if (flip) p = turned(turned(p)), boxes = await findLines(p, side);
  say(0.3);

  // The page's tilt: how most long lines lie.
  const long = boxes.filter((b) => b.w > 3 * b.h).sort((a, b) => a.a - b.a);
  let tilt = 0, half = long.reduce((s, b) => s + b.w, 0) / 2;
  for (const b of long) { half -= b.w; tilt = b.a; if (half <= 0) break; }
  const c = Math.cos(tilt), s = Math.sin(tilt);

  const lines = [];
  let i = 0;
  for (const b of boxes) {
    say(0.3 + (0.7 * i++) / boxes.length);
    if (b.h > 1.5 * b.w && b.h > 60) continue; // text running the other way
    const r = await readLine(p, b, false);
    if (!r.words.length || r.conf < 0.3) continue;
    const x = b.x * c + b.y * s, y = b.y * c - b.x * s;
    // Height of the text itself, without the margin the finder adds.
    const L = x - b.w / 2, h = b.h * 0.7;
    lines.push({
      w: r.words.map((w) => [w.t, Math.round((100 * w.c) / w.n), Math.round(L + w.a * b.w), Math.round(L + w.b * b.w)]),
      b: [Math.round(L), Math.round(y - h / 2), Math.round(L + b.w), Math.round(y + h / 2)],
      y, h, c: r.conf,
    });
  }
  return ordered(lines).map(({ w, b }) => ({ w, b }));
}

/// Reading order: lines that sit under each other form a block (a column of
/// text); blocks go top to bottom, then left to right.
function ordered(lines) {
  // Pieces of one printed line back together.
  lines.sort((a, b) => a.b[0] - b.b[0]);
  const rows = [];
  for (const l of lines) {
    const r = rows.find((q) => Math.abs(q.y - l.y) < 0.4 * Math.min(q.h, l.h) && l.b[0] - q.b[2] < 0.9 * Math.min(q.h, l.h) &&
      l.b[0] - q.b[2] > -1.5 * q.h && Math.max(q.h, l.h) < 1.6 * Math.min(q.h, l.h));
    if (r) {
      r.w.push(...l.w);
      r.y = (r.y * (r.b[2] - r.b[0]) + l.y * (l.b[2] - l.b[0])) / (r.b[2] - r.b[0] + l.b[2] - l.b[0]);
      r.b = [r.b[0], Math.min(r.b[1], l.b[1]), Math.max(r.b[2], l.b[2]), Math.max(r.b[3], l.b[3])];
    } else rows.push(l);
  }
  rows.sort((a, b) => a.y - b.y);
  const blocks = [];
  for (const l of rows) {
    let best = null, gap = 1e9;
    for (const k of blocks) {
      const q = k[k.length - 1];
      const over = Math.min(q.b[2], l.b[2]) - Math.max(q.b[0], l.b[0]);
      const g = l.y - q.y;
      if (over > 0.5 * Math.min(q.b[2] - q.b[0], l.b[2] - l.b[0]) && g > 0 && g < 2.4 * Math.max(q.h, l.h) &&
          Math.max(q.h, l.h) < 1.7 * Math.min(q.h, l.h) && g < gap) { best = k; gap = g; }
    }
    if (best) best.push(l); else blocks.push([l]);
  }
  blocks.sort((a, b) => a[0].y - b[0].y || a[0].b[0] - b[0].b[0]);
  return blocks.flat();
}

onmessage = async (e) => {
  const { id, base, pixels, width, height, side, minW } = e.data;
  try {
    if (minW) MIN_W = minW;
    const t0 = performance.now();
    await load(base);
    postMessage({ id, p: 0.15, loaded: true });
    if (!pixels) return postMessage({ id, lines: [] });
    const t1 = performance.now();
    const lines = await read({ d: new Uint8ClampedArray(pixels), w: width, h: height }, side || 1600, (p) => postMessage({ id, p: 0.15 + 0.85 * p }));
    postMessage({ id, lines, ms: [t1 - t0, performance.now() - t1] });
  } catch (x) {
    postMessage({ id, error: String((x && x.message) || x) });
  }
};
