// Label photo reading for the web build. Runs Tesseract in the browser with
// Hungarian + English language data served from this site, so nothing is
// uploaded. Loaded by index.html; Tesseract itself loads on first use.
// Files: tesseract.min.js, worker.min.js, core/*.wasm.js, lang/*.traineddata.gz
// (refresh with tools/ocr/update_web_ocr.sh).
//
// Tesseract reads best when letters are about 30 px tall, on an evenly lit,
// dark-on-light page, the right way up. Phone photos of packs are rarely any
// of these (small print on a curved bottle, glare, white text on a green
// band), so the photo is read, judged, and read again in a better form until
// an ingredients list comes out clearly or the attempts run out.
(function () {
  const base = new URL('ocr/', document.baseURI).href;
  let workerPromise = null;
  let progressCb = null;
  let passNo = 0;
  let passTotal = 1;

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src;
      s.onload = resolve;
      s.onerror = () => reject(new Error('Could not load ' + src));
      document.head.appendChild(s);
    });
  }

  // Loading the engine and language data is most of the first run's wait,
  // so it counts for the first 30% of the progress bar. Each reading pass
  // then fills an equal share of the rest.
  let loaded = false;
  function report(m) {
    if (!progressCb || !m || typeof m.progress !== 'number') return;
    let p;
    if (m.status === 'recognizing text') {
      loaded = true;
      p = 0.3 + 0.7 * ((passNo + m.progress) / passTotal);
    } else if (!loaded) {
      p = 0.3 * m.progress;
    } else {
      return;
    }
    try { progressCb(Math.max(0, Math.min(1, p))); } catch (_) {}
  }

  // The app's own language first, then English. German users get the German
  // model, everyone else the Hungarian one. A changed language starts a new worker.
  let workerLang = null;
  function getWorker(lang) {
    const own = lang === 'de' ? 'deu' : 'hun';
    if (workerPromise && workerLang !== own) {
      workerPromise.then((w) => w.terminate()).catch(() => {});
      workerPromise = null;
    }
    if (!workerPromise) {
      workerLang = own;
      workerPromise = (async () => {
        if (!window.Tesseract) await loadScript(base + 'tesseract.min.js');
        return window.Tesseract.createWorker([own, 'eng'], 1, {
          workerPath: base + 'worker.min.js',
          corePath: base + 'core',
          langPath: base + 'lang',
          logger: report,
        });
      })().catch((e) => { workerPromise = null; throw e; });
    }
    return workerPromise;
  }

  // ---- Pictures ------------------------------------------------------

  async function loadImage(url) {
    const img = await new Promise((resolve, reject) => {
      const i = new Image();
      i.onload = () => resolve(i);
      i.onerror = reject;
      i.src = url;
    });
    return img;
  }

  const MAX_SIDE = 4000; // canvas memory limit on phones

  // The photo on a canvas whose longest side is [side] px (never above MAX_SIDE).
  function scaled(img, side, turn) {
    const nw = img.naturalWidth || img.width, nh = img.naturalHeight || img.height;
    side = Math.min(side, MAX_SIDE);
    const k = side / Math.max(nw, nh);
    const w = Math.max(1, Math.round(nw * k)), h = Math.max(1, Math.round(nh * k));
    const c = document.createElement('canvas');
    const q = (turn || 0) % 2 === 1;
    c.width = q ? h : w;
    c.height = q ? w : h;
    const g = c.getContext('2d');
    g.imageSmoothingQuality = 'high';
    g.translate(c.width / 2, c.height / 2);
    g.rotate(((turn || 0) * Math.PI) / 2);
    g.drawImage(img, -w / 2, -h / 2, w, h);
    return c;
  }

  // A margin around the canvas: Tesseract misses text that touches the edge,
  // as in a tightly cropped strip of label.
  function withMargin(src, fill) {
    const pad = Math.round(Math.max(src.width, src.height) * 0.04);
    const c = document.createElement('canvas');
    c.width = src.width + 2 * pad;
    c.height = src.height + 2 * pad;
    const g = c.getContext('2d');
    g.fillStyle = fill;
    g.fillRect(0, 0, c.width, c.height);
    g.drawImage(src, pad, pad);
    return c;
  }

  // Average colour of the four corners of the picture (each a 4% square).
  function cornerColour(img) {
    const nw = img.naturalWidth || img.width, nh = img.naturalHeight || img.height;
    const t = document.createElement('canvas');
    t.width = 25; t.height = 25;
    const g = t.getContext('2d');
    g.drawImage(img, 0, 0, nw, nh, 0, 0, 25, 25);
    const d = g.getImageData(0, 0, 25, 25).data;
    let r = 0, gr = 0, b = 0;
    for (const [x, y] of [[0, 0], [24, 0], [0, 24], [24, 24]]) {
      const i = (y * 25 + x) * 4;
      r += d[i]; gr += d[i + 1]; b += d[i + 2];
    }
    return 'rgb(' + Math.round(r / 4) + ',' + Math.round(gr / 4) + ',' + Math.round(b / 4) + ')';
  }

  // A copy of the canvas rescaled by [k].
  function rescale(src, k) {
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(src.width * k));
    c.height = Math.max(1, Math.round(src.height * k));
    const g = c.getContext('2d');
    g.imageSmoothingQuality = 'high';
    g.drawImage(src, 0, 0, c.width, c.height);
    return c;
  }

  // Grey, evenly lit, full contrast. The light on a glossy or curved pack
  // fades across the label, so each pixel is divided by the brightness of its
  // surroundings (a heavily blurred copy), then the range is stretched.
  // [invert] turns light text on a dark band into dark text on light.
  function flatten(src, invert) {
    const w = src.width, h = src.height;
    const g = src.getContext('2d');
    const d = g.getImageData(0, 0, w, h).data;
    const n = w * h;
    const gray = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) gray[i] = 0.299 * d[j] + 0.587 * d[j + 1] + 0.114 * d[j + 2];

    // Background estimate on a small grid: block means, blurred, then
    // sampled back with bilinear interpolation.
    const f = Math.max(4, Math.round(Math.max(w, h) / 120));
    const bw = Math.ceil(w / f), bh = Math.ceil(h / f);
    let bg = new Float32Array(bw * bh);
    const cnt = new Float32Array(bw * bh);
    for (let y = 0; y < h; y++) {
      const by = Math.floor(y / f) * bw;
      for (let x = 0; x < w; x++) {
        const k = by + Math.floor(x / f);
        bg[k] += gray[y * w + x];
        cnt[k]++;
      }
    }
    for (let k = 0; k < bg.length; k++) bg[k] /= cnt[k] || 1;
    // Text is darker than its surroundings, so use a high percentile-ish
    // estimate: grey-level closing (max filter) then blur.
    const maxf = (a, r) => {
      const o = new Float32Array(a.length);
      for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
          let m = 0;
          for (let yy = Math.max(0, y - r); yy <= Math.min(bh - 1, y + r); yy++) {
            for (let xx = Math.max(0, x - r); xx <= Math.min(bw - 1, x + r); xx++) m = Math.max(m, a[yy * bw + xx]);
          }
          o[y * bw + x] = m;
        }
      }
      return o;
    };
    const blur = (a, r) => {
      const o = new Float32Array(a.length);
      for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
          let s = 0, c = 0;
          for (let yy = Math.max(0, y - r); yy <= Math.min(bh - 1, y + r); yy++) {
            for (let xx = Math.max(0, x - r); xx <= Math.min(bw - 1, x + r); xx++) { s += a[yy * bw + xx]; c++; }
          }
          o[y * bw + x] = s / c;
        }
      }
      return o;
    };
    if (invert) for (let i = 0; i < n; i++) gray[i] = 255 - gray[i];
    // (Recompute block means after inversion.)
    if (invert) {
      bg = new Float32Array(bw * bh);
      for (let y = 0; y < h; y++) {
        const by = Math.floor(y / f) * bw;
        for (let x = 0; x < w; x++) bg[by + Math.floor(x / f)] += gray[y * w + x];
      }
      for (let k = 0; k < bg.length; k++) bg[k] /= cnt[k] || 1;
    }
    bg = blur(maxf(bg, 2), 1);

    const out = new Float32Array(n);
    let lo = 255, hi = 0;
    const hist = new Uint32Array(256);
    for (let y = 0; y < h; y++) {
      const fy = Math.min(bh - 1, Math.max(0, y / f - 0.5));
      const y0 = Math.floor(fy), y1 = Math.min(bh - 1, y0 + 1), ty = fy - y0;
      for (let x = 0; x < w; x++) {
        const fx = Math.min(bw - 1, Math.max(0, x / f - 0.5));
        const x0 = Math.floor(fx), x1 = Math.min(bw - 1, x0 + 1), tx = fx - x0;
        const b = (bg[y0 * bw + x0] * (1 - tx) + bg[y0 * bw + x1] * tx) * (1 - ty) +
                  (bg[y1 * bw + x0] * (1 - tx) + bg[y1 * bw + x1] * tx) * ty;
        const v = Math.min(255, (gray[y * w + x] / Math.max(b, 20)) * 255);
        out[y * w + x] = v;
        hist[v | 0]++;
      }
    }
    // Stretch the 0.5% - 90% range to 0 - 255: text is a small share of the
    // pixels, so the dark end matters and the bright end is all background.
    let acc = 0;
    for (lo = 0; lo < 255 && acc < n * 0.005; lo++) acc += hist[lo];
    acc = 0;
    for (hi = 255; hi > 0 && acc < n * 0.1; hi--) acc += hist[hi];
    const span = Math.max(40, hi - lo);
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const cg = c.getContext('2d');
    const img = cg.createImageData(w, h);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      const v = Math.max(0, Math.min(255, ((out[i] - lo) / span) * 255));
      img.data[j] = img.data[j + 1] = img.data[j + 2] = v;
      img.data[j + 3] = 255;
    }
    cg.putImageData(img, 0, 0);
    return c;
  }

  // ---- Reading and judging ------------------------------------------

  async function readLines(worker, image, psm) {
    await worker.setParameters({ tessedit_pageseg_mode: psm, user_defined_dpi: '300' });
    const r = await worker.recognize(image, {}, { blocks: true, text: false });
    const lines = [];
    for (const b of r.data.blocks || []) {
      for (const p of b.paragraphs || []) {
        for (const l of p.lines || []) {
          const bb = l.bbox || {};
          lines.push({
            w: l.words.map((w) => [w.text, Math.round(w.confidence)]),
            b: [bb.x0 || 0, bb.y0 || 0, bb.x1 || 0, bb.y1 || 0],
          });
        }
      }
    }
    return lines;
  }

  // "Ingredients" in the languages printed on Central European packs,
  // including the usual misreads of Ö and the accents.
  const HEADING = new RegExp(
    '(?:^|[^\\p{L}])(?:[öőüûoó0]\\s?s{1,2}z[eé]t[eé]v|[öőüûoó0]sszet[eé]tel|ingr[eé]di[eé]n|zutaten|zlo[žz][eé]nie|slo[žz]en[ií]|sk[łl]ad|sastojci|sastav|sestavine|ingredient[ie]|ingredi[eë]nten)',
    'iu');

  // How well a reading went: letters in confidently read words, a big bonus
  // for an ingredients heading, and how clean the text after it is.
  function judge(lines) {
    let good = 0, all = 0, head = -1;
    const text = lines.map((l) => l.w.map((w) => w[0]).join(' '));
    lines.forEach((l, i) => {
      for (const [t, c] of l.w) {
        const letters = (t.match(/\p{L}/gu) || []).length;
        if (letters < 3) continue;
        all += letters;
        if (c >= 65) good += letters;
      }
      if (head < 0 && HEADING.test(text[i])) head = i;
    });
    let after = 0, afterConf = 0, afterN = 0;
    if (head >= 0) {
      for (let i = head; i < Math.min(lines.length, head + 8); i++) {
        for (const [t, c] of lines[i].w) {
          const letters = (t.match(/\p{L}/gu) || []).length;
          if (letters < 3) continue;
          afterN++;
          afterConf += c;
          if (c >= 65) after += letters;
        }
      }
    }
    const meanAfter = afterN ? afterConf / afterN : 0;
    const q = good + (head >= 0 ? 300 + after : 0);
    // Good enough to stop: a heading and a clearly read run of words after it.
    const done = head >= 0 && after >= 30 && meanAfter >= 78;
    return { q, good, all, head, meanAfter, done };
  }

  // Median height of text lines that read well: how big the letters are.
  function lineHeight(lines) {
    const hs = [];
    for (const l of lines) {
      const ok = l.w.filter((w) => w[1] >= 60 && (w[0].match(/\p{L}/gu) || []).length >= 3);
      if (ok.length >= 2) hs.push(l.b[3] - l.b[1]);
    }
    if (hs.length < 3) return 0;
    hs.sort((a, b) => a - b);
    return hs[Math.floor(hs.length / 2)];
  }

  function wordCount(lines) {
    return lines.reduce((n, l) => n + l.w.length, 0);
  }

  // Returns JSON, one entry per line: {"w": [["word", confidence 0-100], ...],
  // "b": [left, top, right, bottom]}. The box lets the app put a nutrition
  // table's label and value columns back into rows.
  window.labelLensOcrTesseract = async function (imageUrl, onProgress, lang) {
    progressCb = onProgress || null;
    passNo = 0;
    const debug = !!window.labelLensOcrDebug;
    try {
      const worker = await getWorker(lang);
      const img = await loadImage(imageUrl);
      const longSide = Math.max(img.naturalWidth || img.width, img.naturalHeight || img.height);

      let best = null;
      const tried = [];
      // One reading pass: [side] px long edge, optionally flattened,
      // inverted or turned by [turn] quarter turns.
      const pass = async (name, side, o) => {
        o = o || {};
        passTotal = Math.max(passNo + 2, 4);
        let c = scaled(img, side, o.turn);
        c = o.flat ? withMargin(flatten(c, o.invert), 'rgb(255,255,255)') : withMargin(c, cornerColour(img));
        const lines = await readLines(worker, c, o.psm || '3');
        const j = judge(lines);
        tried.push({ name, q: j.q, head: j.head, mean: Math.round(j.meanAfter), words: wordCount(lines), lh: lineHeight(lines) });
        passNo++;
        if (!best || j.q > best.j.q) best = { lines, j, name, side, o };
        return { lines, j };
      };

      // 1. The photo as it is, at a size Tesseract reads quickly.
      const first = Math.min(longSide < 1400 ? 2000 : 2000, MAX_SIDE);
      const a = await pass('plain', first);
      if (!a.j.done) {
        // 2. Letters too small or too large? Tesseract wants about 34 px
        // between the top of one line and the next. With nothing readable to
        // measure, try much smaller (big print on a cropped strip).
        const lh = lineHeight(a.lines);
        let k = lh ? 34 / lh : wordCount(a.lines) < 8 ? 0.4 : 0;
        if (k && (k > 1.3 || k < 0.7)) {
          k = Math.max(0.3, Math.min(2.5, k));
          await pass('resized', Math.min(first * k, MAX_SIDE));
        }
      }
      if (!best.j.done) {
        // 3. Even light and full contrast: helps glossy, curved and
        // shaded packs, and printing on a coloured band.
        const side = Math.min(best.side, 2400);
        await pass('flat', side, { flat: true });
      }
      if (!best.j.done) {
        // 4. White text on a dark or coloured band.
        await pass('inverted', Math.min(best.side, 2400), { flat: true, invert: true });
      }
      if (!best.j.done && best.j.good < 120) {
        // 5. Nothing readable: maybe the photo is sideways or upside down.
        for (const turn of [1, 3, 2]) {
          await pass('turn' + turn, Math.min(best.side, 2000), { turn, flat: best.o.flat, invert: best.o.invert });
          if (best.j.done || best.j.good >= 120) break;
        }
      }
      if (!best.j.done && best.j.good < 120) {
        // 6. A cropped or blurred strip of label, or print on coloured
        // bands, where the page layout step finds no text at all: read it
        // as one block, evenly lit first, then as it is.
        await pass('block-flat', Math.min(best.side, 1600), { flat: true, psm: '6' });
        if (!best.j.done && best.j.good < 120) await pass('block', Math.min(best.side, 1600), { psm: '6' });
      }
      if (debug) console.log('labelLensOcr', JSON.stringify(tried), 'best', best.name);
      return JSON.stringify(best.lines);
    } finally {
      progressCb = null;
    }
  };

  // The user skipped the reading, or it took too long: stop the engine. The
  // next reading starts a new one (the language data is already in the cache).
  window.labelLensOcrTesseractCancel = function () {
    progressCb = null;
    const p = workerPromise;
    workerPromise = null;
    if (p) p.then((w) => w.terminate()).catch(() => {});
  };

  // For tuning: the picture as a pass sees it (only with labelLensOcrDebug set).
  window.labelLensOcrPrep = async function (imageUrl, side, flat, invert) {
    if (!window.labelLensOcrDebug) return '';
    const img = await loadImage(imageUrl);
    let c = scaled(img, side, 0);
    c = flat ? withMargin(flatten(c, invert), 'rgb(255,255,255)') : withMargin(c, cornerColour(img));
    return c.toDataURL('image/png');
  };
})();
