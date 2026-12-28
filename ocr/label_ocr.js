// Label photo reading for the web build. Everything runs in the browser with
// files served from this site: the photo is never uploaded. Loaded by
// index.html; the reader itself (about 15 MB, then kept by the browser) loads
// on first use.
//
// label_worker.js does the reading. Browsers it can't run on (iPhones older
// than iOS 16.4), or a failed download, get the older Tesseract reader.
(function () {
  const base = new URL('ocr/', document.baseURI).href;
  const MAX_SIDE = 3200; // canvas memory limit on phones
  let worker = null, failures = 0, nextId = 0;
  const waiting = new Map();
  // The engine holds a few hundred MB once it has read a photo. Let go of it
  // when the user has moved on; starting it again takes about a second.
  const IDLE_MS = 60000;
  let idle = 0;

  function start() {
    clearTimeout(idle);
    if (worker) return worker;
    worker = new Worker(base + 'label_worker.js', { type: 'module' });
    worker.onmessage = (e) => {
      const m = e.data, q = waiting.get(m.id);
      if (!q) return;
      if (m.p !== undefined) return q.progress(m.p);
      waiting.delete(m.id);
      if (!waiting.size) idle = setTimeout(() => stop(new Error('idle')), IDLE_MS);
      if (m.error) q.reject(new Error(m.error)); else q.resolve(m);
    };
    worker.onerror = (e) => stop(new Error(e.message || 'worker failed'));
    return worker;
  }

  function stop(error) {
    clearTimeout(idle);
    if (worker) worker.terminate();
    worker = null;
    for (const q of waiting.values()) q.reject(error);
    waiting.clear();
  }

  async function pixels(url) {
    const img = await new Promise((resolve, reject) => {
      const i = new Image();
      i.onload = () => resolve(i);
      i.onerror = () => reject(new Error('photo not readable'));
      i.src = url;
    });
    const k = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(img.naturalWidth * k));
    c.height = Math.max(1, Math.round(img.naturalHeight * k));
    const g = c.getContext('2d', { willReadFrequently: true });
    g.fillStyle = '#fff';
    g.fillRect(0, 0, c.width, c.height);
    g.imageSmoothingQuality = 'high';
    g.drawImage(img, 0, 0, c.width, c.height);
    const d = g.getImageData(0, 0, c.width, c.height);
    c.width = c.height = 0; // Safari keeps canvas memory otherwise
    return d;
  }

  async function read(d, onProgress, opt) {
    const w = start(), id = ++nextId;
    return new Promise((resolve, reject) => {
      waiting.set(id, { resolve, reject, progress: (p) => { try { onProgress && onProgress(p); } catch (_) {} } });
      w.postMessage({ id, base, pixels: d.data.buffer, width: d.width, height: d.height, ...opt }, [d.data.buffer]);
    });
  }

  let tess = null;
  function tesseract() {
    return (tess ??= new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = base + 'label_ocr_tesseract.js';
      s.onload = resolve;
      s.onerror = () => { tess = null; reject(new Error('Could not load the reader')); };
      document.head.appendChild(s);
    }));
  }

  // Returns JSON, one entry per line: {"w": [["word", confidence 0-100, left,
  // right], ...], "b": [left, top, right, bottom]}, on a levelled page. The
  // places let the app put a nutrition table back into rows and columns.
  window.labelLensOcr = async function (imageUrl, onProgress, lang) {
    // A dropped download gets a second chance with the next photo.
    if (failures < 2) {
      const d = await pixels(imageUrl);
      try {
        const r = await read(d, onProgress, window.labelLensOcrOptions);
        if (window.labelLensOcrDebug) console.log('labelLensOcr', JSON.stringify(r.ms));
        return JSON.stringify(r.lines);
      } catch (e) {
        if (e && e.cancelled) throw e;
        console.warn('label reader:', e && e.message);
        failures++;
        stop(e);
      }
    }
    await tesseract();
    return window.labelLensOcrTesseract(imageUrl, onProgress, lang);
  };

  // Starts loading the reader while the user is still taking the photo.
  window.labelLensOcrPrepare = function () {
    if (failures > 1) return;
    try { start().postMessage({ id: 0, base }); } catch (_) { /* read() reports it */ }
  };

  // The user skipped the reading, or it took too long: stop the engine.
  window.labelLensOcrCancel = function () {
    const e = new Error('cancelled');
    e.cancelled = true;
    stop(e);
    if (window.labelLensOcrTesseractCancel) window.labelLensOcrTesseractCancel();
  };
})();
