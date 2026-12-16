// Label photo reading for the web build. Runs Tesseract in the browser with
// Hungarian + English language data served from this site, so nothing is
// uploaded. Loaded by index.html; Tesseract itself loads on first use.
// Files: tesseract.min.js, worker.min.js, core/*.wasm.js, lang/*.traineddata.gz
// (refresh with tools/ocr/update_web_ocr.sh).
(function () {
  const base = new URL('ocr/', document.baseURI).href;
  let workerPromise = null;
  let progressCb = null;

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
  // so it counts for the first 40% of the progress bar.
  function report(m) {
    if (!progressCb || !m || typeof m.progress !== 'number') return;
    const p = m.status === 'recognizing text' ? 0.4 + 0.6 * m.progress : 0.4 * m.progress;
    try { progressCb(Math.max(0, Math.min(1, p))); } catch (_) {}
  }

  function getWorker() {
    if (!workerPromise) {
      workerPromise = (async () => {
        if (!window.Tesseract) await loadScript(base + 'tesseract.min.js');
        return window.Tesseract.createWorker(['hun', 'eng'], 1, {
          workerPath: base + 'worker.min.js',
          corePath: base + 'core',
          langPath: base + 'lang',
          logger: report,
        });
      })().catch((e) => { workerPromise = null; throw e; });
    }
    return workerPromise;
  }

  // Large phone photos are slow to read and no more accurate, so scale the
  // longest side down to 2000 px first.
  async function shrink(url) {
    try {
      const img = await new Promise((resolve, reject) => {
        const i = new Image();
        i.onload = () => resolve(i);
        i.onerror = reject;
        i.src = url;
      });
      const max = 2000;
      const scale = Math.min(1, max / Math.max(img.naturalWidth, img.naturalHeight));
      if (scale >= 1) return url;
      const c = document.createElement('canvas');
      c.width = Math.round(img.naturalWidth * scale);
      c.height = Math.round(img.naturalHeight * scale);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      return c;
    } catch (_) {
      return url;
    }
  }

  // Returns JSON: [[["word", confidence 0-100], ...], ...], one array per line.
  window.labelLensOcr = async function (imageUrl, onProgress) {
    progressCb = onProgress || null;
    try {
      const worker = await getWorker();
      const image = await shrink(imageUrl);
      const r = await worker.recognize(image, {}, { blocks: true, text: false });
      const lines = [];
      for (const b of r.data.blocks || []) {
        for (const p of b.paragraphs || []) {
          for (const l of p.lines || []) {
            lines.push(l.words.map((w) => [w.text, Math.round(w.confidence)]));
          }
        }
      }
      return JSON.stringify(lines);
    } finally {
      progressCb = null;
    }
  };
})();
