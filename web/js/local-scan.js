// Reads a card's number and edition in the browser when it's sure, which saves asking the server (scan-worker.js).

/** @typedef {{ number: string, sure: number, gap: number, edition: "first" | "unlimited" | null, edition_score: number }} LocalRead */

/** @type {Worker | null} */
let worker = null;
let ready = false;
let lastId = 0;
/** @type {Map<number, (read: LocalRead | null) => void>} */
const waiting = new Map();

function start() {
  const version = document.querySelector('meta[name="iris-models"]')?.getAttribute("content");
  worker = new Worker(new URL("./scan-worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => {
    if (data.ready) ready = true;
    waiting.get(data.id)?.(data.read);
    waiting.delete(data.id);
  };
  worker.onerror = (err) => {
    console.warn("quick scan unavailable, using the server:", err.message);
    ready = false;
    worker?.terminate();
    for (const done of waiting.values()) done(null);
    waiting.clear();
  };
  worker.postMessage({ models: new URL(version ? `/models/${encodeURIComponent(version)}/` : "/models/", location.href).href });
}

/** Loads the quick scan while the page is idle, so the first photo doesn't wait for it. */
export function warmLocalModels() {
  if (worker || typeof Worker !== "function" || typeof OffscreenCanvas !== "function") return;
  if (typeof window.requestIdleCallback === "function") {
    window.requestIdleCallback(() => { if (!worker) start(); }, { timeout: 2500 });
  } else {
    setTimeout(() => { if (!worker) start(); }, 300);
  }
}

/**
 * The card's number and edition, or null when the browser isn't sure, or isn't ready yet: then the server reads it.
 * @param {Blob} photo
 * @param {Iterable<string>} [setCodes] sets in the binder, to correct a letter lost to glare
 * @returns {Promise<LocalRead | null>}
 */
export function tryLocalRead(photo, setCodes = []) {
  if (!ready) {
    warmLocalModels();
    return Promise.resolve(null);
  }
  const id = ++lastId;
  return new Promise((done) => {
    waiting.set(id, done);
    worker.postMessage({ id, photo, setCodes: [...setCodes] });
  });
}
