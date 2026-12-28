export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) node.append(c);
  return node;
}

export function icon(markup) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = markup;
  return svg;
}

export const plusIcon = () => icon('<path d="M12 5v14M5 12h14"/>');
export const closeIcon = () => icon('<path d="M6 6l12 12M18 6L6 18"/>');
export const haveIcon = () => icon('<circle cx="12" cy="12" r="9"/><path d="M8.5 12.5l2.5 2.5 4.5-5"/>');
export const filterIcon = () => icon('<path d="M4 6h16M7 12h10M10 18h4"/>');
export const searchIcon = () => icon('<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>');

export const tagIcon = () => icon('<path d="M4 5a1 1 0 0 1 1-1h7l8 8-8 8-8-8z"/><path d="M8.5 8.5v.01"/>');
export const linkIcon = () => icon('<path d="M14 4h6v6M20 4l-9 9M18 14v4a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4"/>');

export const cameraIcon = () => icon(
  '<path d="M4 8a2 2 0 0 1 2-2h2.5l1.5-2h4l1.5 2H18a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2z"/>'
  + '<circle cx="12" cy="12.5" r="3.5"/>',
);

export const trashIcon = () => icon(
  '<path d="M4 7h16M10 11v6M14 11v6M5 7l1 12a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2l1-12M9 7V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v3"/>',
);

export const photoSrc = (filename, size) => `/photos/${encodeURIComponent(filename)}?size=${size}`;

export const OVERLAYS = ".lightbox, .confirm-backdrop";

function openLightbox(src, alt, quick = null) {
  const ready = loadedUrls.has(src);
  const img = el("img", { decoding: "sync", src: ready ? src : (quick || src), alt: alt || "" });
  document.querySelector(".lightbox")?.remove();
  const overlay = el("div", {
    class: "lightbox", role: "dialog", "aria-modal": "true", "aria-label": alt || "Card image",
    onclick: () => overlay.remove(),
  },
  el("button", { type: "button", class: "icon lightbox-close", "aria-label": "Close" }, closeIcon()),
  img);
  if (quick && !ready) {
    const full = new Image();
    full.src = src;
    full.decode().then(() => {
      rememberLoaded(src, full);
      if (img.isConnected) img.src = src;
    }, () => {});
  }
  document.body.append(overlay);
  overlay.querySelector(".lightbox-close")?.focus();
}

export function confirmModal(title, message, confirmLabel, onConfirm, cancelLabel = "Cancel") {
  document.querySelector(".confirm-backdrop")?.remove();
  const close = () => overlay.remove();
  const confirmBtn = el("button", {
    type: "button", class: "btn primary center",
    onclick: () => { close(); onConfirm(); },
  }, confirmLabel);
  const overlay = el("div", {
    class: "confirm-backdrop", role: "dialog", "aria-modal": "true", "aria-label": title,
    onclick: (e) => { if (e.target === overlay) close(); },
  },
  el("div", { class: "confirm-box" },
    el("h3", {}, title),
    message ? el("p", {}, message) : null,
    el("div", { class: "confirm-actions" },
      el("button", { type: "button", class: "btn center", onclick: close }, cancelLabel),
      confirmBtn)));
  document.body.append(overlay);
  confirmBtn.focus();
}

export function switchRow({ label, hint = null, checked, onChange }) {
  return el("div", { class: "setting-row" },
    el("div", { class: "setting-copy" },
      el("strong", {}, label),
      hint ? el("p", {}, hint) : null),
    el("button", {
      type: "button",
      class: "switch",
      role: "switch",
      "aria-checked": String(checked),
      "aria-label": label,
      onclick: () => onChange(!checked),
    }));
}

const MAX_PHOTO_WIDTH = 1200;
const PHOTO_QUALITY = 0.84;

function canvasBlob(canvas, type) {
  return new Promise((resolve) => canvas.toBlob(resolve, type, PHOTO_QUALITY));
}

export async function compressPhoto(file) {
  if (typeof createImageBitmap !== "function") return file;
  try {
    const bmp = await createImageBitmap(file);
    const scale = bmp.width > MAX_PHOTO_WIDTH ? MAX_PHOTO_WIDTH / bmp.width : 1;
    const width = Math.max(1, Math.round(bmp.width * scale));
    const height = Math.max(1, Math.round(bmp.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      bmp.close();
      return file;
    }
    ctx.drawImage(bmp, 0, 0, width, height);
    bmp.close();

    const webp = await canvasBlob(canvas, "image/webp");
    if (webp && webp.type === "image/webp" && webp.size < file.size) return webp;

    const jpeg = await canvasBlob(canvas, "image/jpeg");
    if (jpeg && jpeg.size < file.size) return jpeg;
  } catch (err) {
    console.warn("photo compression skipped", err);
  }
  return file;
}

export function capturePhoto(onFile) {
  const input = el("input", {
    type: "file", accept: "image/*", capture: "environment", class: "visually-hidden",
    onchange: () => {
      const file = input.files?.[0];
      input.remove();
      if (file) onFile(file);
    },
  });
  document.body.append(input);
  input.click();
}

/**
 * Opens a live camera viewfinder to capture 3 slightly tilted frames (~220ms apart) for multi-frame foil pooling,
 * with a direct Photo Library fallback and automatic single-photo fallback when `getUserMedia` is unavailable.
 * @param {(files: Blob[]) => void} onFrames
 */
export async function captureBurst(onFrames) {
  if (!navigator.mediaDevices?.getUserMedia) {
    capturePhoto((file) => onFrames([file]));
    return;
  }
  /** @type {MediaStream | null} */
  let stream = null;
  let closed = false;
  const video = /** @type {HTMLVideoElement} */ (el("video", {
    autoplay: true, playsinline: true, muted: true, class: "burst-video",
  }));
  const statusEl = el("p", { class: "burst-status" }, "Center the card, tap Capture, and tilt slightly for shiny foils.");
  const snapBtn = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: "btn" }, "Capture (3× tilt)"));
  const libBtn = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: "btn alt" }, "Photo library"));
  const cancelBtn = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: "sell-cancel" }, "Cancel"));
  const overlay = el("div", { class: "burst-modal", role: "dialog", "aria-modal": "true", "aria-label": "Scan card camera" },
    el("div", { class: "burst-card" },
      el("div", { class: "burst-stage" }, video, el("div", { class: "burst-guide", "aria-hidden": "true" })),
      statusEl,
      el("div", { class: "burst-bar" }, snapBtn, libBtn, cancelBtn)));

  const cleanup = () => {
    if (closed) return;
    closed = true;
    window.removeEventListener("keydown", onKey);
    stream?.getTracks().forEach((t) => t.stop());
    overlay.remove();
  };
  const onKey = (e) => {
    if (e.key === "Escape") cleanup();
  };
  window.addEventListener("keydown", onKey);
  cancelBtn.onclick = cleanup;
  libBtn.onclick = () => {
    cleanup();
    capturePhoto((file) => onFrames([file]));
  };

  snapBtn.onclick = async () => {
    if (!video.videoWidth || !video.videoHeight) return;
    snapBtn.disabled = true;
    libBtn.disabled = true;
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, MAX_PHOTO_WIDTH / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    const ctx = canvas.getContext("2d");
    /** @type {Blob[]} */
    const frames = [];
    for (let i = 0; i < 3; i++) {
      if (closed) return;
      statusEl.textContent = i === 0 ? "Capturing 1/3…" : `Tilt slightly… ${i + 1}/3`;
      ctx?.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await canvasBlob(canvas, "image/jpeg");
      if (blob) frames.push(blob);
      if (i < 2) await new Promise((r) => setTimeout(r, 220));
    }
    cleanup();
    if (frames.length) onFrames(frames);
  };

  document.body.append(overlay);
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1440 } },
      audio: false,
    });
    if (closed) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    video.srcObject = stream;
    await video.play().catch(() => {});
  } catch {
    cleanup();
    capturePhoto((file) => onFrames([file]));
  }
}

export const PHOTO = "photo:";
export const officialFile = (filename) => (filename && !filename.startsWith(PHOTO) ? filename : null);
export const scanFor = (r, edition) => (edition === "first" && r?.image_first) || r?.image || null;

export const pictureSrc = (filename, size) => (
  filename.startsWith(PHOTO) ? photoSrc(filename.slice(PHOTO.length), size) : `/img/${encodeURIComponent(filename)}?size=${size}`
);

export function zoomablePic(picEl, alt) {
  const open = () => {
    const file = picEl.dataset.file;
    if (!file) return;
    const src = picEl.classList.contains("user-pic") ? photoSrc(file, "zoom") : pictureSrc(file, "zoom");
    openLightbox(src, alt, picEl.querySelector("img")?.currentSrc);
  };
  picEl.setAttribute("tabindex", "0");
  picEl.setAttribute("role", "button");
  picEl.setAttribute("aria-label", `View ${alt} full screen`);
  picEl.addEventListener("click", open);
  picEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      open();
    }
  });
  return picEl;
}

const loadedUrls = new Set();
const warmImages = new Map();
const inFlight = new Map();
const MAX_WARM = 1200;

export const isLoaded = (url) => Boolean(url && loadedUrls.has(url));

function rememberLoaded(url, img = null) {
  loadedUrls.add(url);
  if (!img) return;
  warmImages.delete(url);
  warmImages.set(url, img);
  while (warmImages.size > MAX_WARM) warmImages.delete(warmImages.keys().next().value);
}

export function prefetchUrl(url) {
  if (!url) return Promise.resolve();
  if (loadedUrls.has(url)) {
    const kept = warmImages.get(url);
    if (kept) rememberLoaded(url, kept);
    return Promise.resolve();
  }
  const existing = inFlight.get(url);
  if (existing) return existing;
  const img = new Image();
  img.decoding = "async";
  img.src = url;
  warmImages.set(url, img);
  while (warmImages.size > MAX_WARM) warmImages.delete(warmImages.keys().next().value);
  const done = () => rememberLoaded(url, img);
  const fail = () => {
    if (img.complete && img.naturalWidth) done();
    else if (warmImages.get(url) === img) warmImages.delete(url);
  };
  const promise = (typeof img.decode === "function"
    ? img.decode().then(done, fail)
    : new Promise((resolve) => {
      img.addEventListener("load", () => { done(); resolve(undefined); }, { once: true });
      img.addEventListener("error", () => { fail(); resolve(undefined); }, { once: true });
    })
  ).finally(() => {
    if (inFlight.get(url) === promise) inFlight.delete(url);
  });
  inFlight.set(url, promise);
  return promise;
}

export function waitForUrls(urls, timeoutMs = 90) {
  const pending = [];
  for (const u of new Set(urls)) {
    if (u && !loadedUrls.has(u)) pending.push(prefetchUrl(u));
  }
  if (!pending.length) return Promise.resolve();
  return Promise.race([
    Promise.all(pending),
    new Promise((resolve) => setTimeout(resolve, timeoutMs)),
  ]);
}

export function prefetchPictures(filenames, size = "large") {
  for (const f of new Set(filenames)) if (f) prefetchUrl(pictureSrc(f, size));
}

export function prefetchPhotos(filenames, size = "large") {
  for (const f of new Set(filenames)) if (f) prefetchUrl(photoSrc(f, size));
}

export function warmImg(item) {
  if (!item) return;
  if (item.image) prefetchUrl(pictureSrc(item.image, "large"));
  if (item.front_photo || item.back_photo) {
    prefetchPhotos([item.front_photo, item.back_photo], "thumb");
    prefetchPhotos([item.front_photo, item.back_photo], "large");
  }
}

function upgradeImage(img, target, onError) {
  prefetchUrl(target).then(() => {
    if (img.dataset.want !== target) return;
    if (loadedUrls.has(target)) img.src = target;
    else if (onError && !img.naturalWidth) onError();
  });
}

export function picture(filename, size, name, { lazy = size === "thumb", priority = null } = {}) {
  const none = () => el("div", { class: "nopic" }, name || "");
  if (!filename) return none();
  const target = pictureSrc(filename, size);
  const hot = loadedUrls.has(target);
  if (hot) {
    const kept = warmImages.get(target);
    if (kept) rememberLoaded(target, kept);
  }
  const thumb = size !== "thumb" && !lazy ? pictureSrc(filename, "thumb") : null;
  const useThumbFirst = Boolean(thumb && !hot && loadedUrls.has(thumb));
  // loading goes before src: Firefox ignores it otherwise.
  const img = el("img", {
    loading: lazy && !hot ? "lazy" : null,
    decoding: hot ? "sync" : "async",
    fetchpriority: priority,
    "data-want": target,
    src: useThumbFirst ? thumb : target,
    alt: name || "",
    style: thumb && !hot && !useThumbFirst ? `background: url("${thumb}") center / cover no-repeat` : null,
  });
  if (useThumbFirst) {
    upgradeImage(img, target, () => img.replaceWith(none()));
  } else {
    img.addEventListener("load", () => rememberLoaded(target, img), { once: true });
  }
  img.addEventListener("error", () => img.replaceWith(none()), { once: true });
  return img;
}

export function numberForm({ onScan = null, scanning = false } = {}) {
  return el("div", { class: "entry-wrap" },
    el("form", { id: "entry", class: "entry", autocomplete: "off" },
      // Not "card number" in its id, label or placeholder: Safari takes those for a payment card and offers to fill one in.
      el("label", { class: "visually-hidden", for: "lookup" }, "Number or card name"),
      el("input", { id: "lookup", name: "q", type: "search", placeholder: "Number or card name", spellcheck: "false",
        autocapitalize: "characters", enterkeyhint: "go", role: "combobox", "aria-autocomplete": "list",
        "aria-controls": "suggest", "aria-expanded": "false" }),
      onScan ? el("button", { type: "button", class: "icon scan", "aria-label": "Photograph the card to read its number",
        title: "Photograph the card", disabled: scanning, "aria-busy": String(scanning), onclick: onScan }, cameraIcon())
        : null),
    messageLine());
}

const messageLine = () => el("p", { id: "message", class: "message", role: "status", "aria-live": "polite" });

export function bar(fraction) {
  const pct = Math.max(0, Math.min(100, fraction * 100));
  return el("span", { class: fraction >= 1 ? "bar done" : "bar", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100",
    "aria-valuenow": String(Math.round(pct)) }, el("i", { style: `width:${pct}%` }));
}

export function remember(key, value) { try { localStorage.setItem(key, value); } catch { /* private window */ } }
export function recall(key) { try { return localStorage.getItem(key); } catch { return null; } }

const TOAST_MS = 8000;
let toastTimer = null;
let toastPage = null;

export function toast(text) {
  dismissToast();
  toastPage = location.hash || "#/";
  document.body.append(el("div", { class: "toast", role: "status" }, el("span", {}, text)));
  toastTimer = setTimeout(dismissToast, TOAST_MS);
}

function dismissToast() {
  clearTimeout(toastTimer);
  document.querySelector(".toast")?.remove();
}

export function dismissToastOff(page) {
  if (toastPage !== page) dismissToast();
}

export function shownNumber(card) {
  return card.label == null ? card.number : `#${card.short}`;
}
