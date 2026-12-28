import { el } from "./dom.js";

// Scans of foil cards come out flat, so a card picture gets a drawn-on shine for its rarity. Each rarity is built from
// the foils a real one has: one on the name (silver, gold or rainbow), one on the artwork (holo, gold, secret's
// crosshatch, prismatic, glitter...), a texture over the whole card (parallel dots, mosaic squares, stars, shards,
// the Kaiba Corporation pattern, millennium eyes, starlight streaks) and a foil frame. The shine follows the pointer
// and tilts the card; left alone it drifts slowly.
const KINDS = {
  R: "silvername", NR: "silvername",
  KCC: "kc", KCR: "kc silvername", MLR: "millennium silvername",
  NPR: "parallel", DNPR: "parallel", RPR: "parallel silvername", DRPR: "parallel silvername", DNRPR: "parallel silvername",
  MSR: "mosaic silvername", SFR: "starfoil silvername", ShR: "shatter silvername",
  SR: "holo", MLSR: "holo millennium", SPR: "holo parallel",
  UR: "holo goldname", MLUR: "holo goldname millennium", UPR: "holo goldname parallel",
  PlR: "platinum silvername silverframe",
  GUR: "gold goldname goldframe", MLGR: "gold goldname goldframe millennium", PGR: "gold goldglitter goldname goldframe",
  ScR: "secret rainbowname", MLScR: "secret rainbowname millennium", UScR: "secret goldname", "20ScR": "secret glitter rainbowname",
  GScR: "gold goldglitter goldname", EScR: "secret rainbowname extra", ScPR: "secret rainbowname parallel",
  EScPR: "secret rainbowname extra parallel", PlScR: "platinum silverglitter silvername", PScR: "prismatic rainbowname",
  "10000ScR": "secret glitter rainbowname extra",
  UtR: "ultimate goldname", CR: "collectors rainbowname", QCScR: "secret rainbowname qc", GR: "ghost silvername",
  HGR: "holographic silvername", StR: "starlight rainbowname",
};

// The kinds with a whole-card texture, which get an .f-card for it; keep in step with the [data-foil~=…] .f-card rules
// in app.css (an .f-card with no pattern would wash the whole card in rainbow).
const TEXTURES = /\b(parallel|mosaic|starfoil|shatter|kc|millennium|starlight)\b/;

// Drifting shines run only while the card is on screen: each frame of one repaints every foil layer.
const onScreen = typeof IntersectionObserver === "function"
  ? new IntersectionObserver((entries) => { for (const e of entries) e.target.classList.toggle("offscreen", !e.isIntersecting); })
  : null;

// Puts the shine for this rarity on a picture box (.pic), replacing any shine already there. With plain, a card with
// no foil (a common) still tilts and catches a glare, so the guide can show the difference.
function applyFoil(pic, code, plain) {
  pic.querySelector(".foil")?.remove();
  onScreen?.unobserve(pic);
  const kind = (!pic.classList.contains("missing") && pic.querySelector("img") && (KINDS[code] || (plain && "plain"))) || "";
  pic.dataset.foil = kind;
  if (!kind) return;
  pic.append(el("div", { class: "foil", "aria-hidden": "true" },
    TEXTURES.test(kind) ? el("i", { class: "f-card" }) : null, el("i", { class: "f-art" }), el("i", { class: "f-name" }), el("i", { class: "f-glare" })));
  if (kind !== "plain") onScreen?.observe(pic);
}

// The picture box with the shine for its rarity; the shine goes on once the picture has loaded.
export function foiled(pic, code, { plain = false } = {}) {
  pic.dataset.code = code || "";
  const img = pic.querySelector("img");
  if (!img) return pic;
  if (img.complete) applyFoil(pic, code, plain);
  else img.addEventListener("load", () => { if (pic.dataset.code === (code || "")) applyFoil(pic, code, plain); }, { once: true });
  return pic;
}

// One set of pointer listeners for every shiny picture on the page. The light is placed from the card's untilted box,
// taken as the pointer arrives (before it tilts): measuring the tilted box made the tilt feed back on itself and shake.
// Moves are applied at most once a frame.
export function watchFoil(doc = document) {
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
  let cur = null, box = null, px = 0, py = 0, frame = 0;
  const apply = () => {
    frame = 0;
    if (!cur) return;
    const x = Math.min(1, Math.max(0, (px - box.left) / box.width));
    const y = Math.min(1, Math.max(0, (py - box.top) / box.height));
    cur.style.setProperty("--mx", `${(x * 100).toFixed(1)}%`);
    cur.style.setProperty("--my", `${(y * 100).toFixed(1)}%`);
    cur.style.setProperty("--rx", `${((0.5 - y) * 14).toFixed(2)}deg`);
    cur.style.setProperty("--ry", `${((x - 0.5) * 18).toFixed(2)}deg`);
  };
  const stop = (pic) => {
    if (pic === cur) { cur = box = null; }
    pic.classList.remove("shining");
    for (const v of ["--mx", "--my", "--rx", "--ry"]) pic.style.removeProperty(v);
  };
  doc.addEventListener("pointermove", (e) => {
    const pic = (/** @type {Element} */ (e.target)).closest?.('.pic[data-foil]:not([data-foil=""])');
    if (!pic || reduced.matches) return;
    if (pic !== cur) { if (cur) stop(cur); cur = pic; box = pic.getBoundingClientRect(); pic.classList.add("shining"); }
    px = e.clientX; py = e.clientY;
    frame ||= requestAnimationFrame(apply);
  }, { passive: true });
  doc.addEventListener("pointerout", (e) => {
    const pic = (/** @type {Element} */ (e.target)).closest?.(".pic.shining");
    if (pic && !pic.contains(/** @type {Node} */ (e.relatedTarget))) stop(pic);
  });
  doc.addEventListener("pointercancel", (e) => { const pic = (/** @type {Element} */ (e.target)).closest?.(".pic.shining"); if (pic) stop(pic); });
}
