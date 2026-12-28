import { countsOf, editionName, flagFor, flagged, setLabel } from "./collections.js";
import { bar, el, filterIcon, numberForm, picture, shownNumber, warmImg } from "./dom.js";
import { foiled } from "./foil.js";

function setHeader({ language, languageName, region, setName, title, code, hasEditions, edition, onScan = null, scanning = false }) {
  return [
    el("header", { class: "s-head" },
      el("nav", { class: "crumbs", "aria-label": "Where you are" },
        el("a", { class: "back", href: "#/" }, "Collections"),
        el("a", { class: "crumb", href: `#/lang/${language}` }, flagged(language, languageName)),
        hasEditions ? el("span", { class: "here" }, editionName(edition)) : null),
      el("h1", { class: "set-title", title: code ? `${setName} (${code})` : title },
        el("span", { class: "flag", role: "img", "aria-label": languageName, title: languageName },
          flagFor(language, region)), code ? setName : title,
        code ? el("span", { class: "set-code" }, ` (${code})`) : null)),
    el("div", { class: "s-entry" }, numberForm({ onScan, scanning })),
  ];
}

export function renderSet(root, data, binder, {
  match = null, target = null, showLast = true, rarityName = (c) => c, filter = null, missing = false, plain = false,
  onPocket = () => {}, onWarm = null, onFilter = () => {}, onMissing = () => {}, onPlain = () => {},
  onScan = null, scanning = false,
} = {}) {
  const { list, pockets } = data;
  const entry = binder.languages.flatMap((g) => g.lists).find((l) => l.id === list.id);
  const title = entry ? setLabel(entry) : list.set_name;
  const p0 = pockets[0];
  const code = p0 && p0.label == null ? p0.number.slice(0, -p0.short.length).replace(/-$/, "") || null : null;
  const codes = (plain ? data.all_rarities : data.shiny_rarities) || [];
  const shown = filter && codes.includes(filter) ? filter : null;
  const counted = (p) => p.rarities.filter((r) => plain || r === "Unknown" || (data.shiny_rarities || []).includes(r));
  const gap = (p) => inView(p, shown, plain) && !complete(p, shown, counted);
  const cards = pockets.filter((p) => p.number === target || (inView(p, shown, plain) && !(missing && complete(p, shown, counted))));

  root.replaceChildren(el("div", { class: "set" },
    ...setHeader({
      language: list.language,
      languageName: list.language_name,
      region: list.region,
      setName: list.set_name,
      title,
      code,
      hasEditions: list.has_editions,
      edition: list.edition,
      onScan,
      scanning,
    }),
    showLast ? lastAdded(data, rarityName, onPocket, onWarm) : null,
    match ? el("div", { class: "match-wrap" }, match) : null,
    progress(data, shown, plain, missing ? pockets.filter(gap).length : null,
      rarityPicker(codes, shown, rarityName, onFilter, missing, onMissing, plain, hasPlain(data) ? onPlain : null)),
    cards.length
      ? el("div", { class: "grid" }, cards.map((p, i) => slot(p, p.number === target, has(p, shown), onPocket, {
        eager: i < 12, priority: i < 8 ? "high" : null, onWarm,
      })))
      : el("p", { class: "s-none" }, missing ? "Nothing missing. You have them all." : "No cards here.")));
}

export function renderSetLoading(root, binder, id, edition, { plain = false } = {}) {
  const group = binder?.languages?.find((g) => g.lists.some((l) => l.id === id && l.edition === edition))
    || binder?.languages?.find((g) => g.lists.some((l) => l.id === id));
  const entry = group?.lists.find((l) => l.id === id && l.edition === edition)
    || group?.lists.find((l) => l.id === id);
  if (!entry || !group) {
    root.replaceChildren(el("div", { class: "set" },
      el("header", { class: "s-head" },
        el("nav", { class: "crumbs", "aria-label": "Where you are" },
          el("a", { class: "back", href: "#/" }, "Collections"))),
      el("p", { class: "cards-count" }, "Loading…")));
    return;
  }
  const title = setLabel(entry);
  const code = entry.code && entry.code !== "CUSTOM" ? entry.code : null;
  const [collected, total] = countsOf(entry, plain);
  root.replaceChildren(el("div", { class: "set" },
    ...setHeader({
      language: group.code,
      languageName: group.name,
      region: entry.region,
      setName: entry.set_name,
      title,
      code,
      hasEditions: entry.has_editions,
      edition,
    }),
    el("div", { class: "s-progress" },
      bar(total ? collected / total : 0),
      el("span", { class: "s-count" }, el("b", {}, String(collected)), ` / ${total}`)),
    el("p", { class: "cards-count" }, "Loading…")));
}

const copiesOf = (p) => Object.values(p.owned).reduce((a, b) => a + b, 0);
const inView = (p, rarity, plain) => (rarity ? p.rarities.includes(rarity) : plain || !p.plain || copiesOf(p) > 0);
const has = (p, rarity) => (rarity ? (p.owned[rarity] || 0) > 0 : copiesOf(p) > 0);
const complete = (p, rarity, counted) => (rarity ? has(p, rarity) : counted(p).every((r) => (p.owned[r] || 0) > 0));

let filterOpen = false;
document.addEventListener("click", (e) => {
  if (!filterOpen || (/** @type {Element} */ (e.target)).closest?.(".filter")) return;
  filterOpen = false;
  document.querySelector(".filter")?.removeAttribute("open");
});

function rarityPicker(codes, shown, rarityName, onFilter, missing, onMissing, plain, onPlain) {
  const chip = (on, label, onclick) => el("button", { type: "button", class: "tab", role: "radio",
    "aria-checked": String(on), onclick }, label);
  const active = [shown && rarityName(shown), missing && "Missing", onPlain && plain && "Commons"].filter(Boolean);
  const box = el("details", { class: "filter", open: filterOpen, ontoggle: () => { filterOpen = box.open; } },
    el("summary", { class: active.length ? "tab on" : "tab" }, filterIcon(),
      el("span", {}, active.length ? active.join(" · ") : "Filter")),
    el("div", { class: "filter-panel" },
      codes.length
        ? el("div", { class: "r-tabs", role: "radiogroup", "aria-label": "Show the set in one rarity" },
            chip(shown === null, "All", () => onFilter(null)),
            codes.map((c) => chip(shown === c, rarityName(c), () => onFilter(c))))
        : null,
      el("div", { class: "r-tabs", role: "radiogroup", "aria-label": "Which cards to show" },
        chip(!missing, "All cards", () => onMissing(false)),
        chip(missing, "Missing", () => onMissing(true))),
      onPlain && el("label", { class: "plain-switch" }, "Commons and plain rares",
        el("button", { type: "button", class: "switch", role: "switch", "aria-checked": String(plain),
          "aria-label": "Show commons and plain rares", onclick: () => onPlain(!plain) }))));
  return box;
}

const hasPlain = (data) => (data.all_rarities || []).length > (data.shiny_rarities || []).length;

function progress(data, rarity, plain, gaps, filter) {
  const p = data.progress;
  if (!p) return el("div", { class: "s-progress bare" }, filter);
  let [collected, total] = countsOf(p, plain);
  if (rarity) {
    const printed = data.pockets.filter((x) => x.rarities.includes(rarity));
    total = printed.length;
    collected = printed.filter((x) => x.owned[rarity] > 0).length;
  }
  return el("div", { class: "s-progress" },
    bar(total ? collected / total : 0),
    gaps !== null
      ? el("span", { class: "s-count", title: "Cards you still need" }, el("b", {}, String(gaps)), " missing")
      : el("span", { class: "s-count", title: rarity ? "Cards you have in this rarity" : "Rarities collected, counting each rarity of each card" },
          el("b", {}, String(collected)), ` / ${total}`),
    filter);
}

function lastAdded({ last_added: last, pockets }, rarityName, onPocket, onWarm = null) {
  const p = last ? pockets.find((x) => x.number === last.number) : null;
  if (!p) return null;
  const warm = () => warmImg(p);
  const warmDown = () => { warmImg(p); onWarm?.(p); };
  return el("button", { type: "button", class: "last-added", title: `${shownNumber(p)}, ${p.name}`,
    "aria-label": `Last added: ${shownNumber(p)}, ${p.name}, ${rarityName(last.rarity)}`,
    onpointerenter: warm, onpointerdown: warmDown, onclick: () => onPocket(p) },
    el("span", { class: "la-label" }, "Last added"),
    foiled(el("span", { class: "pic la-thumb" }, picture(p.image, "large", p.name)), last.rarity),
    el("span", { class: "la-meta", "aria-hidden": "true" },
      el("span", { class: "la-num" }, shownNumber(p)),
      el("span", { class: "la-name" }, p.name)));
}

export function fillPictures(root, list, fresh) {
  const now = new Map(fresh.pockets.map((p) => [p.number, p.image]));
  for (const p of list.pockets) {
    const image = now.get(p.number);
    if (p.image || !image) continue;
    p.image = image;
    const slotEl = slotFor(root, p.number);
    const box = slotEl?.querySelector(".slot-pic");
    if (!box) continue;
    box.replaceChildren(picture(image, "thumb", p.name));
    if (!slotEl.classList.contains("empty")) foiled(box, p.rarity);
  }
  list.pictures_pending = fresh.pictures_pending;
}

export function slotFor(root, number) {
  return root.querySelector(`.slot[data-number="${CSS.escape(number)}"]`);
}

function slot(p, isTarget, owned, onPocket, { eager = false, priority = null, onWarm = null } = {}) {
  const label = `${shownNumber(p)}, ${p.name}`;
  const pic = el("span", { class: "pic slot-pic" }, picture(p.image, "thumb", p.name, { lazy: !eager, priority }));
  let hoverTimer = null;
  const warm = () => {
    warmImg(p);
    clearTimeout(hoverTimer);
    if (onWarm) hoverTimer = setTimeout(() => onWarm(p), 60);
  };
  const cancelWarm = () => clearTimeout(hoverTimer);
  const warmDown = () => { clearTimeout(hoverTimer); warmImg(p); onWarm?.(p); };
  const button = el("button", { type: "button", class: (owned ? "slot" : "slot empty") + (isTarget ? " target" : ""),
    title: label, "aria-label": owned ? label : `${label}, not collected`, "data-number": p.number,
    onpointerenter: warm, onpointerleave: cancelWarm, onpointerdown: warmDown, onclick: () => onPocket(p) },
    owned ? foiled(pic, p.rarity) : pic);
  return el("div", { class: "pocket" }, button, el("span", { class: "pocket-num", "aria-hidden": "true" }, p.short));
}
