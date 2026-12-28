import { editionName, flagged, LANGUAGES } from "./collections.js";
import { readLabel } from "./details.js";
import { el, filterIcon, picture, recall, remember, shownNumber, warmImg } from "./dom.js";
import { foiled } from "./foil.js";

const FILTERS = [
  ["all", "All"],
  ["spares", "Duplicates"],
  ["no-photos", "No photos"],
  ["ebay", "On eBay"],
  ["mismatch", "Mismatches"],
];

const countBadge = (c) => (c.count > 1 ? el("span", { class: "count-badge", "aria-hidden": "true" }, String(c.count)) : null);

function keeps(c, filter) {
  if (filter === "spares") return c.count > 1;
  if (filter === "no-photos") return !c.has_photos;
  if (filter === "ebay") return Boolean(c.on_ebay);
  if (filter === "mismatch") return Boolean(c.read);
  return true;
}

const KEY = "iris.cardsFilter";
const BATCH = 48;
let moreObserver = null;
let query = "";
let filterOpen = false;
const facets = {
  rarity: new Set(),
  edition: new Set(),
  language: new Set(),
};

document.addEventListener("click", (e) => {
  if (!filterOpen || (/** @type {Element} */ (e.target)).closest?.(".cards-filter")) return;
  filterOpen = false;
  document.querySelector(".cards-filter")?.removeAttribute("open");
});
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || !filterOpen) return;
  filterOpen = false;
  document.querySelector(".cards-filter")?.removeAttribute("open");
});

export const squash = (s) => s.toLowerCase().replace(/[\s-]/g, "");
export const noRegion = (number) => number.replace(/-[A-Z]{1,2}(?=[A-Z]?\d)/, "-");
const searchIndex = new WeakMap();

function searchKey(c) {
  let key = searchIndex.get(c);
  if (key === undefined) {
    const num = squash(c.number);
    const shortNum = squash(noRegion(c.number));
    key = shortNum === num ? `${num}\0${squash(c.name)}` : `${num}\0${shortNum}\0${squash(c.name)}`;
    searchIndex.set(c, key);
  }
  return key;
}

const matches = (c, q) => !q || searchKey(c).includes(q);

function matchesFacets(c) {
  if (facets.rarity.size && !facets.rarity.has(c.rarity)) return false;
  if (facets.edition.size && !facets.edition.has(c.edition)) return false;
  if (facets.language.size && !facets.language.has(c.language)) return false;
  return true;
}

function buildFilterGroups(cards, rarityName) {
  const groups = [];

  const raritySet = new Set();
  const edSet = new Set();
  const langSet = new Set();
  for (const c of cards) {
    if (c.rarity) raritySet.add(c.rarity);
    if (c.edition) edSet.add(c.edition);
    if (c.language) langSet.add(c.language);
  }

  const rarities = [...raritySet].sort((a, b) => {
    if (a === "Unknown") return 1;
    if (b === "Unknown") return -1;
    return rarityName(a).localeCompare(rarityName(b));
  });
  if (rarities.length > 1) {
    groups.push({
      key: "rarity",
      title: "Rarity",
      options: rarities.map((r) => ({ value: r, label: rarityName(r), text: rarityName(r) })),
    });
  }

  const eds = ["first", "unlimited"].filter((e) => edSet.has(e));
  if (eds.length > 1) {
    groups.push({
      key: "edition",
      title: "Edition",
      options: eds.map((e) => ({ value: e, label: editionName(e), text: editionName(e) })),
    });
  }

  const langNames = Object.fromEntries(LANGUAGES);
  const langs = [
    ...LANGUAGES.map(([code]) => code).filter((code) => langSet.has(code)),
    ...[...langSet].filter((code) => !langNames[code]).sort(),
  ];
  if (langs.length > 1) {
    groups.push({
      key: "language",
      title: "Language",
      options: langs.map((code) => {
        const name = langNames[code] || code.toUpperCase();
        return { value: code, label: flagged(code, name), text: name };
      }),
    });
  }

  for (const key of Object.keys(facets)) {
    const group = groups.find((g) => g.key === key);
    if (!group) {
      facets[key].clear();
    } else {
      const valid = new Set(group.options.map((o) => o.value));
      for (const v of facets[key]) {
        if (!valid.has(v)) facets[key].delete(v);
      }
    }
  }

  return groups;
}

export const cardsFilter = () => (FILTERS.some(([k]) => k === recall(KEY)) ? recall(KEY) : "all");
export const setCardsFilter = (f) => remember(KEY, f);

export function renderCards(root, cards, filter, { match = null, popup = null, rarityName = (r) => r, onFilter, onOpen, onWarm = null }) {
  moreObserver?.disconnect();
  moreObserver = null;
  const head = el("header", { class: "c-head cards-head" },
    el("div", { class: "crumbs c-crumbs" },
      el("a", { class: "back", href: "#/" }, "Collections"),
      el("h1", { class: "here" }, "All cards")));
  if (!cards) {
    root.replaceChildren(el("div", { class: "cards" }, head, el("p", { class: "cards-count" }, "Loading…")));
    return;
  }
  if (!cards.length) {
    root.replaceChildren(el("div", { class: "cards" }, head, el("div", { class: "cards-empty" },
      el("p", {}, "No cards in the binder yet. Every card you add shows here."),
      el("a", { class: "btn primary", href: "#/add" }, "Add cards"))));
    return;
  }
  const mismatched = cards.some((c) => c.read);
  const onEbay = cards.some((c) => c.on_ebay);
  if (filter === "mismatch" && !mismatched) filter = "all";
  if (filter === "ebay" && !onEbay) filter = "all";
  const shownTab = (key) => (key !== "mismatch" || mismatched) && (key !== "ebay" || onEbay);
  const tabCounts = Object.fromEntries(FILTERS.map(([key]) => [key, key === "all" ? cards.length : cards.filter((c) => keeps(c, key)).length]));
  let activeFilter = filter;
  const tabButtons = [];
  const tabs = el("div", { class: "r-tabs", role: "radiogroup", "aria-label": "Which cards to show" },
    FILTERS.filter(([key]) => shownTab(key)).map(([key, label]) => {
      const n = tabCounts[key];
      const btn = el("button", { type: "button", class: "tab", role: "radio",
        "aria-checked": String(activeFilter === key),
        onclick: () => {
          if (activeFilter === key) return;
          activeFilter = key;
          for (const [k, b] of tabButtons) b.setAttribute("aria-checked", String(k === activeFilter));
          onFilter?.(key);
          draw();
        } },
      el("span", {}, label),
      key !== "all" && n > 0 ? el("span", { class: "tab-n" }, String(n)) : null);
      tabButtons.push([key, btn]);
      return btn;
    }));
  const results = el("div", {});
  const search = el("input", {
    type: "search", value: query, placeholder: "Search code or name", "aria-label": "Search cards by code or name",
    autocomplete: "off", spellcheck: "false",
    oninput: (e) => { query = e.target.value; draw(); },
  });

  const groups = buildFilterGroups(cards, rarityName);
  let filterBox = null;
  if (groups.length) {
    const summaryText = el("span", {}, "Filter");
    const summary = el("summary", { class: "tab" }, filterIcon(), summaryText);
    const groupRefs = [];
    const clearBtn = el("button", {
      type: "button",
      class: "filter-clear",
      hidden: true,
      onclick: () => {
        for (const key of Object.keys(facets)) facets[key].clear();
        syncFilterUI();
        draw();
      },
    }, "Clear filters");

    const syncFilterUI = () => {
      const activeLabels = [];
      for (const { key, allBtn, optionBtns, options } of groupRefs) {
        const set = facets[key];
        allBtn.setAttribute("aria-pressed", String(set.size === 0));
        for (const [val, btn] of optionBtns) {
          btn.setAttribute("aria-pressed", String(set.has(val)));
        }
        for (const opt of options) {
          if (set.has(opt.value)) activeLabels.push(opt.text);
        }
      }
      const hasActive = activeLabels.length > 0;
      summary.className = hasActive ? "tab on" : "tab";
      summaryText.textContent = hasActive ? activeLabels.join(" · ") : "Filter";
      clearBtn.hidden = !hasActive;
    };

    const panel = el("div", { class: "filter-panel" },
      groups.map((g) => {
        const set = facets[g.key];
        const allBtn = el("button", {
          type: "button", class: "tab", "aria-pressed": String(set.size === 0),
          onclick: () => {
            if (!set.size) return;
            set.clear();
            syncFilterUI();
            draw();
          },
        }, "All");
        const optionBtns = [];
        const optEls = g.options.map((opt) => {
          const btn = el("button", {
            type: "button", class: "tab", "aria-pressed": String(set.has(opt.value)),
            onclick: () => {
              if (set.has(opt.value)) set.delete(opt.value);
              else set.add(opt.value);
              syncFilterUI();
              draw();
            },
          }, opt.label);
          optionBtns.push([opt.value, btn]);
          return btn;
        });
        groupRefs.push({ key: g.key, allBtn, optionBtns, options: g.options });
        return el("div", { class: "filter-group" },
          el("div", { class: "filter-label" }, g.title),
          el("div", { class: "r-tabs", role: "group", "aria-label": `Filter by ${g.title.toLowerCase()}` }, allBtn, optEls));
      }),
      clearBtn);

    filterBox = el("details", {
      class: "filter cards-filter",
      open: filterOpen,
      ontoggle: () => { filterOpen = filterBox.open; },
    }, summary, panel);
    syncFilterUI();
  }

  function draw() {
    moreObserver?.disconnect();
    moreObserver = null;
    const q = squash(query);
    const shown = cards.filter((c) => keeps(c, activeFilter) && matchesFacets(c) && matches(c, q));
    if (activeFilter === "spares") shown.sort((a, b) => b.count - a.count || a.name.localeCompare(b.name) || a.number.localeCompare(b.number));
    const cardOf = (e) => {
      const slot = e.target?.closest?.("button.slot");
      return slot ? shown[Number(slot.dataset.idx)] : null;
    };
    let hoverTimer = null;
    const grid = el("div", {
      class: "grid",
      onpointerover: (e) => {
        const c = cardOf(e);
        if (!c) return;
        warmImg(c);
        clearTimeout(hoverTimer);
        if (onWarm) hoverTimer = setTimeout(() => onWarm(c), 60);
      },
      onpointerleave: () => clearTimeout(hoverTimer),
      onpointerdown: (e) => { clearTimeout(hoverTimer); const c = cardOf(e); if (c) { warmImg(c); onWarm?.(c); } },
      onclick: (e) => {
        const slot = e.target?.closest?.("button.slot");
        const idx = slot ? Number(slot.dataset.idx) : -1;
        const c = idx >= 0 ? shown[idx] : null;
        if (c) onOpen(c, { mismatchOnly: activeFilter === "mismatch", list: shown, index: idx });
      },
    });
    let next = 0;
    const appendBatch = () => {
      const end = Math.min(next + BATCH, shown.length);
      const frag = document.createDocumentFragment();
      for (; next < end; next++) {
        const c = shown[next];
        frag.append(cardTile(c, next, {
          read: activeFilter === "mismatch" ? readLabel(c.read, rarityName) : null,
          eager: next < 24,
          priority: next < 8 ? "high" : null,
        }));
      }
      grid.append(frag);
    };
    appendBatch();
    let more = null;
    if (next < shown.length) {
      if (typeof IntersectionObserver === "function") {
        more = el("div", { class: "cards-more", "aria-hidden": "true" });
        moreObserver = new IntersectionObserver((entries) => {
          if (!entries.some((e) => e.isIntersecting)) return;
          while (next < shown.length && more.getBoundingClientRect().top < window.innerHeight + 800) {
            appendBatch();
          }
          if (next >= shown.length) {
            moreObserver?.disconnect();
            moreObserver = null;
            more.remove();
          }
        }, { rootMargin: "800px 0px" });
      } else {
        while (next < shown.length) appendBatch();
      }
    }
    results.replaceChildren(
      el("p", { class: "cards-count" }, `${shown.length} ${shown.length === 1 ? "card" : "cards"}`),
      grid,
      ...(more ? [more] : []),
    );
    if (more && moreObserver) moreObserver.observe(more);
  }
  draw();
  root.replaceChildren(el("div", { class: "cards" }, head,
    match ? el("div", { class: "match-wrap" }, match) : null,
    el("div", { class: "cards-bar" },
      el("div", { class: "entry cards-search" }, search),
      filterBox),
    tabs, results,
    popup ? el("div", { class: "match-wrap" }, popup) : null));
}

export function cardTile(c, idx, { read = null, eager = false, priority = null } = {}) {
  const copies = `${c.count} ${c.count === 1 ? "copy" : "copies"}`;
  const ed = c.edition === "first" ? ", 1st Edition" : "";
  const note = read ? `, the photo read says ${read}` : "";
  const label = `${shownNumber(c)}, ${c.name}, ${c.rarity}${ed}, ${copies}${note}`;
  const sub = read ? null : [c.rarity && c.rarity !== "Unknown" ? c.rarity : null, c.edition === "first" ? "1st" : null].filter(Boolean).join(" · ");
  return el("div", { class: "pocket" },
    el("button", { type: "button", class: "slot", "data-idx": String(idx), title: label, "aria-label": label },
      foiled(el("span", { class: "pic slot-pic" }, picture(c.image, "thumb", c.name, { lazy: !eager, priority })), c.rarity),
      read ? null : countBadge(c)),
    el("span", { class: "pocket-num", "aria-hidden": "true" },
      el("span", { class: read ? null : "nowrap" }, read || shownNumber(c))),
    sub ? el("span", { class: "pocket-sub", "aria-hidden": "true" }, sub) : null);
}
