import { bar, closeIcon, el, numberForm, plusIcon, picture, recall, remember, searchIcon, warmImg } from "./dom.js";
import { cardTile, noRegion, squash } from "./cards.js";

export const editionName = (edition) => (edition === "first" ? "1st Edition" : "Unlimited");
export const editionShort = (edition) => (edition === "first" ? "1st Ed." : "Unlimited");

export const LANGUAGES = [
  ["ko", "Korean"], ["ja", "Japanese"], ["en", "English"], ["ae", "Asian English"],
  ["fr", "French"], ["de", "German"], ["it", "Italian"], ["pt", "Portuguese"], ["es", "Spanish"],
  ["zh-hans", "Simplified Chinese"], ["zh-hant", "Traditional Chinese"],
];

const FLAGS = {
  ja: "🇯🇵", en: "🇬🇧", ko: "🇰🇷", ae: "🌏", fr: "🇫🇷", de: "🇩🇪", it: "🇮🇹", pt: "🇵🇹", es: "🇪🇸",
  "zh-hans": "🇨🇳", "zh-hant": "🇹🇼",
};
const REGION_FLAGS = { NA: "🇺🇸", AU: "🇦🇺" };

export function flagFor(language, region) {
  return REGION_FLAGS[region] || FLAGS[language] || "🏳️";
}

export const flagged = (code, name) => [el("span", { class: "lang-flag", "aria-hidden": "true" }, flagFor(code)), name];

const editionTag = (has, edition) => (has ? el("span", { class: "ed-tag" }, editionName(edition)) : null);

export function setLabel(l) {
  return l.show_region ? `${l.set_name} (${l.region})` : l.set_name;
}

export const collectionHash = (id, edition) => `#/set/${id}${edition === "first" ? "/first" : ""}`;
const collectionKey = (id, edition) => `${id}${edition === "first" ? ".first" : ""}`;

export const rarityFor = (id, edition) => recall(`iris.rarity.${collectionKey(id, edition)}`) || null;
export const setRarityFor = (id, edition, code) => remember(`iris.rarity.${collectionKey(id, edition)}`, code || "");

export const missingFor = (id, edition) => recall(`iris.missing.${collectionKey(id, edition)}`) === "1";
export const setMissingFor = (id, edition, on) => remember(`iris.missing.${collectionKey(id, edition)}`, on ? "1" : "");

export const plainFor = (id, edition) => recall(`iris.plainShown.${collectionKey(id, edition)}`) === "1";
export const setPlainFor = (id, edition, on) => remember(`iris.plainShown.${collectionKey(id, edition)}`, on ? "1" : "0");

const emptyShownKey = "iris.emptyCollections";
export const emptyShown = () => recall(emptyShownKey) === "1";
// Also kept in a cookie so the server embeds the matching binder payload in index.html.
export function setEmptyShown(on) {
  remember(emptyShownKey, on ? "1" : "");
  document.cookie = `iris_empty=${on ? 1 : 0}; path=/; max-age=31536000; samesite=lax`;
}

export const countsOf = (p, plain) => (plain ? [p.collected, p.total] : [p.collected_shiny, p.total_shiny]);
const counts = (l) => countsOf(l, plainFor(l.id, l.edition));

const editionShownKey = (lang) => `iris.edition.${lang}`;

function shownEditionFor(g) {
  const picked = recall(editionShownKey(g.code));
  if (picked === "first" || picked === "unlimited") return picked;
  return g.lists.some((l) => l.edition === "first") ? "first" : "unlimited";
}

function visibleListsFor(g, showEmpty) {
  const base = showEmpty ? g.lists : g.lists.filter((l) => counts(l)[0] > 0);
  const split = g.editions && base.some((l) => l.edition === "first") && base.some((l) => l.edition !== "first");
  return { list: split ? base.filter((l) => l.edition === shownEditionFor(g)) : base, split };
}

const hoverTimers = new Set();

export function clearHoverTimers() {
  for (const t of hoverTimers) clearTimeout(t);
  hoverTimers.clear();
}

function hoverWarm(fn) {
  if (!fn) return {};
  let timer = null;
  const cancel = () => {
    if (!timer) return;
    clearTimeout(timer);
    hoverTimers.delete(timer);
    timer = null;
  };
  return {
    onpointerenter: () => {
      if (timer) return;
      timer = setTimeout(() => {
        hoverTimers.delete(timer);
        timer = null;
        fn();
      }, 90);
      hoverTimers.add(timer);
    },
    onpointerleave: cancel,
    onpointerdown: () => {
      cancel();
      fn();
    },
  };
}

const LANG_NAMES = Object.fromEntries(LANGUAGES);
const CARD_BATCH = 48;
let searchQuery = "";
let cardGridObserver = null;
let currentCards = null;
let redrawSearchBody = null;

export function refreshCollectionsSearch(cards) {
  currentCards = cards;
  if (searchQuery.trim() && redrawSearchBody) redrawSearchBody();
}

function tokenize(raw) {
  return raw.trim().toLowerCase().split(/\s+/).filter(Boolean);
}

function matchesTokens(tokens, rawText, squashedText) {
  for (const t of tokens) {
    if (!rawText.includes(t) && !squashedText.includes(squash(t))) return false;
  }
  return true;
}

function collectionMatches(g, l, tokens) {
  const raw = [
    l.set_name, setLabel(l), l.code, l.set_code, l.region,
    editionName(l.edition), editionShort(l.edition), g.name, g.code,
  ].filter(Boolean).join(" ").toLowerCase();
  const compact = squash([l.set_name, l.code, l.set_code].filter(Boolean).join(" "));
  return matchesTokens(tokens, raw, compact);
}

const searchFields = new WeakMap();

function cardMatches(c, tokens, rarityName) {
  const label = rarityName(c.rarity);
  const cached = searchFields.get(c);
  if (cached && cached.label === label) return matchesTokens(tokens, cached.raw, cached.compact);
  const shortNum = noRegion(c.number);
  const raw = [
    c.name, c.number, shortNum, c.short, c.set_name,
    c.rarity, label,
    editionName(c.edition), editionShort(c.edition),
    c.language, LANG_NAMES[c.language],
  ].filter(Boolean).join(" ").toLowerCase();
  const compact = `${squash(c.number)}\0${squash(shortNum)}\0${squash(c.name)}\0${squash(c.set_name || "")}`;
  searchFields.set(c, { label, raw, compact });
  return matchesTokens(tokens, raw, compact);
}

export function renderCollections(root, binder, lang = null, opts = {}) {
  const {
    onAdd = null, onWarm = null, onWarmCards = null, onScan = null, scanning = false, onCustom = null,
    cards = null, match = null, popup = null, rarityName = (r) => r,
    onNeedCards = null, onOpenCard = null, onWarmCard = null,
  } = opts;
  clearHoverTimers();
  cardGridObserver?.disconnect();
  cardGridObserver = null;
  currentCards = cards;
  redrawSearchBody = null;
  const group = lang ? binder.languages.find((g) => g.code === lang) : null;
  const languages = group ? [group] : binder.languages;
  if (!languages.some((g) => g.lists.length)) {
    root.replaceChildren(el("div", { class: "collections" },
      el("header", { class: "c-head" }, el("h1", {}, "Collections")),
      el("div", { class: "c-empty" },
        el("p", { class: "c-empty-hint" }, "Type a card code like QCDB-JP019, a card name, or snap a photo to start your binder."),
        numberForm({ onScan, scanning }),
        onCustom ? el("button", { type: "button", class: "custom-link", onclick: onCustom }, "No code? Add custom card") : null)));
    return;
  }

  const showEmpty = emptyShown();
  const has = (l) => counts(l)[0] > 0;
  const nonEmptyFilter = (ls) => (showEmpty ? ls : ls.filter(has));
  const split = (g) => visibleListsFor(g, showEmpty).split;
  const visible = (g) => visibleListsFor(g, showEmpty).list;
  const activeLists = languages.flatMap((g) => g.lists).filter(has);
  const lists = activeLists.length ? activeLists : nonEmptyFilter(languages.flatMap((g) => g.lists));

  const body = el("div", { class: "c-body" });

  const clearBtn = el("button", {
    type: "button",
    class: "icon c-search-clear",
    "aria-label": "Clear search",
    title: "Clear search",
    hidden: !searchQuery,
    onclick: () => {
      searchQuery = "";
      searchInput.value = "";
      clearBtn.hidden = true;
      drawBody();
      searchInput.focus();
    },
  }, closeIcon());

  const searchInput = el("input", {
    type: "search",
    value: searchQuery,
    placeholder: "Search collections or cards",
    "aria-label": "Search collections or cards",
    autocomplete: "off",
    spellcheck: "false",
    onfocus: () => onNeedCards?.(),
    oninput: (e) => {
      searchQuery = e.target.value;
      clearBtn.hidden = !searchQuery;
      if (searchQuery.trim()) onNeedCards?.();
      drawBody();
    },
    onkeydown: (e) => {
      if (e.key === "Escape" && searchQuery) {
        e.preventDefault();
        e.stopPropagation();
        searchQuery = "";
        searchInput.value = "";
        clearBtn.hidden = true;
        drawBody();
      }
    },
  });

  const searchBox = el("div", { class: "entry c-search" },
    el("span", { class: "c-search-icon", "aria-hidden": "true" }, searchIcon()),
    searchInput,
    clearBtn);

  const head = el("header", { class: "c-head" },
    group
      ? el("div", { class: "c-title" },
        el("div", { class: "crumbs c-crumbs" },
          el("a", { class: "back", href: "#/" }, "Collections"),
          el("h1", { class: "here" }, flagged(group.code, group.name))),
        searchBox)
      : el("div", { class: "c-title" },
        el("h1", {}, "Collections"),
        searchBox,
        el("div", { class: "c-links" },
          el("a", { class: "guide-btn", href: "#/cards", ...hoverWarm(onWarmCards) }, "All cards"),
          el("a", { class: "btn primary add-link", href: "#/add", "aria-label": "Add cards", title: "Add cards", onclick: onAdd },
            plusIcon()))));

  const got = new Map(lists.map((l) => [l, counts(l)]));
  const have = lists.reduce((n, l) => n + got.get(l)[0], 0);
  const total = lists.reduce((n, l) => n + got.get(l)[1], 0);
  const overall = el("div", { class: "overall" },
    bar(total ? have / total : 0),
    el("span", { class: "pct" }, `${total ? Math.round((have / total) * 100) : 0}%`));

  let coverIndex = 0;
  const rows = (ls, tagged) => el("ul", { class: "rows" }, ls.map((l) => {
    const [had, of] = got.get(l) || counts(l);
    const idx = coverIndex++;
    return el("li", {},
      el("a", {
        class: of && had >= of ? "row done" : "row",
        href: collectionHash(l.id, l.edition),
        style: `--p:${of ? had / of : 0}`,
        ...hoverWarm(onWarm ? () => onWarm(l) : null),
      },
      el("span", { class: "cover" }, l.cover
        ? picture(l.cover, "thumb", l.set_name, { lazy: idx >= 12, priority: idx < 8 ? "high" : null })
        : el("div", { class: "nopic" }, (l.code || l.set_code || "").split("-")[0] || "SET")),
      el("span", { class: "name" }, setLabel(l), tagged ? editionTag(l.has_editions && l.edition === "first", l.edition) : null),
      el("span", { class: "code" }, l.code || l.set_code),
      el("span", { class: "count" }, el("b", {}, String(had)), ` / ${of}`)));
  }));

  const tabs = (g) => {
    const shown = shownEditionFor(g);
    const tab = (ed) => el("button", { type: "button", class: "tab", role: "radio", "aria-checked": String(shown === ed),
      onclick: () => {
        if (shown === ed) return;
        remember(editionShownKey(g.code), ed);
        renderCollections(root, binder, lang, opts);
      } },
    editionName(ed));
    return el("div", { class: "r-tabs ed-tabs", role: "radiogroup", "aria-label": `${g.name} edition` }, tab("unlimited"), tab("first"));
  };

  function buildSections() {
    coverIndex = 0;
    const sections = languages.map((g) => {
      const ls = visible(g);
      if (!ls.length) return null;
      return el("section", { class: "lang" },
        group ? null : el("h2", {}, el("a", { href: `#/lang/${g.code}` }, flagged(g.code, g.name))),
        split(g) ? tabs(g) : null,
        rows(ls, !split(g)));
    }).filter(Boolean);
    const emptyNote = !sections.length
      ? el("p", { class: "s-none" }, "No cards yet. Tap + to add cards, or enable Empty collections in Settings.")
      : null;
    return [overall, emptyNote, ...sections];
  }

  function buildCardResults(matchedCards) {
    const cardOf = (e) => {
      const slot = e.target?.closest?.("button.slot");
      return slot ? matchedCards[Number(slot.dataset.idx)] : null;
    };
    let hoverTimer = null;
    const grid = el("div", {
      class: "grid c-cards-grid",
      onpointerover: (e) => {
        const c = cardOf(e);
        if (!c) return;
        warmImg(c);
        clearTimeout(hoverTimer);
        if (onWarmCard) hoverTimer = setTimeout(() => onWarmCard(c), 60);
      },
      onpointerleave: () => clearTimeout(hoverTimer),
      onpointerdown: (e) => { clearTimeout(hoverTimer); const c = cardOf(e); if (c) { warmImg(c); onWarmCard?.(c); } },
      onclick: (e) => {
        const slot = e.target?.closest?.("button.slot");
        const idx = slot ? Number(slot.dataset.idx) : -1;
        const c = idx >= 0 ? matchedCards[idx] : null;
        if (c && onOpenCard) onOpenCard(c, { list: matchedCards, index: idx });
      },
    });
    let next = 0;
    const appendBatch = () => {
      const end = Math.min(next + CARD_BATCH, matchedCards.length);
      const frag = document.createDocumentFragment();
      for (; next < end; next++) {
        frag.append(cardTile(matchedCards[next], next, {
          eager: next < 24,
          priority: next < 8 ? "high" : null,
        }));
      }
      grid.append(frag);
    };
    appendBatch();
    let more = null;
    let observer = null;
    if (next < matchedCards.length) {
      if (typeof IntersectionObserver === "function") {
        more = el("div", { class: "cards-more", "aria-hidden": "true" });
        observer = new IntersectionObserver((entries) => {
          if (!entries.some((e) => e.isIntersecting)) return;
          while (next < matchedCards.length && more.getBoundingClientRect().top < window.innerHeight + 800) {
            appendBatch();
          }
          if (next >= matchedCards.length) {
            observer?.disconnect();
            if (cardGridObserver === observer) cardGridObserver = null;
            more.remove();
          }
        }, { rootMargin: "800px 0px" });
      } else {
        while (next < matchedCards.length) appendBatch();
      }
    }
    return { grid, more, observer };
  }

  function drawBody() {
    cardGridObserver?.disconnect();
    cardGridObserver = null;
    const tokens = tokenize(searchQuery);
    if (!tokens.length) {
      body.replaceChildren(...buildSections().filter(Boolean));
      return;
    }

    const matchedCols = languages.flatMap((g) => {
      const ls = showEmpty ? g.lists : g.lists.filter(has);
      return ls.filter((l) => collectionMatches(g, l, tokens));
    });

    const scopedCards = currentCards
      ? (lang ? currentCards.filter((c) => c.language === lang) : currentCards)
      : null;
    const matchedCards = scopedCards ? scopedCards.filter((c) => cardMatches(c, tokens, rarityName)) : null;

    const nodes = [];
    if (matchedCols.length) {
      coverIndex = 0;
      nodes.push(el("section", { class: "lang" },
        el("h2", { class: "c-results-head" }, "Collections", el("span", { class: "c-results-n" }, String(matchedCols.length))),
        rows(matchedCols, true)));
    }

    let moreEl = null;
    let nextObserver = null;
    if (matchedCards === null) {
      nodes.push(el("section", { class: "lang" },
        el("h2", { class: "c-results-head" }, "Cards"),
        el("p", { class: "cards-count" }, "Loading cards…")));
    } else if (matchedCards.length) {
      const { grid, more, observer } = buildCardResults(matchedCards);
      moreEl = more;
      nextObserver = observer;
      nodes.push(el("section", { class: "lang" },
        el("h2", { class: "c-results-head" }, "Cards", el("span", { class: "c-results-n" }, String(matchedCards.length))),
        grid,
        more));
    }

    if (!matchedCols.length && matchedCards !== null && !matchedCards.length) {
      nodes.push(el("p", { class: "s-none" }, `No collections or cards match “${searchQuery.trim()}”.`));
    }

    body.replaceChildren(...nodes);
    cardGridObserver = nextObserver;
    if (moreEl && nextObserver) nextObserver.observe(moreEl);
  }

  redrawSearchBody = drawBody;
  if (searchQuery.trim()) onNeedCards?.();
  drawBody();

  root.replaceChildren(el("div", { class: "collections" },
    head,
    match ? el("div", { class: "match-wrap" }, match) : null,
    body,
    popup ? el("div", { class: "match-wrap" }, popup) : null));
}
