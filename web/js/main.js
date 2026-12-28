import {
  binderGet, changes, copyAdd, copyEdit, copyPhotosGet, copyReadChecked, copyRemove,
  customCardAdd, getCards, getVersion, listGet, lookupGet, photoDelete, raritiesGet, readName, readNumber,
  scoreRarityMulti, uploadPhoto,
} from "./api.js";
import {
  captureBurst, capturePhoto, compressPhoto, confirmModal, dismissToastOff, el, isLoaded, numberForm, officialFile,
  photoSrc, pictureSrc, prefetchPhotos, prefetchPictures, prefetchUrl, recall, remember, toast,
  shownNumber, waitForUrls, warmImg,
  OVERLAYS,
} from "./dom.js";
import {
  clearHoverTimers, collectionHash, editionName, emptyShown, missingFor, plainFor, rarityFor,
  refreshCollectionsSearch, renderCollections, setEmptyShown, setMissingFor, setPlainFor, setRarityFor,
} from "./collections.js";
import { confirmMatch, customCardForm, updateConfirm } from "./confirm.js";
import { activeCopyFor, detailsFile, detailsMatch, detailsRows } from "./details.js";
import { fillPictures, renderSet, renderSetLoading, slotFor } from "./set.js";
import { attachSuggest } from "./suggest.js";
import { loadSetCodes } from "./numbers.js";
import { watchFoil } from "./foil.js";
import { renderRarities } from "./rarities.js";
import { renderAdd } from "./add.js";
import { renderSettings } from "./settings.js";
import { cardsFilter, renderCards, setCardsFilter } from "./cards.js";
import { tryLocalRead, warmLocalModels } from "./local-scan.js";

const root = document.getElementById("app");
watchFoil();
const warmIdle = () => {
  loadSetCodes();
  if (!state.cards && hash() !== "#/cards") warmCards();
};
if (typeof requestIdleCallback === "function") requestIdleCallback(warmIdle, { timeout: 1000 });
else setTimeout(warmIdle, 300);

// Brings the cookie in line with this device's setting, for pages loaded before it was kept there.
setEmptyShown(emptyShown());
// The newest fetch of the binder: pages that show it wait for it, and an older fetch answering after it is dropped.
let binderLoad = null;

function loadBinder() {
  // The first load takes the binder the server put in the page, when it's the one shown (empty collections or not).
  const inPage = document.getElementById("binder-data");
  inPage?.remove();
  const ready = inPage?.dataset.empty === String(emptyShown());
  if (ready) {
    state.binder = /** @type {import("./api-types.d.ts").components["schemas"]["BinderBody"]} */ (JSON.parse(inPage.textContent));
    binderLoad = null;
    return Promise.resolve(state.binder);
  }
  const load = binderGet(emptyShown()).then((binder) => {
    if (binderLoad === load) {
      state.binder = binder;
      binderLoad = null;
    }
    return state.binder;
  });
  binderLoad = load;
  return load;
}

// Waits for the binder being fetched, if it is; whoever fetched it says when that fails.
const binderSettled = () => binderLoad?.catch(() => {});

/** @type {{
 *   binder: import("./api.js").Schemas["BinderBody"],
 *   list: import("./api.js").Schemas["ListBody"] | null,
 *   cards: import("./api.js").Schemas["CardsBody"]["cards"] | null,
 *   rarities: import("./api.js").Schemas["RaritiesOut"]["rarities"] | null,
 *   view: string, lang: any, match: any,
 * }} */
const state = {
  binder: { languages: [], recently_added: [] }, view: "collections", lang: null, list: null, match: null,
  rarities: null, cards: null,
};
const RARITY_NAMES = {};
let skipRouteHash = null;
let lastShown = null;
// Quick add's photo of a card (taken there, or by the + on Collections): its number is read, and it waits to go in as
// the front photo of the next card opened there. reading: while its number is being read. Dropped on leaving the page.
let scanned = null;

const hash = () => location.hash || "#/";
// The collection a page shows: a set and an edition ("#/set/2" is its Unlimited cards, "#/set/2/first" its 1st Edition).
const collectionIn = (h) => {
  const m = h.match(/^#\/set\/(\d+)(\/first)?$/);
  return m ? { id: Number(m[1]), edition: m[2] ? "first" : "unlimited" } : null;
};
// Cached set list and card detail fetches, invalidated on any write so opening or hovering a card is instant.
const listCache = new Map();
const listCacheData = new Map();
const copyPhotosCache = new Map();
const copyPhotosData = new Map();
const lookupCache = new Map();
const lookupData = new Map();
const MAX_CARD_CACHE = 200;
let listCacheAt = changes;
function trimMap(map, max = MAX_CARD_CACHE) {
  while (map.size > max) map.delete(map.keys().next().value);
}
function syncListCache() {
  if (listCacheAt !== changes) {
    listCache.clear();
    listCacheData.clear();
    copyPhotosCache.clear();
    copyPhotosData.clear();
    lookupCache.clear();
    lookupData.clear();
    listCacheAt = changes;
  }
}
function cachedList(id, edition) {
  syncListCache();
  return listCacheData.get(`${id}:${edition}`) || null;
}
function loadList(id, edition, { fresh = false } = {}) {
  syncListCache();
  const key = `${id}:${edition}`;
  if (fresh || !listCache.has(key)) {
    const req = listGet(id, edition).then((data) => {
      if (listCache.get(key) === req) {
        if (data.pictures_pending) {
          listCache.delete(key);
          listCacheData.delete(key);
        } else {
          listCacheData.set(key, data);
        }
      }
      return data;
    }).catch((err) => {
      if (listCache.get(key) === req) {
        listCache.delete(key);
        listCacheData.delete(key);
      }
      throw err;
    });
    listCache.set(key, req);
  }
  return listCache.get(key);
}
const copyPhotosKey = (listId, number, ed) => `${listId}:${ed}:${number}`;
function cachedCopyPhotos(listId, number, ed) {
  syncListCache();
  return copyPhotosData.get(copyPhotosKey(listId, number, ed)) || null;
}
function loadCopyPhotos(listId, number, ed, { fresh = false } = {}) {
  syncListCache();
  const key = copyPhotosKey(listId, number, ed);
  if (fresh || !copyPhotosCache.has(key)) {
    const params = new URLSearchParams({ list_id: String(listId), number, edition: ed });
    const req = copyPhotosGet(params).then((res) => {
      if (copyPhotosCache.get(key) === req) {
        copyPhotosData.set(key, res);
        trimMap(copyPhotosData);
      }
      return res;
    }).catch((err) => {
      if (copyPhotosCache.get(key) === req) {
        copyPhotosCache.delete(key);
        copyPhotosData.delete(key);
      }
      throw err;
    });
    copyPhotosCache.set(key, req);
    trimMap(copyPhotosCache);
  }
  return copyPhotosCache.get(key);
}
const lookupKey = (listId, number) => `${listId}:${number}`;
function cachedLookup(listId, number) {
  syncListCache();
  return lookupData.get(lookupKey(listId, number)) || null;
}
function loadLookup(listId, number) {
  syncListCache();
  const key = lookupKey(listId, number);
  if (!lookupCache.has(key)) {
    const params = new URLSearchParams({ q: number, list_id: String(listId) });
    const req = lookupGet(params).then((res) => {
      if (lookupCache.get(key) === req) {
        lookupData.set(key, res);
        trimMap(lookupData);
      }
      return res;
    }).catch((err) => {
      if (lookupCache.get(key) === req) {
        lookupCache.delete(key);
        lookupData.delete(key);
      }
      throw err;
    });
    lookupCache.set(key, req);
    trimMap(lookupCache);
  }
  return lookupCache.get(key);
}
function warmCardDetails(listId, number, ed) {
  if (!listId || !number) return;
  loadCopyPhotos(listId, number, ed).catch(() => {});
  loadLookup(listId, number).catch(() => {});
}

function setLastAddedUrl(data) {
  if (!data.last_added) return null;
  const last = data.pockets.find((p) => p.number === data.last_added.number);
  return last?.image ? pictureSrc(last.image, "large") : null;
}

let cardsEtag = null;
let cardsInFlight = null;
function fetchCards() {
  if (cardsInFlight) return cardsInFlight;
  const req = getCards(state.cards ? cardsEtag : null).then((res) => {
    if (!res) return false;
    cardsEtag = res.etag;
    if (res.body.rarity_names) Object.assign(RARITY_NAMES, res.body.rarity_names);
    state.cards = res.body.cards;
    if (state.view === "collections") refreshCollectionsSearch(state.cards);
    return true;
  }).finally(() => {
    if (cardsInFlight === req) cardsInFlight = null;
  });
  cardsInFlight = req;
  return req;
}
function warmCards() {
  fetchCards().catch(() => {});
}
const showing = (id, edition) => state.list?.list.id === id && state.list.list.edition === edition;
const edition = () => state.list?.list.edition || "unlimited";
const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const touch = () => window.matchMedia("(pointer: coarse)").matches;

function say(text, isError = false) {
  const m = document.getElementById("message");
  if (!m || document.querySelector(".backdrop")) {
    if (text) toast(text);
    return;
  }
  m.textContent = text || "";
  m.classList.toggle("error", isError);
}

function rarityName(code) {
  return state.list?.rarity_names?.[code] || RARITY_NAMES[code] || code;
}

function go(h) {
  if (hash() === h) route();
  else location.hash = h;
}

let routeSeq = 0;

async function route() {
  const seq = ++routeSeq;
  stopWatchingPictures();
  clearHoverTimers();
  state.match = null;
  if (hash() !== "#/add") dropScanned();
  dismissToastOff(hash());

  if (hash() === "#/rarities") {
    state.view = "rarities";
    state.list = null;
    render();
    window.scrollTo({ top: 0 });
    if (!state.rarities) {
      try {
        state.rarities = (await raritiesGet()).rarities;
        if (seq === routeSeq && state.view === "rarities") render();
      } catch (err) {
        say(err.message, true);
      }
    }
    return;
  }

  if (hash() === "#/settings") {
    state.view = "settings";
    state.list = null;
    render();
    window.scrollTo({ top: 0 });
    return;
  }

  if (hash() === "#/cards") {
    state.view = "cards";
    state.list = null;
    render();
    window.scrollTo({ top: 0 });
    try {
      // Read fresh each visit, so cards added since show; 304 leaves the drawn grid alone.
      const changed = await fetchCards();
      if (seq === routeSeq && state.view === "cards" && changed) render();
    } catch (err) {
      say(err.message, true);
    }
    return;
  }

  if (hash() === "#/add") {
    state.view = "add";
    state.list = null;
    render();
    warmLocalModels();
    return;
  }

  const at = collectionIn(hash());
  if (at === null) {
    if (binderLoad) {
      await binderSettled();
      if (seq !== routeSeq) return;
    }
    // "#/lang/ko" is Collections narrowed to one language.
    const lang = hash().match(/^#\/lang\/([\w-]+)$/)?.[1] || null;
    state.lang = lang;
    state.view = "collections";
    state.list = null;
    render();
    return;
  }
  const opening = !showing(at.id, at.edition);
  if (opening) {
    const cached = cachedList(at.id, at.edition);
    if (cached && !binderLoad) {
      state.list = cached;
    } else {
      state.view = "set";
      state.list = null;
      renderSetLoading(root, state.binder, at.id, at.edition, { plain: plainFor(at.id, at.edition) });
      window.scrollTo({ top: 0 });
      try {
        [state.list] = await Promise.all([loadList(at.id, at.edition), binderSettled()]);
      } catch {
        if (seq !== routeSeq) return;
        state.list = null;
        go("#/");
        return;
      }
      if (seq !== routeSeq) return;
    }
  } else if (binderLoad) {
    await binderSettled();
    if (seq !== routeSeq) return;
  }
  const lastUrl = setLastAddedUrl(state.list);
  if (lastUrl) prefetchUrl(lastUrl);
  state.view = "set";
  render();
  // A set opened from lower down Collections starts at its top, not wherever that page was scrolled to.
  if (opening) window.scrollTo({ top: 0 });
}

// Pages that show cards from many sets (quick add, All cards): a card clicked there opens its pop-up over the page,
// which stays put. The card's set is held only while its pop-up (or the step to add a copy from it) is open.
const IN_PLACE = new Set(["add", "cards", "collections"]);
const inPlace = () => IN_PLACE.has(state.view);

async function openCardHere(card, { mismatchOnly = false, list: cardList = null, index = -1, stepped = false } = {}) {
  const view = state.view;
  const cached = cachedList(card.list_id, card.edition);
  if (cached) {
    const pocket = cached.pockets.find((p) => p.number === card.number);
    if (pocket) {
      state.list = cached;
      openDetails(pocket, card.rarity || null, { stepped, mismatchOnly, cardList, cardIndex: index });
      return;
    }
  }
  const binderEntry = state.binder.languages
    .flatMap((g) => g.lists)
    .find((l) => l.id === card.list_id && l.edition === card.edition);
  const stubPocket = /** @type {any} */ ({
    number: card.number,
    short: card.short ?? card.number,
    label: card.label ?? null,
    name: card.name,
    owned: card.owned || (card.rarity ? { [card.rarity]: card.count || 1 } : {}),
    rarity: card.rarity || null,
    rarities: card.rarity ? [card.rarity] : [],
    plain: false,
    image: card.image ?? null,
    front_photo: card.front_photo ?? null,
    back_photo: card.back_photo ?? null,
  });
  state.list = /** @type {any} */ ({
    list: {
      id: card.list_id,
      edition: card.edition,
      set_name: card.set_name,
      has_editions: Boolean(binderEntry?.has_editions),
      edition_marked: false,
    },
    pockets: [stubPocket],
  });
  openDetails(stubPocket, card.rarity || null, { stepped, mismatchOnly, cardList, cardIndex: index });
  const opened = state.match;
  try {
    const list = await loadList(card.list_id, card.edition);
    if (state.view !== view || state.match !== opened) return;
    const pocketIdx = list.pockets.findIndex((p) => p.number === card.number);
    if (pocketIdx < 0) return;
    const pocket = list.pockets[pocketIdx];
    const nextShowEd = Boolean(list.list.edition_marked);
    const changed = opened.showEdition !== nextShowEd
      || Object.keys(pocket.owned).length !== Object.keys(opened.pocket.owned).length;
    state.list = list;
    opened.pocket = pocket;
    opened.hasEditions = Boolean(list.list.has_editions);
    opened.showEdition = nextShowEd;
    if (changed && opened.copiesLoaded) render({ popupOnly: true });
  } catch {
    // The pop-up already works from the card's own details.
  }
}

let pictureTimer = null;
function stopWatchingPictures() {
  clearTimeout(pictureTimer);
  pictureTimer = null;
}
function watchPictures() {
  if (pictureTimer !== null || state.view !== "set" || !state.list?.pictures_pending) return;
  const { id, edition: ed } = state.list.list;
  pictureTimer = setTimeout(async () => {
    pictureTimer = null;
    try {
      const fresh = await loadList(id, ed, { fresh: true });
      if (state.view !== "set" || !showing(id, ed)) return;
      fillPictures(root, state.list, fresh);
    } catch {
      // Offline for a moment: try again next time round.
    }
    watchPictures();
  }, 4000);
}

const detailsHandlers = {
  onTakeOut: takeOut, onAdd: addOne, onShow: showOwned, onClose: closeDetails, onStep: stepCard,
  onViewSide: setViewSide, onPickCopy: pickCopy, onToggleCopies: toggleCopies,
  onDetailsPhoto: pickDetailsPhoto, onDetailsPhotoClear: clearDetailsPhoto,
  onEditCopy: editCopy, onFix: startFix, onFixBack: endFix, onKeepRead: keepRead,
  onRedraw: () => render({ popupOnly: true }),
};

const confirmHandlers = {
  onSelect: selectRarity, onToggle: toggleRarity, onConfirm: putIn, onCancel: () => notThisOne(),
  onPhotoPick: pickConfirmPhoto, onPhotoClear: clearConfirmPhoto,
};

// Only the add page can switch the copies to the set's other edition: a collection page is already one edition.
const addConfirmHandlers = { ...confirmHandlers, onEdition: switchEdition };

const customHandlers = {
  onChange: updateCustomField, onPhotoPick: pickConfirmPhoto, onPhotoClear: clearConfirmPhoto,
  onSubmit: saveCustomCard, onCancel: cancelCustomCard,
};

// popupOnly: only a card's pop-up changed (opened, stepped to the next card, its rarities loaded, closed), so the
// grid behind it is left as drawn rather than rebuilt card by card.
function render({ popupOnly = false } = {}) {
  suggest.close();
  const drawnSet = popupOnly && state.view === "set" ? root.querySelector(".set") : null;
  const drawnCards = popupOnly && state.view === "cards" ? root.querySelector(".cards") : null;
  const drawnCollections = popupOnly && state.view === "collections" ? root.querySelector(".collections") : null;
  const drawnAdd = popupOnly && state.view === "add" ? root.querySelector(".add") : null;
  if (drawnSet) {
    redrawPopup(drawnSet);
  } else if (drawnCards) {
    redrawCardsPopup(drawnCards);
  } else if (drawnCollections) {
    redrawCardsPopup(drawnCollections);
  } else if (drawnAdd) {
    redrawAddPopup(drawnAdd);
  } else {
    (viewDrawers[state.view] ?? viewDrawers.collections)();
  }

  // While confirming, the box shows the number that matched, so a typo can be caught.
  const input = /** @type {HTMLInputElement | null} */ (document.getElementById("lookup"));
  if (input && state.match?.mode === "confirm") input.value = state.match.result.card.number;

  // The guide button isn't needed on the guide itself, or on the quick-add page (just the box).
  const foot = /** @type {HTMLElement | null} */ (document.querySelector(".site-foot"));
  if (foot) foot.hidden = state.view === "rarities" || state.view === "add";

  holdOpeningAnimation();
  makeBehindPopupInert();
  focusTarget()?.focus({ preventScroll: true });
  watchPictures();
}

function suppressPopupAnimation(wrap) {
  if (!wrap) return;
  for (const node of wrap.querySelectorAll(".backdrop, .details")) node.classList.add("no-anim");
}

// Reuses already-loaded <img> nodes across popup redraws so async updates (copies, rarities, side switches) never flash.
function preservePopupImages(oldWrap, newWrap) {
  if (!oldWrap || !newWrap) return;
  const oldImg = oldWrap.querySelector(".d-media .pic img");
  const newImg = newWrap.querySelector(".d-media .pic img");
  if (oldImg && newImg && oldImg.dataset.want && oldImg.dataset.want === newImg.dataset.want
      && oldImg.complete && oldImg.naturalWidth) {
    newImg.replaceWith(oldImg);
  }
  const oldThumbs = new Map();
  for (const img of oldWrap.querySelectorAll(".d-thumbs img")) {
    if (img.dataset.want && img.complete && img.naturalWidth) oldThumbs.set(img.dataset.want, img);
  }
  for (const img of newWrap.querySelectorAll(".d-thumbs img")) {
    const kept = img.dataset.want && oldThumbs.get(img.dataset.want);
    if (kept) img.replaceWith(kept);
  }
}

function replacePopupContent(oldWrap, newWrap) {
  const oldDetails = oldWrap?.querySelector(".details");
  const newDetails = newWrap?.querySelector(".details");
  if (!oldDetails || !newDetails) return false;
  newDetails.classList.add("no-anim");
  const scrollTop = oldDetails.scrollTop;
  preservePopupImages(oldWrap, newWrap);
  oldDetails.replaceWith(newDetails);
  newDetails.scrollTop = scrollTop;
  return true;
}

function redrawPopup(drawn) {
  const isDetails = state.match?.mode === "details";
  const matchEl = isDetails ? detailsMatch(state.match, rarityName, detailsHandlers) : null;
  const oldWrap = drawn.querySelector(":scope > .match-wrap");
  if (matchEl) {
    const wrap = el("div", { class: "match-wrap" }, matchEl);
    if (!replacePopupContent(oldWrap, wrap)) {
      if (state.match?.stepped) suppressPopupAnimation(wrap);
      preservePopupImages(oldWrap, wrap);
      if (oldWrap) oldWrap.replaceWith(wrap);
      else drawn.querySelector(":scope > .s-progress").before(wrap);
    }
  } else {
    oldWrap?.remove();
    for (const node of drawn.children) /** @type {HTMLElement} */ (node).inert = false;
  }

  // As a full redraw leaves them: an empty box, no message, nothing inert until the pop-up's check below.
  const lookup = /** @type {HTMLInputElement | null} */ (drawn.querySelector(":scope > .s-entry #lookup"));
  if (!matchEl || lookup?.value) drawn.querySelector(":scope > .s-entry").replaceChildren(numberForm({ onScan: scanCard, scanning: !!scanned?.reading }));
}

function redrawCardsPopup(drawn) {
  const oldWraps = [...drawn.querySelectorAll(":scope > .match-wrap")];
  const oldDetails = oldWraps.find((w) => w.querySelector(".details"));
  const match = state.match?.mode === "confirm" ? confirmMatch(state.match, confirmHandlers) : null;
  const popup = popupHere();
  const popupWrap = popup ? el("div", { class: "match-wrap" }, popup) : null;
  if (!match && popupWrap && oldDetails && oldWraps.length === 1 && replacePopupContent(oldDetails, popupWrap)) {
    return;
  }
  if (popupWrap) {
    if (oldDetails || state.match?.stepped) suppressPopupAnimation(popupWrap);
    preservePopupImages(oldDetails, popupWrap);
  }
  for (const wrap of oldWraps) wrap.remove();
  if (match) drawn.querySelector(":scope > .c-head")?.after(el("div", { class: "match-wrap" }, match));
  if (popupWrap) drawn.append(popupWrap);
  else for (const node of drawn.children) /** @type {HTMLElement} */ (node).inert = false;
}

function redrawAddPopup(drawn) {
  const oldWrap = drawn.querySelector(":scope > .match-wrap");
  const popup = popupHere();
  if (popup) {
    const wrap = el("div", { class: "match-wrap" }, popup);
    if (!replacePopupContent(oldWrap, wrap)) {
      if (state.match?.stepped) suppressPopupAnimation(wrap);
      preservePopupImages(oldWrap, wrap);
      if (oldWrap) oldWrap.replaceWith(wrap);
      else drawn.append(wrap);
    }
  } else {
    oldWrap?.remove();
    for (const node of drawn.children) /** @type {HTMLElement} */ (node).inert = false;
  }
}

function setPageMatch() {
  const mode = state.match?.mode;
  if (mode === "confirm") return confirmMatch(state.match, confirmHandlers);
  if (mode === "details") return detailsMatch(state.match, rarityName, detailsHandlers);
  return null;
}

function drawSet() {
  const confirming = state.match?.mode === "confirm";
  const listId = state.list?.list.id;
  renderSet(root, state.list, state.binder, {
    match: setPageMatch(),
    target: confirming ? state.match.result.card.number : null,
    showLast: !confirming,
    rarityName,
    filter: rarityFilter(),
    missing: !!state.list && missingFor(listId, edition()),
    plain: !!state.list && plainFor(listId, edition()),
    onPocket: openDetails,
    onWarm: (p) => { if (listId) warmCardDetails(listId, p.number, edition()); },
    onFilter: setRarityFilter,
    onMissing: setMissingOnly,
    onPlain: setPlain,
    onScan: scanCard,
    scanning: !!scanned?.reading,
  });
}

function drawAdd() {
  const mode = state.match?.mode;
  const matchEl = mode === "confirm"
    ? confirmMatch(state.match, addConfirmHandlers)
    : mode === "custom"
      ? customCardForm(state.match, customHandlers)
      : null;
  const recent = state.binder.recently_added;
  renderAdd(root, {
    match: matchEl, popup: popupHere(), recent, rarityName, onLast: openCardHere,
    onWarm: (c) => { loadList(c.list_id, c.edition).catch(() => {}); warmCardDetails(c.list_id, c.number, c.edition); },
    onCustom: openCustom, onScan: scanCard, scanning: !!scanned?.reading,
  });
}

// A card's pop-up on a page of cards from many sets: its number links to its set's page, and when opened from All
// cards (with a filtered list of cards behind it), ← / → and swipe step through that list.
function popupHere() {
  if (state.match?.mode !== "details") return null;
  const { id, edition: ed, set_name: name } = state.list.list;
  // The set is loaded afresh there, so its page opens at the top.
  const collection = { href: collectionHash(id, ed), name, onOpen: () => { state.list = null; } };
  const canStep = Boolean(state.match.cardList && state.match.cardList.length > 1);
  return detailsMatch(state.match, rarityName, { ...detailsHandlers, onStep: canStep ? stepCard : null, collection });
}

function drawCards() {
  renderCards(root, state.cards, cardsFilter(), {
    match: state.match?.mode === "confirm" ? confirmMatch(state.match, confirmHandlers) : null,
    popup: popupHere(),
    rarityName,
    onFilter: (filter) => { setCardsFilter(filter); },
    onOpen: openCardHere,
    onWarm: (c) => { loadList(c.list_id, c.edition).catch(() => {}); warmCardDetails(c.list_id, c.number, c.edition); },
  });
}

const viewDrawers = {
  collections: () => renderCollections(root, state.binder, state.lang, {
    onAdd: addByPhoto,
    onWarm: (l) => { loadList(l.id, l.edition).catch(() => {}); },
    onWarmCards: warmCards,
    onScan: scanCard,
    scanning: !!scanned?.reading,
    onCustom: () => { go("#/add"); openCustom(); },
    cards: state.cards,
    match: state.match?.mode === "confirm" ? confirmMatch(state.match, confirmHandlers) : null,
    popup: popupHere(),
    rarityName,
    onNeedCards: warmCards,
    onOpenCard: openCardHere,
    onWarmCard: (c) => { loadList(c.list_id, c.edition).catch(() => {}); warmCardDetails(c.list_id, c.number, c.edition); },
  }),
  set: drawSet,
  add: drawAdd,
  rarities: () => renderRarities(root, state.rarities),
  cards: drawCards,
  settings: () => renderSettings(root, {
    showEmpty: emptyShown(),
    onToggleEmpty: toggleEmptyCollections,
  }),
};

// Redrawing the same card's pop-up (rarities loaded, a copy added) shouldn't replay its opening animation.
function holdOpeningAnimation() {
  const shown = state.match ? state.match.pocket?.number ?? state.match.mode : null;
  if (shown && (shown === lastShown || state.match?.stepped)) {
    for (const node of root.querySelectorAll(".backdrop, .details")) /** @type {HTMLElement} */ (node).style.animation = "none";
  }
  lastShown = shown;
}

// While a pop-up is open, everything behind it is inert: Tab and screen readers stay inside it.
function makeBehindPopupInert() {
  const backdrop = root.querySelector(".backdrop");
  const foot = /** @type {HTMLElement | null} */ (document.querySelector(".site-foot"));
  if (foot) foot.inert = !!backdrop;
  const page = backdrop?.closest(".set, .add, .cards, .collections");
  if (!page) return;
  for (const node of page.children) {
    if (!node.contains(backdrop)) /** @type {HTMLElement} */ (node).inert = true;
  }
}

function focusTarget() {
  if (state.match) return /** @type {HTMLElement | null} */ (root.querySelector(".match"));
  // On a touch screen, putting the cursor in the box opens the keyboard over the cards, so the box waits to be tapped.
  if (touch()) return null;
  return document.getElementById("lookup");
}

function selectRarity(i) {
  if (!state.match || state.match.mode !== "confirm" || state.match.selected === i) return;
  state.match.selected = i;
  updateConfirm(root, state.match);
}

function likeliest(scores, listed) {
  const known = listed.filter((r) => r.code in scores);
  return known.length ? known.reduce((a, b) => (scores[b.code] > scores[a.code] ? b : a)).code : null;
}

// The tick-a-rarity step for a card going into one collection (its set, in that edition). Every rarity can be
// ticked; without a rarity to go on, the first from Super Rare up is picked, since commons and rares are less wanted.
async function showConfirm(result, from, query, prefer, ed, read = null) {
  const card = result.card;
  const rarities = card.rarities.length
    ? card.rarities
    : [{ code: "Unknown", name: "Rarity not listed", image: card.image }];
  // read is the card's read off a photo. With the rarity model's scores, the likeliest rarity listed for the card is
  // picked, and kept with the copy so the model's picks can be checked against what goes in; how likely each listed
  // rarity is (out of those listed) is shown on its row, and how likely each edition is on its tile.
  const scores = read?.rarities;
  let guessed = null;
  let odds = null;
  if (scores) {
    const known = rarities.filter((r) => r.code in scores);
    const total = known.reduce((sum, r) => sum + scores[r.code], 0);
    if (rarities.length > 1 && total > 0) odds = Object.fromEntries(known.map((r) => [r.code, scores[r.code] / total]));
    prefer = likeliest(scores, rarities);
    if (rarities.length > 1) guessed = prefer;
  }
  const fromPhoto = Boolean(read);
  const firstOdds = read?.edition_score ?? null;
  const lastOwned = Object.keys(card.owned[ed] || {}).pop();
  const at = (code) => rarities.findIndex((r) => r.code === code);
  const selected = [prefer, lastOwned].map(at).find((i) => i >= 0) ?? Math.max(0, rarities.findIndex((r) => !r.plain));
  state.match = {
    mode: "confirm", result, rarities, edition: ed, selected, checked: new Set([selected]), from, query, guessed,
    photos: { front: takeScanned(), back: null }, fromPhoto, odds, firstOdds,
  };
  prefetchPictures(rarities.flatMap((r) => [r.image, r.image_first]));

  // On the quick-add page the card is ticked right there, under the box; on All cards or Collections, above the results.
  if (inPlace() && (state.view !== "collections" || state.binder.languages.some((g) => g.lists.length))) {
    render();
    if (state.view === "cards" || state.view === "collections") window.scrollTo({ top: 0, behavior: "instant" });
    return;
  }

  if (!showing(result.list.id, ed)) {
    state.list = await loadList(result.list.id, ed);
  }
  state.view = "set";
  const dest = collectionHash(result.list.id, ed);
  if (hash() !== dest) {
    skipRouteHash = dest;
    location.hash = dest;
  }
  render();
  window.scrollTo({ top: 0, behavior: "instant" });
}

function flyToSlot(picEl, fromRect, number) {
  if (!picEl || reducedMotion() || !fromRect.width || !fromRect.height) return;
  const slotEl = slotFor(root, number);
  if (!slotEl) return;
  const toRect = slotEl.getBoundingClientRect();
  if (!toRect.width || !toRect.height) return;

  const clone = picEl.cloneNode(true);
  clone.className = "flying";
  clone.style.left = `${fromRect.left}px`;
  clone.style.top = `${fromRect.top}px`;
  clone.style.width = `${fromRect.width}px`;
  clone.style.height = `${fromRect.height}px`;
  document.body.append(clone);
  slotEl.style.opacity = "0";

  const dx = toRect.left - fromRect.left;
  const dy = toRect.top - fromRect.top;
  const sx = toRect.width / fromRect.width;
  const sy = toRect.height / fromRect.height;
  clone.animate([
    { transform: "translate(0, 0) scale(1, 1)", borderRadius: "10px" },
    { transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})`, borderRadius: "4px" },
  ], { duration: 450, easing: "cubic-bezier(.2,.8,.3,1)", fill: "forwards" })
    .finished.catch(() => {})
    .finally(() => {
      clone.remove();
      slotEl.style.opacity = "";
    });
}

// Ticks a rarity in the confirm step, unticking any other: one at a time. Clicking the ticked one unticks it.
function toggleRarity(i) {
  const m = state.match;
  if (!m?.checked) return;
  const was = m.checked.has(i);
  m.checked.clear();
  if (!was) m.checked.add(i);
  updateConfirm(root, m);
}

// Switches the confirm step to the set's other edition: the copies go in that collection, shown with its scans and
// the copies already in it. The ticks stay.
function switchEdition(ed) {
  const m = state.match;
  if (m?.mode !== "confirm") return;
  m.edition = ed;
  render();
}

// The ticked rarities' codes, in list order.
const tickedCodes = (m) => m.rarities.filter((_, i) => m.checked.has(i)).map((r) => r.code);

function clearConfirmPhoto(side) {
  const m = state.match;
  if ((m?.mode !== "confirm" && m?.mode !== "custom") || !m.photos?.[side]) return;
  confirmModal(`Remove ${side} photo?`, "You can take another one anytime.", "Remove", () => {
    if (state.match !== m || !m.photos?.[side]) return;
    URL.revokeObjectURL(m.photos[side].url);
    m.photos[side] = null;
    render();
  });
}

/** @typedef {{ file: any, url: string, ready: Promise<any>, scanned?: boolean, reading?: boolean, scanId?: string | null, read?: import("./api.js").Schemas["NumberRead"] | null }} QuickPhoto */
/** @returns {QuickPhoto} */
const newPhoto = (file) => ({ file, url: URL.createObjectURL(file), ready: compressPhoto(file) });

function clearConfirmPhotos(photos) {
  if (!photos) return;
  for (const side of ["front", "back"]) {
    if (photos[side]?.url) URL.revokeObjectURL(photos[side].url);
  }
}

function pickConfirmPhoto(side) {
  const m = state.match;
  if (m?.mode !== "confirm" && m?.mode !== "custom") return;
  capturePhoto((file) => setConfirmPhoto(m, side, file));
}

function setConfirmPhoto(m, side, file) {
  if (state.match !== m) return;
  if (m.photos[side]?.url) URL.revokeObjectURL(m.photos[side].url);
  m.photos[side] = newPhoto(file);
  render();
  if (side !== "front") return;
  readCustomName(m);
  if (!m.photos.back) backNext(() => pickConfirmPhoto("back"));
}

// After a front photo with no back yet, the camera opens again for the back where the browser still counts the
// moment as a tap (Android Chrome mostly). Where it doesn't (iPhone), nothing pops up: the Back slot is one tap away.
function backNext(take) {
  if (navigator.userActivation?.isActive) take();
}

async function uploadSelectedPhotos(copyId, photos) {
  if (!photos) return;
  const hasFront = Boolean(photos.front?.file);
  const hasBack = Boolean(photos.back?.file);
  if (hasFront) {
    const blob = await (photos.front.ready || photos.front.file);
    await uploadPhoto(copyId, "front", blob, { scanId: photos.front.scanId || null });
  }
  if (hasBack) {
    const blob = await (photos.back.ready || photos.back.file);
    await uploadPhoto(copyId, "back", blob);
  }
}

function takeScanned() {
  const photo = scanned;
  scanned = null;
  return photo;
}

// Ends a step that put nothing in: its photos go, but quick add's photo waits to be the front photo of the right card.
function releasePhotos(photos) {
  if (photos?.front?.scanned) {
    scanned = photos.front;
    photos.front = null;
  }
  clearConfirmPhotos(photos);
}

function dropScanned() {
  if (scanned?.url) URL.revokeObjectURL(scanned.url);
  scanned = null;
}

let activeSave = null;
function startSave() {
  let done;
  const p = new Promise((r) => { done = r; });
  activeSave = p;
  return () => {
    done();
    if (activeSave === p) activeSave = null;
  };
}

const SLOW_READ_MS = 4000;

// Photographs a card (or 3-shot tilt burst from the live camera) and reads its number + rarity.
function scanCard() {
  const fromView = state.view;
  if (fromView !== "add" && fromView !== "set" && fromView !== "collections") return;
  const fromListId = fromView === "set" ? (state.list?.list.id ?? null) : null;
  const fromEdition = fromView === "set" ? edition() : null;
  captureBurst(async (files) => {
    const file = files[0];
    if (!file || state.view !== fromView) return;
    dropScanned();
    const photo = { ...newPhoto(file), scanned: true, reading: true };
    scanned = photo;
    render();
    const slow = setTimeout(() => {
      if (scanned === photo && photo.reading) say("Still reading. The server is busy, so this can take a few seconds.");
    }, SLOW_READ_MS);
    say(files.length > 1 ? "Reading card & pooling 3 frames for foil…" : "Reading the number…");
    let found = null;
    let failed = null;
    try {
      const readyBlob = await photo.ready;
      const knownCodes = (state.binder?.languages || []).flatMap((lang) => lang.lists.map((l) => l.set_code)).filter(Boolean);
      const local = await tryLocalRead(readyBlob, knownCodes);
      if (local) {
        const quick = await lookupGet(`q=${encodeURIComponent(local.number)}`).catch(() => null);
        if (quick?.ok && quick.card.rarities.length <= 1) {
          if (!quick.list.has_editions) {
            found = { number: quick.card.number, read: null, rarities: null };
          } else if (local.edition !== null) {
            found = {
              number: quick.card.number,
              read: null,
              rarities: null,
              ...(local.edition === "first" ? { edition: "first" } : {}),
              ...(local.edition_score !== null ? { edition_score: local.edition_score } : {}),
            };
          }
        }
      }
      if (!found) {
        found = await readNumber(readyBlob, (id) => { photo.scanId = id; });
      }
      // A card that can only be one rarity has nothing left for the other frames to settle.
      const open = Object.values(found?.rarities || {}).filter((score) => score > 0).length !== 1;
      if (files.length > 1 && found?.number && found.rarities && open) {
        const extraBlobs = await Promise.all(files.slice(1).map((f) => compressPhoto(f)));
        const multi = await scoreRarityMulti([readyBlob, ...extraBlobs]).catch(() => null);
        if (multi?.rarities) {
          const allowed = Object.keys(found.rarities).filter((k) => found.rarities[k] > 0);
          if (allowed.length) {
            const masked = {};
            let sum = 0;
            for (const k of Object.keys(multi.rarities)) {
              const v = allowed.includes(k) ? multi.rarities[k] : 0;
              masked[k] = v;
              sum += v;
            }
            if (sum > 0) {
              for (const k of allowed) masked[k] = Math.round((masked[k] / sum) * 10000) / 10000;
              found.rarities = masked;
            }
          } else {
            found.rarities = multi.rarities;
          }
        }
      }
    } catch (err) {
      failed = err;
    }
    clearTimeout(slow);
    photo.reading = false;
    photo.read = found;
    if (activeSave) await activeSave;
    if (state.view !== fromView || scanned !== photo || state.match) return;
    render();
    const input = /** @type {HTMLInputElement | null} */ (document.getElementById("lookup"));
    if (failed) {
      say(failed.message, true);
    } else if (found.number) {
      if (input) input.value = found.number;
      // A card that says 1st Edition goes in that collection, wherever it was taken from.
      await lookUp(found.number, fromListId, null, found.edition || fromEdition || null, found);
    } else if (found.read) {
      if (input) {
        input.value = found.read;
        input.focus();
      }
      say("That number didn't match a card. Check it, then press Enter.", true);
    } else {
      say("Couldn't read the number. Get closer so the card fills the photo, or type it.", true);
    }
  });
}

// The + on Collections: quick add with the camera already open (it has to open inside the click). A click with a
// modifier key just follows the link.
function addByPhoto(e) {
  if (e.metaKey || e.ctrlKey || e.shiftKey) return;
  e.preventDefault();
  go("#/add");
  scanCard();
}

// Quick add, empty, shows the binder's last added card: drawn again once a binder fetched behind it arrives.
function binderArrived() {
  if (state.view === "add" && !state.match) render();
}

function refreshBinderAsync() {
  loadBinder().then(binderArrived).catch((err) => console.warn("binder refresh failed", err));
}

function openCustom() {
  const typed = /** @type {HTMLInputElement | null} */ (document.getElementById("lookup"))?.value?.trim() || "";
  state.match = {
    mode: "custom",
    name: typed,
    language: recall("iris.customLang") || "ko",
    number: "",
    rarity: "UR",
    photos: { front: takeScanned(), back: null },
  };
  say("");
  render();
  /** @type {HTMLElement | null} */ (root.querySelector(".custom-form input"))?.focus();
  readCustomName(state.match);
}

function updateCustomField(field, value) {
  if (state.match?.mode !== "custom") return;
  state.match[field] = value;
  if (field === "language") readCustomName(state.match);
}

// A Korean custom card's name, read off its front photo and put in the box in English. Only while the box is empty, so
// nothing typed is written over.
async function readCustomName(m) {
  const photo = m.photos.front;
  if (m.language !== "ko" || m.name.trim() || !photo || m.nameRead === photo) return;
  m.nameRead = photo;
  say("Reading the name…");
  let found = null;
  let failed = null;
  try {
    found = await readName(await photo.ready);
  } catch (err) {
    failed = err;
  }
  if (state.match !== m || m.photos.front !== photo) return;
  if (m.name.trim()) {
    say("");
    return;
  }
  m.name = found?.name || found?.read || "";
  if (m.name) render();
  if (failed) say(failed.message, true);
  else if (found.name) say("");
  else if (found.read) say("That name isn't on Yugipedia, so it's as printed. Check it, or type it in English.", true);
  else say("Couldn't read the name. Get closer so the card fills the photo, or type it.", true);
}

function cancelCustomCard() {
  if (state.match?.mode !== "custom") return;
  releasePhotos(state.match.photos);
  state.match = null;
  render();
}

async function saveCustomCard() {
  const m = state.match;
  if (m?.mode !== "custom") return;
  const name = m.name.trim();
  if (!name) return;
  const { language, number, rarity, photos } = m;
  const submitBtn = /** @type {HTMLButtonElement | null} */ (root.querySelector(".custom-form .put"));
  if (submitBtn) {
    submitBtn.disabled = true;
    submitBtn.textContent = "Adding…";
  }
  state.match = { mode: "saving" };
  const finishSave = startSave();
  try {
    const created = await customCardAdd({ name, language, number, rarity });
    await uploadSelectedPhotos(created.copy_id, photos);
    clearConfirmPhotos(photos);
    remember("iris.customLang", language);
    state.match = null;
    render();
    const input = /** @type {HTMLInputElement | null} */ (document.getElementById("lookup"));
    if (input) input.value = "";
    toast(`Added ${name}.`);
    refreshBinderAsync();
  } catch (err) {
    state.match = m;
    render();
    say(err.message, true);
  } finally {
    finishSave();
  }
}

// Adds one copy of each rarity to the collection (the set's copies of that edition). Returns the photo uploads still
// going (null when there are none): the server crops each, which takes a moment, so the caller picks whether
// to wait.
async function addCopies(listId, number, codes, ed, photos = null, guessed = null) {
  const ids = [];
  // The model's pick is only checked against a card put in as one rarity.
  const guessed_rarity = codes.length === 1 ? guessed : null;
  // What the front photo's read came back with goes in with the copy, so a card, rarity or edition changed here
  // counts as a wrong read: the number it read ("" for none), and its edition when it read this card and could tell.
  const read = photos?.front?.read;
  const key = (n) => n.toUpperCase().replaceAll("-", "");
  const guessed_number = read ? read.number || read.read || "" : undefined;
  const sameCard = read?.number && key(read.number) === key(number);
  const guessed_edition = sameCard && read.edition_score != null ? read.edition || "unlimited" : undefined;
  for (const rarity of codes) {
    const res = await copyAdd({ list_id: listId, number, rarity, edition: ed, guessed_rarity, guessed_edition, guessed_number });
    ids.push(res.copy_id);
  }
  if (!photos?.front?.file && !photos?.back?.file) return { uploads: null };
  // One copy's photos at a time, so several rarities don't all crop on the server at once. In an object,
  // or this async function would wait for them itself.
  return {
    uploads: (async () => {
      for (const id of ids) await uploadSelectedPhotos(id, photos);
    })(),
  };
}

// The binder is fetched now for the new card, and again once its photos (if any) are up.
function refreshAfterPutIn(uploads) {
  refreshBinderAsync();
  uploads?.then(refreshBinderAsync).catch((err) => toast(`The card went in, but its photo didn't: ${err.message}`));
}

// A set page shows the card as soon as it's in, then catches up once its photos are up. Anything else open by then
// (another card being confirmed) is left alone.
function reloadAfterUploads(uploads) {
  const reload = () => {
    const onSet = state.view === "set" || state.view === "collections";
    if (onSet && (!state.match || state.match.mode === "details")) return reloadSet();
    refreshBinderAsync();
  };
  uploads?.then(reload, async (err) => {
    toast(`The card went in, but its photo didn't: ${err.message}`);
    await reload();
  }).catch((err) => console.warn("set refresh failed", err));
}

async function putIn() {
  if (!state.match || state.match.mode !== "confirm") return;
  const { result, edition: ed, photos, guessed } = state.match;
  const codes = tickedCodes(state.match);
  if (!codes.length) return;
  const picEl = root.querySelector(".match .pic");
  const fromRect = picEl ? picEl.getBoundingClientRect() : null;
  const putBtn = /** @type {HTMLButtonElement | null} */ (root.querySelector(".match .put"));
  if (putBtn) {
    putBtn.disabled = true;
    putBtn.textContent = "Putting in…";
  }
  // A card photographed on quick add: on a phone the camera opens again for the next card, from this same tap (a
  // phone only opens it inside one). Closing the camera ends the run.
  const scanNext = state.view === "add" && photos?.front?.scanned && touch();
  state.match = { mode: "saving" };
  const finishSave = startSave();
  if (scanNext) scanCard();

  try {
    const { uploads } = await addCopies(result.list.id, result.card.number, codes, ed, photos, guessed);
    clearConfirmPhotos(photos);
    if (state.view === "add") {
      state.match = null;
      render();
      const input = /** @type {HTMLInputElement | null} */ (document.getElementById("lookup"));
      if (input) input.value = "";
      input?.focus({ preventScroll: true });
      refreshAfterPutIn(uploads);
      return;
    }
    if (state.view === "cards") {
      state.match = null;
      await fetchCards();
      render();
      refreshAfterPutIn(uploads);
      return;
    }
    [, state.list] = await Promise.all([loadBinder(), loadList(result.list.id, ed)]);
    state.match = null;
    const dest = collectionHash(result.list.id, ed);
    if (hash() !== dest) {
      skipRouteHash = dest;
      location.hash = dest;
    }
    render();
    document.getElementById("lookup")?.focus({ preventScroll: true });
    if (picEl && fromRect) flyToSlot(picEl, fromRect, result.card.number);
    reloadAfterUploads(uploads);
  } catch (err) {
    state.match = null;
    render();
    say(err.message, true);
  } finally {
    finishSave();
  }
}

async function notThisOne() {
  if (!state.match || state.match.mode !== "confirm") return;
  const { from, query, photos } = state.match;
  releasePhotos(photos);
  state.match = null;
  if (hash() !== from) {
    skipRouteHash = from;
    location.hash = from;
    await route();
  } else {
    render();
  }
  const input = /** @type {HTMLInputElement | null} */ (document.getElementById("lookup"));
  if (input) {
    input.value = query;
    input.focus();
    input.select();
  }
}

function detailsLargeUrl(m, side, copy = activeCopyFor(m)) {
  const file = detailsFile({ ...m, viewSide: side }, copy);
  return file ? pictureSrc(file, "large") : null;
}

let sideSeq = 0;

async function setViewSide(side) {
  const m = state.match;
  if (m?.mode !== "details") return;
  const seq = ++sideSeq;
  const url = detailsLargeUrl(m, side);
  if (url && !isLoaded(url)) {
    await waitForUrls([url], 120);
    if (state.match !== m || seq !== sideSeq) return;
  }
  m.viewSide = side;
  render({ popupOnly: true });
}

// Shows another copy of the rarity in the pop-up, on its front photo if it has one.
async function pickCopy(copyId) {
  const m = state.match;
  const copy = m?.mode === "details" && m.copyPhotos?.find((c) => c.id === copyId);
  if (!copy) return;
  const seq = ++sideSeq;
  const nextSide = copy.front_photo ? "front" : copy.back_photo ? "back" : "official";
  prefetchPhotos([copy.front_photo, copy.back_photo], "large");
  prefetchPhotos([copy.front_photo, copy.back_photo], "thumb");
  const want = [
    detailsLargeUrl(m, nextSide, copy),
    copy.front_photo ? photoSrc(copy.front_photo, "thumb") : null,
    copy.back_photo ? photoSrc(copy.back_photo, "thumb") : null,
  ].filter(Boolean);
  await waitForUrls(want, 120);
  if (state.match !== m || seq !== sideSeq) return;
  m.copyId = copyId;
  m.viewSide = nextSide;
  render({ popupOnly: true });
}

function toggleCopies() {
  const m = state.match;
  if (m?.mode !== "details") return;
  m.copiesOpen = !m.copiesOpen;
  render({ popupOnly: true });
}

function pickDetailsPhoto(copyId, side) {
  const m = state.match;
  if (m?.mode !== "details") return;
  capturePhoto((file) => saveDetailsPhoto(m, copyId, side, file));
}

async function saveDetailsPhoto(m, copyId, side, file) {
  const copy = m.copyPhotos?.find((c) => c.id === copyId);
  if (side === "front" && copy && !copy.back_photo) {
    backNext(() => pickDetailsPhoto(copyId, "back"));
  }
  try {
    const blob = await compressPhoto(file);
    const res = await uploadPhoto(copyId, side, blob);
    if (state.match !== m) return;
    const target = m.copyPhotos?.find((c) => c.id === copyId);
    if (target) target[`${side}_photo`] = res.filename;
    m.viewSide = side;
    render({ popupOnly: true });
  } catch (err) {
    say(err.message, true);
  }
}

function clearDetailsPhoto(copyId, side) {
  const m = state.match;
  if (m?.mode !== "details") return;
  confirmModal(`Remove ${side} photo?`, "This deletes the photo from this card.", "Remove", async () => {
    try {
      await photoDelete(copyId, side);
      if (state.match !== m) return;
      const target = m.copyPhotos?.find((c) => c.id === copyId);
      if (target) target[`${side}_photo`] = null;
      const hasOfficial = Boolean(officialFile(m.pocket.image));
      const other = side === "front" ? target?.back_photo : target?.front_photo;
      m.viewSide = hasOfficial ? "official" : other ? (side === "front" ? "back" : "front") : "official";
      render({ popupOnly: true });
    } catch (err) {
      say(err.message, true);
    }
  });
}

function prefetchAdjacentCards(match) {
  if (state.view === "cards" && match.cardList?.length > 1 && match.cardIndex >= 0) {
    for (const step of [-1, 1]) {
      const c = match.cardList[(match.cardIndex + step + match.cardList.length) % match.cardList.length];
      if (!c) continue;
      warmImg(c);
      loadList(c.list_id, c.edition).catch(() => {});
      warmCardDetails(c.list_id, c.number, c.edition);
    }
    return;
  }
  if (!state.list) return;
  const numbers = [...root.querySelectorAll(".grid .slot[data-number]")].map((s) => /** @type {HTMLElement} */ (s).dataset.number);
  const at = numbers.indexOf(match.pocket.number);
  if (at < 0 || numbers.length < 2) return;
  const listId = state.list.list.id;
  const ed = match.edition;
  for (const step of [-1, 1]) {
    const p = state.list.pockets.find((x) => x.number === numbers[(at + step + numbers.length) % numbers.length]);
    if (!p) continue;
    warmImg(p);
    warmCardDetails(listId, p.number, ed);
  }
}

function applyLookupResult(match, result, prefer) {
  if (!result?.ok) return;
  const rarities = result.card.rarities.length
    ? result.card.rarities
    : [{ code: "Unknown", name: "Rarity not listed", image: result.card.image }];
  for (const r of rarities) RARITY_NAMES[r.code] = r.name;
  match.rarities = rarities;
  const targetCode = prefer || match.pocket.rarity;
  const idx = rarities.findIndex((r) => r.code === targetCode);
  match.selected = idx >= 0 ? idx : 0;
  prefetchPictures(rarities.flatMap((r) => [r.image, r.image_first]));
}

function applyCopyPhotosResult(match, photoRes, prefer) {
  const pocket = match.pocket;
  match.copyPhotos = (photoRes?.copies || []).map((c) => ({ ...c }));
  match.copiesLoaded = true;
  const shownCode = match.rarities?.[match.selected]?.code || prefer || pocket.rarity;
  const allOfRarity = match.copyPhotos.filter((c) => c.rarity === shownCode).reverse();
  const firstCopy = allOfRarity[0] || null;
  if (firstCopy) prefetchPhotos([firstCopy.front_photo, firstCopy.back_photo], "large");
  prefetchPhotos(match.copyPhotos.flatMap((c) => [c.front_photo, c.back_photo]), "thumb");
  const hasOfficial = Boolean(officialFile(pocket.image));
  // A copy whose photo read disagrees with it opens on that copy and its photo, to check against.
  const flagged = match.copyPhotos.find((c) => c.read && c.rarity === shownCode);
  let active = firstCopy;
  if (flagged) {
    active = flagged;
    match.copyId = flagged.id;
    match.copiesOpen = true;
    match.viewSide = flagged.front_photo ? "front" : flagged.back_photo ? "back" : "official";
    prefetchPhotos([flagged.front_photo, flagged.back_photo], "large");
  } else if (!hasOfficial && firstCopy) {
    active = firstCopy;
    match.viewSide = active.front_photo ? "front" : active.back_photo ? "back" : "official";
  }
  return active;
}

async function openDetails(pocket, prefer = null, { stepped = false, mismatchOnly = false, cardList = null, cardIndex = -1 } = {}) {
  const listId = state.list.list.id;
  const ed = edition();
  const match = {
    mode: "details", listId, pocket, rarities: null, selected: 0, edition: ed, stepped, mismatchOnly,
    copyPhotos: [], copiesLoaded: false, viewSide: "official", hasEditions: Boolean(state.list.list.has_editions),
    showEdition: Boolean(state.list.list.edition_marked),
    cardList, cardIndex,
  };
  const cachedLook = cachedLookup(listId, pocket.number);
  const cachedPhotos = cachedCopyPhotos(listId, pocket.number, ed);
  if (cachedLook) applyLookupResult(match, cachedLook, prefer);
  if (cachedPhotos) applyCopyPhotosResult(match, cachedPhotos, prefer);
  warmImg(pocket);
  state.match = match;
  render({ popupOnly: true });
  // The cards either side wait for this one's photos, so they don't share the connection with them.
  const own = [pocket.front_photo, pocket.back_photo].filter(Boolean)
    .flatMap((f) => [photoSrc(f, "thumb"), photoSrc(f, "large")]);
  waitForUrls(own, 4000).then(() => {
    if (state.match === match) prefetchAdjacentCards(match);
  });
  if (cachedLook && cachedPhotos) return;
  try {
    const [photoRes, lookRes] = await Promise.all([
      cachedPhotos ? Promise.resolve(cachedPhotos) : loadCopyPhotos(listId, pocket.number, ed).catch(() => ({ copies: [] })),
      cachedLook ? Promise.resolve(cachedLook) : loadLookup(listId, pocket.number).catch(() => null),
    ]);
    if (state.match !== match) return;
    if (!cachedLook && lookRes) applyLookupResult(match, lookRes, prefer);
    let active = null;
    if (!cachedPhotos) active = applyCopyPhotosResult(match, photoRes, prefer);
    if (match.viewSide !== "official" && active) {
      const largeUrl = detailsLargeUrl(match, match.viewSide, active);
      if (largeUrl && !isLoaded(largeUrl)) await waitForUrls([largeUrl], 90);
      if (state.match !== match) return;
    }
    render({ popupOnly: true });
  } catch {
    // The pop-up still works without the rarity list.
  }
}

// Moves the pop-up to the card before (-1) or after (1) in the set's grid or All cards' filtered list, going round at the ends.
function stepCard(step) {
  const m = state.match;
  if (m?.mode !== "details") return;
  if (state.view === "cards" && m.cardList?.length > 1) {
    const nextIdx = (m.cardIndex + step + m.cardList.length) % m.cardList.length;
    const nextCard = m.cardList[nextIdx];
    if (nextCard) openCardHere(nextCard, { mismatchOnly: m.mismatchOnly, list: m.cardList, index: nextIdx, stepped: true });
    return;
  }
  if (!state.list) return;
  const numbers = [...root.querySelectorAll(".grid .slot[data-number]")].map((s) => /** @type {HTMLElement} */ (s).dataset.number);
  const at = numbers.indexOf(m.pocket.number);
  if (at < 0 || numbers.length < 2) return;
  const next = state.list.pockets.find((p) => p.number === numbers[(at + step + numbers.length) % numbers.length]);
  if (next) openDetails(next, null, { stepped: true });
}

// A sideways swipe across the pop-up moves to the card beside it, as the arrow keys do.
let swipeFrom = null;
document.addEventListener("touchstart", (e) => {
  swipeFrom = state.match?.mode === "details" && e.touches.length === 1 && /** @type {Element} */ (e.target).closest(".details")
    ? { x: e.touches[0].clientX, y: e.touches[0].clientY } : null;
}, { passive: true });
document.addEventListener("touchend", (e) => {
  if (!swipeFrom || state.match?.mode !== "details") return;
  const t = e.changedTouches[0];
  const dx = t.clientX - swipeFrom.x;
  const dy = t.clientY - swipeFrom.y;
  swipeFrom = null;
  if (Math.abs(dx) > 60 && Math.abs(dx) > 2 * Math.abs(dy)) stepCard(dx < 0 ? 1 : -1);
}, { passive: true });

// Shows one of the card's rarities in the pop-up (clicked in its list, or reached with the arrow keys).
function showOwned(code) {
  const i = state.match?.rarities?.findIndex((r) => r.code === code) ?? -1;
  if (i >= 0) selectDetailsRarity(i);
}

async function selectDetailsRarity(i) {
  if (state.match?.mode !== "details" || state.match.selected === i) return;
  const m = state.match;
  const seq = ++sideSeq;
  const chosen = m.rarities?.[i];
  const code = chosen?.code;
  const first = code && m.copyPhotos?.filter((c) => c.rarity === code).reverse()[0];
  if (first) warmImg(first);
  const scanFile = detailsFile({ ...m, selected: i, viewSide: "official" }, null);
  const scanUrl = scanFile ? pictureSrc(scanFile, "large") : null;
  if (scanUrl && !isLoaded(scanUrl)) {
    await waitForUrls([scanUrl], 90);
    if (state.match !== m || seq !== sideSeq) return;
  }
  m.selected = i;
  m.copyId = null;
  m.copiesOpen = false;
  m.viewSide = "official";
  render({ popupOnly: true });
}

// Re-reads the binder and the open set after a change, keeping an open card pop-up on the same card and rarity.
// A set left with no cards drops off the binder, so the page goes back to Collections.
async function reloadSet() {
  if (state.view === "cards" || state.view === "collections") await Promise.all([loadBinder(), fetchCards()]);
  else await loadBinder();
  if ((state.view === "set" || inPlace()) && state.list) {
    const { id, edition: ed } = state.list.list;
    if (!state.binder.languages.some((g) => g.lists.some((l) => l.id === id && l.edition === ed))) {
      state.match = null;
      state.list = null;
      // On a page of many sets the pop-up just closes; a set page has nothing left to show.
      if (inPlace()) render();
      else go("#/");
      return;
    }
    state.list = await loadList(id, ed, { fresh: true });
    if (state.match?.mode === "details") {
      const updated = state.list.pockets.find((p) => p.number === state.match.pocket.number);
      if (updated) {
        const photoRes = await loadCopyPhotos(id, updated.number, ed, { fresh: true });
        state.match = {
          ...state.match,
          pocket: updated,
          copyPhotos: (photoRes.copies || []).map((c) => ({ ...c })),
          copiesLoaded: true,
          viewSide: "official",
        };
      } else {
        state.match = null;
      }
    }
  }
  render();
}

// Takes out the selected copy (or the newest of that rarity when picked from the rarity menu), after asking.
function takeOut(pocket, code, copy = null) {
  if (!state.list || state.match?.mode !== "details") return;
  const what = `${shownNumber(pocket)} (${rarityName(code)})`;
  const hasPhotos = Boolean(copy?.front_photo || copy?.back_photo);
  const onEbay = Boolean(copy?.ebay && ["listing", "listed"].includes(copy.ebay.status));
  const detail = copy?.added_at ? `Added ${new Date(copy.added_at).toLocaleDateString("en-GB")}` : null;
  const msg = (detail ? `${detail}. ` : "")
    + (onEbay ? "Warning: this copy is currently listed on eBay. " : "")
    + (copy
      ? (hasPhotos ? "This removes this copy and deletes its photos. It can't be undone." : "This removes this copy. It can't be undone.")
      : "This removes one copy and deletes its photos. It can't be undone.");
  confirmModal(`Delete ${what}?`, msg, "Delete", async () => {
    try {
      const { id: listId, edition } = state.list.list;
      const { removed } = await copyRemove({
        list_id: listId,
        number: pocket.number,
        rarity: code,
        edition: /** @type {"first" | "unlimited"} */ (edition),
        ...(copy?.id ? { copy_id: copy.id } : {}),
      });
      await reloadSet();
      if (removed) toast(`Deleted ${what}.`);
    } catch (err) {
      say(err.message, true);
    }
  });
}

// The pencil in the pop-up: "Fix this copy" in place of the card, starting from the copy as it is.
function startFix(copy) {
  const m = state.match;
  if (m?.mode !== "details" || !state.list) return;
  m.fix = {
    copyId: copy.id, listId: state.list.list.id, rarity: copy.rarity, edition: copy.edition,
    card: null, q: "", found: [],
  };
  render({ popupOnly: true });
  /** @type {HTMLElement | null} */ (document.querySelector(".fix input"))?.focus({ preventScroll: true });
}

function endFix() {
  if (!state.match?.fix) return;
  state.match.fix = null;
  render({ popupOnly: true });
}

async function keepRead(copy) {
  if (!state.list || state.match?.mode !== "details") return;
  try {
    await copyReadChecked(copy.id);
    if (state.match.mismatchOnly) closeDetails();
    await reloadSet();
    toast("Kept as is — saved for AI training.");
  } catch (err) {
    say(err.message, true);
  }
}

// Saves "Fix this copy": the copy's new rarity, edition or card, together. A new edition moves it to that collection,
// so the pop-up then shows the card as it is left in this one; a new card closes it.
async function editCopy(copy, change) {
  if (!state.list || state.match?.mode !== "details") return;
  try {
    const edited = await copyEdit(copy.id, change);
    state.match.fix = null;
    if (change.card) {
      // Filed under the card it really is, so it's gone from this one's pop-up.
      closeDetails();
      await reloadSet();
      toast(`Moved to ${edited.number}.`);
      return;
    }
    await reloadSet();
    if (change.rarity && state.match?.mode === "details") showOwned(edited.rarity);
    toast(change.edition ? `Moved to ${editionName(edited.edition)}.` : `Changed to ${rarityName(edited.rarity)}.`);
  } catch (err) {
    say(err.message, true);
  }
}

// From the card's pop-up: on to the tick-a-rarity step for that card, with the rarity the pop-up showed ticked.
async function addOne(pocket, code) {
  if (!state.list || state.match?.mode !== "details") return;
  state.match = null;
  const { id, edition: ed } = state.list.list;
  if (inPlace()) state.list = null;
  await lookUp(pocket.number, id, code || null, ed);
}

async function toggleEmptyCollections(on) {
  setEmptyShown(on);
  render();
  try {
    await loadBinder();
    if (state.view === "settings") render();
  } catch (err) {
    say(err.message, true);
  }
}

function closeDetails() {
  if (state.match?.mode !== "details") return;
  state.match = null;
  if (inPlace()) state.list = null;
  render({ popupOnly: true });
}

// The rarity picked above a collection's cards, remembered per collection; null shows them all.
function rarityFilter() {
  return state.list ? rarityFor(state.list.list.id, edition()) : null;
}

function setMissingOnly(on) {
  if (!state.list) return;
  setMissingFor(state.list.list.id, edition(), on);
  render();
}

function setPlain(on) {
  if (!state.list) return;
  setPlainFor(state.list.list.id, edition(), on);
  render();
  /** @type {HTMLElement | null} */ (document.querySelector(".plain-switch .switch"))?.focus();
}

function setRarityFilter(code) {
  if (!state.list) return;
  setRarityFor(state.list.list.id, edition(), code);
  render();
}

// A card from a set Iris hasn't seen waits on Yugipedia for the set's list, so a lookup still going after this long
// says why.
const SLOW_LOOKUP_MS = 1200;

async function lookUp(raw, listId = null, prefer = null, ed = null, read = null) {
  if (!raw.trim()) return;
  say("Looking that up…");
  const why = "Fetching that set from Yugipedia. The first card from a new set takes a few seconds.";
  const slow = setTimeout(() => say(why), SLOW_LOOKUP_MS);
  const input = /** @type {HTMLInputElement | null} */ (document.getElementById("lookup"));
  try {
    const params = new URLSearchParams({ q: raw });
    if (listId) params.set("list_id", listId);
    else if (state.view === "set" && state.list) params.set("list_id", String(state.list.list.id));
    const result = await lookupGet(params).finally(() => clearTimeout(slow));
    if (!result.ok) {
      say(result.message, true);
      input?.select();
      return;
    }
    for (const r of result.card.rarities) RARITY_NAMES[r.code] = r.name;
    loadSetCodes();
    say("");
    const lst = result.list;
    // Inside one of the set's collections, the card goes in that one. From elsewhere it goes in Unlimited, or in the
    // only edition the set was printed in.
    const here = ed || (state.view === "set" && state.list?.list.id === lst.id ? edition() : null);
    await showConfirm(result, hash(), raw, prefer, here || lst.default_edition || "unlimited", read);
  } catch (err) {
    say(err.message, true);
    input?.select();
  }
}

const suggest = attachSuggest(root, {
  listId: () => (state.view === "set" && state.list ? state.list.list.id : null),
  onPick: (s) => lookUp(s.number, s.list_id),
});

window.addEventListener("hashchange", () => {
  // The photo viewer and confirm box sit outside the page, so going back would leave them up, locking the scroll.
  for (const overlay of document.querySelectorAll(OVERLAYS)) overlay.remove();
  if (skipRouteHash && hash() === skipRouteHash) {
    skipRouteHash = null;
    return;
  }
  skipRouteHash = null;
  route();
});

root.addEventListener("submit", (e) => {
  if (/** @type {HTMLElement} */ (e.target).id === "entry") {
    e.preventDefault();
    const input = /** @type {HTMLInputElement | null} */ ((/** @type {HTMLElement} */ (e.target)).querySelector("#lookup"));
    if (input) lookUp(input.value);
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "," && (e.metaKey || e.ctrlKey) && !e.altKey) {
    e.preventDefault();
    go("#/settings");
    return;
  }
  if (e.key === "Escape") {
    const overlay = document.querySelector(OVERLAYS);
    if (overlay) {
      e.preventDefault();
      overlay.remove();
      return;
    }
    if (state.match?.mode === "confirm") {
      e.preventDefault();
      notThisOne();
      return;
    }
    if (state.match?.fix) {
      e.preventDefault();
      endFix();
      return;
    }
    if (state.match?.mode === "details") {
      e.preventDefault();
      closeDetails();
      return;
    }
  }


  // In a card's pop-up, left and right go to the card before or after it; up and down step through its rarities.
  if (state.match?.fix && /^Arrow/.test(e.key)) return;
  if (state.match?.mode === "details" && /^Arrow(Left|Right)$/.test(e.key)) {
    if ((/** @type {Element} */ (e.target)).closest("input, textarea, select")) return;
    e.preventDefault();
    stepCard(e.key === "ArrowRight" ? 1 : -1);
    return;
  }
  if (state.match?.mode === "details" && /^Arrow(Up|Down)$/.test(e.key)) {
    const n = state.match.rarities?.length || 0;
    if (n < 2 || (/** @type {Element} */ (e.target)).closest("input, textarea, select")) return;
    e.preventDefault();
    // Steps down the pop-up's list of rarities, owned or not.
    const codes = detailsRows(state.match.pocket, state.match.rarities, rarityName).map((r) => r.code);
    if (codes.length < 2) return;
    const at = codes.indexOf(state.match.rarities[state.match.selected]?.code);
    const step = e.key === "ArrowDown" ? 1 : codes.length - 1;
    showOwned(codes[(Math.max(at, 0) + step) % codes.length]);
    return;
  }

  if (state.match?.mode === "confirm" && (/** @type {Element} */ (e.target)).closest(".match")) {
    const n = state.match.rarities.length;
    if (!n) return;
    if ((e.key === "Enter" || /^[1-9]$/.test(e.key)) && e.repeat) {
      e.preventDefault();
      return;
    }
    if (e.key === "Enter") {
      e.preventDefault();
      putIn();
    } else if (/^[1-9]$/.test(e.key) && Number(e.key) <= n) {
      e.preventDefault();
      selectRarity(Number(e.key) - 1);
      toggleRarity(Number(e.key) - 1);
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      // The arrows move the tick itself, not only the picture.
      const i = (state.match.selected + (e.key === "ArrowDown" ? 1 : n - 1)) % n;
      state.match.selected = i;
      state.match.checked = new Set([i]);
      updateConfirm(root, state.match);
    }
  }
});

// Reload stale SPA tabs when a new /v/<version>/ deploy is live, unless a popup or lookup input is active.
const loadedVersion = new URL(import.meta.url).pathname.match(/^\/v\/(\w+)\//)?.[1];
document.addEventListener("visibilitychange", async () => {
  if (document.hidden || !loadedVersion) return;
  if (state.match || document.querySelector(OVERLAYS) || /** @type {HTMLInputElement | null} */ (document.getElementById("lookup"))?.value) return;
  const now = await getVersion();
  if (now && now !== loadedVersion) location.reload();
});

(async function start() {
  const binder = loadBinder().then(binderArrived);
  try {
    await route();
    await binder;
  } catch (err) {
    render();
    say(err.message, true);
  }
})();
