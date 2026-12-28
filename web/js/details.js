import { suggestGet } from "./api.js";
import { editionName, editionShort } from "./collections.js";
import {
  cameraIcon, closeIcon, el, haveIcon, icon, linkIcon,
  officialFile, PHOTO, photoSrc, picture, pictureSrc, plusIcon, prefetchUrl, scanFor,
  shownNumber, trashIcon, zoomablePic,
} from "./dom.js";
import { ebayCopyPanel } from "./ebay.js";
import { foiled } from "./foil.js";

export const readLabel = ({ number, rarity, edition }, rarityName = (r) => r) =>
  number || (rarity ? rarityName(rarity) : editionShort(edition));

function previewCopy({ rarity, front_photo, back_photo }, shownCode) {
  return shownCode === rarity && (front_photo || back_photo) ? { id: null, front_photo, back_photo } : null;
}

function rarityCopiesFor(match) {
  const shownCode = match.rarities?.[match.selected]?.code || match.pocket.rarity;
  // Oldest first so "Copy 1" stays the same copy as more go in.
  const allOfRarity = (match.copyPhotos || []).filter((c) => c.rarity === shownCode).reverse();
  const flaggedOfRarity = match.mismatchOnly ? allOfRarity.filter((c) => c.read) : [];
  const ofRarity = flaggedOfRarity.length ? flaggedOfRarity : allOfRarity;
  const activeCopy = ofRarity.find((c) => c.id === match.copyId) || ofRarity[0] || null;
  return { shownCode, ofRarity, flaggedOfRarity, activeCopy };
}

export function activeCopyFor(match) {
  const { shownCode, activeCopy } = rarityCopiesFor(match);
  return activeCopy || (match.copiesLoaded ? null : previewCopy(match.pocket, shownCode));
}

export function detailsFile(match, copy = activeCopyFor(match)) {
  if (match.viewSide === "front" && copy?.front_photo) return PHOTO + copy.front_photo;
  if (match.viewSide === "back" && copy?.back_photo) return PHOTO + copy.back_photo;
  const chosen = match.rarities?.[match.selected];
  const official = (chosen && scanFor(chosen, match.edition)) || officialFile(match.pocket.image);
  if (official) return official;
  const fallback = copy?.front_photo || copy?.back_photo;
  return fallback ? PHOTO + fallback : null;
}

function ebayUrl(number, rarityName, buy = false) {
  const params = new URLSearchParams({ _nkw: rarityName ? `${number} ${rarityName}` : number });
  if (buy) params.set("_sop", "15");
  else { params.set("LH_Sold", "1"); params.set("LH_Complete", "1"); }
  return `https://www.ebay.co.uk/sch/i.html?${params}`;
}

function popup(cls, label, tools, onClose, onStep, ...body) {
  return el("div", { class: "backdrop", onclick: (e) => { if (e.target === e.currentTarget) onClose(); } },
    el("section", { class: `match details ${cls}`, tabindex: "-1", role: "dialog", "aria-modal": "true", "aria-label": label },
      onStep ? el("div", { class: "card-nav" },
        el("button", { type: "button", class: "icon", "aria-label": "Previous card", title: "Previous card (←)",
          onclick: () => onStep(-1) }, icon('<path d="M15 5l-7 7 7 7"/>')),
        el("button", { type: "button", class: "icon", "aria-label": "Next card", title: "Next card (→)",
          onclick: () => onStep(1) }, icon('<path d="M9 5l7 7-7 7"/>'))) : null,
      el("div", { class: "tools" }, tools,
        el("button", { type: "button", class: "icon close", "aria-label": "Close", title: "Close (Esc)", onclick: onClose }, closeIcon())),
      ...body));
}

export function detailsMatch(
  match,
  rarityName,
  { onTakeOut, onAdd, onClose, onStep, onShow, onViewSide, onDetailsPhoto, onDetailsPhotoClear, onEditCopy,
    onFix, onFixBack, onPickCopy, onToggleCopies, onKeepRead, onRedraw = null, collection = null },
) {
  const {
    pocket, rarities, selected, edition, viewSide = "official", hasEditions = false,
    showEdition = false, copiesOpen = false, fix = null, copiesLoaded = false,
  } = match;
  const entries = copyKinds(pocket);
  const missing = !entries.length;
  const many = entries.length > 1;
  const chosen = rarities?.[selected];
  const { shownCode, ofRarity, flaggedOfRarity, activeCopy } = rarityCopiesFor(match);
  const menu = many
    ? el("div", { class: "trash-menu", role: "menu", hidden: true },
        el("p", {}, "Take one out"),
        entries.map(({ code, n }) => el("button", { type: "button", role: "menuitem",
          onclick: () => onTakeOut(pocket, code, code === shownCode ? activeCopy : null) },
          el("span", {}, rarityName(code)),
          el("span", { class: "n" }, `×${n}`))))
    : null;
  const trash = missing ? null : el("button", {
    type: "button", class: "icon trash", "aria-label": "Take one out", title: "Take one out",
    "aria-haspopup": many ? "menu" : null,
    onclick: () => (many ? (menu.hidden = !menu.hidden) : onTakeOut(pocket, entries[0].code, activeCopy)),
  }, trashIcon());
  const official = officialFile(detailsFile({ ...match, viewSide: "official" }, null));
  const expandable = Boolean(onPickCopy) && (ofRarity.length > 1 || flaggedOfRarity.length > 0);
  const photoCopy = activeCopy || (copiesLoaded ? null : previewCopy(pocket, shownCode));
  const fallbackPhoto = !official ? (photoCopy?.front_photo || photoCopy?.back_photo || null) : null;
  const userPhoto = viewSide === "front" ? photoCopy?.front_photo : viewSide === "back" ? photoCopy?.back_photo : fallbackPhoto;
  const picEl = zoomablePic(
    userPhoto
      ? el("div", { class: "pic user-pic", "data-file": userPhoto },
          picture(PHOTO + userPhoto, "large", `${pocket.name} (${viewSide})`, { priority: "high" }))
      : foiled(el("div", { class: missing ? "pic missing" : "pic", "data-file": official || "" },
          picture(official, "large", pocket.name, { priority: "high" })), shownCode),
    pocket.name,
  );
  const addText = addLabel(pocket, chosen);
  const addBtn = el("button", {
    type: "button", class: "icon add-one", "aria-label": addText, title: addText,
    onclick: () => onAdd(pocket, rarities?.[selected]?.code || pocket.rarity),
  }, plusIcon());
  const rows = detailsRows(pocket, rarities, rarityName);
  if (fix && activeCopy?.id === fix.copyId) {
    return popup("fixing", `Fix ${pocket.name}`, [], onClose, null,
      fixView({ ...activeCopy, number: pocket.number, name: pocket.name }, official, rarities, hasEditions, fix, rarityName,
        { onBack: onFixBack, onSave: onEditCopy }));
  }
  const edit = !missing && activeCopy && onFix
    ? el("button", { type: "button", class: "icon edit-copy", "aria-label": "Fix this copy", title: "Fix this copy",
        onclick: () => onFix(activeCopy) }, icon('<path d="M4 20h4L19 9a2.8 2.8 0 0 0-4-4L4 16v4z"/><path d="M13.5 6.5l4 4"/>'))
    : null;
  const tag = pocket.label || (showEdition && editionName(edition));
  const openCopies = expandable && copiesOpen ? copyList(ofRarity, activeCopy, onPickCopy, rarityName) : null;
  return popup("", pocket.name, [
    edit,
    addBtn,
    missing ? null : el("div", { class: "trash-wrap" }, trash, menu),
  ], onClose, onStep,
    el("div", { class: "d-media" },
      !missing && photoCopy && onViewSide
        ? photoThumbs(official, photoCopy, userPhoto ? viewSide : "official", onViewSide, onDetailsPhoto)
        : null,
      el("div", { class: "pic-wrap" }, picEl,
        userPhoto && activeCopy ? photoMenu(activeCopy, viewSide, onDetailsPhoto, onDetailsPhotoClear) : null)),
    el("div", { class: "d-info" },
      el("h2", {}, pocket.name),
      el("p", { class: "num" }, collection
        ? el("a", { href: collection.href, title: `Open ${collection.name}`, onclick: collection.onOpen }, shownNumber(pocket))
        : shownNumber(pocket),
        tag ? ` · ${tag}` : null),
      rows.length ? el("div", { class: "chips have", role: "group", "aria-label": "Rarities" }, rows.map(({ code, name, n }) => {
        const showing = shownCode === code;
        const fold = showing && expandable;
        return el("button", { type: "button", class: `chip${showing ? " showing" : ""}${n ? " owned" : ""}`,
          "data-code": code, "aria-pressed": String(showing),
          "aria-expanded": fold ? String(copiesOpen) : null,
          "aria-label": `${name}, ${n ? `you have ${n}` : "not collected"}`,
          onclick: () => (fold ? onToggleCopies() : onShow(code)) },
          n ? haveIcon() : null, el("span", {}, name), n ? el("strong", {}, `×${n}`) : null);
      })) : null,
      openCopies,
      activeCopy?.read && onKeepRead ? el("div", { class: "read-note" },
        el("p", {}, `Photo read says ${readLabel(activeCopy.read, rarityName)}`),
        el("div", { class: "read-note-actions" },
          el("button", { type: "button", class: "btn", onclick: () => onKeepRead(activeCopy) }, "AI is wrong"),
          onFix ? el("button", { type: "button", class: "btn primary", onclick: () => onFix(activeCopy) }, "Fix copy") : null))
        : null,
      el("div", { class: "d-actions" },
        !missing && activeCopy && onRedraw ? ebayCopyPanel(activeCopy, onRedraw) : null,
        el("a", { class: "btn center ebay", href: detailsEbay(pocket, chosen, rarities, rarityName), target: "_blank", rel: "noopener",
          "aria-label": ebayLabel(pocket, chosen), title: ebayLabel(pocket, chosen) },
          linkIcon(), el("span", { class: "ebay-text" }, ebayLabel(pocket, chosen))))));
}

function fixView(copy, official, rarities, hasEditions, fix, rarityName, { onBack, onSave }) {
  const ownCodes = rarities?.length ? rarities.map((r) => r.code) : [copy.rarity];
  const codesFor = () => {
    const codes = fix.card ? (fix.card.rarities.length ? [...fix.card.rarities] : ["Unknown"]) : [...ownCodes];
    if (!fix.card && !codes.includes(copy.rarity)) codes.push(copy.rarity);
    return codes;
  };
  const rarityBox = el("div", { class: "chips", role: "radiogroup", "aria-label": "Rarity" });
  const editionBox = hasEditions ? el("div", { class: "seg-pick", role: "radiogroup", "aria-label": "Edition" }) : null;
  const found = el("ul", { class: "fix-found", "aria-label": "Matching cards" });
  const said = el("p", { class: "fix-said", "aria-live": "polite" });
  const save = el("button", { type: "submit", class: "btn primary" }, "Save");
  let seq = 0;

  const radio = (label, on, pick) => el("button", {
    type: "button", role: "radio", "aria-checked": String(on), class: on ? "on" : null, onclick: pick }, label);

  function draw() {
    const codes = codesFor();
    if (!codes.includes(fix.rarity)) fix.rarity = codes.includes(copy.rarity) ? copy.rarity : codes[0];
    rarityBox.replaceChildren(...codes.map((code) =>
      radio(rarityName(code), code === fix.rarity, () => { fix.rarity = code; draw(); })));
    editionBox?.replaceChildren(...["unlimited", "first"].map((ed) =>
      radio(editionName(ed), ed === fix.edition, () => { fix.edition = ed; draw(); })));
    const shown = fix.card && !fix.found.some((s) => same(s, fix.card)) ? [fix.card, ...fix.found] : fix.found;
    found.replaceChildren(...shown.slice(0, 5).map((s) => {
      const on = Boolean(fix.card) && same(s, fix.card);
      return el("li", {}, el("button", {
        type: "button", class: on ? "on" : null, "aria-pressed": String(on),
        onclick: () => { fix.card = on ? null : s; draw(); },
      },
        el("span", { class: "thumb" }, picture(s.image, "thumb", "", { lazy: false })),
        el("span", { class: "text" }, el("strong", {}, s.number), el("span", {}, s.name)),
        on ? haveIcon() : null));
    }));
    if (fix.q.trim() && !shown.length) found.replaceChildren(el("li", { class: "none" }, "No card matches that."));
    const changes = [
      fix.card && [copy.name, fix.card.name === copy.name ? fix.card.number : fix.card.name],
      fix.rarity !== copy.rarity && [rarityName(copy.rarity), rarityName(fix.rarity)],
      fix.edition !== copy.edition && [editionName(copy.edition), editionName(fix.edition)],
    ].filter(Boolean);
    said.replaceChildren(...changes.flatMap(([from, to], n) =>
      [n ? " · " : "", el("s", {}, from), " → ", el("strong", {}, to)]));
    said.hidden = !changes.length;
    save.disabled = !changes.length;
  }

  const same = (a, b) => a.list_id === b.list_id && a.number === b.number;
  const notThis = (s) => !(s.list_id === fix.listId && s.number === copy.number);
  async function search(q) {
    fix.q = q;
    const mine = ++seq;
    if (!q.trim()) { fix.found = []; draw(); return; }
    const params = new URLSearchParams({ q: q.trim() });
    if (fix.listId) params.set("list_id", fix.listId);
    try {
      const res = await suggestGet(params);
      if (mine !== seq) return;
      fix.found = res.suggestions.filter(notThis);
      draw();
    } catch {
      // Offline for a moment: the next keystroke asks again.
    }
  }

  const input = el("input", {
    type: "search", value: fix.q, placeholder: "Number or name", "aria-label": "Search for the card it really is",
    autocomplete: "off", autocapitalize: "characters", spellcheck: "false",
    oninput: (e) => search(e.target.value),
  });
  draw();
  return el("form", { class: "fix", onsubmit: (e) => {
    e.preventDefault();
    if (save.disabled) return;
    const change = {
      ...(fix.card && { card: fix.card.number, card_list_id: fix.card.list_id }),
      ...(fix.rarity !== copy.rarity && { rarity: fix.rarity }),
      ...(fix.edition !== copy.edition && { edition: fix.edition }),
    };
    onSave(copy, change);
  } },
    el("header", { class: "fix-head" },
      el("button", { type: "button", class: "icon", "aria-label": "Back to the card", title: "Back (Esc)", onclick: onBack },
        icon('<path d="M15 5l-7 7 7 7"/>')),
      el("span", { class: "thumb" }, picture(official, "thumb", "", { lazy: false })),
      el("span", { class: "text" }, el("strong", {}, "Fix this copy"), el("span", {}, `${copy.number} · ${copy.name}`))),
    el("div", { class: "fix-body" },
      el("section", {}, el("p", { class: "fix-label" }, "Rarity"), rarityBox),
      editionBox ? el("section", {}, el("p", { class: "fix-label" }, "Edition"), editionBox) : null,
      el("section", {}, el("p", { class: "fix-label" }, "Wrong card?"),
        el("div", { class: "fix-search" }, input), found)),
    el("footer", { class: "fix-foot" }, said, save));
}

function photoThumbs(official, copy, viewSide, onViewSide, onPick) {
  const files = { official, front: copy.front_photo, back: copy.back_photo };
  const thumb = (side, label) => {
    const active = viewSide === side;
    const file = files[side];
    const empty = side !== "official" && !file;
    const what = empty ? `Add ${label.toLowerCase()} photo` : label;
    const warmSide = () => {
      if (empty || !file) return;
      prefetchUrl(side === "official" ? pictureSrc(file, "large") : photoSrc(file, "large"));
    };
    return el("button", {
      type: "button", class: `thumb${active ? " on" : ""}${empty ? " empty" : ""}`, "data-side": side,
      role: "tab", "aria-selected": String(active), "aria-label": what, title: what,
      onpointerenter: warmSide, onpointerdown: warmSide,
      onclick: () => (empty ? copy.id && onPick(copy.id, side) : onViewSide(side)),
    }, empty
      ? [cameraIcon(), el("span", {}, label)]
      : picture(side === "official" ? file : PHOTO + file, "thumb", "", { lazy: false }));
  };
  return el("div", { class: "d-thumbs", role: "tablist", "aria-label": "Card photos" },
    official ? thumb("official", "Official") : null,
    thumb("front", "Front"),
    thumb("back", "Back"));
}

const addedOn = (c) => (c.added_at ? new Date(c.added_at).toLocaleDateString("en-GB") : "Unknown date");

function copyList(copies, active, onPick, rarityName) {
  return el("ul", { class: "copies", "aria-label": "Copies" }, copies.map((c) => el("li", {},
    el("button", { type: "button", class: c === active ? "copy-row on" : "copy-row", "aria-pressed": String(c === active),
      onclick: () => onPick(c.id) },
      el("span", {}, addedOn(c)),
      c.read ? el("span", { class: "copy-read" }, `→ ${readLabel(c.read, rarityName)}`) : null))));
}

function photoMenu(copy, side, onPick, onClear) {
  const menu = el("div", { class: "trash-menu photo-menu", role: "menu", hidden: true },
    el("button", { type: "button", role: "menuitem", onclick: () => { menu.hidden = true; onPick(copy.id, side); } },
      cameraIcon(), el("span", {}, "Retake photo")),
    el("button", { type: "button", role: "menuitem", class: "danger", onclick: () => { menu.hidden = true; onClear(copy.id, side); } },
      trashIcon(), el("span", {}, "Remove photo")));
  const toggle = el("button", {
    type: "button", class: "photo-more", "aria-label": `${side} photo options`, title: "Photo options",
    "aria-haspopup": "menu", onclick: (e) => {
      e.stopPropagation();
      menu.hidden = !menu.hidden;
      if (!menu.hidden) document.addEventListener("click", () => { menu.hidden = true; }, { once: true });
    },
  }, icon('<circle cx="5" cy="12" r="1.4"/><circle cx="12" cy="12" r="1.4"/><circle cx="19" cy="12" r="1.4"/>'));
  return el("div", { class: "photo-more-wrap" }, toggle, menu);
}

export function detailsRows(pocket, rarities, rarityName) {
  const owned = pocket.owned;
  const known = rarities || (pocket.rarities || []).map((code) => ({ code, name: rarityName(code) }));
  const rows = known.filter((r) => r.code !== "Unknown" || owned.Unknown)
    .map((r) => ({ code: r.code, name: r.name, n: owned[r.code] || 0 }));
  for (const [code, n] of Object.entries(owned)) {
    if (!rows.some((r) => r.code === code)) rows.push({ code, name: rarityName(code), n });
  }
  return rows;
}

const copyKinds = (pocket) => Object.entries(pocket.owned).map(([code, n]) => ({ code, n }));
const missingShown = (pocket, chosen) => !(pocket.owned[chosen?.code || pocket.rarity] > 0);
const detailsEbay = (pocket, chosen, rarities, rarityName) =>
  ebayUrl(pocket.number,
    (rarities || pocket.rarities || []).length > 1
      ? chosen ? chosen.name : pocket.rarity ? rarityName(pocket.rarity) : null
      : null,
    missingShown(pocket, chosen));
const addLabel = (pocket, chosen) => (missingShown(pocket, chosen) ? "Add to collection" : "Add one more");
const ebayLabel = (pocket, chosen) => (missingShown(pocket, chosen) ? "Buy on eBay" : "See sold prices on eBay");
