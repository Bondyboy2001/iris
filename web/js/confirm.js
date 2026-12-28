import { editionName, LANGUAGES } from "./collections.js";
import { cameraIcon, el, picture, scanFor, trashIcon, zoomablePic } from "./dom.js";
import { foiled } from "./foil.js";

const CUSTOM_RARITIES = [
  ["UR", "Ultra rare"], ["ScR", "Secret rare"], ["SR", "Super rare"], ["R", "Rare"], ["C", "Common"],
  ["GUR", "Gold rare"], ["PGR", "Premium gold rare"], ["PScR", "Prismatic secret rare"],
  ["UtR", "Ultimate rare"], ["QCScR", "Quarter century secret rare"], ["GR", "Ghost rare"],
  ["StR", "Starlight rare"], ["Unknown", "Other / Not listed"],
];

export function confirmMatch(match, handlers) {
  const { result, rarities, selected, checked, edition, photos = {}, fromPhoto = false, odds = null, firstOdds = null } = match;
  const { onSelect, onToggle, onConfirm, onEdition, onCancel, onPhotoPick, onPhotoClear } = handlers;
  const { card } = result;
  const switcher = !(onEdition && result.list.has_editions) ? null
    : fromPhoto ? editionTiles(edition, onEdition, firstOdds) : editionSwitch(edition, onEdition);
  const ticks = checklist(rarities, selected, checked, card.owned[edition], { onSelect, onToggle }, odds);

  const pictures = el("div", { class: onPhotoPick ? "m-pics with-photos" : "m-pics" },
    officialScan(card, rarities[selected], edition),
    onPhotoPick ? photoCardSlot("front", "Front", photos?.front, onPhotoPick, onPhotoClear) : null,
    onPhotoPick ? photoCardSlot("back", "Back", photos?.back, onPhotoPick, onPhotoClear) : null);

  return el("section", { class: "match", tabindex: "-1", "aria-label": card.name },
    pictures,
    el("div", {},
      el("h2", {}, card.name),
      switcher,
      ticks,
      putInButton(checked.size, onConfirm),
      notThisButton(onCancel)));
}

export function customCardForm(match, handlers) {
  const { name, language, number, rarity, photos = {} } = match;
  const { onChange, onPhotoPick, onPhotoClear, onSubmit, onCancel } = handlers;
  const pictures = el("div", { class: "m-pics with-photos custom-pics" },
    photoCardSlot("front", "Front", photos.front, onPhotoPick, onPhotoClear),
    photoCardSlot("back", "Back", photos.back, onPhotoPick, onPhotoClear));
  const field = (label, control) => el("label", { class: "c-field" },
    el("span", { class: "c-label" }, label), control);
  const langSelect = el("select", {
    value: language,
    onchange: (e) => onChange("language", e.target.value),
  }, LANGUAGES.map(([code, title]) => el("option", { value: code, selected: code === language }, title)));
  const raritySelect = el("select", {
    value: rarity,
    onchange: (e) => onChange("rarity", e.target.value),
  }, CUSTOM_RARITIES.map(([code, title]) => el("option", { value: code, selected: code === rarity }, title)));
  const form = el("form", {
    class: "custom-form",
    onsubmit: (e) => { e.preventDefault(); onSubmit(); },
  },
  el("h2", {}, "Custom card"),
  field("Card name", el("input", {
    type: "text", required: true, placeholder: "e.g. Slifer the Sky Dragon", value: name,
    oninput: (e) => onChange("name", e.target.value),
  })),
  field("Language", langSelect),
  field("Label (optional)", el("input", {
    type: "text", placeholder: "e.g. Replica, Promo", value: number,
    oninput: (e) => onChange("number", e.target.value),
  })),
  field("Rarity", raritySelect),
  el("button", { type: "submit", class: "btn primary put" }, "Add custom card"),
  el("button", { type: "button", class: "not-this", onclick: onCancel }, "Cancel"));
  return el("section", { class: "match", tabindex: "-1", "aria-label": "Add custom card" }, pictures, form);
}

export function updateConfirm(root, { result, rarities, selected, checked, edition }) {
  const panel = root.querySelector(".match");
  if (!panel || !rarities.length) return;
  panel.querySelectorAll(".check-row").forEach((row, i) => {
    row.classList.toggle("showing", i === selected);
    row.setAttribute("aria-checked", String(checked.has(i)));
  });
  const put = panel.querySelector(".put");
  put.textContent = putInLabel(checked.size);
  put.classList.toggle("none", !checked.size);
  syncPicture(panel, scanFor(rarities[selected], edition) || result.card.image, result.card.name, rarities[selected]?.code);
}

function photoCardSlot(side, label, picked, onPick, onClear) {
  if (picked?.url) {
    return el("figure", { class: "photo-card-fig" },
      el("div", { class: "pic photo-card has-photo" },
        el("button", { type: "button", class: "photo-card-hit", title: `Retake ${label.toLowerCase()} photo`,
          "aria-label": `Retake ${label.toLowerCase()} photo`, onclick: () => onPick(side) },
          el("img", { src: picked.url, alt: `${label} photo` })),
        el("button", { type: "button", class: "photo-card-x", "aria-label": `Remove ${label.toLowerCase()} photo`,
          title: `Remove ${label.toLowerCase()} photo`, onclick: () => onClear(side) }, trashIcon())),
      el("figcaption", {}, `${label} ✓`));
  }
  return el("figure", { class: "photo-card-fig" },
    el("button", { type: "button", class: "pic photo-card cam", onclick: () => onPick(side) },
      cameraIcon(), el("span", {}, label)),
    el("figcaption", {}, "Optional"));
}

function officialScan(card, rarity, edition) {
  const file = scanFor(rarity, edition) || card.image;
  const pic = zoomablePic(
    el("div", { class: "pic", "data-file": file || "" }, picture(file, "large", card.name)),
    card.name,
  );
  return el("figure", { class: "scan" }, foiled(pic, rarity?.code), el("figcaption", {}, "Official scan"));
}

function notThisButton(onCancel) {
  if (!onCancel) return null;
  return el("button", { type: "button", class: "not-this", title: "Not this one (Esc)", onclick: onCancel }, "Not this one");
}

function editionSwitch(edition, onEdition) {
  const chip = (ed) => el("button", { type: "button", class: "tab", role: "radio", "aria-checked": String(edition === ed),
    onclick: () => { if (edition !== ed) onEdition(ed); } }, editionName(ed));
  return el("div", { class: "r-tabs ed-switch", role: "radiogroup", "aria-label": "Edition" }, chip("unlimited"), chip("first"));
}

function editionTiles(edition, onEdition, firstOdds) {
  const tile = (ed, p) => el("button", {
    type: "button", class: "ed-tile", role: "radio", "aria-checked": String(edition === ed),
    style: p === null ? null : `--p: ${p}`, onclick: () => { if (edition !== ed) onEdition(ed); },
  },
  el("span", { class: "tick", "aria-hidden": "true" }),
  el("span", { class: "name" }, editionName(ed)),
  p === null ? null : el("span", { class: "pct" }, percent(p)));
  return el("div", { class: "ed-tiles ed-switch", role: "radiogroup", "aria-label": "Edition" },
    tile("unlimited", firstOdds === null ? null : 1 - firstOdds), tile("first", firstOdds));
}

const percent = (p) => (p < 0.005 ? "<1%" : `${Math.round(p * 100)}%`);

function checklist(rarities, selected, checked, owned, { onSelect, onToggle }, odds = null) {
  const back = () => { const [ticked] = checked; if (ticked !== undefined) onSelect(ticked); };
  return el("div", { class: odds ? "checklist odds" : "checklist", role: "radiogroup", "aria-label": "Rarities", onmouseleave: back },
    rarities.map((r, i) => el("button", {
      type: "button",
      class: i === selected ? "check-row showing" : "check-row",
      role: "radio",
      "aria-checked": String(checked.has(i)),
      style: odds ? `--p: ${odds[r.code] ?? 0}` : null,
      onmouseenter: () => onSelect(i),
      onclick: () => { onSelect(i); onToggle(i); },
    },
    el("span", { class: "tick", "aria-hidden": "true" }),
    el("span", { class: "name" }, r.name),
    owned?.[r.code] ? el("span", { class: "n" }, `×${owned[r.code]}`) : null,
    odds && r.code in odds ? el("span", { class: "pct" }, percent(odds[r.code])) : null)));
}

function putInButton(count, onClick) {
  return el("button", { type: "button", class: count ? "btn primary put" : "btn primary put none", onclick: onClick },
    putInLabel(count));
}

const putInLabel = (count) => (count === 0 ? "Tick a rarity" : count === 1 ? "Put it in" : `Put ${count} in`);

function syncPicture(panel, file, name, code) {
  const pic = panel.querySelector(".pic");
  if (pic && (pic.dataset.file !== (file || "") || pic.dataset.code !== (code || ""))) {
    pic.dataset.file = file || "";
    pic.replaceChildren(picture(file || null, "large", name));
    foiled(pic, code);
  }
}
