import { el, numberForm, picture, shownNumber, warmImg } from "./dom.js";
import { foiled } from "./foil.js";
import { editionName } from "./collections.js";

// The quick-add page: just the number box in the middle of the page. A card goes in without leaving it, ready for the
// next one from any set. Above the box sit the last 10 cards that went in, newest on the left, whichever sets
// they're in. popup: a card's pop-up shown over the page (one of the last added, opened without leaving it).
export function renderAdd(root, {
  match = null, popup = null, recent = [], rarityName = (c) => c, onLast = () => {}, onWarm = null, onCustom = () => {},
  onScan = null, scanning = false,
} = {}) {
  root.replaceChildren(el("div", { class: "add" },
    el("header", { class: "s-head" }, el("a", { class: "back", href: "#/" }, "Collections")),
    el("div", { class: "add-main" },
      match ? null : lastAdded(recent, rarityName, onLast, onWarm),
      numberForm({ onScan, scanning }),
      match ? null : el(
        "button", { type: "button", class: "custom-link", onclick: onCustom }, "No code? Add custom card",
      ),
      match ? el("div", { class: "match-wrap" }, match) : null),
    popup ? el("div", { class: "match-wrap" }, popup) : null));
}

// A row of cards under one label; clicking one opens its pop-up over the page.
function lastAdded(recent, rarityName, onLast, onWarm = null) {
  if (!recent.length) return null;
  return el("section", { class: "add-last", "aria-label": "Last added" },
    el("h2", { class: "la-label" }, "Last added"),
    el("ol", { class: "la-row" }, recent.map((last) => {
      const where = last.set_name + (last.edition === "first" ? `, ${editionName("first")}` : "");
      return el("li", {}, el("button", { type: "button", class: "last-added", title: `${shownNumber(last)}, ${last.name}, ${where}`,
        "aria-label": `${shownNumber(last)}, ${last.name}, ${rarityName(last.rarity)}, in ${where}`,
        onpointerenter: () => warmImg(last),
        onpointerdown: () => { warmImg(last); onWarm?.(last); },
        onclick: () => onLast(last) },
        foiled(el("span", { class: "pic la-thumb" }, picture(last.image, "large", last.name)), last.rarity),
        el("span", { class: "pocket-num la-num", "aria-hidden": "true" }, shownNumber(last))));
    })));
}
