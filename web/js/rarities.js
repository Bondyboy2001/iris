import { el, picture } from "./dom.js";
import { foiled } from "./foil.js";

// The rarity guide: how to spot each rarity, with real cards from the binder's sets as examples.
export function renderRarities(root, rarities) {
  root.replaceChildren(el("div", { class: "guide" },
    el("header", { class: "s-head" },
      el("a", { class: "back", href: "#/" }, "Collections")),
    el("h1", {}, "Guide: Rarities"),
    el("p", { class: "lede" }, "Tilt the card under a light. Look at the name first, then the artwork. Point at a card to move the light."),
    rarities === null ? el("p", { class: "lede" }, "Loading…") : sections(rarities)));
}

// The rarities in your sets first; the rest after, under their own heading.
function sections(rarities) {
  const yours = rarities.filter((r) => r.yours);
  const others = rarities.filter((r) => !r.yours);
  return [
    yours.length ? el("ul", { class: "rarity-list" }, yours.map(row)) : null,
    others.length && yours.length ? el("h2", { class: "guide-sub" }, "Other rarities") : null,
    others.length ? el("ul", { class: "rarity-list" }, others.map(row)) : null,
  ];
}

function row(r) {
  return el("li", { class: "rarity-row" },
    el("div", { class: "rarity-text" },
      el("h2", {}, r.name),
      r.hint ? el("p", {}, r.hint) : null),
    r.examples.length
      ? el("div", { class: "examples" }, r.examples.map((e) => el("figure", {},
          foiled(el("div", { class: "pic ex-pic" }, picture(e.image, "mid", e.name, { lazy: true })), r.code, { plain: true }))))
      : el("p", { class: "no-example" }, "None in your sets yet"));
}
