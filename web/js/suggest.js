import { changes, suggestGet } from "./api.js";
import { el, picture } from "./dom.js";
import { dashed } from "./numbers.js";

// Suggestions under the number box: cards already known to Iris whose number starts with what's typed.
// Calls onPick(suggestion) when one is chosen with the mouse, Enter (after arrowing to it) or Tab.
// Asks on every keystroke (Iris answers in well under a millisecond; the trip there is the wait). Answers already seen
// show at once while a fresh one is fetched, and are forgotten once a copy is added or taken out.
export function attachSuggest(root, { listId, onPick }) {
  let items = [];
  let active = -1;
  let seq = 0;
  const seen = new Map();
  let seenAt = changes;

  const input = () => root.querySelector("#lookup");
  const box = () => root.querySelector("#suggest");

  function collapse() {
    box()?.remove();
    const i = input();
    if (i) {
      i.setAttribute("aria-expanded", "false");
      i.removeAttribute("aria-activedescendant");
    }
  }

  function close() {
    seq++;
    items = [];
    active = -1;
    collapse();
  }

  function draw() {
    const i = input();
    if (!i) return;
    collapse();
    if (!items.length) return;
    const list = el("ul", { id: "suggest", class: "suggest", role: "listbox", "aria-label": "Matching cards" },
      items.map((s, n) => el("li", {
        id: `suggest-${n}`, role: "option",
        class: s.owned ? "owned" : null,
        onmousedown: (e) => e.preventDefault(),
        onmousemove: () => { if (active !== n) { active = n; mark(false); } },
        onclick: () => pick(n),
      },
        el("span", { class: "thumb" }, picture(s.image, "thumb", "", { lazy: false })),
        el("span", { class: "text" },
          el("span", { class: "num" }, s.number),
          el("span", { class: "name" }, s.name)),
        s.owned ? el("span", { class: "have" }, `×${s.owned}`) : null)));
    i.closest(".entry").append(list);
    i.setAttribute("aria-expanded", "true");
    mark();
  }

  function mark(scroll = true) {
    const i = input();
    box()?.querySelectorAll("[role=option]").forEach((o, n) => o.setAttribute("aria-selected", String(n === active)));
    if (active >= 0) {
      i?.setAttribute("aria-activedescendant", `suggest-${active}`);
      if (scroll) root.querySelector(`#suggest-${active}`)?.scrollIntoView({ block: "nearest" });
    } else {
      i?.removeAttribute("aria-activedescendant");
    }
  }

  function pick(n) {
    const s = items[n];
    if (!s) return;
    const i = input();
    if (i) i.value = s.number;
    close();
    onPick(s);
  }

  function show(suggestions) {
    items = suggestions;
    active = -1;
    draw();
  }

  async function fetchFor(q) {
    const mine = ++seq;
    const params = new URLSearchParams({ q });
    const id = listId();
    if (id) params.set("list_id", id);
    const key = params.toString();
    if (seenAt !== changes) { seen.clear(); seenAt = changes; }
    if (seen.has(key)) show(seen.get(key));
    try {
      const res = await suggestGet(key);
      if (seenAt === changes) seen.set(key, res.suggestions);
      // Unchanged from what's shown (it was seen before): leave the list, and any arrowing, alone.
      if (mine === seq && JSON.stringify(res.suggestions) !== JSON.stringify(items)) show(res.suggestions);
    } catch {
      if (mine === seq) close();
    }
  }

  root.addEventListener("input", (e) => {
    if (e.target.id !== "lookup") return;
    // Typing forward at the end of the box puts the number's dash in (never while deleting or editing mid-way).
    const i = e.target;
    if (e.inputType?.startsWith("insert") && i.selectionStart === i.value.length) {
      const next = dashed(i.value);
      if (next !== i.value) i.value = next;
    }
    const q = i.value.trim();
    if (q) fetchFor(q);
    else close();
  });

  // Runs before the page-wide key handler, so Escape closes the list rather than the open card.
  root.addEventListener("keydown", (e) => {
    if (e.target.id !== "lookup" || !items.length) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const n = items.length;
      active = e.key === "ArrowDown" ? (active + 1) % n : (active <= 0 ? n - 1 : active - 1);
      mark();
    } else if (e.key === "Enter" && active >= 0) {
      e.preventDefault();
      e.stopPropagation();
      pick(active);
    } else if (e.key === "Tab" && !e.shiftKey && active >= 0) {
      e.preventDefault();
      pick(active);
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close();
    }
  });

  root.addEventListener("focusout", (e) => { if (e.target.id === "lookup") close(); });
  root.addEventListener("submit", () => close(), true);

  return { close };
}
