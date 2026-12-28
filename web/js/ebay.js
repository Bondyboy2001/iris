import {
  copyEbayEnd, copyEbayGet, copyEbayList, ebayDisconnect, ebayDuplicatesGet, ebayGet, ebayLocationAdd, ebayOptionsGet,
  ebayRun, ebaySettingsPut,
} from "./api.js";
import { editionShort } from "./collections.js";
import { confirmModal, el, photoSrc, switchRow, tagIcon } from "./dom.js";

/** @typedef {import('./api-types.d.ts').components['schemas']} Schemas */

const money = (value, currency = "GBP") =>
  value == null ? "" : new Intl.NumberFormat("en-GB", { style: "currency", currency }).format(value);

const STATUS_WORDS = {
  listing: "Going up on eBay…", listed: "On eBay", sold: "Sold on eBay", ended: "Taken down",
  failed: "Couldn't list",
};

const drafts = new Map();

/** @param {Schemas['CopyPhotoRow']} copy */
export function ebayCopyPanel(copy, redraw) {
  const d = drafts.get(copy.id) || { open: false, price: "", busy: false, error: null, info: null };
  drafts.set(copy.id, d);
  const listing = copy.ebay;
  const up = listing && ["listing", "listed", "sold"].includes(listing.status);

  async function act(fn) {
    d.busy = true; d.error = null; redraw();
    try {
      const body = await fn();
      d.info = body;
      copy.ebay = body.listing;
      if (body.listing?.status === "listed") d.open = false;
    } catch (err) {
      d.error = err.message;
      copy.ebay = (await copyEbayGet(copy.id).catch(() => null))?.listing ?? copy.ebay;
    } finally {
      d.busy = false; redraw();
    }
  }

  if (up) {
    return el("div", { class: "sell" },
      el("p", { class: "sell-k" }, STATUS_WORDS[listing.status]),
      el("div", { class: "sell-row" },
        el("strong", {}, money(listing.price, listing.currency || undefined)),
        listing.url ? el("a", { class: "sell-link", href: listing.url, target: "_blank", rel: "noopener" }, "View listing") : null,
        listing.status === "listed" ? el("button", { type: "button", class: "sell-end", disabled: d.busy,
          onclick: () => confirmModal("End eBay listing?", "Take this listing down on eBay?", "End listing",
            () => act(() => copyEbayEnd(copy.id))) }, "End") : null),
      d.error ? el("p", { class: "sell-err" }, d.error) : null);
  }

  if (!d.open) {
    return el("div", { class: "sell-wrap" },
      el("button", { type: "button", class: "btn sell-open", onclick: async () => {
        d.open = true; d.error = null; d.info = null; redraw();
        try {
          d.info = await copyEbayGet(copy.id);
          if (d.info.price != null && !d.price) d.price = d.info.price.toFixed(2);
        } catch (err) { d.error = err.message; }
        redraw();
      } }, tagIcon(), el("span", {}, listing?.status === "failed" ? "Try listing again" : "List on eBay")),
      listing?.status === "failed" && listing.error ? el("p", { class: "sell-err" }, listing.error) : null);
  }

  const info = d.info;
  const input = el("input", { type: "number", min: "0.01", step: "0.01", inputmode: "decimal", value: d.price,
    "aria-label": "Price", oninput: (e) => { d.price = e.target.value; } });
  const source = info?.price_source === "market" ? "From copies for sale now" : info?.price_source === "default" ? "Your default price" : null;
  return el("form", { class: "sell", onsubmit: (e) => {
      e.preventDefault();
      const price = Number(d.price);
      if (!(price > 0)) { d.error = "Type a price."; redraw(); return; }
      act(() => copyEbayList(copy.id, price));
    } },
    el("p", { class: "sell-k" }, "List on eBay"),
    !info && !d.error ? el("p", { class: "sell-note" }, "Checking…") : null,
    info && !info.ready ? el("p", { class: "sell-err" }, info.reason) : null,
    info?.ready ? el("div", { class: "sell-row" },
      el("label", { class: "sell-price" }, el("span", {}, info.currency === "GBP" ? "£" : info.currency), input),
      el("button", { type: "submit", class: "btn primary", disabled: d.busy }, d.busy ? "Listing…" : "List")) : null,
    info?.ready && source ? el("p", { class: "sell-note" }, source) : null,
    d.error ? el("p", { class: "sell-err" }, d.error) : null,
    el("button", { type: "button", class: "sell-cancel", onclick: () => { d.open = false; redraw(); } }, "Cancel"));
}

export function ebaySettings() {
  const box = el("section", { class: "set-block ebay-set", "aria-labelledby": "ebay-h" },
    el("h2", { id: "ebay-h" }, "eBay"),
    el("div", { class: "set-card" }, el("div", { class: "setting-row" }, el("p", { class: "sell-note" }, "Loading…"))));
  /** @type {Schemas['EbayStatus'] | null} */ let status = null;
  /** @type {Schemas['EbayOptions'] | null} */ let options = null;
  /** @type {Schemas['EbayDuplicatesOut'] | null} */ let dups = null;
  let message = null, isError = false, optionsError = null;

  const say = (text, error = false) => { message = text; isError = error; draw(); };

  async function load() {
    try {
      status = await ebayGet();
      if (status.connect_error) say(status.connect_error, true);
      if (status.connected && !options) {
        try { options = await ebayOptionsGet(); } catch (err) { optionsError = err.message; }
      }
      if (status.connected) dups = await ebayDuplicatesGet().catch(() => null);
    } catch (err) {
      say(err.message, true);
    }
    draw();
  }

  async function save(changes) {
    try {
      status = await ebaySettingsPut(changes);
      draw();
    } catch (err) { say(err.message, true); }
  }

  function row(title, control, desc = null) {
    return el("div", { class: "setting-row" },
      el("div", { class: "setting-copy" }, el("strong", {}, title), desc ? el("p", {}, desc) : null), control);
  }

  function pick(label, value, choices, key, empty) {
    return el("select", { class: "sell-select", "aria-label": label, onchange: (e) => save({ [key]: e.target.value }) },
      el("option", { value: "" }, choices.length ? "Choose…" : empty),
      choices.map((c) => el("option", { value: c.id, selected: c.id === value }, c.name)));
  }

  function priceInput(label, key) {
    return el("input", { type: "number", class: "sell-num", min: "0.01", step: "0.01", value: status.settings[key],
      "aria-label": label, onchange: (e) => { const v = Number(e.target.value); if (v > 0) save({ [key]: v }); } });
  }

  function duplicatesBlock() {
    if (!dups) return null;
    const rows = dups.duplicates;
    const ready = rows.filter((r) => r.duplicate && !r.listing && !r.reason).length;
    const cur = status.currency;
    return el("div", { class: "sell-dups" },
      el("div", { class: "sell-dups-head" },
        el("h3", {}, `Duplicates (${rows.filter((r) => r.duplicate).length})`),
        el("button", { type: "button", class: "btn primary", disabled: !ready || status.running || status.todo.length > 0,
          onclick: async () => {
            try {
              await ebayRun(rows.some((r) => r.listing?.status === "failed"));
              status.running = true;
              say("Listing duplicates…");
              poll();
            } catch (err) { say(err.message, true); }
          } }, status.running ? "Listing…" : `List ${ready} now`)),
      status.last_run ? el("p", { class: "sell-note" },
        `Last run: ${status.last_run.message || "nothing to list"}` +
        (status.last_run.at ? `, ${new Date(status.last_run.at * 1000).toLocaleString("en-GB")}` : "")) : null,
      rows.length ? el("ul", { class: "sell-list" }, rows.map((r) => el("li", {},
        r.photo ? el("img", { src: photoSrc(r.photo, "thumb"), alt: "", loading: "lazy" }) : el("span", { class: "sell-nopic" }),
        el("div", { class: "sell-what" },
          el("strong", {}, r.name || r.number),
          el("span", {}, `${r.number} · ${dups.rarity_names[r.rarity] || r.rarity}${r.edition === "first" ? ` · ${editionShort("first")}` : ""}`)),
        el("div", { class: "sell-state" },
          r.listing?.url ? el("a", { href: r.listing.url, target: "_blank", rel: "noopener" }, STATUS_WORDS[r.listing.status])
            : r.listing ? el("span", { class: r.listing.status === "failed" ? "sell-err" : "", title: r.listing.error || "" },
              STATUS_WORDS[r.listing.status])
            : r.reason ? el("span", { class: "sell-err" }, r.reason) : el("span", {}, "Ready"),
          r.price != null ? el("strong", {}, money(r.price, cur)) : null)))) :
        el("p", { class: "sell-note" }, "No duplicates."));
  }

  let polling = false;
  async function poll() {
    if (polling) return;
    polling = true;
    try {
      do {
        await new Promise((r) => setTimeout(r, 3000));
        if (!box.isConnected) return;
        status = await ebayGet();
      } while (status.running);
      dups = await ebayDuplicatesGet().catch(() => dups);
      polling = false;
      say(status.last_run?.message || "Done.");
    } catch (err) {
      if (status) status.running = false;
      polling = false;
      say(err.message, true);
    } finally { polling = false; }
  }

  function draw() {
    const parts = [el("h2", { id: "ebay-h" }, status?.sandbox ? "eBay (Sandbox)" : "eBay")];
    if (!status) {
      parts.push(el("div", { class: "set-card" },
        el("div", { class: "setting-row" },
          el("p", { class: message && isError ? "message error" : "sell-note" }, message || "Loading…"))));
      box.replaceChildren(...parts);
      return;
    }
    if (message) parts.push(el("p", { class: isError ? "message error" : "message" }, message));
    if (!status.configured) {
      parts.push(el("div", { class: "set-card" },
        row("Not configured", null, `Set ${status.missing_env.join(", ")}`)));
    } else if (!status.connected) {
      parts.push(el("div", { class: "set-card" },
        row("Account", el("a", { class: "btn primary", href: "/api/ebay/connect" }, "Connect"))));
    } else {
      const s = status.settings;
      const o = options || { fulfillment: [], payment: [], returns: [], locations: [] };
      if (optionsError) parts.push(el("p", { class: "message error" }, `Couldn't load eBay policies: ${optionsError}`));
      parts.push(el("div", { class: "set-card" },
        row("Account", el("button", { type: "button", class: "btn", onclick: () => confirmModal(
          "Disconnect eBay?",
          "Disconnect Iris from your eBay account? Listings already up stay up.",
          "Disconnect",
          async () => {
            try {
              status = await ebayDisconnect(); options = null; dups = null; draw();
            } catch (err) { say(err.message, true); }
          },
        ) }, "Disconnect"), status.marketplace.replace("EBAY_", "eBay ")),
        row("Postage", pick("Postage policy", s.fulfillment_policy_id, o.fulfillment, "fulfillment_policy_id", "None")),
        row("Payment", pick("Payment policy", s.payment_policy_id, o.payment, "payment_policy_id", "None")),
        row("Returns", pick("Returns policy", s.return_policy_id, o.returns, "return_policy_id", "None")),
        row("Ships from", o.locations.length
          ? pick("Ships from", s.location_key, o.locations.map((l) => ({ id: l.key, name: l.name })), "location_key", "")
          : el("form", { class: "sell-row", onsubmit: async (e) => {
              e.preventDefault();
              const postcode = /** @type {HTMLInputElement} */ (e.target.elements.postcode).value;
              try { status = await ebayLocationAdd({ postcode, country: "GB", city: "" }); options = await ebayOptionsGet(); draw(); }
              catch (err) { say(err.message, true); }
            } },
            el("input", { name: "postcode", class: "sell-num", placeholder: "Postcode", "aria-label": "Postcode", required: true }),
            el("button", { type: "submit", class: "btn" }, "Add"))),
        switchRow({
          label: "Price from eBay",
          checked: s.market_price,
          onChange: (v) => save({ market_price: v }),
        }),
        row("Default price", el("div", { class: "sell-row" },
          priceInput("Default price below Super Rare", "price_plain"),
          priceInput("Default price, Super Rare or better", "price_shiny"))),
        row("Lowest price", priceInput("Lowest price", "min_price")),
        switchRow({
          label: "List duplicates automatically",
          checked: s.auto,
          onChange: (v) => save({ auto: v }),
        })));
      if (status.todo.length) parts.push(el("p", { class: "message error" }, `Still to do: ${status.todo.join(", ").toLowerCase()}.`));
      parts.push(duplicatesBlock());
      if (status.running) poll();
    }
    box.replaceChildren(...parts);
  }

  load();
  return box;
}
