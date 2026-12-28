import { checkMismatchesStart, checkMismatchesStatus } from "./api.js";
import { bar, el, switchRow } from "./dom.js";
import { ebaySettings } from "./ebay.js";

function jobRow({ label, buttonLabel, busyLabel, getStatus, startJob, formatStatus }) {
  const row = el("div", { class: "setting-row" });
  let status = null;
  let error = null;
  let timer = null;

  function schedulePoll() {
    clearTimeout(timer);
    if (!status?.running) return;
    timer = setTimeout(async () => {
      if (!row.isConnected) return;
      try {
        status = await getStatus();
        error = null;
      } catch (err) {
        error = err.message;
      }
      draw();
      if (status?.running) schedulePoll();
    }, 1000);
  }

  function draw() {
    const running = Boolean(status?.running);
    const note = error || formatStatus(status);
    row.replaceChildren(
      el("div", { class: "setting-copy" },
        el("strong", {}, label),
        note ? el("p", { class: error ? "message error" : null }, note) : null,
        running && status.total ? bar((status.done + status.failed) / status.total) : null),
      el("button", {
        type: "button",
        class: "btn",
        disabled: running,
        onclick: async () => {
          error = null;
          try {
            status = await startJob();
          } catch (err) {
            error = err.message;
          }
          draw();
          if (status?.running) schedulePoll();
        },
      }, running ? busyLabel : buttonLabel),
    );
  }

  draw();
  getStatus().then((s) => {
    if (!row.isConnected) return;
    status = s;
    draw();
    if (status?.running) schedulePoll();
  }).catch(() => {});

  return row;
}

function cardToolsSettings() {
  return el("section", { class: "set-block", "aria-labelledby": "cards-tools-h" },
    el("h2", { id: "cards-tools-h" }, "Cards"),
    el("div", { class: "set-card" },
      jobRow({
        label: "Check for mismatches",
        buttonLabel: "Check all",
        busyLabel: "Checking…",
        getStatus: checkMismatchesStatus,
        startJob: checkMismatchesStart,
        formatStatus(status) {
          if (status?.running) {
            const base = `Checking ${status.done + status.failed} of ${status.total}…`;
            return status.mismatches
              ? `${base} (${status.mismatches} ${status.mismatches === 1 ? "mismatch" : "mismatches"})`
              : base;
          }
          if (status?.finished_at) {
            if (status.total === 0) return "No cards with a front photo.";
            const found = status.mismatches
              ? `${status.mismatches} ${status.mismatches === 1 ? "mismatch" : "mismatches"}`
              : "no mismatches";
            const base = `Checked ${status.done} of ${status.total} — ${found}`;
            return status.failed ? `${base} (${status.failed} failed).` : `${base}.`;
          }
          return null;
        },
      })));
}

export function renderSettings(root, { showEmpty, onToggleEmpty }) {
  root.replaceChildren(el("div", { class: "guide settings" },
    el("header", { class: "s-head" },
      el("a", { class: "back", href: "#/" }, "Collections")),
    el("h1", {}, "Settings"),
    el("section", { class: "set-block", "aria-labelledby": "collections-h" },
      el("h2", { id: "collections-h" }, "Collections"),
      el("div", { class: "set-card" },
        switchRow({
          label: "Show empty collections",
          checked: showEmpty,
          onChange: onToggleEmpty,
        }))),
    cardToolsSettings(),
    ebaySettings()));
}
