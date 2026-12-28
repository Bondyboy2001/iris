export let changes = 0;

/** Generated from Iris's OpenAPI schema by `npm run gen` — never hand-edit api-types.d.ts. */
/** @typedef {import('./api-types.d.ts').components['schemas']} Schemas */

async function api(path, options = {}) {
  const writes = (options.method || "GET") !== "GET";
  try {
    const res = await fetch(path, { headers: { "content-type": "application/json" }, ...options });
    if (res.status === 204) return null;
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || "Something went wrong talking to Iris. Try again.");
    return body;
  } finally {
    if (writes) changes++;
  }
}

async function postFile(path, file, fallback, { onResponse = null, allowGone = false } = {}) {
  const init = file
    ? { method: "POST", headers: { "content-type": file.type || "application/octet-stream" }, body: file }
    : { method: "POST" };
  const res = await fetch(path, init);
  onResponse?.(res);
  if (allowGone && res.status === 410) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || fallback);
  return body;
}

/** @param {(scanId: string | null) => void} [onScanId] @returns {Promise<Schemas['NumberRead']>} */
export const readNumber = (file, onScanId) => postFile(
  "/api/read-number",
  file,
  "Could not read that photo. Try again.",
  { onResponse: onScanId ? (res) => onScanId(res.headers.get("x-scan-id")) : null },
);

/** @returns {Promise<Schemas['NameRead']>} */
export const readName = (file) => postFile("/api/read-name", file, "Could not read the name. Type it instead.");

/**
 * Pool multiple tilted front photos of one card for higher-accuracy rarity scoring.
 * @param {Blob[]} blobs
 * @returns {Promise<{ rarities: Record<string, number>, frames: number }>}
 */
export async function scoreRarityMulti(blobs) {
  const bufs = await Promise.all(blobs.map((b) => b.arrayBuffer()));
  const total = 4 + bufs.reduce((sum, b) => sum + 4 + b.byteLength, 0);
  const out = new ArrayBuffer(total);
  const view = new DataView(out);
  const bytes = new Uint8Array(out);
  view.setUint32(0, bufs.length, true);
  let pos = 4;
  for (const buf of bufs) {
    view.setUint32(pos, buf.byteLength, true);
    pos += 4;
    bytes.set(new Uint8Array(buf), pos);
    pos += buf.byteLength;
  }
  const res = await fetch("/api/score-rarity-multi", {
    method: "POST",
    headers: { "content-type": "application/octet-stream" },
    body: out,
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || "Could not score multi-frame rarity.");
  return body;
}

/**
 * @param {number} copyId
 * @param {string} side
 * @param {Blob} file
 * @param {{ scanId?: string | null }} [opts]
 * @returns {Promise<Schemas['PhotoUploaded']>}
 */
export async function uploadPhoto(copyId, side, file, opts = {}) {
  const { scanId = null } = opts;
  const qs = (withScan) => {
    const p = new URLSearchParams();
    if (withScan && scanId) p.set("scan_id", scanId);
    const s = p.toString();
    return s ? `?${s}` : "";
  };
  try {
    if (scanId) {
      const reused = await postFile(
        `/api/copies/${copyId}/photos/${side}${qs(true)}`,
        null,
        "Could not upload photo. Try again.",
        { allowGone: true },
      );
      if (reused) return reused;
    }
    return await postFile(`/api/copies/${copyId}/photos/${side}${qs(false)}`, file, "Could not upload photo. Try again.");
  } finally {
    changes++;
  }
}

/** @param {string | null} [etag] @returns {Promise<{ body: Schemas['CardsBody'], etag: string | null } | null>} */
export async function getCards(etag = null) {
  const headers = { "content-type": "application/json" };
  if (etag) headers["if-none-match"] = etag;
  const res = await fetch("/api/cards", { headers });
  if (res.status === 304) return null;
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || "Something went wrong talking to Iris. Try again.");
  return { body, etag: res.headers.get("etag") };
}

/** @returns {Promise<string | null>} */
export async function getVersion() {
  try {
    const res = await fetch("/api/version", { cache: "no-store" });
    return res.ok ? await res.text() : null;
  } catch {
    return null;
  }
}

/** @returns {Promise<Schemas['BinderBody']>} */
export const binderGet = (empty) => api(empty ? "/api/binder?empty=1" : "/api/binder");

/** @returns {Promise<Schemas['ListBody']>} */
export const listGet = (id, edition) => api(`/api/lists/${id}?edition=${edition}`);

/** @returns {Promise<Schemas['RaritiesOut']>} */
export const raritiesGet = () => api("/api/rarities");

/** @returns {Promise<Schemas['SetCodesOut']>} */
export const setCodesGet = () => api("/api/set-codes");

/** @param {URLSearchParams | string} query @returns {Promise<Schemas['SuggestOut']>} */
export const suggestGet = (query) => api(`/api/suggest?${query}`);

/** @param {URLSearchParams | string} query @returns {Promise<Schemas['LookupOk'] | Schemas['LookupFail']>} */
export const lookupGet = (query) => api(`/api/lookup?${query}`);

/** @param {URLSearchParams | string} query @returns {Promise<Schemas['CopyPhotosOut']>} */
export const copyPhotosGet = (query) => api(`/api/copies/photos?${query}`);

/** @param {Schemas['CopyIn']} copy @returns {Promise<Schemas['CopyAdded']>} */
export const copyAdd = (copy) => api("/api/copies", { method: "POST", body: JSON.stringify(copy) });

/** @param {Schemas['CustomCardIn']} card @returns {Promise<Schemas['CustomCardAdded']>} */
export const customCardAdd = (card) => api("/api/custom-cards", { method: "POST", body: JSON.stringify(card) });

/** @param {Schemas['CopyIn']} copy @returns {Promise<Schemas['CopyRemoved']>} */
export const copyRemove = (copy) => api("/api/copies/remove", { method: "POST", body: JSON.stringify(copy) });

/** @param {Schemas['CopyEdit']} edit @returns {Promise<Schemas['Copy']>} */
export const copyEdit = (copyId, edit) => api(`/api/copies/${copyId}`, { method: "PATCH", body: JSON.stringify(edit) });

/** @returns {Promise<Schemas['OkOut']>} */
export const copyReadChecked = (copyId) => api(`/api/copies/${copyId}/read-checked`, { method: "POST" });

/** @returns {Promise<Schemas['PhotoDeleted']>} */
export const photoDelete = (copyId, side) => api(`/api/copies/${copyId}/photos/${side}`, { method: "DELETE" });

/** @returns {Promise<{ running: boolean, total: number, done: number, failed: number, mismatches: number, finished_at: string | null }>} */
export const checkMismatchesStatus = () => api("/api/check-mismatches");

/** @returns {Promise<{ running: boolean, total: number, done: number, failed: number, mismatches: number, finished_at: string | null }>} */
export const checkMismatchesStart = () => api("/api/check-mismatches", { method: "POST" });

/** @returns {Promise<Schemas['EbayStatus']>} */
export const ebayGet = () => api("/api/ebay");

/** @param {Schemas['EbaySettingsIn']} changes @returns {Promise<Schemas['EbayStatus']>} */
export const ebaySettingsPut = (changes) => api("/api/ebay/settings", { method: "PUT", body: JSON.stringify(changes) });

/** @returns {Promise<Schemas['EbayStatus']>} */
export const ebayDisconnect = () => api("/api/ebay/disconnect", { method: "POST" });

/** @returns {Promise<Schemas['EbayOptions']>} */
export const ebayOptionsGet = () => api("/api/ebay/options");

/** @param {Schemas['EbayLocationIn']} place @returns {Promise<Schemas['EbayStatus']>} */
export const ebayLocationAdd = (place) => api("/api/ebay/locations", { method: "POST", body: JSON.stringify(place) });

/** @returns {Promise<Schemas['EbayDuplicatesOut']>} */
export const ebayDuplicatesGet = () => api("/api/ebay/duplicates");

/** @returns {Promise<Schemas['EbayStarted']>} */
export const ebayRun = (retryFailed = false) => api("/api/ebay/run", { method: "POST", body: JSON.stringify({ retry_failed: retryFailed }) });

/** @returns {Promise<Schemas['EbayCopyOut']>} */
export const copyEbayGet = (copyId) => api(`/api/copies/${copyId}/ebay`);

/** @param {number | null} price @returns {Promise<Schemas['EbayCopyOut']>} */
export const copyEbayList = (copyId, price) => api(`/api/copies/${copyId}/ebay`, { method: "POST", body: JSON.stringify({ price }) });

/** @returns {Promise<Schemas['EbayCopyOut']>} */
export const copyEbayEnd = (copyId) => api(`/api/copies/${copyId}/ebay`, { method: "DELETE" });
