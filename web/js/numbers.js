import { setCodesGet } from "./api.js";

// Puts the dash into a card number typed without one, once it's clear where the set code ends: "20ap" becomes
// "20AP-" and "20apkr093" becomes "20AP-KR093". Only set codes Iris knows count, and only while no longer known code
// could still be being typed. A code of letters alone (LOB, DUNE) waits for a region or digits after it, so typing a
// card's name isn't cut up.
const REGIONS2 = ["JP", "EN", "KR", "AE", "FR", "DE", "IT", "PT", "SP", "SC", "TC", "NA", "EU", "AU", "JA"];
const REGIONS1 = ["E", "G", "F", "I", "S", "P", "K"];

let codes = [];
let loading = null;

// Fetches the known set codes; again after a card is looked up, since that can add a set.
export function loadSetCodes() {
  loading ??= setCodesGet()
    .then((res) => { codes = res.codes; })
    .catch(() => {})
    .finally(() => { loading = null; });
  return loading;
}

export function dashed(value, known = codes) {
  const key = value.trim().toUpperCase();
  if (!/^[A-Z0-9]{2,}$/.test(key)) return value;
  let code = "";
  for (const c of known) if (c.length > code.length && key.startsWith(c)) code = c;
  if (!code || known.some((c) => c.length > key.length && c.startsWith(key))) return value;
  const rest = key.slice(code.length);
  const hasDigit = /\d/.test(code);
  if (!rest) return hasDigit ? `${code}-` : value;
  const regionLike = /^\d/.test(rest)
    || REGIONS2.some((r) => rest.startsWith(r) || (hasDigit && r.startsWith(rest)))
    || (hasDigit && REGIONS1.some((r) => rest.startsWith(r)));
  return regionLike ? `${code}-${rest}` : value;
}
