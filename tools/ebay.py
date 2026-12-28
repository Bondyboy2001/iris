"""The eBay Browse API and the listing-title checks the photo-collecting tools (ebay_photos, ebay_condition_photos)
use to pick one raw copy of the right card and rarity. Needs an eBay app's keys in EBAY_APP_ID and EBAY_CERT_ID."""

import os
import time

import httpx

from app.ebaymatch import FIRST_EDITION, is_one_copy, is_rarity, squash  # noqa: F401 (used by the tools)

TOKEN_URL = "https://api.ebay.com/identity/v1/oauth2/token"
SEARCH_URL = "https://api.ebay.com/buy/browse/v1/item_summary/search"
MARKETPLACE = "EBAY_GB"


class Ebay:
    """The eBay Browse API, signed in with the app's own keys (no eBay account needed to search)."""

    def __init__(self, app_id: str, cert_id: str, http: httpx.Client | None = None):
        self._auth = (app_id, cert_id)
        self._http = http or httpx.Client(timeout=30)
        self._token: str | None = None
        self._token_until = 0.0

    @classmethod
    def from_env(cls) -> "Ebay | None":
        app_id, cert_id = os.environ.get("EBAY_APP_ID"), os.environ.get("EBAY_CERT_ID")
        return cls(app_id, cert_id) if app_id and cert_id else None

    def _bearer(self) -> str:
        if time.time() > self._token_until:
            r = self._http.post(TOKEN_URL, auth=self._auth, data={
                "grant_type": "client_credentials", "scope": "https://api.ebay.com/oauth/api_scope"})
            r.raise_for_status()
            body = r.json()
            self._token = body["access_token"]
            self._token_until = time.time() + body.get("expires_in", 7200) - 300
        return self._token

    def search(self, query: str) -> list[dict]:
        """Fixed-price listings on eBay UK for the words, cheapest first, with prices in pounds."""
        r = self._http.get(SEARCH_URL, params={
            "q": query, "limit": 50, "sort": "price",
            "filter": "buyingOptions:{FIXED_PRICE},priceCurrency:GBP"},
            headers={"Authorization": f"Bearer {self._bearer()}", "X-EBAY-C-MARKETPLACE-ID": MARKETPLACE})
        r.raise_for_status()
        return r.json().get("itemSummaries", [])
