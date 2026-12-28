# Selling duplicates on eBay

Iris can list your spare copies on eBay with your own photos: automatically every few hours, or one copy at a time
from its card ("List on eBay"). A duplicate is any copy beyond the one you keep of the same card, rarity and edition
(the oldest is kept). A copy needs a front photo to be listed.

One-time setup:

1. On [developer.ebay.com](https://developer.ebay.com/my/keys), use the app whose keys are already in
   `EBAY_APP_ID` and `EBAY_CERT_ID` (or make one). Under **User Tokens**, add an eBay redirect URL (a "RuName") with
   its accept and decline URLs both set to `https://<where Iris is served>/api/ebay/callback`. Put the RuName in
   `EBAY_RU_NAME`.
2. In your eBay seller account, turn on business policies and make a postage, a payment and a returns policy.
3. Restart Iris with those three variables set, open **Settings → Selling on eBay**, press **Connect**, pick the
   policies and where cards ship from, check the prices, and switch on **List duplicates automatically** if you want it.

`EBAY_ENV=sandbox` uses eBay's sandbox (with the sandbox app's keys) to try it without selling anything.
`EBAY_AUTO_HOURS` sets how often the automatic run happens (default 6). The sign-in is kept in `data/ebay/token.json`,
which backups leave out.
