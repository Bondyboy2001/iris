# Iris

A web app for filing a Yu-Gi-Oh card collection into a binder, for one collector.

Rust · axum · SQLite · ONNX Runtime · vanilla JS · Docker

![Iris](docs/screenshot.png)

## What it does

- Looks up a card from the number printed on it, such as `QCDB-JP019`, and shows its picture.
- Files each copy under its set, with a chosen rarity and a progress bar per set.
- Takes card data and pictures from Yugipedia, then keeps them on disk for offline use.
- Saves a backup each day the collection changes, and keeps the last 10.

## Run it

Needs Rust. The first two commands are only for reading card photos on a Mac, which borrows ONNX Runtime from the
Python environment (or set `ORT_DYLIB_PATH` to another copy). Run them from the project folder.

```bash
uv sync
export ORT_DYLIB_PATH="$(ls .venv/lib/python*/site-packages/onnxruntime/capi/libonnxruntime.*.dylib)"
IRIS_DATA=data IRIS_WEB=web PORT=8765 HOST=127.0.0.1 cargo run --release --manifest-path rust/iris-server/Cargo.toml
```

| Variable | Default | What it sets |
|---|---|---|
| `IRIS_DATA` | `data` | Folder for the database and pictures |
| `IRIS_WEB` | `web` | The frontend |
| `IRIS_MODELS` | `models` | The card-reading models |
| `HOST`, `PORT` | `0.0.0.0`, `8080` | Where it listens |
| `IRIS_WORKER` | on | `0` stops the background picture fetching |

## Check it

```bash
./check.sh
```

It runs the Rust tests, then type-checks the JavaScript (`bun install` in `web/` first). It needs Rust's
`wasm32-unknown-unknown` target. `npm run gen` in `web/`
rebuilds `js/api-types.d.ts` from `openapi.json`, which is edited by hand when the API changes.

## Score a change to card reading

With a copy of the data folder (`iris.db` and `photos/originals/`), send every front photo to a running Iris, before
and after the change:

```bash
uv run python tools/eval_reads.py ~/iris-train --server http://127.0.0.1:8765 --out after.json --compare before.json
```

The browser reads a card itself when it's sure, and asks the server otherwise. Score that part, on photos in `photos/`, with:

```bash
cd rust/iris-scan && cargo run --release --example eval -- ~/iris-train/live ../../models/cardcrop-web.onnx
```

`models/cardcrop-web.onnx` is a small copy of `cardcrop.onnx` for the browser. After retraining the full model, make a
new one with `tools/train_crop_web.py`.

## Selling duplicates on eBay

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

## Layout

| Path | What's there |
|---|---|
| `rust/iris-server/` | The server: API, card lookup, Yugipedia client, image cache, photo reading, eBay, and its tests |
| `rust/iris-scan/` | The quick scan the browser runs: Rust built into `web/scan.wasm`, sharing the server's card straightening |
| `web/` | Static frontend: HTML, CSS and JS modules |
| `models/` | The ONNX models and their settings |
| `tools/` | Python training and scoring scripts |
| `app/`, `pyproject.toml`, `uv.lock` | The Python card reading those scripts share. The site doesn't run it: a change to reading goes in `rust/iris-server/` too |
| `Dockerfile`, `docker-compose.yml` | Container image and service definition |
| `deploy.sh` | Build on the Mac and sync what changed to the home server |

## Deploy

`deploy.sh` builds on the Mac and syncs only what changed to the NAS: the server binary, the bundled web files and the
models, which the container mounts. When the Rust sources change it runs the server's tests and cross-compiles the
binary natively on the Mac with `cargo-zigbuild`. The NAS rebuilds the image only when the `Dockerfile` changes. It needs
`cargo-zigbuild`, `zig`, Bun, `zstd`, `brotli` and SSH access to the NAS.

```bash
./deploy.sh
```

## License

MIT, see `LICENSE`.

### Offline OCR evaluation

Run `sh rust/build-ctc.sh` or `./check.sh` to build the local CTC decoder on macOS or Linux.
Run `uv run python tools/bench_ctc.py` for parity checks and timings. The Python reader uses
the server's Rust beam search and candidate scorer for contiguous float32 input. It keeps
the Python path for ambiguous beam cutoffs, large prefix sets and unavailable or stale builds.
The library lives in the local Cargo target directory. Rebuild it after changing the decoder.
