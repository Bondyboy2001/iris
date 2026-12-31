# Iris

**A self-hosted web app that catalogues a Yu-Gi-Oh! card collection and reads cards from photos.**

You photograph a card. Small vision models I trained find it in the picture, read its printed number, match its artwork and classify its rarity and edition. Iris files the card under its set, tracks your progress per set, and keeps everything on your own disk.

Rust · axum · SQLite · ONNX Runtime · WebAssembly · Docker

![A set page in Iris, with collected cards in colour and missing ones greyed out](docs/screenshot.png)

![The collections page, with progress for each set](docs/screenshot-collections.png)

## Highlights

- **Reads cards from photos.** Models find the card's corners, read the printed number, match the artwork and classify rarity and edition. The browser makes a first pass with Rust compiled to WebAssembly and asks the server when it isn't sure.
- **Measured properly.** The edition model (1st Edition or not) scored **98.8% on 1,189 photos of real cards**, in 5-fold cross-validation grouped by card name, so no card appears in both training and test data ([record](models/edition.json)).
- **Finds cards two ways.** By the number printed on the card, or from a photo.
- **Tracks a collection.** Each copy is filed under its set, with progress per set and missing cards greyed out.
- **Yours, offline.** Card data and pictures live on disk, it works without a connection, and it backs up daily.
- **Sells spares.** Spare copies can be listed on eBay ([setup](docs/ebay.md)).

## How it works

The server is Rust (axum) with SQLite for the catalogue and ONNX Runtime for the vision models. The frontend is plain HTML, CSS and JavaScript. Scanning starts in the browser: the same Rust scan code is compiled to WebAssembly, and the server only gets involved when the browser pass is unsure. Models are trained in Python and exported to ONNX. In production it runs in Docker on a home server, and when the Rust code has changed, the deployment script runs the server's tests first and stops if any fail.

## Run it

Needs Rust and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
export ORT_DYLIB_PATH="$(ls .venv/lib/python*/site-packages/onnxruntime/capi/libonnxruntime.*.dylib)"
IRIS_DATA=data IRIS_WEB=web PORT=8765 HOST=127.0.0.1 cargo run --release --manifest-path rust/iris-server/Cargo.toml
```

`./check.sh` runs the tests. Settings, model scoring and deployment are in [docs/development.md](docs/development.md).

## Layout

| Path | What's there |
|---|---|
| `rust/iris-server/` | Server: API, card lookup, photo reading, eBay |
| `rust/iris-scan/` | The scan the browser runs, built to WebAssembly |
| `web/` | Frontend: HTML, CSS and JavaScript |
| `models/` | ONNX models |
| `tools/`, `app/` | Python training and scoring scripts |

## Deploy

`./deploy.sh` builds on a Mac and syncs what changed to a home server running Docker.

## License

MIT, see `LICENSE`.
