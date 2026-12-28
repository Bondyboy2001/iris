# Iris

A self-hosted web app that catalogues a Yu-Gi-Oh card collection and reads cards from photos.

Rust · axum · SQLite · ONNX Runtime · WebAssembly · Docker

![A set page in Iris, with collected cards in colour and missing ones greyed out](docs/screenshot.png)

![The collections page, with progress for each set](docs/screenshot-collections.png)

## What it does

- Finds a card from the number printed on it, or from a photo.
- Reads photos with small vision models: card corners, printed number, artwork, rarity and edition.
- The edition model (1st Edition or not) scored 98.8% on 1,189 photos of real cards, in 5-fold cross-validation grouped by card name ([record](models/edition.json)).
- Files each copy under its set and tracks progress per set.
- Keeps card data and pictures on disk, so it works offline, and backs up daily.
- Can list spare copies on eBay ([setup](docs/ebay.md)).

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
