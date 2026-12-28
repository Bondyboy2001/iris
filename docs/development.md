# Developing Iris

## Settings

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

## Offline OCR evaluation

Run `sh rust/build-ctc.sh` or `./check.sh` to build the local CTC decoder on macOS or Linux.
Run `uv run python tools/bench_ctc.py` for parity checks and timings. The Python reader uses
the server's Rust beam search and candidate scorer for contiguous float32 input. It keeps
the Python path for ambiguous beam cutoffs, large prefix sets and unavailable or stale builds.
The library lives in the local Cargo target directory. Rebuild it after changing the decoder.

## Deploy

`deploy.sh` builds on the Mac and syncs only what changed to the NAS: the server binary, the bundled web files and the
models, which the container mounts. When the Rust sources change it runs the server's tests and cross-compiles the
binary natively on the Mac with `cargo-zigbuild`. The NAS rebuilds the image only when the `Dockerfile` changes. It needs
`cargo-zigbuild`, `zig`, Bun, `zstd`, `brotli` and SSH access to the NAS.

```bash
./deploy.sh
```
