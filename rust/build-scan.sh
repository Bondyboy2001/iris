#!/bin/sh
# Builds the browser's quick scan (rust/iris-scan) into web/scan.wasm, when it or the code it shares has changed.
set -eu
cd "$(dirname "$0")"
shared=iris-server/src
stamp=iris-server/dist/.scan.sha
sum=$( { cat build-scan.sh iris-scan/Cargo.* iris-scan/.cargo/config.toml iris-scan/src/*.rs \
  $shared/bands.rs $shared/edges.rs $shared/geometry.rs $shared/straighten.rs; rustc --version; } | sha256sum | awk '{print $1}' )
if [ -s "$stamp" ] && [ -f ../web/scan.wasm ] && [ "$(cat "$stamp")" = "$sum" ]; then
  exit 0
fi
(cd iris-scan && cargo build --profile wasm-release --locked --quiet --target wasm32-unknown-unknown)
built=iris-scan/target/wasm32-unknown-unknown/wasm-release/iris_scan.wasm
cmp -s "$built" ../web/scan.wasm || install -m 644 "$built" ../web/scan.wasm
mkdir -p "$(dirname "$stamp")"
printf '%s\n' "$sum" > "$stamp"
