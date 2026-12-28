#!/bin/sh
# Cross-compiles iris-server for the NAS (x86_64-unknown-linux-gnu) natively on macOS using
# cargo-zigbuild + sccache (zero Docker/OrbStack VM overhead). Uses a dedicated target/nas
# directory so NAS cross-compiles never contend with host `cargo test` on `.cargo-lock`.
# ONNX Runtime is loaded dynamically at runtime from /usr/local/lib/libonnxruntime.so in the container.
set -eu
cd "$(dirname "$0")/iris-server"
mkdir -p dist
target="x86_64-unknown-linux-gnu"
nas_target="$PWD/target/nas"
CARGO_TARGET_DIR="$nas_target" \
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-cpu=x86-64-v3" \
  cargo zigbuild --profile nas --locked --target "${target}.2.36"
cp "$nas_target/$target/nas/iris-server" dist/iris-server.tmp
mv -f dist/iris-server.tmp dist/iris-server
