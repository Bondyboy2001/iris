#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case $(uname -s) in
  Darwin) ext=dylib ;;
  Linux) ext=so ;;
  *) exit 0 ;;
esac
dir=rust/iris-server/target
mkdir -p "$dir"
out="$dir/libiris_ctc.$ext"
stamp="$dir/.ctc.sha"
sum=$( { cat rust/ctc_python.rs rust/build-ctc.sh; rustc --version; } | sha256sum | awk '{print $1}' )
if [ -s "$out" ] && [ -s "$stamp" ] && [ "$(cat "$stamp")" = "$sum" ]; then
  exit 0
fi
rustc --edition 2021 --crate-type cdylib -O rust/ctc_python.rs -o "$out.new"
mv "$out.new" "$out"
printf '%s\n' "$sum" > "$stamp"
