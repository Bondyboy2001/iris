#!/bin/sh
# This project's quick checks, parallelized across independent lanes with content-hash skipping.
# Set IRIS_FORCE_CHECK=1 to bypass stamps and force every gate.
set -eu
cd "$(dirname "$0")"

mkdir -p rust/iris-server/target
force="${IRIS_FORCE_CHECK:-0}"
server_stamp="rust/iris-server/target/.check-server.sha"
scan_stamp="rust/iris-server/target/.check-scan.sha"
web_stamp="rust/iris-server/target/.check-web.sha"

hash_files() {
  find "$@" \( -name node_modules -o -name target -o -name dist -o -name '.DS_Store' \) -prune \
    -o -type f -print0 2>/dev/null | xargs -0 sha256sum | LC_ALL=C sort | sha256sum | awk '{print $1}'
}

server_sum=$(hash_files rust/iris-server/src rust/iris-server/Cargo.toml rust/iris-server/Cargo.lock)
scan_sum=$(hash_files rust/iris-scan/src rust/iris-scan/Cargo.toml rust/iris-scan/Cargo.lock rust/iris-scan/.cargo \
  rust/iris-server/src/bands.rs rust/iris-server/src/edges.rs rust/iris-server/src/geometry.rs rust/iris-server/src/straighten.rs)
web_sum=$(hash_files web)

logs=$(mktemp -d)
pids=""
cleanup() {
  for p in $pids; do
    pkill -P "$p" 2>/dev/null || true
    kill "$p" 2>/dev/null || true
  done
  rm -rf "$logs"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

sh rust/build-scan.sh >"$logs/scan-wasm.log" 2>&1 & p_wasm=$!; pids="$pids $p_wasm"
sh rust/build-ctc.sh >"$logs/ctc.log" 2>&1 & p_ctc=$!; pids="$pids $p_ctc"

p_srv="" p_scan="" p_web=""
if [ "$force" != 1 ] && [ -s "$server_stamp" ] && [ "$(cat "$server_stamp")" = "$server_sum" ]; then
  echo "Reusing passed iris-server tests (sources unchanged)." >"$logs/server.log"
else
  (
    if command -v cargo-nextest >/dev/null 2>&1; then
      cargo nextest run --manifest-path rust/iris-server/Cargo.toml --cargo-quiet --status-level fail
    else
      cargo test --quiet --manifest-path rust/iris-server/Cargo.toml
    fi
  ) >"$logs/server.log" 2>&1 &
  p_srv=$!; pids="$pids $p_srv"
fi

if [ "$force" != 1 ] && [ -s "$scan_stamp" ] && [ "$(cat "$scan_stamp")" = "$scan_sum" ]; then
  echo "Reusing passed iris-scan tests (sources unchanged)." >"$logs/scan.log"
else
  (
    if command -v cargo-nextest >/dev/null 2>&1; then
      cargo nextest run --release --manifest-path rust/iris-scan/Cargo.toml --cargo-quiet --status-level fail
    else
      cargo test --quiet --release --manifest-path rust/iris-scan/Cargo.toml
    fi
  ) >"$logs/scan.log" 2>&1 &
  p_scan=$!; pids="$pids $p_scan"
fi

if [ "$force" != 1 ] && [ -s "$web_stamp" ] && [ "$(cat "$web_stamp")" = "$web_sum" ]; then
  echo "Reusing passed web typecheck (sources unchanged)." >"$logs/web.log"
else
  (cd web && bun run --silent --bun check) >"$logs/web.log" 2>&1 &
  p_web=$!; pids="$pids $p_web"
fi

rc=0
rc_wasm=0; wait "$p_wasm" || rc_wasm=$?
rc_ctc=0;  wait "$p_ctc"  || rc_ctc=$?
rc_srv=0;  [ -n "$p_srv" ]  && { wait "$p_srv"  || rc_srv=$?; }
rc_scan=0; [ -n "$p_scan" ] && { wait "$p_scan" || rc_scan=$?; }
rc_web=0;  [ -n "$p_web" ]  && { wait "$p_web"  || rc_web=$?; }
pids=""

cat "$logs/scan-wasm.log" "$logs/ctc.log" "$logs/server.log" "$logs/scan.log" "$logs/web.log"

[ "$rc_srv" -eq 0 ] && [ -n "$p_srv" ] && printf '%s\n' "$server_sum" >"$server_stamp"
[ "$rc_scan" -eq 0 ] && [ -n "$p_scan" ] && printf '%s\n' "$scan_sum" >"$scan_stamp"
[ "$rc_web" -eq 0 ] && [ -n "$p_web" ] && printf '%s\n' "$web_sum" >"$web_stamp"

if [ "$rc_wasm" -ne 0 ] || [ "$rc_ctc" -ne 0 ] || [ "$rc_srv" -ne 0 ] || [ "$rc_scan" -ne 0 ] || [ "$rc_web" -ne 0 ]; then
  rc=1
fi
exit "$rc"
