#!/bin/sh
# Cargo never deletes stale build output: every dependency version ever built stays in deps/ and build/, so
# target/ only grows. This drops debug incremental caches and examples, removes unused cross targets, and
# empties any profile folder past its cap in GB. Skipped while cargo runs.
target="$(dirname "$0")/../rust/iris-server/target"
caps="debug:3 release:3 x86_64-unknown-linux-gnu:0"

# Skipped while cargo is building or testing in this project, so nothing is pulled from under it. Builds elsewhere
# don't count: with several sessions at work one is nearly always running somewhere.
root=$(cd "$(dirname "$0")/.." && pwd -P)
for pid in $(pgrep '^cargo'); do
  lsof -a -p "$pid" -d cwd -Fn 2>/dev/null | grep -qE "^n$root(/|\$)" && exit 0
done
rm -rf "$target"/*/examples "$target"/*/*/examples
# Incremental caches nothing has built into for a day.
[ -d "$target/debug/incremental" ] && find "$target/debug/incremental" -mindepth 1 -maxdepth 1 -mtime +0 -exec rm -rf {} +
for c in $caps; do
  dir="$target/${c%%:*}"
  [ -d "$dir" ] || continue
  [ -n "$(lsof -t +D "$dir" 2>/dev/null)" ] && continue
  cap=${c##*:}
  if [ "$cap" -eq 0 ]; then
    rm -rf "$dir"
  else
    kb=$(du -sk "$dir" 2>/dev/null | cut -f1)
    [ "${kb:-0}" -gt $((cap * 1000000)) ] && rm -rf "$dir"
  fi
done
# The browser scanner's build folder.
kb=$(du -sk "$root/rust/iris-scan/target" 2>/dev/null | cut -f1)
[ "${kb:-0}" -gt 1500000 ] && rm -rf "$root/rust/iris-scan/target"
exit 0
