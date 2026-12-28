#!/bin/zsh
# Tests Iris (Rust), builds any changed assets on the Mac, and syncs only what changed to the NAS.
# The binary, bundled web assets, and models are bind-mounted into the container from /mnt/ssd/iris/,
# so normal deploys never run `docker build` on the NAS (zero NAS build cache growth, ~2-5s deploys).
set -euo pipefail
cd ${0:A:h}
zmodload zsh/datetime
start=$EPOCHREALTIME

# The home server's SSH login and the address Iris is served at live in deploy.env, which isn't published:
#   nas=user@host
#   url=https://host:port
[[ -f deploy.env ]] || { echo "deploy.sh: make deploy.env with nas= and url= (see the comment above)" >&2; exit 1; }
source ./deploy.env
dir=/mnt/ssd/iris
dist=rust/iris-server/dist
bin=$dist/iris-server
ssh_opts=(-o ControlMaster=auto -o "ControlPath=/tmp/iris-deploy-ssh-%C" -o ControlPersist=30m -o Compression=no)

# Someone is waiting for a deploy, so ~/.local/bin/cargo lets it skip the queue behind other builds (up to 15 minutes).
export CARGO_URGENT=1

mkdir -p "$dist"

# Warm SSH right away so a cold handshake overlaps local hashing/builds/tests.
ssh_warm=
if ! ssh "${ssh_opts[@]}" -O check $nas 2>/dev/null; then
  ssh "${ssh_opts[@]}" -MNf $nas </dev/null >/dev/null 2>&1 &
  ssh_warm=$!
fi

hash_files() { LC_ALL=C sort | xargs sha256sum | sha256sum | awk '{print $1}'; }

# --- 1. Rust binary & tests (skip Docker compile when Rust sources haven't changed) ---
rust_src_sha=$( { find rust/iris-server/src -name '*.rs'; print -l rust/build-nas.sh rust/iris-server/Cargo.toml rust/iris-server/Cargo.lock; } | hash_files )
need_rust=0
if [[ ! -f $bin || ! -f $dist/.src.sha || $(<$dist/.src.sha) != "$rust_src_sha" ]]; then
  need_rust=1
fi

tests_log=${TMPDIR:-/tmp}/iris-deploy-tests.$$
build_log=${TMPDIR:-/tmp}/iris-deploy-build.$$
tests_pid=
build_pid=
cleanup() {
  kill ${tests_pid:-} ${build_pid:-} 2>/dev/null || true
  rm -f "$tests_log" "$build_log"
}
trap cleanup EXIT

if (( need_rust )); then
  # The build can replace the binary before tests finish. Invalidate its old stamp first.
  rm -f "$dist/.src.sha"
  if command -v cargo-nextest >/dev/null 2>&1; then
    cargo nextest run --manifest-path rust/iris-server/Cargo.toml --cargo-quiet --status-level fail > "$tests_log" 2>&1 &
  else
    cargo test --manifest-path rust/iris-server/Cargo.toml > "$tests_log" 2>&1 &
  fi
  tests_pid=$!
  rust/build-nas.sh > "$build_log" 2>&1 &
  build_pid=$!
fi

sh rust/build-scan.sh
# --- 2. Web bundle on Mac (skip when web sources haven't changed) ---
web_src_sha=$(find web \
  \( -path web/node_modules -o -name bun.lock -o -name package.json -o -name tsconfig.json -o -name openapi.json -o -name api-types.d.ts -o -name '.DS_Store' -o -name '*.orig' -o -name '.syncthing*' -o -name '~syncthing*' -o -name '*.sync-conflict-*' \) -prune \
  -o -type f -print | hash_files)

if [[ ! -d $dist/web || ! -f $dist/.web.sha || ! -f $dist/web/js/main.js.br || $(<$dist/.web.sha) != "$web_src_sha" ]]; then
  rm -rf "$dist/web.new"
  mkdir -p "$dist/web.new"
  COPYFILE_DISABLE=1 tar cf - --no-xattrs \
    --exclude 'node_modules' --exclude 'bun.lock' --exclude 'package.json' --exclude 'tsconfig.json' \
    --exclude 'openapi.json' --exclude 'js/api-types.d.ts' --exclude '*.orig' --exclude '.DS_Store' \
    --exclude '.syncthing*' --exclude '~syncthing*' --exclude '*.sync-conflict-*' \
    -C web . | tar xf - -C "$dist/web.new"
  (
    cd "$dist/web.new"
    bun build js/main.js --allow-overwrite --outfile js/main.js --minify --target browser >/dev/null &
    pid_js=$!
    bun build js/scan-worker.js --allow-overwrite --outfile js/scan-worker.js --minify --target browser >/dev/null &
    pid_worker=$!
    bun build app.css --allow-overwrite --outfile app.css --minify --external "/fonts/*" >/dev/null &
    pid_css=$!
    wait "$pid_js" && wait "$pid_worker" && wait "$pid_css"
    sed -i '' '/<link rel="modulepreload"/d' index.html
    find js -maxdepth 1 -type f -name '*.js' ! -name 'main.js' ! -name 'scan-worker.js' -delete
    # Pre-compress the main JS/CSS bundles at -q 11 so the server never spends CPU compressing them on-the-fly.
    for f in js/main.js js/scan-worker.js app.css; do
      (brotli -q 11 -f -o "$f.br" "$f" && touch -r "$f" "$f.br") &
    done
    wait
  )
  # -q 11 on wasm is slow, so keep the last result, keyed by the wasm's sha (outside web/, which is replaced).
  wasm_sha=$(sha256sum "$dist/web.new/scan.wasm" | awk '{print $1}')
  br=$dist/.wasm-br/$wasm_sha.br
  if [[ ! -f $br ]]; then
    rm -rf "$dist/.wasm-br" && mkdir -p "$dist/.wasm-br"
    brotli -q 11 -o "$br.tmp" "$dist/web.new/scan.wasm"
    mv "$br.tmp" "$br"
  fi
  cp "$br" "$dist/web.new/scan.wasm.br"
  touch -r "$dist/web.new/scan.wasm" "$dist/web.new/scan.wasm.br"
  chmod -R a+rX "$dist/web.new"
  rm -rf "$dist/web" && mv "$dist/web.new" "$dist/web"
  printf '%s\n' "$web_src_sha" > "$dist/.web.sha"
fi

# --- 3. Hash models (cached by mtime+size so 45 MB of ONNX isn't re-read every deploy), Dockerfile, and compose ---
models_meta=$(cd models && LC_ALL=C stat -f '%N %z %m' * 2>/dev/null | sort || LC_ALL=C stat -c '%n %s %Y' * | sort)
models_meta_sha=$(printf '%s' "$models_meta" | sha256sum | awk '{print $1}')
if [[ -f $dist/.models.meta && $(<$dist/.models.meta) == "$models_meta_sha" && -s $dist/.models.sha ]]; then
  models_sha=$(<$dist/.models.sha)
else
  models_sha=$(cd models && LC_ALL=C sha256sum * | sha256sum | awk '{print $1}')
  printf '%s\n' "$models_meta_sha" > "$dist/.models.meta"
  printf '%s\n' "$models_sha" > "$dist/.models.sha"
fi
df_sha=$(sed '/^ *#/d;/^$/d' Dockerfile | sha256sum | awk '{print $1}')
compose_sha=$(sha256sum docker-compose.yml | awk '{print $1}')

# Wait for Rust build and tests before touching the NAS.
if [[ -n $build_pid ]]; then
  if ! wait $build_pid; then
    grep -E '^error' -A8 "$build_log" || tail -20 "$build_log"
    echo 'Build failed: nothing deployed'
    exit 1
  fi
fi
if [[ -n $tests_pid ]]; then
  if ! wait $tests_pid; then
    cat "$tests_log"
    echo 'Tests failed: nothing deployed'
    exit 1
  fi
  grep -E 'test result:' "$tests_log" || tail -3 "$tests_log"
  printf 'NAS binary ready in %.1f s\n' $((EPOCHREALTIME - start))
  printf '%s\n' "$rust_src_sha" > "$dist/.src.sha"
fi

bin_sha=$(sha256sum "$bin" | awk '{print $1}')
[[ -z $ssh_warm ]] || wait $ssh_warm 2>/dev/null || true

# --- 4. Query NAS state in one round-trip ---
eval "$(ssh "${ssh_opts[@]}" $nas "mkdir -p $dir/data $dir/bin $dir/app $dir/models $dir/image
  printf 'nas_bin=%q\n' \"\$(cat $dir/bin.sha 2>/dev/null || true)\"
  printf 'nas_web=%q\n' \"\$(cat $dir/web.sha 2>/dev/null || true)\"
  printf 'nas_models=%q\n' \"\$(cat $dir/models.sha 2>/dev/null || true)\"
  printf 'nas_df=%q\n' \"\$(cat $dir/dockerfile.sha 2>/dev/null || true)\"
  printf 'nas_compose=%q\n' \"\$(cat $dir/compose.sha 2>/dev/null || true)\"
  printf 'nas_running=%q\n' \"\$(docker inspect -f '{{.State.Running}}' iris 2>/dev/null || true)\"")"

changed_app=0
changed_compose=0
changed_image=0

# --- 5. Sync binary (zstd binary delta when NAS has our previous binary, else full zstd) ---
if [[ "$nas_bin" != "$bin_sha" ]]; then
  changed_app=1
  if [[ -f $dist/.deployed.bin && -f $dist/.deployed.bin.sha && $(<$dist/.deployed.bin.sha) == "$nas_bin" ]]; then
    zstd -q -T2 -2 --long=27 --patch-from="$dist/.deployed.bin" -c "$bin" \
      | ssh "${ssh_opts[@]}" $nas "set -e; cd $dir && exec 9>.deploy.lock && flock 9
        zstd -dq --long=27 --patch-from=bin/iris-server -o bin/iris-server.new
        chmod a+rx bin/iris-server.new && mv -f bin/iris-server.new bin/iris-server
        printf '%s\n' '$bin_sha' > bin.sha"
  else
    zstd -q -T2 -2 -c "$bin" \
      | ssh "${ssh_opts[@]}" $nas "set -e; cd $dir && exec 9>.deploy.lock && flock 9
        zstd -dq -o bin/iris-server.new
        chmod a+rx bin/iris-server.new && mv -f bin/iris-server.new bin/iris-server
        printf '%s\n' '$bin_sha' > bin.sha"
  fi
fi
if [[ ! -f $dist/.deployed.bin || ! -f $dist/.deployed.bin.sha || $(<$dist/.deployed.bin.sha) != "$bin_sha" ]]; then
  ln -f "$bin" "$dist/.deployed.bin"
  printf '%s\n' "$bin_sha" > "$dist/.deployed.bin.sha"
fi

# --- 6. Sync bundled web assets when changed ---
if [[ "$nas_web" != "$web_src_sha" ]]; then
  changed_app=1
  COPYFILE_DISABLE=1 tar cf - --no-xattrs -C "$dist/web" . | zstd -q -T2 -2 \
    | ssh "${ssh_opts[@]}" $nas "set -e; cd $dir && exec 9>.deploy.lock && flock 9
      rm -rf app/web.new app/web.old && mkdir -p app/web.new
      zstd -dq | tar xf - -C app/web.new
      chmod -R a+rX app/web.new
      [ ! -d app/web ] || mv app/web app/web.old
      mv app/web.new app/web
      rm -rf app/web.old
      printf '%s\n' '$web_src_sha' > web.sha"
fi

# --- 7. Sync models when changed ---
if [[ "$nas_models" != "$models_sha" ]]; then
  changed_app=1
  echo "Uploading updated models..."
  COPYFILE_DISABLE=1 tar cf - --no-xattrs -C models . | zstd -q -T2 -2 \
    | ssh "${ssh_opts[@]}" $nas "set -e; cd $dir && exec 9>.deploy.lock && flock 9
      rm -rf models.new models.old && mkdir -p models.new
      zstd -dq | tar xf - -C models.new
      chmod -R a+rX models.new
      [ ! -d models ] || mv models models.old
      mv models.new models
      rm -rf models.old
      printf '%s\n' '$models_sha' > models.sha"
fi

# --- 8. Sync Dockerfile / docker-compose.yml when changed ---
[[ "$nas_df" == "$df_sha" ]] || changed_image=1
[[ "$nas_compose" == "$compose_sha" ]] || changed_compose=1
if (( changed_image || changed_compose )); then
  COPYFILE_DISABLE=1 tar cf - --no-xattrs Dockerfile docker-compose.yml \
    | ssh "${ssh_opts[@]}" $nas "set -e; cd $dir && exec 9>.deploy.lock && flock 9
      tar xf - -C image
      mv image/docker-compose.yml docker-compose.yml
      printf '%s\n' '$compose_sha' > compose.sha"
fi

# --- 9. Apply on NAS (rebuild only when Dockerfile changed; restart only when app changed) ---
ssh "${ssh_opts[@]}" $nas "set -e
  cd $dir && exec 9>.deploy.lock && flock 9
  if [ $changed_image -eq 1 ]; then
    # This account's home can't be written, so Docker gets its settings folder here.
    DOCKER_CONFIG=$dir/.docker DOCKER_BUILDKIT=1 docker build -q -t iris:latest image >/dev/null
    printf '%s\n' '$df_sha' > dockerfile.sha
    nohup sh -c 'docker image prune -f >/dev/null 2>&1; DOCKER_CONFIG=$dir/.docker docker builder prune -f --keep-storage=500MB >/dev/null 2>&1' </dev/null >/dev/null 2>&1 &
  fi
  if [ $changed_image -eq 1 ] || [ $changed_compose -eq 1 ] || [ '$nas_running' != 'true' ]; then
    docker compose up -d --remove-orphans 2>&1 | tail -3
  elif [ $changed_app -eq 1 ]; then
    docker restart -t 3 iris >/dev/null
  fi
  (
    if ! docker exec tailscale tailscale serve status 2>/dev/null | grep -q ':42506'; then
      docker exec tailscale tailscale serve --bg --https=42506 http://127.0.0.1:42505 >/dev/null
    fi
  ) >/dev/null 2>&1 &
  for i in \$(seq 400); do
    if wget -qO- http://127.0.0.1:42505/api/binder >/dev/null 2>&1; then
      exit 0
    fi
    sleep 0.15
  done
  echo 'Iris did not answer after 60 s'; docker logs --tail 30 iris; exit 1"

printf 'Deployed in %.1f s: %s\n' $((EPOCHREALTIME - start)) $url
