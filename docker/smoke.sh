#!/bin/sh
# usage: smoke.sh <image> <project dir>
# Serves the project locally and from the image (mounted read-only), posts the same document to
# both and fails unless the entities match and the container's HEALTHCHECK passes.
set -eu
IMAGE=$1
P=$(cd "$2" && pwd)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LPORT=${LPORT:-18091}
CPORT=${CPORT:-18092}
NAME=lince-smoke-$$
DOC='{"text": "O Fortaleza venceu o Corinthians no Castelão e o técnico elogiou o time.", "mentions": [{"start": 2, "end": 11}, {"start": 21, "end": 32}, {"start": 36, "end": 44}]}'
TMP=$(mktemp -d)
PID=

for port in "$LPORT" "$CPORT"; do
  if curl -s -o /dev/null "http://127.0.0.1:$port/"; then
    echo "smoke: port $port already answers; stop that server or set LPORT/CPORT" >&2
    exit 1
  fi
done

cleanup() {
  [ -n "$PID" ] && kill "$PID" 2>/dev/null || true
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  rm -rf "$TMP"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# the venv's launcher, not `uv run`, so $PID is the server itself
"$ROOT/.venv/bin/lince" serve --project "$P" --profile fast --port "$LPORT" >"$TMP/local.log" 2>&1 &
PID=$!
docker run -d --name "$NAME" --health-interval 2s --health-start-period 60s \
  -p "127.0.0.1:$CPORT:8080" -v "$P:/project:ro" "$IMAGE" >/dev/null

fail() {
  echo "smoke: $1" >&2
  echo "--- local server" >&2
  cat "$TMP/local.log" >&2
  echo "--- container" >&2
  docker logs "$NAME" >&2 || true
  exit 1
}
wait_up() {
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 && return 0
    kill -0 "$PID" 2>/dev/null || fail "the local server exited"
    [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" = true ] || fail "the container exited"
    sleep 0.5
  done
  fail "nothing answers on port $1"
}
wait_up "$LPORT"
wait_up "$CPORT"

for port in "$LPORT" "$CPORT"; do
  curl -sf -X POST "http://127.0.0.1:$port/disambiguate" \
    -H 'content-type: application/json' -d "$DOC" >"$TMP/$port.json"
done
python3 - "$TMP/$LPORT.json" "$TMP/$CPORT.json" <<'EOF'
import json, math, sys
local, container = (json.load(open(p))["entities"] for p in sys.argv[1:])
print(json.dumps(container, ensure_ascii=False))
key = lambda e: (e["surface"], e["start"], e["end"], e["entity"])
same = (
    local
    and [key(e) for e in local] == [key(e) for e in container]
    and all(math.isclose(a["score"], b["score"], rel_tol=1e-6, abs_tol=1e-9)
            for a, b in zip(local, container))
)
if not same:
    sys.exit(f"smoke: entities differ\nlocal:     {local}\ncontainer: {container}")
print(f"smoke: {len(local)} entities identical (local vs container)")
EOF

status=
for _ in $(seq 1 30); do
  status=$(docker inspect -f '{{.State.Health.Status}}' "$NAME")
  [ "$status" = healthy ] && break
  sleep 1
done
echo "smoke: container health: $status $(curl -sf "http://127.0.0.1:$CPORT/health")"
[ "$status" = healthy ]
