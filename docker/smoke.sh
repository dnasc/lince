#!/bin/sh
# usage: smoke.sh <image> <project dir>
# Serves the project locally and from the image (mounted read-only), posts the same document to
# both and fails unless the entities are identical and the container's HEALTHCHECK passes.
set -eu
IMAGE=$1
P=$(cd "$2" && pwd)
LPORT=${LPORT:-18091}
CPORT=${CPORT:-18092}
NAME=lince-smoke-$$
DOC='{"text": "O <entity>Fortaleza</entity> venceu o <entity>Corinthians</entity> no <entity>Castelão</entity> e o técnico elogiou o time."}'
TMP=$(mktemp -d)

uv run lince serve --project "$P" --profile fast --port "$LPORT" >"$TMP/local.log" 2>&1 &
PID=$!
cleanup() {
  kill "$PID" 2>/dev/null || true
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  rm -rf "$TMP"
}
trap cleanup EXIT INT TERM
docker run -d --name "$NAME" --health-interval 2s --health-start-period 60s \
  -p "127.0.0.1:$CPORT:8080" -v "$P:/project:ro" "$IMAGE" >/dev/null

wait_up() {
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$1/kb/stats" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  echo "smoke: nothing answers on port $1" >&2
  cat "$TMP/local.log" >&2
  docker logs "$NAME" >&2
  return 1
}
wait_up "$LPORT"
wait_up "$CPORT"

for port in "$LPORT" "$CPORT"; do
  curl -sf -X POST "http://127.0.0.1:$port/disambiguate" \
    -H 'content-type: application/json' -d "$DOC" >"$TMP/$port.json"
done
python3 - "$TMP/$LPORT.json" "$TMP/$CPORT.json" <<'EOF'
import json, sys
local, container = (json.load(open(p))["entities"] for p in sys.argv[1:])
print(json.dumps(container, ensure_ascii=False))
if not local or local != container:
    sys.exit(f"smoke: entities differ\nlocal:     {local}\ncontainer: {container}")
print(f"smoke: {len(local)} entities identical (local vs container)")
EOF

for _ in $(seq 1 30); do
  status=$(docker inspect -f '{{.State.Health.Status}}' "$NAME")
  [ "$status" = healthy ] && break
  sleep 1
done
echo "smoke: container health: $status"
[ "$status" = healthy ]
