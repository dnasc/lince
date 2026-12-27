#!/bin/sh
# usage: smoke.sh "<lince launcher>" <project dir> <port>
set -e
CLI=$1; P=$2; PORT=$3
$CLI serve --project "$P" --profile fast --port "$PORT" >/dev/null 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT
for _ in $(seq 1 60); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 0.5
done
curl -sf -X POST "http://127.0.0.1:$PORT/disambiguate" -H 'content-type: application/json' \
  -d '{"text": "O Fortaleza venceu o Corinthians e o técnico elogiou o time.", "mentions": [{"start": 2, "end": 11}, {"start": 21, "end": 32}]}'
echo
