#!/bin/sh
# `lince serve` on the mounted project or a standalone KB with its ranker card.
# Arguments after the image name are appended, so
# `docker run IMAGE --workers 4` overrides LINCE_WORKERS (argparse keeps the last value).
set -eu
for var in LINCE_HOST LINCE_PORT LINCE_WORKERS; do
  eval "value=\${$var:-}"
  if [ -z "$value" ]; then
    echo "lince-entrypoint: $var is empty; unset it to use the image default" >&2
    exit 2
  fi
done
if [ -n "${LINCE_KB:-}" ]; then
  : "${LINCE_MODEL_CARD:?lince-entrypoint: set LINCE_MODEL_CARD with LINCE_KB}"
  if [ -n "${LINCE_MODEL_DIR:-}" ]; then
    set -- --model-dir "$LINCE_MODEL_DIR" "$@"
  fi
  if [ -n "${LINCE_CARD_ROOT:-}" ]; then
    set -- --card-root "$LINCE_CARD_ROOT" "$@"
  fi
  if [ "${LINCE_ALLOW_KB_MISMATCH:-0}" = 1 ]; then
    set -- --allow-kb-mismatch "$@"
  fi
  set -- --kb "$LINCE_KB" serve --model-card "$LINCE_MODEL_CARD" \
    --host "$LINCE_HOST" --port "$LINCE_PORT" --workers "$LINCE_WORKERS" "$@"
  if [ "${LINCE_WIKIDATA:-0}" = 1 ]; then
    set -- --wikidata "$@"
  fi
  exec lince "$@"
fi
: "${LINCE_PROJECT:?lince-entrypoint: set LINCE_PROJECT or LINCE_KB}"
: "${LINCE_PROFILE:?lince-entrypoint: set LINCE_PROFILE for project serving}"
exec lince serve \
  --project "$LINCE_PROJECT" \
  --profile "$LINCE_PROFILE" \
  --host "$LINCE_HOST" \
  --port "$LINCE_PORT" \
  --workers "$LINCE_WORKERS" \
  "$@"
