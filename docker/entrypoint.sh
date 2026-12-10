#!/bin/sh
# `lince serve` on the mounted project. Arguments after the image name are appended, so
# `docker run IMAGE --workers 4` overrides LINCE_WORKERS (argparse keeps the last value).
set -eu
for var in LINCE_PROJECT LINCE_PROFILE LINCE_HOST LINCE_PORT LINCE_WORKERS; do
  eval "value=\${$var:-}"
  if [ -z "$value" ]; then
    echo "lince-entrypoint: $var is empty; unset it to use the image default" >&2
    exit 2
  fi
done
exec lince serve \
  --project "$LINCE_PROJECT" \
  --profile "$LINCE_PROFILE" \
  --host "$LINCE_HOST" \
  --port "$LINCE_PORT" \
  --workers "$LINCE_WORKERS" \
  "$@"
