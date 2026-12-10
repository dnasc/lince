#!/bin/sh
# `lince serve` on the mounted project. Arguments after the image name are appended, so
# `docker run IMAGE --workers 4` overrides LINCE_WORKERS (argparse keeps the last value).
set -e
exec lince serve \
  --project "$LINCE_PROJECT" \
  --profile "$LINCE_PROFILE" \
  --host "$LINCE_HOST" \
  --port "$LINCE_PORT" \
  --workers "$LINCE_WORKERS" \
  "$@"
