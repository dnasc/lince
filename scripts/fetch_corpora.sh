#!/usr/bin/env bash
# Download the NIF benchmark corpora used in bench/ (third-party data, not committed).
# --ood also fetches the GERBIL out-of-domain sources read by scripts/prepare_ood_corpora.py.
# Each file is checked against the sha256 the published numbers were measured on.
set -euo pipefail

fetch() {  # url path sha256
  curl -fsSL -o "$2" "$1"
  echo "$3  $2" | shasum -a 256 -c -
}

mkdir -p data/corpus
fetch https://raw.githubusercontent.com/AKSW/n3-collection/master/Reuters-128.ttl data/corpus/reuters128.ttl \
  bb6fc49fc5469b044f444ce3284e897f3073680e844fed9d1d71169f14f78bbb
fetch https://raw.githubusercontent.com/uhh-lt/kb2vec/master/datasets/kore50.ttl data/corpus/kore50.ttl \
  df3fcc4be94f78661cba7cdf41dcbe68826be2cfa9b90c377bed11a74d619619
if [[ "${1:-}" == "--ood" ]]; then
  raw=data/corpus/ood/raw
  mkdir -p "$raw/rss500" "$raw/wikification"
  fetch https://raw.githubusercontent.com/AKSW/n3-collection/master/RSS-500.ttl "$raw/rss500/RSS-500.ttl" \
    b63fbafd2c4b234d0ce69a02bcdcadc35d4f1e2bcd79d1078867cbc188acbb99
  fetch https://cogcomp.seas.upenn.edu/Data/ACL2011WikificationData.zip "$raw/wikification.zip" \
    6a94aa1f4ea3b961cbea92597d5026bfcb895bac6ffd48114a0fc557038e9f2c
  unzip -q -o "$raw/wikification.zip" -d "$raw/wikification"
fi
ls -la data/corpus
