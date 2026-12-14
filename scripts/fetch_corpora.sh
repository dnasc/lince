#!/usr/bin/env bash
# Download the NIF benchmark corpora used in bench/ (third-party data, not committed).
# --ood also fetches the GERBIL out-of-domain sources read by scripts/prepare_ood_corpora.py.
set -euo pipefail
mkdir -p data/corpus
curl -sL -o data/corpus/reuters128.ttl https://raw.githubusercontent.com/AKSW/n3-collection/master/Reuters-128.ttl
curl -sL -o data/corpus/kore50.ttl https://raw.githubusercontent.com/uhh-lt/kb2vec/master/datasets/kore50.ttl
if [[ "${1:-}" == "--ood" ]]; then
  raw=data/corpus/ood/raw
  mkdir -p "$raw/rss500" "$raw/wikification"
  curl -sL -o "$raw/rss500/RSS-500.ttl" https://raw.githubusercontent.com/AKSW/n3-collection/master/RSS-500.ttl
  curl -sL -o "$raw/wikification.zip" https://cogcomp.seas.upenn.edu/Data/ACL2011WikificationData.zip
  unzip -q -o "$raw/wikification.zip" -d "$raw/wikification"
fi
ls -la data/corpus
