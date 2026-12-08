#!/usr/bin/env bash
# Download the NIF benchmark corpora used in bench/ (third-party data, not committed).
set -euo pipefail
mkdir -p data/corpus
curl -sL -o data/corpus/reuters128.ttl https://raw.githubusercontent.com/AKSW/n3-collection/master/Reuters-128.ttl
curl -sL -o data/corpus/kore50.ttl https://raw.githubusercontent.com/uhh-lt/kb2vec/master/datasets/kore50.ttl
ls -la data/corpus
