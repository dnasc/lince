#!/usr/bin/env bash
# usage: bench/sweep.sh <kb> <corpus.ttl> <tag> [--wikidata]; runs the configurations below
set -euo pipefail
kb=$1; corpus=$2; tag=$3; shift 3
for cfg in "0 hits" "0 pagerank" "0 coherence" "10 hits" "10 coherence" "30 coherence"; do
  set -- $cfg "$@"; k=$1; algo=$2; shift 2
  out=bench/results/${tag}_${algo}_k${k}.json
  uv run python bench/evaluate.py "$kb" "$corpus" --partial-names-k "$k" --algorithm "$algo" "$@" --json "$out" > /dev/null
  python3 -c "import json; d=json.load(open('$out')); print(f\"k={$k:<3} {'$algo':<10} acc={d['accuracy']:.3f} cand_recall={d['candidate_recall']:.3f} p50={d['latency_ms']['p50']}ms p90={d['latency_ms']['p90']}ms\")"
done
