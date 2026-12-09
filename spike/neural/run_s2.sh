#!/bin/sh
# Stage-2 ablation batch: attention with / without the hand-crafted collective features.
cd "$(dirname "$0")" || exit 1
PY=/Users/daniel/Documents/projects/data-ml/agdistis-ng/.venv/bin/python
J=../../.tmp/s2.jsonl
C="--budget 6000 --epochs 20 --cosine"
$PY nn.py --arch attn --feats local --emb gnn --seeds 1 $C --tag attn_local_gnn --json $J
$PY nn.py --arch attn --feats local --emb gnn,desc --seeds 0,1 $C --tag attn_local_gnn_desc --json $J
$PY nn.py --arch attn --feats local --seeds 0,1 $C --tag attn_local_noemb --json $J
$PY nn.py --arch attn --feats D --seeds 0,1 $C --tag attn_D_noemb --json $J
$PY nn.py --arch attn --feats D --emb gnn --seeds 0,1 $C --tag attn_D_gnn --json $J
$PY nn.py --arch attn --feats local --emb gnn --layers 4 --drop 0.2 --seeds 0,1 $C --tag attn_local_gnn_L4d2 --json $J
