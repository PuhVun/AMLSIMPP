#!/bin/bash
# Sequential on purpose: three parallel processes were OOM-killed on the 3.9 GB workspace. Stops on first failure.
# usage: run_all.sh   (from repo root)
P=$HOME/mlenv/bin/python; R=research_analysis/candidate_B_heterogeneous/models/run_gnn.py
run() { $P $R "$@" || { echo "FAILED: $*"; exit 1; }; }
for s in 0 1 2; do for m in Os Hs Ot Ht; do run $s $m 14; done; done          # primary horizon with grid search
for s in 0 1 2; do for H in 7 30; do for m in Os Hs Ot Ht; do run $s $m $H; done; done; done   # other horizons, config transferred from 14d
for s in 0 1 2; do
  for m in Os Hs Ot Ht; do run $s $m 14 edge_shuffle; done
  for m in Ot Ht; do run $s $m 14 order_shuffle; done
  for m in Os Hs; do run $s $m 14 no_edge; done
done
echo DONE
