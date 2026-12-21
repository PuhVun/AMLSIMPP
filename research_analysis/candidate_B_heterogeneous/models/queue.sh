#!/bin/bash
# Resumable queue. Run from repo root repeatedly: `BUDGET=120 models/queue.sh`; each call does up to ~170 s of work (tool calls cap at 180 s) and resumes from checkpoints.
P=$HOME/mlenv/bin/python; R=research_analysis/candidate_B_heterogeneous/models/run_gnn.py; RES=research_analysis/candidate_B_heterogeneous/results; T0=$(date +%s)
jobs=()
for s in 0 1 2; do for m in Os Hs Ot Ht; do jobs+=("$s $m 14"); done; done
for s in 0 1 2; do for H in 7 30; do for m in Os Hs Ot Ht; do jobs+=("$s $m $H"); done; done; done
for s in 0 1 2; do for m in Os Hs Ot Ht; do jobs+=("$s $m 14 edge_shuffle"); done; for m in Ot Ht; do jobs+=("$s $m 14 order_shuffle"); done; for m in Os Hs; do jobs+=("$s $m 14 no_edge"); done; done
NS=${NSHARD:-1}; SI=${SHARD:-0}; k=-1
for j in "${jobs[@]}"; do
  k=$((k+1)); m=$((k % 4)); sh=$([ $m -eq 0 -o $m -eq 3 ] && echo 0 || echo 1); [ $sh -ne $SI ] && continue
  set -- $j; tag=$2; [ -n "$4" ] && tag=$2_$4
  [ -f $RES/res_${tag}_s$1_$3d.json ] && continue
  el=$(( $(date +%s) - T0 )); rem=$(( ${BUDGET:-110} - el )); [ $rem -lt 25 ] && { echo "budget used; rerun"; exit 3; }
  BUDGET=$rem $P $R $j; rc=$?; [ $rc -eq 3 ] && exit 3; [ $rc -ne 0 ] && { echo "FAILED: $j"; exit 1; }
done
echo ALL_DONE
