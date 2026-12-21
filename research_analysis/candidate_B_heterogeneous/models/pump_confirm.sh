#!/usr/bin/env bash
# usage (from repo root): pump_confirm.sh "<seeds A>" "<seeds B>" ["<seeds C>"]  - parallel time-boxed shards; re-run until all print SHARD DONE
P=$HOME/mlenv/bin/python; R=research_analysis/candidate_B_heterogeneous/models/run_confirm.py
shard() { for s in $1; do NJOBS=${NJOBS:-1} BUDGET=${BUDGET:-1e9} timeout 172 $P $R $s --test || return; done; echo "SHARD DONE: $1"; }
i=0; for a in "$@"; do shard "$a" > /tmp/shard$i.txt 2>&1 & i=$((i+1)); done
wait; for j in $(seq 0 $((i-1))); do tail -2 /tmp/shard$j.txt; done; free -m | sed -n 2p
