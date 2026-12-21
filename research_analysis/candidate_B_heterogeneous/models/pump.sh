#!/bin/bash
# one tool call's worth of work: 2 shards in parallel, ~165 s wall
cd $HOME/mnt/amlsim; Q=research_analysis/candidate_B_heterogeneous/models/queue.sh
NSHARD=2 SHARD=0 BUDGET=${1:-120} $Q > /tmp/q0.txt 2>&1 & NSHARD=2 SHARD=1 BUDGET=${1:-120} $Q > /tmp/q1.txt 2>&1 & wait
tail -n 2 /tmp/q0.txt /tmp/q1.txt
