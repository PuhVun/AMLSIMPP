#!/usr/bin/env bash
# usage (from scratch dir): gen_B.sh <conf.json>
set -e
W=$HOME/work; PY=$W/venv311/bin/python; JH=$(ls -d $W/jdk-17*)
$PY $W/run_graph_gen_B.py scripts/transaction_graph_generator.py "$1" > $W/last_B.log 2>&1
mkdir -p "$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['output']['directory'])" "$1")"
$JH/bin/java -Xms1g -Xmx2g -cp "$W/classes:$(cat $W/cp.txt)" amlsim.AMLSim "$1" >> $W/last_B.log 2>&1
$PY $W/shim_run.py scripts/convert_logs.py "$1" >> $W/last_B.log 2>&1
