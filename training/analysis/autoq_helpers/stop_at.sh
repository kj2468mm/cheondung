#!/bin/bash
# Stop all autoq work at a given clock time today (KJ 2026-12-09: "stop the whole training schedule at 09:30").
# Usage: bash stop_at.sh 0930   -> at 09:30: hold the pending jobs, stop the runner, kill the running job.
Q=/c/IsaacLab/scripts/autoq
T=${1:-0930}
until [ "$(date +%H%M)" \> "$T" ] || [ "$(date +%H%M)" = "$T" ]; do sleep 20; done
date
mkdir -p $Q/prepared/held_$T
mv $Q/pending/*.json $Q/prepared/held_$T/ 2>/dev/null
echo "held jobs:"; ls $Q/prepared/held_$T
touch $Q/STOP
if grep -q '"state": "running"' $Q/status.json; then echo "killing running job:"; grep '"job"' $Q/status.json; touch $Q/KILL; fi
sleep 30; cat $Q/status.json; ls $Q | grep -E "STOP|KILL"
