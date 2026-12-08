#!/bin/bash
# Wait for the S2R11n training job to start, then queue its eval set (copied from the finished S2R11m evals).
Q=/c/IsaacLab/scripts/autoq
L=/c/IsaacLab/logs/rsl_rl/cheondung_student_s2r11n
until grep -q '"job": "20261209_0605_11_train_s2r11n"' $Q/status.json; do sleep 60; done
# the smoke run made one dir before; the training run dir is the newest one, created after the job started
until [ "$(ls $L | wc -l)" -ge 2 ]; do sleep 30; done
R=$(ls $L | sort | tail -1)
for f in $Q/done/20261209_0345_09[0-5]_*s2r11m*.json; do
  n=$(basename $f | sed -e 's/20261209_0345_09/20261209_0605_09/' -e 's/s2r11m/s2r11n/')
  sed -e "s#cheondung_student_s2r11m/2026-12-09_03-35-36#cheondung_student_s2r11n/$R#" -e 's/s2r11m/s2r11n/g' $f > $Q/prepared/$n
  uv run --no-project python -c "
import json,sys
p=sys.argv[1]; d=json.load(open(p))
d={k:d[k] for k in ('script','full_train','args','timeout_min') if k in d}
json.dump(d,open(p,'w'),indent=1)
" "$Q/prepared/$n"
  mv $Q/prepared/$n $Q/pending/$n
done
date; echo "run dir: $R"; ls $L; ls $Q/pending
