#!/bin/bash
# Wait for the S2R11i training job to start, then queue its eval set (copied from the finished S2R11f evals).
Q=/c/IsaacLab/scripts/autoq
L=/c/IsaacLab/logs/rsl_rl/cheondung_student_s2r11i
until grep -q '"job": "20261208_0010_08_train_s2r11i"' $Q/status.json; do sleep 60; done
N0=$(ls $L 2>/dev/null | wc -l)
# the smoke run made one dir before; the training run dir is the newest one, created after the job started
until [ "$(ls $L | wc -l)" -ge 2 ]; do sleep 30; done
R=$(ls $L | sort | tail -1)
for f in $Q/done/20261208_0010_03[0-5]_*s2r11f*.json; do
  b=$(basename $f)
  n=$(echo $b | sed -E 's/_03([0-5])_/_09\1_/; s/s2r11f/s2r11i/')
  sed -e "s#cheondung_student_s2r11f/2026-12-08_01-37-50#cheondung_student_s2r11i/$R#" -e 's/s2r11f/s2r11i/g' $f > $Q/prepared/$n
  uv run --no-project python -c "
import json,sys
p=sys.argv[1]; d=json.load(open(p))
d={k:d[k] for k in ('script','full_train','args','timeout_min') if k in d}
json.dump(d,open(p,'w'),indent=1)
" "$Q/prepared/$n"
  mv $Q/prepared/$n $Q/pending/$n
done
date; echo "run dir: $R (dirs before: $N0)"; ls $L; ls $Q/pending
