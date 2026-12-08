#!/bin/bash
# Wait for the S2R11g training run dir (created after the train job starts), then queue its eval set.
Q=/c/IsaacLab/scripts/autoq
L=/c/IsaacLab/logs/rsl_rl/cheondung_student_s2r11g
# status.json "pending" also lists the g train file name, so match the running "job" field only
until grep -q '"job": "20261208_0010_05_train_s2r11g"' $Q/status.json; do sleep 60; done
# wait for the training run dir: any dir other than the smoke run 2026-12-08_01-37-26
until [ -n "$(ls $L | grep -v '^2026-12-08_01-37-26$')" ]; do sleep 30; done
R=$(ls $L | grep -v '^2026-12-08_01-37-26$' | head -1)
for f in $Q/done/20261208_0010_03[0-5]_*s2r11f*.json; do
  b=$(basename $f)
  n=$(echo $b | sed -E 's/_03([0-5])_/_06\1_/; s/s2r11f/s2r11g/')
  sed -e "s#cheondung_student_s2r11f/2026-12-08_01-37-50#cheondung_student_s2r11g/$R#" -e 's/s2r11f/s2r11g/g' $f > $Q/prepared/$n
  uv run --no-project python -c "
import json,sys
p=sys.argv[1]; d=json.load(open(p))
d={k:d[k] for k in ('script','full_train','args','timeout_min') if k in d}
json.dump(d,open(p,'w'),indent=1)
" "$Q/prepared/$n"
  mv $Q/prepared/$n $Q/pending/$n
done
date; echo "run dir: $R"; ls $Q/pending
