#!/bin/bash
# Run the recorder until the time is over; after every end (camera failure) bring the USB back and start again.
# usage: usb_hunt.sh <seconds> [extra recorder arguments]      2026-12-22, hunt for the USB controller hang
# The recordings are throw-away: ~/depth/rec_test/run (the one before is deleted at each start).
cd ~/depth; S=$1; shift; end=$(( $(date +%s) + S )); n=0
while [ $(date +%s) -lt $end ]; do
  n=$((n+1)); rm -rf ~/depth/rec_test/run
  echo "$(cut -d' ' -f1 /proc/uptime) run $n start: $*"
  timeout -s INT $(( end - $(date +%s) + 3 )) python3 -u depth_record.py --out ~/depth/rec_test --name run --minutes 90 "$@" | grep --line-buffered -vE "^part +[0-9]+ "
  echo "$(cut -d' ' -f1 /proc/uptime) run $n ended"
  [ $(date +%s) -lt $end ] && { sudo -n python3 ~/depth/usb_restart.py 2>&1 | tail -2; sleep 5; }
done
rm -rf ~/depth/rec_test/run; echo "$(cut -d' ' -f1 /proc/uptime) hunt over"
