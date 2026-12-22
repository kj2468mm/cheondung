#!/bin/bash
# Camera streaming test with a temperature guard (2026-12-22, hunt for the USB controller hang after a cold start).
# usage: usb_hunt_guard.sh <seconds> <cpu pause degC> <cpu resume degC> <board pause degC>
# Stops depth-auto, runs usb_hunt.sh in pieces, pauses the streaming while the Jetson is too hot,
# logs the temperatures every 10 s to ~/depth/usbwatch/temp.log and starts depth-auto again at the end.
S=$1; HOT=$2; COOL=$3; AOHOT=$4
W=~/depth/usbwatch; end=$(( $(date +%s) + S )); hunt=0
t() { echo $(( $(cat /sys/devices/virtual/thermal/thermal_zone$1/temp) / 1000 )); }   # zone 0 AO (board), 1 CPU
stop_hunt() {
  [ $hunt -ne 0 ] || return
  kill $hunt 2>/dev/null
  for p in $(pgrep -f "depth_record.py --out /home/user/depth/rec_test"); do kill -INT $p; done
  sleep 4; hunt=0; rm -rf ~/depth/rec_test/run
}
sudo -n systemctl stop depth-auto
echo "$(cut -d' ' -f1 /proc/uptime) guard start: $S s, pause at cpu $HOT / board $AOHOT, resume at cpu $COOL" >> $W/hunt.log
while [ $(date +%s) -lt $end ]; do
  c=$(t 1); a=$(t 0); up=$(cut -d' ' -f1 /proc/uptime)
  echo "$up cpu $c board $a pwm $(cat /sys/devices/pwm-fan/cur_pwm) stream $([ $hunt -ne 0 ] && echo 1 || echo 0)" >> $W/temp.log
  if [ $hunt -ne 0 ] && { [ $c -ge $HOT ] || [ $a -ge $AOHOT ]; }; then
    echo "$up PAUSE too hot: cpu $c board $a" >> $W/hunt.log; stop_hunt
  elif [ $hunt -eq 0 ] && [ $c -le $COOL ] && [ $a -lt $AOHOT ]; then
    left=$(( end - $(date +%s) ))
    [ $left -gt 20 ] && { ~/depth/usb_hunt.sh $left >> $W/hunt.log 2>&1 & hunt=$!; }
  fi
  sleep 10
done
stop_hunt
sudo -n systemctl start depth-auto
echo "$(cut -d' ' -f1 /proc/uptime) guard over, depth-auto $(systemctl is-active depth-auto)" >> $W/hunt.log
