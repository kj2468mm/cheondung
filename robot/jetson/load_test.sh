#!/bin/bash
# Depth pipeline load test on the Jetson: bash load_test.sh <rate Hz> <encoder repeats> <seconds>
# Prints the pipeline reports, then input voltage / current (INA3221 rail 0 = POM_5V_IN, 5 Hz samples) and new OC alarms.
D=/sys/bus/i2c/drivers/ina3221x/6-0040/iio:device0
oc0=$(dmesg | grep -c "OC ALARM")
( while true; do echo "$(sudo -n cat $D/in_voltage0_input) $(sudo -n cat $D/in_current0_input)"; sleep 0.2; done ) > /tmp/pwr.txt &
PW=$!
python3 ~/depth/depth_pipeline.py --engine ~/enc_test/test_encoder_fp16.engine --rate $1 --repeat $2 --seconds $3 --report 8 2>&1 | grep -v "^binding"
kill $PW
awk '{v+=$1; c+=$2; if(min==""||$1<min)min=$1; if($2>max)max=$2; n++} END {printf "power: %d samples | voltage mean %.0f mV min %d mV | current mean %.0f mA max %d mA\n", n, v/n, min, c/n, max}' /tmp/pwr.txt
echo "new OC alarms: $(( $(dmesg | grep -c "OC ALARM") - oc0 )) | temp $(cat /sys/devices/virtual/thermal/thermal_zone*/temp | sort -n | tail -1)"
