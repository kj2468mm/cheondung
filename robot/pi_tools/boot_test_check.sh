#!/bin/bash
# After the "boot without the router" experiment: read the Pi link log and the Jetson service log.
# Run on the PC (Git Bash): bash robot/pi_tools/boot_test_check.sh
# The two ssh targets are examples: replace them with the account and address of your Pi and Jetson.
echo "===== Pi: newest boot log"
ssh -o ConnectTimeout=10 pi@192.168.1.10 '
f=$(ls -t ~/depth_link_log/boot_*.log | head -1); echo $f; ls ~/depth_link_log; head -1 $f
echo "-- first second with packets / first with static address / first with router address / first carrier:"
awk "!/^#/ && \$3>0 {print \"packets:\", \$0; exit}" $f
awk "!/^#/ && \$8==\"yes\" {print \"static :\", \$0; exit}" $f
awk "!/^#/ && \$9==\"yes\" {print \"router :\", \$0; exit}" $f
awk "!/^#/ && \$7==\"1\" {print \"carrier:\", \$0; exit}" $f
echo "-- while the router address was absent: seconds, packets, lost"
awk "!/^#/ && \$9==\"no\" {s++; p+=\$3; l+=\$5} END{print s+0, p+0, l+0}" $f
echo "-- whole log: seconds, seconds with >=9 packets, packets, lost"
awk "!/^#/ {s++; p+=\$3; l+=\$5; if(\$3>=9)g++} END{print s+0, g+0, p+0, l+0}" $f
echo "-- first 5 and last 3 lines:"; grep -v "^#" $f | head -5; tail -3 $f
uptime; systemctl is-active quad.service depth-link-log | tr "\n" " "; echo' 2>/dev/null
echo "===== Jetson: service since boot"
ssh -o ConnectTimeout=10 user@192.168.1.20 '
uptime; systemctl is-active depth-pipeline; ip -4 -br addr show eth0
journalctl -b -u depth-pipeline --no-pager | grep -E "Started|exited|restart|no camera|gave no frame|sending" | cut -c1-140 | head -12
journalctl -b -u depth-pipeline --no-pager | grep " s | " | sed "s/ | pre.*latent\[0:3\] \[[^]]*\]//" | cut -c1-160 | head -8' 2>/dev/null
