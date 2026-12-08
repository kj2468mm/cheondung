#!/bin/sh
# Keep the static robot-link address 10.0.0.2/24 on eth0 of the Jetson.
# NetworkManager 1.10 sets the profile's static address only after DHCP has answered, so without a router the
# address would never appear. This loop adds it by hand - but only once NetworkManager has started to activate
# "Wired connection 1" on eth0. Adding it earlier (seen 2026-12-09) makes NetworkManager adopt the interface as an
# external connection "eth0" and it then never asks for a DHCP address.
while true; do
    con=$(nmcli -t -f GENERAL.CONNECTION dev show eth0 2>/dev/null | cut -d: -f2)
    if [ "$con" = "Wired connection 1" ]; then
        ip -4 addr show dev eth0 | grep -q "10.0.0.2/24" || ip addr add 10.0.0.2/24 dev eth0 2>/dev/null
    fi
    sleep 2
done
