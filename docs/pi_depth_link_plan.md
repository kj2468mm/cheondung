# Pi side of the depth link - PLAN ONLY (KJ 2026-12-09: apply later, when the depth policy goes in)

Nothing of this is on the Pi yet. /home/pi/rl is unchanged; the Jetson side is done (scripts\jetson\depth_pipeline.py).

## What exists
- Wired link through the Anyport AP-GLAN12SP (acts as a gigabit switch, works with the router side unplugged).
- Static addresses added on 2026-12-09 next to DHCP, NetworkManager profile "Wired connection 1" on both boards:
  Pi eth0 10.0.0.1/24, Jetson eth0 10.0.0.2/24, ipv4.dhcp-timeout 2147483647 (keep trying DHCP, never give up).
  Undo: sudo nmcli con mod "Wired connection 1" -ipv4.addresses 10.0.0.1/24 ipv4.dhcp-timeout 0 ; sudo nmcli device reapply eth0
  (10.0.0.2/24 on the Jetson). The addresses given by the router still work for ssh.
- Jetson -> Pi: UDP 10.0.0.1:5606, 20 Hz (since 2026-12-11; was 10 Hz), 149 bytes, struct "<4sIdBI32f":
  "CDL1", sequence, capture time (Jetson clock), flags (bit0 D415 fresh, bit1 D405 fresh), loop time us, 32 x latent.
- Pi -> Jetson (optional): UDP 10.0.0.2:5607, 21 bytes, struct "<4sIdBI": "CDA1", answered sequence, Pi clock,
  Pi flags (bit0 = policy uses the latent), reserved. Reference implementation: scripts\pi\latent_recv_test.py.

## To add to the Pi code (new CTRL_VER, files in cheondung_pi_rl, KJ's OK before copying / restarting)
1. Receiver: non-blocking UDP socket on port 5606, drained once per 50 Hz control step (no thread needed; a read of
   an empty socket costs microseconds). Keep the newest valid packet (magic, length 149, sequence newer than the last).
   Answer each accepted packet with "CDA1".
2. Latent used by the policy each step:
   - packet younger than 0.3 s (by Pi receive time) and both camera flags set -> latent of the packet (held between
     packets: 20 Hz source, 50 Hz policy -> held 2 or 3 steps; the training must hold it the same way);
   - otherwise -> 32 zeros ("blind") and a warning to the controller (new code, e.g. <E,10,depth lost>), cleared
     when packets return. One camera not fresh: decide at training time (zero everything, or train with per-camera
     dropout and pass it through).
3. Policy input: proprioception as now + 32 latent values appended at the end (input weights of the new columns
   start at zero, so a zero latent reproduces the blind policy). Needs the new policy file -> export / deploy only
   with KJ's OK.
4. Log per step: latent age, sequence, flags, used / zeroed, so robot logs show when the depth was in use.
5. Safety: the receiver must never block or raise into the control loop (try / except around the socket, ignore
   malformed packets); the Jetson being off, rebooting or flooding must not change the loop timing. Bind to
   10.0.0.1 only, so packets from the Wi-Fi side are ignored.
6. Test order: (a) receiver alone with logging, policy unchanged (latent ignored) -> check ages / losses while
   walking; (b) policy with latent on a stand; (c) floor.

## Training side that this plan assumes
- Sim cameras at 20 Hz; latent held 2-3 policy steps; image-to-policy delay about 125 ms worst case (measured 12-11) -> randomise 60-140 ms; latent dropout to zeros for random stretches
  (Jetson loss), per-camera dropout if single-camera failures are to be passed through.

## Open
- Boot with no router: failed on the Jetson in test #1 (NM 1.10 sets the static address only after DHCP); fixed with
  robot-link-addr.service on the Jetson (gated on NetworkManager); passed the no-router boot test on 12-09 07:10. Old note: power both boards
  "pi: answers" (needs a receiver on the Pi) or ping 10.0.0.1 from the Jetson console.
- Jetson autostart: installed 2026-12-09 (depth-pipeline.service, see HANDOFF.md).
- Clock offset Pi / Jetson is not needed (ages are measured on the Pi's own clock).
