# Cheondung RL17 robot test (policy S2R8 25398, 2026-11-26)

There is no walking log of this test (KJ's observation). From RL18 on, logs are saved automatically in 20 s pieces, so later tests have logs.

## Result (KJ's judgement)
- Walking very stable, satisfied: it no longer stamps on the ground as before.
- Speed satisfying.
- Boost: the roll splay is much smaller and it stays stable over long runs. The roll is still slightly short of what he wants.
- Roll tracking: much better. Almost perfect without boost; improved but not perfect with boost.

## Requests for the next round (KJ)
1. Better stair walking.
2. Further improvement of the roll at boost.

## Reference (simulation figures, from the S2R8 training results in the actuator fit log)
- Stair ascent gain (front): 25398 5.2 cm vs S2R5 20899 9.2 cm (in the S2R5 environment). Front foot apex at forward 0.46: 1.7 cm (23399: 4.3–4.9).
- Stair tiles: stairs_up / stairs_down 0.15 each, step height 2–12 cm (BASIC), tread 30 cm; on stairs_up the share of side and backward commands is ×0.3.
- Boost: vx up to 1.5 on flat and rough terrain. roll_mode_offset −20 (saturation 15°) is gated by side and turn commands and does not depend on vx.
