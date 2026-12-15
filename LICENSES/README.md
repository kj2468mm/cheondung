# Licences

Copyright (c) 2026 kj2468mm (Cheondung project).

| Part of the repository | Licence | Text |
|---|---|---|
| Code: `robot/`, `training/` | BSD-3-Clause | [BSD-3-Clause.txt](BSD-3-Clause.txt) (same as [`../LICENSE`](../LICENSE)) |
| Hardware: `hardware/`, `description/` (CAD, URDF, meshes) | CERN-OHL-P-2.0 | [CERN-OHL-P-2.0.txt](CERN-OHL-P-2.0.txt) |
| Documents and media: `docs/`, `media/`, README files | CC BY 4.0 | [CC-BY-4.0.txt](CC-BY-4.0.txt) |

Not covered by these licences:

- Third-party part models contained in the assembly STEP (Intel RealSense D415 / D405, Raspberry Pi 4 Model B,
  NVIDIA Jetson Nano, motors, bearings and other purchased parts). They belong to their manufacturers and are included only to show the assembly.
- Files under `training/isaaclab_cheondung/` follow the structure of the Isaac Lab velocity-tracking task
  (BSD-3-Clause, The Isaac Lab Project Developers); that notice applies to the parts taken from it.
- The trained policy files (`robot/pi/policy_*.npz`) are released under BSD-3-Clause like the code.

Source location for CERN-OHL-P section 4: https://github.com/kj2468mm/cheondung

`hardware/motor_driver/firmware/` holds a third-party firmware build based on ODrive 0.5.1 (MIT, ODrive Robotics). It is not covered by the licences above.
