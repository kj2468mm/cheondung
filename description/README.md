# cheondung_description

- `urdf/cheondung.urdf` : 29 links, 12 actuated joints (`*_roll_joint`, `*_hip_joint`, `*_knee_joint`), 16 mimic joints.
- `urdf/cheondung_mass1220.urdf` : the same robot with weighed leg masses (2026-12-20): 1.575 kg per leg, body 4.80 kg, 11.1 kg in total, knee rods in carbon. Only masses and inertias differ. The training uses this file. The split of the leg mass between the links is an estimate.
- `urdf/cheondung_terrain.urdf`, `urdf/cheondung_terrain_mass1220.urdf` : versions for the terrain tasks (cylinders for the leg collision).
- `meshes/*.stl` : visual meshes in link frames, meters.
- `config/actuators.yaml` : gear ratios, armature, knee coupling, placeholder limits.

Conventions
- q = 0 is the CAD standing pose (feet 245 mm below the hip axis plane).
- Frames are axis-aligned with CAD: x forward, y left, z up. Base origin is midway between front and rear hip axes, on the body centerline, at hip-axis height.
- `*_knee_joint` is the shank angle relative to the thigh. The real knee motor tracks hip + knee (see actuators.yaml).
- Mimic joints (exact parallelograms): crank = +knee, rodBE = -knee, rodCF = +knee, foot = -knee.
- Collision: box per base / hip / thigh / shank, sphere at the foot tip (r 12.7 mm). Crank and rods have no collision.
- Joint limits come from the IK clamps in can_do_lg_sync.py; efforts are placeholders.
