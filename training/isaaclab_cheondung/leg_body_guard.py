"""Leg-body collision guard for Cheondung (joint space of the simulation / policy).

The thigh, linkage and shank can hit the body when a hip joint is raised far forward or backward
(|hip| > ~65..90 deg) while the roll joint tilts the leg toward the body, even inside the joint limits.
The table below was computed offline from the CAD meshes (base.stl and the leg links of
cheondung_description, all six moving leg parts incl. the knee parallelogram) by sweeping
roll x hip x knee and recording the first roll angle that touches the body. It stores, per leg,
the largest roll angle TOWARD THE BODY that is still free, minus a 3 deg margin, on a
4 deg (hip) x 8 deg (knee) grid; each entry is the minimum over its neighbouring grid
cells, and lookups take the minimum of the four surrounding entries, so the guard stays conservative
between grid points.

Conventions (same as the simulation / RL policy):
  * angles in radians, URDF joint zero (all zeros = default standing pose)
  * leg order FL, FR, RL, RR; joint order per leg: roll, hip, knee (12 values)
  * "toward the body" is +roll for the left legs (FL, RL) and -roll for the right legs (FR, RR)
Only the roll target is changed: it is pulled back toward 0 until the pose is collision free.
Converting these joint angles to motor commands (zero offsets, signs, gear ratios, knee coupling)
is done by the caller.
"""

import math

LEG_ORDER = ("FL", "FR", "RL", "RR")
TOWARD_BODY = {"FL": 1.0, "FR": -1.0, "RL": 1.0, "RR": -1.0}  # roll sign that moves the leg toward the body
HIP0_DEG, HIP_STEP_DEG, N_HIP = -116.0, 4.0, 57
KNEE0_DEG, KNEE_STEP_DEG, N_KNEE = -44.0, 8.0, 15
ROLL_LIMIT_DEG = 35.0  # joint limit; rows not listed below are free up to this value
MARGIN_DEG = 3.0  # already included in the table

# leg -> {hip angle [deg]: [max roll toward the body [deg] for knee = -44, -36, ..., 68 deg]}
ROLL_TOWARD_BODY_MAX_DEG = {
    "FL": {
        -116: [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17],
        -112: [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17],
        -108: [19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19],
        -104: [21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
        -100: [23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23],
        -96: [25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25],
        -92: [27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27],
        -88: [30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
        -84: [32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32],
        64: [35, 35, 35, 35, 35, 35, 35, 35, 32, 31, 31, 31, 31, 32, 35],
        68: [35, 35, 35, 35, 35, 35, 35, 31, 30, 30, 30, 30, 30, 31, 35],
        72: [35, 35, 35, 35, 35, 35, 31, 29, 29, 29, 29, 29, 29, 30, 35],
        76: [35, 35, 35, 35, 35, 30, 29, 28, 28, 28, 28, 28, 28, 30, 32],
        80: [35, 35, 35, 35, 30, 28, 27, 26, 26, 26, 26, 26, 28, 29, 32],
        84: [35, 35, 35, 30, 28, 26, 26, 25, 25, 25, 26, 26, 27, 29, 32],
        88: [35, 35, 32, 27, 26, 25, 24, 24, 24, 24, 24, 25, 26, 29, 32],
        92: [35, 31, 28, 25, 24, 24, 22, 22, 22, 22, 23, 24, 26, 28, 31],
        96: [30, 27, 25, 24, 23, 21, 21, 21, 21, 21, 22, 23, 25, 27, 30],
        100: [26, 24, 23, 23, 23, 20, 20, 20, 20, 20, 20, 22, 24, 26, 29],
        104: [24, 23, 23, 23, 20, 20, 20, 20, 20, 20, 20, 21, 23, 25, 29],
        108: [24, 23, 23, 23, 20, 20, 20, 20, 20, 20, 20, 21, 23, 25, 29],
    },
    "FR": {
        -116: [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17],
        -112: [17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17],
        -108: [19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19],
        -104: [21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
        -100: [23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23],
        -96: [25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25],
        -92: [27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27],
        -88: [30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
        -84: [32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32],
        64: [35, 35, 35, 35, 35, 35, 35, 35, 32, 31, 31, 31, 31, 32, 35],
        68: [35, 35, 35, 35, 35, 35, 35, 31, 30, 30, 30, 30, 30, 31, 35],
        72: [35, 35, 35, 35, 35, 35, 31, 29, 29, 29, 29, 29, 29, 30, 35],
        76: [35, 35, 35, 35, 35, 30, 29, 28, 28, 28, 28, 28, 28, 30, 32],
        80: [35, 35, 35, 35, 30, 28, 27, 26, 26, 26, 26, 26, 28, 29, 32],
        84: [35, 35, 35, 30, 28, 26, 26, 25, 25, 25, 26, 26, 27, 29, 32],
        88: [35, 35, 32, 27, 26, 25, 24, 24, 24, 24, 24, 25, 26, 29, 32],
        92: [35, 31, 28, 25, 24, 24, 22, 22, 22, 22, 23, 24, 26, 28, 31],
        96: [30, 27, 25, 24, 23, 21, 21, 21, 21, 21, 22, 23, 25, 27, 30],
        100: [26, 24, 23, 23, 23, 20, 20, 20, 20, 20, 20, 22, 24, 26, 29],
        104: [24, 23, 23, 23, 20, 20, 20, 20, 20, 20, 20, 21, 23, 25, 29],
        108: [24, 23, 23, 23, 20, 20, 20, 20, 20, 20, 20, 21, 23, 25, 29],
    },
    "RL": {
        -116: [19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19],
        -112: [19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19],
        -108: [20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20],
        -104: [21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
        -100: [23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23],
        -96: [25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25],
        -92: [27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27],
        -88: [30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
        64: [35, 35, 35, 35, 35, 35, 35, 35, 32, 31, 31, 31, 31, 32, 35],
        68: [35, 35, 35, 35, 35, 35, 35, 31, 30, 30, 30, 30, 30, 31, 35],
        72: [35, 35, 35, 35, 35, 35, 31, 29, 29, 29, 29, 29, 29, 30, 35],
        76: [35, 35, 35, 35, 35, 30, 29, 28, 28, 28, 28, 28, 28, 30, 32],
        80: [35, 35, 35, 35, 30, 28, 27, 26, 26, 26, 26, 26, 28, 29, 32],
        84: [35, 35, 35, 30, 28, 26, 26, 25, 25, 25, 26, 26, 27, 29, 32],
        88: [35, 35, 30, 27, 26, 25, 24, 24, 24, 24, 24, 25, 26, 29, 32],
        92: [35, 30, 27, 25, 24, 22, 22, 22, 22, 22, 23, 24, 26, 28, 32],
        96: [35, 26, 25, 24, 22, 21, 21, 21, 21, 21, 22, 23, 25, 27, 30],
        100: [27, 25, 23, 23, 20, 20, 20, 20, 20, 20, 20, 22, 24, 26, 29],
        104: [25, 23, 23, 20, 20, 20, 20, 20, 20, 20, 20, 21, 23, 25, 29],
        108: [25, 23, 23, 20, 20, 20, 20, 20, 20, 20, 20, 21, 23, 25, 29],
    },
    "RR": {
        -116: [19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19],
        -112: [19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19],
        -108: [20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20],
        -104: [21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
        -100: [23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23, 23],
        -96: [25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25],
        -92: [27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27],
        -88: [30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
        64: [35, 35, 35, 35, 35, 35, 35, 35, 32, 31, 31, 31, 31, 32, 35],
        68: [35, 35, 35, 35, 35, 35, 35, 31, 30, 30, 30, 30, 30, 31, 35],
        72: [35, 35, 35, 35, 35, 35, 31, 29, 29, 29, 29, 29, 29, 30, 35],
        76: [35, 35, 35, 35, 35, 30, 29, 28, 28, 28, 28, 28, 28, 30, 32],
        80: [35, 35, 35, 35, 30, 28, 27, 26, 26, 26, 26, 26, 28, 29, 32],
        84: [35, 35, 35, 30, 28, 26, 26, 25, 25, 25, 26, 26, 27, 29, 32],
        88: [35, 35, 30, 27, 26, 25, 24, 24, 24, 24, 24, 25, 26, 29, 32],
        92: [35, 30, 27, 25, 24, 22, 22, 22, 22, 22, 23, 24, 26, 28, 32],
        96: [35, 26, 25, 24, 22, 21, 21, 21, 21, 21, 22, 23, 25, 27, 30],
        100: [27, 25, 23, 23, 20, 20, 20, 20, 20, 20, 20, 22, 24, 26, 29],
        104: [25, 23, 23, 20, 20, 20, 20, 20, 20, 20, 20, 21, 23, 25, 29],
        108: [25, 23, 23, 20, 20, 20, 20, 20, 20, 20, 20, 21, 23, 25, 29],
    },
}


def _entry(leg, i, j):
    row = ROLL_TOWARD_BODY_MAX_DEG[leg].get(int(HIP0_DEG + i * HIP_STEP_DEG))
    return ROLL_LIMIT_DEG if row is None else float(row[j])


def roll_toward_body_max(leg, hip, knee):
    """Largest collision-free roll angle toward the body [rad] for this hip / knee angle [rad]."""
    fh = (math.degrees(hip) - HIP0_DEG) / HIP_STEP_DEG
    fk = (math.degrees(knee) - KNEE0_DEG) / KNEE_STEP_DEG
    i0 = min(max(int(math.floor(fh)), 0), N_HIP - 1)
    j0 = min(max(int(math.floor(fk)), 0), N_KNEE - 1)
    i1 = min(i0 + 1, N_HIP - 1)
    j1 = min(j0 + 1, N_KNEE - 1)
    lim = min(_entry(leg, i0, j0), _entry(leg, i0, j1), _entry(leg, i1, j0), _entry(leg, i1, j1))
    return math.radians(lim)


def is_safe(leg, roll, hip, knee):
    """True if the pose keeps at least the margin away from the body."""
    return TOWARD_BODY[leg] * roll <= roll_toward_body_max(leg, hip, knee)


def clamp_roll_targets(q):
    """Return (q_safe, changed): q = 12 joint targets in LEG_ORDER x (roll, hip, knee) [rad].

    Each roll target that would bring the leg into the body for its hip / knee target is pulled back
    toward 0 to the safe limit. changed lists the legs that were limited (for logging)."""
    out = list(q)
    changed = []
    for n, leg in enumerate(LEG_ORDER):
        roll, hip, knee = out[3 * n], out[3 * n + 1], out[3 * n + 2]
        lim = roll_toward_body_max(leg, hip, knee)
        s = TOWARD_BODY[leg]
        if s * roll > lim:
            out[3 * n] = s * lim
            changed.append(leg)
    return out, changed


if __name__ == "__main__":
    # quick self-test: default pose untouched, a raised-thigh pose limited
    q0 = [0.0] * 12
    assert clamp_roll_targets(q0) == (q0, [])
    q = [0.0] * 12
    q[3 * 1 + 0], q[3 * 1 + 1] = math.radians(-35.0), math.radians(-110.0)  # FR: roll toward body, thigh up
    safe, changed = clamp_roll_targets(q)
    print("FR roll -35 deg at hip -110 deg ->", round(math.degrees(safe[3]), 1), "deg, limited legs:", changed)
