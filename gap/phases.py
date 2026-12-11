"""Offline state-based annotation; simulator state is never added to policy inputs."""
import numpy as np

PHASES = ("reach", "grasp", "transport", "place")


def first_sustained(mask, start=0, count=3):
    for t in range(start, len(mask) - count + 1):
        if np.all(mask[t:t + count]):
            return t
    raise ValueError("No sustained event detected")


def annotate(eef, obj, actions, lift_height=0.03, near_distance=0.12,
             target_radius=0.06, sustained=3, grasp_lead=6, lift_settle=6, place_lead=8):
    """Return half-open segments. Final object XY is an OFFLINE labeling proxy.

    Object xyz must be the manipulated object world position (v1.5: object[7:10]).
    A positive last action is closing in robosuite's Panda gripper convention.
    Reject ambiguous trajectories rather than inventing equal-time phases.
    """
    eef, obj, actions = map(np.asarray, (eef, obj, actions))
    n = len(actions)
    if n < 20 or len(obj) != n or len(eef) != n:
        raise ValueError("Trajectory too short or inconsistent")
    if not all(np.isfinite(x).all() for x in (eef, obj, actions)):
        raise ValueError("Non-finite trajectory")
    near = np.linalg.norm(eef - obj, axis=1) < near_distance
    closing = actions[:, -1] > 0
    grasp = first_sustained(near & closing, count=sustained)
    z0 = np.median(obj[max(0, grasp - 5):grasp + 1, 2])
    lifted = first_sustained(obj[:, 2] > z0 + lift_height, start=grasp + 3, count=sustained)
    target_xy = np.median(obj[-5:, :2], axis=0)
    place = first_sustained(
        np.linalg.norm(obj[:, :2] - target_xy, axis=1) < target_radius,
        start=lifted + 5, count=sustained)
    bounds = [0, grasp - grasp_lead, lifted + lift_settle, place - place_lead, n]
    if min(np.diff(bounds)) < sustained:
        raise ValueError("Degenerate phase; inspect thresholds / trajectory")
    return {p: [int(a), int(b)] for p, a, b in zip(PHASES, bounds, bounds[1:])}


def allowed_frames(length, segments, selected):
    mask = np.zeros(length, dtype=bool)
    for phase in selected:
        a, b = segments[phase]
        mask[a:b] = True
    return mask


def valid_window_starts(mask, frame_stack=2, seq_length=16):
    """Every source frame used by upstream SequenceDataset must be allowed.

    Includes upstream's frame-stack prefix for both actions and observations.
    Padding is disabled: no repeated actions at artificial phase boundaries.
    Returned indices are source timesteps, not compacted/concatenated indices.
    """
    mask = np.asarray(mask, dtype=bool)
    if frame_stack < 1 or seq_length < 1:
        raise ValueError("Horizons must be positive")
    candidates = np.arange(frame_stack - 1, len(mask) - seq_length + 1)
    prefix = np.r_[0, np.cumsum(~mask)]
    return candidates[(prefix[candidates + seq_length] -
                       prefix[candidates - frame_stack + 1]) == 0]
