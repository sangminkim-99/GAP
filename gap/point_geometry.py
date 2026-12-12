"""Oracle 3D-point pilot geometry; no rendering, CAD mesh, or learned dynamics.

Four virtual anchors per rigid frame: origin and three 3-cm axes. These are
pose-derived simulator correspondences, NOT visually detected surface points.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ANCHORS = np.array([[0, 0, 0], [.03, 0, 0], [0, .03, 0], [0, 0, .03]])
POINT_COUNT = 12
OBS_DIM = POINT_COUNT * 3 + 2


def transform_points(position, quaternion, anchors=ANCHORS):
    matrix = Rotation.from_quat(np.asarray(quaternion).reshape(-1, 4)).as_matrix()
    return np.einsum('tij,kj->tki', matrix, anchors) + np.asarray(position).reshape(-1, 1, 3)


def encode_observation(raw, goal_position=(.23, .1, .85)):
    """23-D official Square obs -> 12 ordered XYZ points and two finger qpos.

    Gripper anchors are in world coordinates (absolute-action reference).
    Object and goal anchors are in the moving EEF frame. EEF is a proxy for
    a calibrated wrist camera; this pilot does not claim RGB perception.
    """
    raw = np.asarray(raw)
    if raw.shape[-1] != 23:
        raise ValueError('Expected official Square object14 + EEF7 + finger2')
    shape = raw.shape[:-1]
    x = raw.reshape(-1, 23)
    pos, quat = x[:, 14:17], x[:, 17:21]
    inv = Rotation.from_quat(quat).inv().as_matrix()
    gripper = transform_points(pos, quat)
    obj = transform_points(x[:, :3], x[:, 3:7])
    goal = np.asarray(goal_position)[None, None, :] + ANCHORS[None]
    obj_local = np.einsum('tij,tkj->tki', inv, obj - pos[:, None])
    goal_local = np.einsum('tij,tkj->tki', inv, goal - pos[:, None])
    points = np.concatenate([gripper, obj_local, goal_local], axis=1)
    return np.concatenate([points.reshape(-1, 36), x[:, 21:23]], axis=-1).reshape(*shape, OBS_DIM).astype(np.float32)


def make_transport(left, right, max_translation=.004, max_rotation=.04,
                   speed_scale=1., arc_height=.0):
    """Synthesize obs23/action7 from two admitted contact-boundary observations.

    No discarded transport samples, original transport duration or commands
    enter this function. Attachment is fixed at the left boundary. Incompatible
    right-boundary grasps are rejected rather than deforming object points.
    """
    left, right = np.asarray(left), np.asarray(right)
    er = Rotation.from_quat(np.stack([left[17:21], right[17:21]]))
    ore = Rotation.from_quat(np.stack([left[3:7], right[3:7]]))
    rel_pos = er.inv().apply(np.stack([left[:3]-left[14:17], right[:3]-right[14:17]]))
    rel_rot = er.inv() * ore
    slip = float(np.linalg.norm(rel_pos[1]-rel_pos[0]))
    turn = float((rel_rot[0].inv()*rel_rot[1]).magnitude())
    if slip > .01 or turn > .25:
        raise ValueError(f'Incompatible grasp: {slip:.5f} m, {turn:.5f} rad')
    distance = np.linalg.norm(right[14:17]-left[14:17])
    angle = (er[0].inv()*er[1]).magnitude()
    # Quintic smoothstep peak derivative is 1.875. Arc derivatives add a
    # conservative vertical-motion allowance; controller runs at 20 Hz.
    steps = max(18, int(np.ceil(max(1.875*(distance+2*abs(arc_height))/max_translation,
                                   1.875*angle/max_rotation)*speed_scale)))
    u = np.linspace(0, 1, steps+1)
    s = 10*u**3 - 15*u**4 + 6*u**5
    pos = left[14:17] + s[:, None]*(right[14:17]-left[14:17])
    pos[:, 2] += arc_height*np.sin(np.pi*s)**2
    rot = Slerp([0, 1], er)(s)
    if np.any(pos[:, 2] < .86) or np.any(pos[:, 2] > 1.3):
        raise ValueError('Transport outside conservative free-space height bounds')
    obj_pos = pos + rot.apply(np.broadcast_to(rel_pos[0], pos.shape))
    obj_quat = (rot*rel_rot[0]).as_quat()
    obs = np.zeros((steps+1, 23), dtype=np.float32)
    obs[:, :3], obs[:, 3:7] = obj_pos, obj_quat
    obs[:, 14:17], obs[:, 17:21] = pos, rot.as_quat()
    obs[:, 21:23] = left[21:23]
    # The redundant object-to-gripper channels [7:14] are deliberately unused.
    actions = np.concatenate([pos[1:], rot[1:].as_rotvec(), np.ones((steps, 1))], axis=-1).astype(np.float32)
    audit = dict(steps=steps, boundary_position_error_m=slip,
                 boundary_rotation_error_rad=turn, max_step_m=float(np.linalg.norm(np.diff(pos, axis=0), axis=1).max()),
                 source='contact endpoints only; constant rigid attachment', arc_height=arc_height)
    return obs[:-1], actions, audit
