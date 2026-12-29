"""The movement job's pure logic (no torch, no Modal, no GPU): the request checks, the dense path, the call of the motion
model, and turning the model's output into the result JSON. numpy only, so all of it is tested on a CPU
(tests/test_h3_motion.py) with made-up arrays and a stand-in model object.

Conventions (the same as the model's, read in nv-tlabs/kimodo at e1c219c)
    world     metres, y up, the floor is y = 0. A person facing +z has their left side on +x.
    heading   degrees about +y: 0 = facing +z, 90 = facing +x (kimodo compute_heading_angle: the same sign, in radians)
    turn      how far a joint has turned from the model's standard T-pose, about the WORLD's axes, x y z w. It is the model's
              own global rotation: with every rotation at identity its skeleton stands in that T-pose, facing +z.
    moving    a child joint is at parent + turn[parent] applied to (rest child - rest parent)
"""
import base64
import json
import math

import numpy as np

from texture_service import JobError

FPS = 30
VERSION = 1
MAX_SEGMENTS = 5
SEGMENT_SECONDS = (1.0, 10.0)            # the model makes at most 10 seconds for one sentence
MAX_SECONDS = 30.0
MAX_TEXT = 200
PATH_POINTS = (2, 60)
MAX_PATH_METRES = 100.0
MAX_SEED = 0xFFFFFFFF
MAX_BODY_BYTES = 32 * 1024
DIFFUSION_STEPS = 100                    # kimodo/scripts/generate.py's own default

# The 17 joints of the result, in this order, each with the model's joint of the same body part (looked up by NAME) and the
# model's joint at the far end of its bone. The model calls the thigh "Leg", the lower leg "Shin" and the upper arm "Arm".
# Its collar bones ("Shoulder"), second neck and lower spine joint have no place of their own here.
_MAP = [("hips", "Hips", "Spine2"), ("spine", "Spine2", "Chest"), ("chest", "Chest", "Neck1"), ("neck", "Neck1", "Head"),
        ("head", "Head", "HeadEnd"),
        ("shoulder_L", "LeftArm", "LeftForeArm"), ("elbow_L", "LeftForeArm", "LeftHand"),
        ("wrist_L", "LeftHand", "LeftHandMiddleEnd"),
        ("hip_L", "LeftLeg", "LeftShin"), ("knee_L", "LeftShin", "LeftFoot"), ("ankle_L", "LeftFoot", "LeftToeEnd"),
        ("shoulder_R", "RightArm", "RightForeArm"), ("elbow_R", "RightForeArm", "RightHand"),
        ("wrist_R", "RightHand", "RightHandMiddleEnd"),
        ("hip_R", "RightLeg", "RightShin"), ("knee_R", "RightShin", "RightFoot"), ("ankle_R", "RightFoot", "RightToeEnd")]
JOINTS = [m[0] for m in _MAP]
SOURCE_JOINTS = [m[1] for m in _MAP]
END_JOINTS = [m[2] for m in _MAP]


# ---------------------------------------------------------------- the request

def _number(v, name, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (lo <= v <= hi):       # NaN fails the range too
        raise JobError(f"{name} must be a number from {lo:g} to {hi:g}.")
    return float(v)


def normalize(body):
    """Check the JSON body of POST /motion. Returns the frozen settings:
    {"segments": [{"text", "seconds"}], "path": [[s, x, z]] | None, "heading": degrees | None, "seed": int | None}."""
    if not isinstance(body, dict):
        raise JobError('Send JSON like {"segments": [{"text": "a person waves", "seconds": 3}]}.')
    extra = sorted(set(body) - {"segments", "path", "heading", "seed"})
    if extra:
        raise JobError("Unknown field: " + str(extra[0])[:40] + ".")
    segments = body.get("segments")
    if not isinstance(segments, list) or not 1 <= len(segments) <= MAX_SEGMENTS:
        raise JobError(f"Send 1 to {MAX_SEGMENTS} segments, each with a sentence and its seconds.")
    out = []
    for s in segments:
        if not isinstance(s, dict) or set(s) != {"text", "seconds"}:
            raise JobError("Each segment needs exactly text and seconds.")
        text = s["text"].strip() if isinstance(s["text"], str) else ""
        # a sentence with no letter or number would reach the model as nothing at all
        if not any(c.isalnum() for c in text) or len(text) > MAX_TEXT:
            raise JobError(f"Each sentence must have words, at most {MAX_TEXT} characters.")
        out.append({"text": text, "seconds": _number(s["seconds"], "Seconds", *SEGMENT_SECONDS)})
    total = sum(s["seconds"] for s in out)
    if total > MAX_SECONDS + 1e-9:
        raise JobError(f"All segments together can be at most {MAX_SECONDS:g} seconds.")

    path = body.get("path")
    if path is not None:
        lo, hi = PATH_POINTS
        if not isinstance(path, list) or not lo <= len(path) <= hi \
                or any(not isinstance(p, list) or len(p) != 3 for p in path):
            raise JobError(f"The path must be {lo} to {hi} points, each [seconds, x, z].")
        path = [[_number(p[0], "A path time", 0, MAX_SECONDS), _number(p[1], "A path x", -MAX_PATH_METRES, MAX_PATH_METRES),
                 _number(p[2], "A path z", -MAX_PATH_METRES, MAX_PATH_METRES)] for p in path]
        if path[0] != [0.0, 0.0, 0.0]:
            raise JobError("The path must start at [0, 0, 0].")
        if any(b[0] <= a[0] for a, b in zip(path, path[1:])):
            raise JobError("Path times must go forward.")
        if path[-1][0] > total + 1e-9:
            raise JobError("The path ends after the movement does.")

    heading = body.get("heading")
    if heading is not None:
        heading = _number(heading, "Heading", 0, 360)
    seed = body.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED):
        raise JobError(f"Seed must be a whole number from 0 to {MAX_SEED}.")
    return {"segments": out, "path": path, "heading": heading, "seed": seed}


def segment_frames(settings):
    return [int(round(s["seconds"] * FPS)) for s in settings["segments"]]


def dense_path(path, frames):
    """[[x, z]] for EVERY frame: straight lines between the given points, and after the last point the person stays there.
    (Every frame, also because the model's code fails on a later segment that gets no path frame at all.)"""
    times = np.array([p[0] for p in path])
    at = np.arange(frames) / FPS
    return np.stack([np.interp(at, times, [p[i] for p in path]) for i in (1, 2)], axis=1)


def heading_radians(settings):
    """The direction faced at the start: the given heading, else where the path first goes, else +z."""
    if settings["heading"] is not None:
        return math.radians(settings["heading"])
    for _, x, z in settings["path"] or []:
        if math.hypot(x, z) > 0.05:
            return math.atan2(x, z)
    return 0.0


# ---------------------------------------------------------------- the model call

def generate(model, settings, path_constraint, post_processing):
    """Call kimodo's Kimodo object. `path_constraint(skeleton, frame_indices, xz)` builds its Root2DConstraintSet."""
    frames = segment_frames(settings)
    constraints = []
    if settings["path"]:
        xz = dense_path(settings["path"], sum(frames))
        constraints = [path_constraint(model.skeleton, list(range(len(xz))), xz.tolist())]
    return model([s["text"] for s in settings["segments"]], frames, num_denoising_steps=DIFFUSION_STEPS, multi_prompt=True,
                 constraint_lst=constraints, num_samples=1, first_heading_angle=heading_radians(settings),
                 post_processing=post_processing, return_numpy=True)


# ---------------------------------------------------------------- the result

def quats(mats):
    """Rotation matrices (..., 3, 3) -> unit quaternions (..., 4) as x y z w."""
    m = np.asarray(mats, dtype=np.float64)
    a, b, c = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    # four ways to the same answer; the one with the largest diagonal term is the stable one
    cand = np.stack([
        np.stack([1 + a - b - c, m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] - m[..., 1, 2]], -1),
        np.stack([m[..., 0, 1] + m[..., 1, 0], 1 - a + b - c, m[..., 1, 2] + m[..., 2, 1], m[..., 0, 2] - m[..., 2, 0]], -1),
        np.stack([m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], 1 - a - b + c, m[..., 1, 0] - m[..., 0, 1]], -1),
        np.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1], 1 + a + b + c], -1),
    ], -2)
    best = np.argmax(np.stack([1 + a - b - c, 1 - a + b - c, 1 - a - b + c, 1 + a + b + c], -1), axis=-1)
    q = np.take_along_axis(cand, best[..., None, None], axis=-2)[..., 0, :]
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def continuous(q):
    """q and -q are the same turn: pick signs so a joint's numbers never jump from one frame (axis 0) to the next."""
    q = q.copy()
    q[0] *= np.where(q[0, ..., 3:] < 0, -1, 1)
    for i in range(1, len(q)):
        q[i] *= np.where((q[i] * q[i - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    return q


def _b64(a, kind):
    return base64.b64encode(np.ascontiguousarray(a, dtype=kind).tobytes()).decode("ascii")


def _one(a):
    """The model answers with a leading axis of one sample."""
    a = np.asarray(a)
    return a[0] if a.ndim >= 3 and a.shape[0] == 1 else a


def result(output, names, neutral, foot_cleanup):
    """The result dict from the model's output. `names`: the model skeleton's joint names, in its order; `neutral`: its joint
    positions (J, 3) in the standard T-pose, hips at the origin."""
    index = {n: i for i, n in enumerate(names)}
    missing = [n for n in SOURCE_JOINTS + END_JOINTS if n not in index]
    if missing:
        raise ValueError("the model's skeleton has no joint called " + ", ".join(missing))
    src = [index[n] for n in SOURCE_JOINTS]
    rot = _one(output["global_rot_mats"])[:, src]
    root = np.array(_one(output["root_positions"]), dtype=np.float64)
    contacts = _one(output["foot_contacts"])
    frames = len(rot)
    if contacts.shape[-1] == 6:                          # heel, toe, toe tip for each foot: the tip repeats the toe
        contacts = contacts[:, [0, 1, 3, 4]]
    if not frames or root.shape != (frames, 3) or contacts.shape != (frames, 4):
        raise ValueError("the model's output does not fit together")
    if not (np.isfinite(rot).all() and np.isfinite(root).all()):
        raise ValueError("the model's output has numbers that are not finite")
    root[:, [0, 2]] -= root[0, [0, 2]]                   # the movement starts over the person's own spot

    neutral = np.asarray(neutral, dtype=np.float64)
    hips = neutral[index["Hips"]]
    move = np.array([-hips[0], -neutral[:, 1].min(), -hips[2]])       # the lowest point of the T-pose stands on y = 0
    rest = {k: np.round(neutral[[index[n] for n in which]] + move, 5).tolist()
            for k, which in (("pos", SOURCE_JOINTS), ("end", END_JOINTS))}
    q = continuous(quats(rot))
    return {"version": VERSION, "fps": FPS, "frames": frames, "joints": JOINTS, "rest": rest,
            "turn": _b64(np.round(np.clip(q, -1, 1) * 32767), "<i2"), "root": _b64(root, "<f4"),
            "contacts": _b64(contacts > 0.5, "u1"), "foot_cleanup": bool(foot_cleanup)}


def encode(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
