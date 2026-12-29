"""Movement job (sentences, and optionally a walking path -> a person's movement): the weights rules, the request checks, the
dense path, the call of the motion model, the result JSON, POST /motion and the routes that read the job, and the SAFETY RULE.
No Modal, no graphics card, no network, and none of Kimodo's code: the model is a stand-in and its output is made up."""
import ast
import base64
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_api
import h3_engine as h3
import motion_core as mc
from test_h3_mesh import READS, h3_jobs
from texture_service import JobError

SEG = {"text": "a person waves", "seconds": 2}
NO_COUNTRY = {}


def body(**kw):
    return {"segments": [dict(SEG)], **kw}


# ---------------------------------------------------------------- a made-up skeleton and model output

NAMES = ["Hips"] + [n for n in dict.fromkeys(mc.SOURCE_JOINTS + mc.END_JOINTS + ["LeftShoulder", "Neck2"]) if n != "Hips"]
PLACES = {"Hips": (0, 0, 0), "LeftArm": (0.2, 0.4, 0), "LeftForeArm": (0.5, 0.4, 0), "LeftToeEnd": (0.1, -1.0, 0.2),
          "RightToeEnd": (-0.1, -1.0, 0.2), "Chest": (0, 0.2, -0.01)}
NEUTRAL = np.array([PLACES.get(n, (0.01 * i, 0.02 * i, 0)) for i, n in enumerate(NAMES)], float)


def rot(axis, degrees):
    """A rotation matrix about a world axis, written out by hand (right-handed, column vectors)."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis], float)


def made_output(frames=4, feet=6):
    r = np.tile(np.eye(3), (1, frames, len(NAMES), 1, 1))
    root = np.zeros((1, frames, 3))
    root[..., 0] = 0.05 + 0.1 * np.arange(frames)
    root[..., 1] = 0.98
    root[..., 2] = -0.02
    return {"global_rot_mats": r, "root_positions": root, "foot_contacts": np.zeros((1, frames, feet), bool)}


class Skeleton:
    pass


class Model:
    """Stands in for kimodo's Kimodo object."""
    skeleton = Skeleton()

    def __init__(self):
        self.calls = []

    def __call__(self, prompts, num_frames, **kw):
        self.calls.append((prompts, num_frames, kw))
        return made_output(sum(num_frames))


def unpack(data):
    f = data["frames"]
    turn = np.frombuffer(base64.b64decode(data["turn"]), "<i2").reshape(f, 17, 4) / 32767
    root = np.frombuffer(base64.b64decode(data["root"]), "<f4").reshape(f, 3)
    contacts = np.frombuffer(base64.b64decode(data["contacts"]), np.uint8).reshape(f, 4)
    return turn, root, contacts


def apply(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2 * np.cross(u, np.cross(u, v) + w * np.array(v))


# ---------------------------------------------------------------- weights

def test_the_files_are_pinned_with_size_and_sha256_from_the_three_allowed_repos():
    got = h3.motion_downloads()
    assert h3.MOTION_TOTAL_BYTES == sum(s["size"] for _, s in got) == 2410481146
    sizes = {f"{m['folder']}/{m['file']}": s["size"] for m, s in got}
    assert sizes["motion/Kimodo-SOMA-RP-v1.2/model.safetensors"] == 1133177724
    assert sizes["motion/Qwen3-Embedding-0.6B/model.safetensors"] == 1191586416
    assert sizes["motion/kimodo-qwen3-0.6b-adapter/adapter.safetensors"] == 69815960
    assert "motion/Kimodo-SOMA-RP-v1.2/LICENSE" in sizes and len(sizes) == len(got) == 17
    for m, s in got:
        assert s["repo_id"] in ("nvidia/Kimodo-SOMA-RP-v1.2", "Qwen/Qwen3-Embedding-0.6B", "ubaada/kimodo-qwen3-0.6b-adapter")
        assert m["folder"].startswith("motion/" + s["repo_id"].split("/")[1])
        assert re.fullmatch(r"[0-9a-f]{40}", s["revision"]) and re.fullmatch(r"[0-9a-f]{64}", s["sha256"])


@pytest.mark.parametrize("repo", ["nvidia/Kimodo-SMPLX-RP-v1", "meta-llama/Meta-Llama-3-8B-Instruct", "", None])
def test_no_other_weights_are_allowed(repo, monkeypatch):
    with pytest.raises(ValueError, match="not allowed"):
        h3.check_motion_repo(repo)
    key = "Kimodo-SOMA-RP-v1.2/model.safetensors"
    monkeypatch.setitem(h3.MOTION_MODEL_SOURCES, key, {**h3.MOTION_MODEL_SOURCES[key], "repo_id": repo})
    with pytest.raises(ValueError, match="not allowed"):
        h3.motion_downloads()


def test_motion_weights_state_follows_its_own_fetch_flag(tmp_path):
    assert h3.motion_weights_state(tmp_path) == "missing"
    (tmp_path / h3.SCAN_FETCH_FLAG).write_text("1000")
    assert h3.motion_weights_state(tmp_path, now=1001) == "missing"
    (tmp_path / h3.MOTION_FETCH_FLAG).write_text("1000")
    assert h3.motion_weights_state(tmp_path, now=1001) == "downloading"
    for m in h3.MOTION_MODEL_FILES:
        p = tmp_path / m["folder"] / m["file"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    assert h3.motion_weights_state(tmp_path) == "ready" and h3.scan_weights_state(tmp_path) == "missing"


def test_the_pip_list_is_fully_pinned_and_the_code_is_pinned_to_full_commits():
    lines = [x for x in (ROOT / "requirements-motion.txt").read_text().splitlines() if x and not x.startswith("#")]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9.+]+", x) for x in lines), lines
    names = {x.split("==")[0].lower() for x in lines}
    assert {"torch", "transformers", "peft", "numpy", "scipy", "hydra-core", "omegaconf", "einops", "pydantic",
            "safetensors", "huggingface-hub", "tqdm", "pybind11", "opencv-python-headless"} <= names
    assert not names & {"gradio", "viser", "bitsandbytes", "boto3"}
    app = (ROOT / "h3_app.py").read_text()
    assert 'KIMODO_REF = "e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"' in app
    assert re.search(r'KIMODO_QWEN_REF = "[0-9a-f]{40}"', app)


def test_the_job_has_its_own_image_the_L4_card_and_a_10_minute_cap():
    src = (ROOT / "h3_app.py").read_text()
    assert 'os.environ.get("SYOK_H3_MOTION_GPU", "L4")' in src and "MOTION_MINUTES = 10 " in src
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "motion_job")
    kw = {k.arg: ast.unparse(k.value) for k in fn.decorator_list[0].keywords}
    assert kw["image"] == "motion_image" and kw["gpu"] == "GPU_MOTION" and kw["max_containers"] == "1"
    assert kw["timeout"] == "MOTION_MINUTES * 60" and h3.MOTION_CAP_MINUTES == 10


# ---------------------------------------------------------------- the request

def test_a_good_request():
    s = mc.normalize({"segments": [{"text": "  walks  ", "seconds": 10}, {"text": "坐下 sits", "seconds": 1.5}],
                      "path": [[0, 0, 0], [4, 1, 2]], "heading": 90, "seed": 7})
    assert s == {"segments": [{"text": "walks", "seconds": 10.0}, {"text": "坐下 sits", "seconds": 1.5}],
                 "path": [[0.0, 0.0, 0.0], [4.0, 1.0, 2.0]], "heading": 90.0, "seed": 7}
    assert mc.normalize(body()) == {"segments": [{"text": "a person waves", "seconds": 2.0}], "path": None, "heading": None,
                                    "seed": None}


@pytest.mark.parametrize("bad", [
    None, [], {}, {"segments": []}, {"segments": [SEG] * 6}, {"segments": [SEG], "fps": 60}, {"segments": "walk"},
    {"segments": [{"text": "a"}]}, {"segments": [{"text": "", "seconds": 2}]}, {"segments": [{"text": "...", "seconds": 2}]},
    {"segments": [{"text": "a" * 201, "seconds": 2}]}, {"segments": [{"text": 5, "seconds": 2}]},
    {"segments": [{"text": "a", "seconds": 0.5}]}, {"segments": [{"text": "a", "seconds": 10.1}]},
    {"segments": [{"text": "a", "seconds": True}]}, {"segments": [{"text": "a", "seconds": float("nan")}]},
    {"segments": [{"text": "a", "seconds": 10}] * 4},
    body(path=[[0, 0, 0]]), body(path=[[0, 0, 0]] + [[i / 100, 0, 0] for i in range(1, 61)]), body(path=[[0, 1, 0], [1, 2, 0]]),
    body(path=[[0.5, 0, 0], [1, 2, 0]]), body(path=[[0, 0, 0], [0, 1, 0]]), body(path=[[0, 0, 0], [3, 1, 0]]),
    body(path=[[0, 0, 0], [1, 101, 0]]), body(path=[[0, 0, 0], [1, float("inf"), 0]]), body(path=[[0, 0, 0], [1, 0]]),
    body(heading=-1), body(heading=361), body(heading="90"), body(seed=-1), body(seed=1.5), body(seed=True), body(seed=2 ** 32),
])
def test_a_bad_request_is_refused(bad):
    with pytest.raises(JobError):
        mc.normalize(bad)


def test_the_path_is_one_point_for_every_frame_and_the_person_stays_at_its_end():
    xz = mc.dense_path([[0, 0, 0], [1, 2, 0], [2, 2, 3]], 90)
    assert xz.shape == (90, 2) and xz[0].tolist() == [0, 0]
    assert np.allclose(xz[15], [1, 0]) and np.allclose(xz[30], [2, 0]) and np.allclose(xz[45], [2, 1.5])
    assert np.allclose(xz[60:], [2, 3])


def test_the_heading_is_the_given_one_else_the_way_the_path_goes():
    path = [[0, 0, 0], [1, 0, 0], [2, 2, 0]]
    assert mc.heading_radians({"heading": 180.0, "path": path}) == pytest.approx(math.pi)
    assert mc.heading_radians({"heading": None, "path": path}) == pytest.approx(math.pi / 2)       # +x
    assert mc.heading_radians({"heading": None, "path": None}) == 0
    forward = rot("y", math.degrees(mc.heading_radians({"heading": 90.0, "path": None}))) @ [0, 0, 1]
    assert np.allclose(forward, [1, 0, 0])                                                         # 90 = facing +x


def test_the_model_is_called_with_every_segment_as_one_clip():
    m, made = Model(), []
    s = mc.normalize({"segments": [{"text": "walks", "seconds": 2}, {"text": "sits", "seconds": 1}],
                      "path": [[0, 0, 0], [2, 0, 1]], "heading": 90})

    def constraint(skeleton, frames, xz):
        made.append((skeleton, frames, xz))
        return "PATH"

    mc.generate(m, s, constraint, True)
    (prompts, frames, kw), = m.calls
    assert prompts == ["walks", "sits"] and frames == [60, 30]
    assert kw == {"num_denoising_steps": 100, "multi_prompt": True, "constraint_lst": ["PATH"], "num_samples": 1,
                  "first_heading_angle": pytest.approx(math.pi / 2), "post_processing": True, "return_numpy": True}
    assert made[0][0] is m.skeleton and made[0][1] == list(range(90)) and made[0][2][-1] == [0.0, 1.0]
    mc.generate(m, mc.normalize(body()), lambda *a: pytest.fail("no path"), False)
    assert m.calls[-1][2]["constraint_lst"] == [] and m.calls[-1][2]["post_processing"] is False


# ---------------------------------------------------------------- the result

def test_the_17_joints_are_in_the_contracts_order():
    assert mc.JOINTS == ("hips spine chest neck head shoulder_L elbow_L wrist_L hip_L knee_L ankle_L shoulder_R elbow_R "
                         "wrist_R hip_R knee_R ankle_R").split()


@pytest.mark.parametrize("axis,degrees", [("x", 0), ("x", 90), ("y", 90), ("z", -90), ("x", 180), ("y", 180), ("z", 180),
                                          ("y", -135), ("z", 179.9)])
def test_a_matrix_becomes_the_quaternion_that_turns_the_same_way(axis, degrees):
    m = rot(axis, degrees)
    q = mc.quats(m)
    assert np.linalg.norm(q) == pytest.approx(1)
    for v in ((1, 0, 0), (0, 1, 0), (0.3, -0.5, 0.7)):
        assert np.allclose(apply(q, np.array(v, float)), m @ v)


def test_signs_never_jump():
    r = np.stack([rot("y", d) for d in range(0, 721, 10)])[:, None]
    q = mc.continuous(mc.quats(r))
    assert (q[1:] * q[:-1]).sum(-1).min() > 0.99 and q[0, 0, 3] > 0


def test_identity_is_the_t_pose_and_a_turn_is_about_the_worlds_axes():
    out = made_output(2)
    arm, fore = NAMES.index("LeftArm"), NAMES.index("LeftForeArm")
    for j in (arm, fore):
        out["global_rot_mats"][0, 1, j] = rot("z", -90)          # the left arm (+x in the T-pose) hangs down
    data = mc.result(out, NAMES, NEUTRAL, True)
    turn, _, _ = unpack(data)
    assert np.allclose(turn[0], [0, 0, 0, 1], atol=1e-4)         # no turn at all = standing in the model's T-pose
    shoulder, elbow = mc.JOINTS.index("shoulder_L"), mc.JOINTS.index("elbow_L")
    pos = np.array(data["rest"]["pos"])
    bone = pos[elbow] - pos[shoulder]
    assert np.allclose(bone, [0.3, 0, 0])
    assert np.allclose(apply(turn[1, shoulder], bone), [0, -0.3, 0], atol=1e-4)
    assert np.allclose(turn[1, mc.JOINTS.index("chest")], [0, 0, 0, 1], atol=1e-4)     # world turns, not parent-relative


def test_joints_are_taken_by_name_whatever_the_models_order():
    out = made_output(1)
    for i in range(len(NAMES)):
        out["global_rot_mats"][0, 0, i] = rot("y", i)
    order = list(reversed(range(len(NAMES))))
    shuffled = {**out, "global_rot_mats": out["global_rot_mats"][:, :, order]}
    a = mc.result(out, NAMES, NEUTRAL, True)
    b = mc.result(shuffled, [NAMES[i] for i in order], NEUTRAL[order], True)
    assert a == b
    turn, _, _ = unpack(a)
    for k, name in enumerate(mc.SOURCE_JOINTS):
        assert np.allclose(apply(turn[0, k], np.array([0, 0, 1.0])), rot("y", NAMES.index(name)) @ [0, 0, 1], atol=1e-3)


def test_the_floor_is_at_zero_the_start_is_over_the_persons_spot_and_the_heights_are_kept():
    data = mc.result(made_output(3), NAMES, NEUTRAL, False)
    turn, root, contacts = unpack(data)
    assert np.allclose(root, [[0, 0.98, 0], [0.1, 0.98, 0], [0.2, 0.98, 0]], atol=1e-6)
    pos, end = np.array(data["rest"]["pos"]), np.array(data["rest"]["end"])
    assert np.allclose(pos[0], [0, 1.0, 0])                                  # the toe tips were 1 m under the hips
    assert end[mc.JOINTS.index("ankle_L"), 1] == 0 and min(pos[:, 1].min(), end[:, 1].min()) == 0
    assert pos.shape == end.shape == (17, 3)
    assert (data["version"], data["fps"], data["frames"], data["joints"], data["foot_cleanup"]) == (1, 30, 3, mc.JOINTS, False)
    assert set(data) == {"version", "fps", "frames", "joints", "rest", "turn", "root", "contacts", "foot_cleanup"}
    assert json.loads(mc.encode(data)) == data


@pytest.mark.parametrize("feet", [4, 6])
def test_contacts_are_left_heel_left_toe_right_heel_right_toe(feet):
    out = made_output(2, feet)
    # six: heel, toe, toe tip for the left foot, then for the right
    out["foot_contacts"][0, 1, [1, feet // 2]] = True
    _, _, contacts = unpack(mc.result(out, NAMES, NEUTRAL, True))
    assert contacts.tolist() == [[0, 0, 0, 0], [0, 1, 1, 0]]


def test_thirty_seconds_stays_far_under_the_routers_8_mb():
    assert len(mc.encode(mc.result(made_output(900), NAMES, NEUTRAL, True))) < 1_000_000


def test_an_output_that_does_not_fit_is_not_a_result():
    with pytest.raises(ValueError, match="no joint called"):
        mc.result(made_output(), ["Hips"] + ["x"] * (len(NAMES) - 1), NEUTRAL, True)
    bad = made_output()
    bad["root_positions"][0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        mc.result(bad, NAMES, NEUTRAL, True)


# ---------------------------------------------------------------- the web API

class Rig:
    """The movement engine wired with a stand-in model and the real job-folder steps. The client sends NO header of its own,
    like the router's motion routes."""

    def __init__(self, tmp_path, weights="ready", runs=True, spawn_fails=False, wired=True):
        self.root = tmp_path / "jobs"
        self.root.mkdir()
        self.weights, self.runs, self.spawn_fails = weights, runs, spawn_fails
        self.calls = {"motion": 0, "weights": 0}
        kw = dict(spawn_motion=self.motion, motion_weights_state=lambda: self.weights,
                  spawn_motion_weights=self.fetch) if wired else {}
        app = h3_api.build_h3_app(self.root, lambda j: None, lambda j: None, lambda: None, lambda: "ready", **kw)
        self.c = TestClient(app)

    def fetch(self):
        self.calls["weights"] += 1

    def motion(self, job):
        self.calls["motion"] += 1
        if self.spawn_fails:
            raise RuntimeError("modal down")
        if not self.runs:
            return
        h3.begin(self.root, job, "swap")
        settings = h3.motion_job_inputs(self.root, job)
        data = mc.result(mc.generate(Model(), settings, lambda *a: "PATH", True), NAMES, NEUTRAL, True)
        h3.finish_motion(self.root, job, mc.encode(data), {"frames": data["frames"], "foot_cleanup": True,
                                                          "seed": settings["seed"]})

    def jobs(self):
        return list(self.root.iterdir())


def test_a_movement_from_start_to_delete(tmp_path):
    r = Rig(tmp_path)
    got = r.c.post("/motion", json=body()).json()
    job = got["job"]
    assert got["state"] == "queued" and got["estimate"]["swap_minutes"] is None and got["estimate"]["seconds"] == 2
    st = r.c.get(f"/status/{job}").json()
    assert (st["kind"], st["swap"]["state"], st["model_label"]) == ("motion", "done", "Kimodo")
    assert st["motion"]["frames"] == 60 and st["motion"]["foot_cleanup"] and 0 <= st["request"]["seed"] < 2 ** 32
    res = r.c.get(f"/result/{job}")
    assert res.headers["content-type"] == "application/json" and res.json()["frames"] == 60
    assert f"syok-motion-{job}.json" in res.headers["content-disposition"]
    assert r.c.delete(f"/job/{job}").json() == {"deleted": True} and not r.jobs()


def test_without_the_weights_it_is_409_downloading_and_the_fetch_starts_once(tmp_path):
    r = Rig(tmp_path, weights="missing")
    res = r.c.post("/motion", json=body())
    assert res.status_code == 409 and res.json()["weights"] == "downloading" and res.json()["message"]
    r.weights = "downloading"
    assert r.c.post("/motion", json=body()).status_code == 409
    assert r.calls == {"motion": 0, "weights": 1} and not r.jobs()


@pytest.mark.parametrize("raw,status", [(b"", 400), (b"{", 400), (b"\xff\xfe", 400), (b"[1]", 400), (b'{"segments":[]}', 400),
                                        (b"[" * 30000, 400), (b" " * (mc.MAX_BODY_BYTES + 1), 413)],
                         ids=["empty", "cut", "bytes", "list", "no segments", "deep", "huge"])
def test_a_bad_body_starts_nothing(tmp_path, raw, status):
    r = Rig(tmp_path, weights="missing")
    res = r.c.post("/motion", content=raw, headers={"content-type": "application/json"})
    assert res.status_code == status and res.json()["message"]
    assert r.calls == {"motion": 0, "weights": 0} and not r.jobs()


def test_one_press_is_one_run_and_a_start_that_fails_says_so(tmp_path):
    r = Rig(tmp_path, spawn_fails=True)
    assert r.c.post("/motion", json=body()).status_code == 500
    job = r.jobs()[0].name
    st = r.c.get(f"/status/{job}").json()
    assert st["swap"]["state"] == "error" and r.c.get(f"/result/{job}").status_code == 409
    with pytest.raises(JobError, match="already started"):
        h3.start_motion(r.root, job)


def test_an_engine_without_movements(tmp_path):
    r = Rig(tmp_path, wired=False)
    assert r.c.post("/motion", json=body()).status_code == 501 and "motion" not in r.c.get("/health").json()


def test_health_says_whether_movements_are_ready(tmp_path):
    r = Rig(tmp_path, weights="missing")
    assert r.c.get("/health").json()["motion"] == {"ready": False, "seconds": 30, "segment_seconds": 10}
    r.weights = "ready"
    assert r.c.get("/health").json()["motion"]["ready"] is True


def test_a_run_that_never_ends_is_an_error_after_its_cap(tmp_path):
    r = Rig(tmp_path, runs=False)
    job = r.c.post("/motion", json=body()).json()["job"]
    st = h3.status(r.root, job, now=10 ** 11)
    assert st["swap"]["state"] == "error" and st["swap"]["message"] == h3.MOTION_STUCK_MESSAGE


def test_the_swap_steps_never_run_on_a_movement_job(tmp_path):
    r = Rig(tmp_path)
    job = r.c.post("/motion", json=body()).json()["job"]
    for step in (h3.start_swap, h3.start_check):
        with pytest.raises(JobError, match="movement job"):
            step(r.root, job)
    assert r.c.post(f"/generate/{job}", headers={"X-Syok-Country": "MY"}).status_code == 409


def test_without_a_country_header_no_h3_job_can_be_read_or_deleted(tmp_path):
    r = Rig(tmp_path)
    for job in h3_jobs(r, tmp_path):
        for method, path in READS:
            res = r.c.request(method, path.format(job), headers=NO_COUNTRY)
            assert res.status_code == 404, (method, path)
        assert (r.root / job).is_dir()


def test_an_adapter_that_does_not_fit_stops_the_run():
    from types import SimpleNamespace as N
    import motion_gpu
    ok = N(missing_keys=["model.embed.weight"], unexpected_keys=[])
    assert motion_gpu.checked(lambda m, w: ok)("model", {"a": 1}) is ok
    for bad in (N(missing_keys=["layers.0.lora_A.weight"], unexpected_keys=[]), N(missing_keys=[], unexpected_keys=["x"])):
        with pytest.raises(RuntimeError):
            motion_gpu.checked(lambda m, w, bad=bad: bad)("model", {"a": 1})
    with pytest.raises(RuntimeError):
        motion_gpu.checked(lambda m, w: ok)("model", {})
