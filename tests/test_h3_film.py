"""Film clip job (start picture, optional end picture, one sentence -> a clip): the pure graph functions, POST /film and the
routes that read the job. No Modal, no GPU, no network."""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_engine as h3
import texture_service as svc
from texture_service import JobError
from test_swapkit import make_video
from test_texture_service import SKIN, photo_bytes

FL2VA = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
LORA = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
OK = {"X-Syok-Country": "MY"}


def picture(w=854, h=480, ext=".png"):
    return cv2.imencode(ext, np.full((h, w, 3), 90, np.uint8))[1].tobytes()


def fill(d, names):
    for m in h3.MODEL_FILES + h3.FILM_MODEL_FILES:
        if m["file"] in names:
            (d / m["folder"]).mkdir(parents=True, exist_ok=True)
            (d / m["folder"] / m["file"]).write_bytes(b"x")


# ---------------------------------------------------------------- model files

def test_the_film_files_are_pinned_with_size_and_sha256():
    got = h3.film_downloads()
    assert [(m["folder"], m["file"]) for m, _ in got] == [("diffusion_models", FL2VA), ("loras", LORA)]
    assert [s["size"] for _, s in got] == [20970379616, 1956193000]
    assert [s["sha256"] for _, s in got] == ["e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
                                             "2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e"]
    for _, s in got:
        assert s["repo_id"] == "Comfy-Org/MiniMax-H3" and re.fullmatch(r"[0-9a-f]{40}", s["revision"])
        assert s["path_in_repo"].endswith(".safetensors")


def test_the_swap_needs_no_film_file_and_the_film_needs_no_swap_model(tmp_path):
    assert not {FL2VA, LORA} & {m["file"] for m in h3.MODEL_FILES}
    fetched = [m["file"] for m, _ in h3.film_fetch_list()]
    assert sorted(fetched) == sorted([*h3.FILM_SHARED_FILES, FL2VA, LORA])
    fill(tmp_path, fetched)
    assert h3.film_missing(tmp_path) == [] and h3.film_weights_state(tmp_path) == "ready"
    assert h3.weights_state(tmp_path) == "missing"                 # the swap's model and SAM are not there


def test_film_weights_state_follows_its_own_fetch_flag(tmp_path):
    assert h3.film_weights_state(tmp_path) == "missing"
    (tmp_path / h3.FETCH_FLAG).write_text("1000")                  # the swap's fetch does not bring the film files
    assert h3.film_weights_state(tmp_path, now=1001) == "missing"
    (tmp_path / h3.FILM_FETCH_FLAG).write_text("1000")
    assert h3.film_weights_state(tmp_path, now=1001) == "downloading"
    assert h3.film_weights_state(tmp_path, now=1000 + h3.FETCH_STALE_SECONDS + 1) == "missing"
    (tmp_path / h3.FILM_FETCH_FLAG).unlink()
    fill(tmp_path, [FL2VA, LORA])                                  # only shared files left: the swap's fetch brings them
    assert h3.film_weights_state(tmp_path, now=1001) == "downloading"


# ---------------------------------------------------------------- the graph

def settings(**kw):
    return {"prompt": "A boat leaves the pier.", "width": 864, "height": 480, "frames": 124, "seed": 7, **kw}


def test_the_bundled_graph_names_exactly_the_film_files_and_only_core_nodes():
    g = h3.load_film_workflow()
    named = {v for n in g.values() for k, v in n["inputs"].items() if str(v).endswith(".safetensors")}
    assert named == {FL2VA, LORA, *h3.FILM_SHARED_FILES}
    h3.check_links(g)
    assert g[h3.FILM_NODES["video"]]["class_type"] == "MiniMaxH3ImageToVideo"
    assert g[h3.FILM_NODES["save"]]["class_type"] == "SaveVideo"
    assert g[h3.FILM_NODES["scheduler"]]["inputs"]["steps"] == h3.FILM_STEPS
    assert g[h3.FILM_NODES["createVideo"]]["inputs"]["fps"] == h3.FPS


def test_the_graph_is_filled_with_both_pictures():
    src = h3.load_film_workflow()
    before = json.dumps(src)
    g = h3.film_graph(settings(), "a.png", "b.png", source=src)
    assert json.dumps(src) == before                               # the source is not modified
    video = g["8"]["inputs"]
    assert (video["prompt"], video["width"], video["height"], video["length"]) == ("A boat leaves the pier.", 864, 480, 124)
    assert video["first_frame"] == ["1", 0] and video["last_frame"] == ["2", 0]
    assert g["1"]["inputs"]["image"] == "a.png" and g["2"]["inputs"]["image"] == "b.png"
    assert g["9"]["inputs"]["noise_seed"] == 7


def test_without_an_end_picture_its_loader_and_input_are_removed():
    g = h3.film_graph(settings(), "a.png")
    assert "2" not in g and "last_frame" not in g["8"]["inputs"] and g["8"]["inputs"]["first_frame"] == ["1", 0]
    h3.check_links(g)


@pytest.mark.parametrize("seconds,frames", [(2.5, 73), (5, 124), (6, 158), (10, 243), (15, 362)])
def test_length_is_on_the_models_frame_grid_rounded_up(seconds, frames):
    assert h3.film_frames(seconds) == frames and frames % 17 == 5


@pytest.mark.parametrize("size,res,want", [((854, 480), "480p", [864, 480]), ((480, 854), "480p", [480, 864]),
                                           ((1000, 1000), "768p", [768, 768]), ((1920, 1080), "1080p", [1920, 1088]),
                                           ((4000, 1000), "1080p", [2048, 512])])
def test_size_follows_the_start_picture(size, res, want):
    assert h3.film_size(*size, res) == want


def test_a_very_long_shape_is_refused():
    with pytest.raises(JobError, match="too wide"):
        h3.film_size(4100, 1000, "480p")


def test_the_camera_rotation_is_applied_before_the_size_is_read():
    jpg = picture(64, 32, ".jpg")
    exif = b"Exif\x00\x00II*\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00\x00"
    turned = jpg[:2] + b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif + jpg[2:]
    png, w, h = h3.read_picture(turned, "start")
    assert (w, h) == (32, 64) and png.startswith(b"\x89PNG")


def test_the_stuck_cap_matches_the_apps_default_time_limit():
    app = (ROOT / "h3_app.py").read_text()
    assert f'os.environ.get("SYOK_H3_FILM_MINUTES", "{h3.FILM_CAP_MINUTES}")' in app


# ---------------------------------------------------------------- job rules

def test_the_swaps_steps_never_run_on_a_film_job(tmp_path):
    job = h3.new_film_job(tmp_path, picture(), None, "A boat leaves.")
    for step in (h3.start_check, h3.start_swap, h3.start_faces):
        with pytest.raises(JobError, match="film clip job"):
            step(tmp_path, job)
    h3.start_film(tmp_path, job)
    with pytest.raises(JobError, match="already started"):
        h3.start_film(tmp_path, job)


def test_the_graph_for_a_job_copies_the_pictures_into_comfys_input_folder(tmp_path):
    job = h3.new_film_job(tmp_path, picture(), picture(), "A boat leaves.", seed="3")
    g = h3.film_graph_for(tmp_path, job)
    d = tmp_path / job
    assert (d / "comfy_in" / "start.png").is_file() and (d / "comfy_in" / "end.png").is_file()
    assert g == json.loads((d / "graph_swap.json").read_text()) and g["9"]["inputs"]["noise_seed"] == 3


def test_a_film_run_that_died_reads_as_failed_after_its_own_cap(tmp_path):
    job = h3.new_film_job(tmp_path, picture(), None, "A boat leaves.")
    h3.start_film(tmp_path, job)
    at = svc.read_meta(tmp_path / job)["swap"]["at"]
    assert h3.status(tmp_path, job, now=at + 3600)["swap"]["state"] == "queued"
    st = h3.status(tmp_path, job, now=at + h3.FILM_CAP_MINUTES * 60 + 301)["swap"]
    assert st["state"] == "error" and st["message"] == h3.FILM_STUCK_MESSAGE


# ---------------------------------------------------------------- the HTTP API

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
import h3_api
from test_h3_api import RouterClient


class Rig:
    def __init__(self, tmp_path, film_weights="ready", runs=True, spawn_fails=False, wired=True):
        self.root = tmp_path / "jobs"
        self.root.mkdir()
        self.tmp = tmp_path
        self.film_weights, self.runs, self.spawn_fails = film_weights, runs, spawn_fails
        self.calls = {"film": 0, "swap": 0, "faces": 0, "film_weights": 0}
        kw = dict(spawn_film=self.film, film_weights_state=lambda: self.film_weights,
                  spawn_film_weights=self.fetch_film) if wired else {}
        app = h3_api.build_h3_app(self.root, lambda j: None, self.swap, lambda: None, lambda: "missing",
                                  spawn_faces=self.faces, faces_weights_state=lambda: "ready", **kw)
        self.c = RouterClient(app)

    def film(self, job):
        self.calls["film"] += 1
        if self.spawn_fails:
            raise RuntimeError("modal down")
        if self.runs:
            h3.begin(self.root, job, "swap")
            h3.finish(self.root, job, "swap", make_video(self.tmp / "out.mp4", SKIN, n=8, fps=24, w=32, h=32))

    def swap(self, job):
        self.calls["swap"] += 1

    def faces(self, job):
        self.calls["faces"] += 1

    def fetch_film(self):
        self.calls["film_weights"] += 1

    def post(self, start=True, end=False, headers=OK, **data):
        files = {}
        if start:
            files["start"] = ("s.png", picture() if start is True else start, "image/png")
        if end:
            files["end"] = ("e.jpg", picture(ext=".jpg") if end is True else end, "image/jpeg")
        d = {"prompt": "A boat leaves the pier.", "territory": "yes", **data}
        return self.c.post("/film", files=files or {"x": ("x", b"x")}, data=d, headers=headers)

    def jobs(self):
        return sorted(p.name for p in self.root.iterdir())


def test_one_press_starts_one_run_and_the_clip_is_served(tmp_path):
    r = Rig(tmp_path)
    up = r.post(end=True)                                  # works although the swap's own files are "missing"
    assert up.status_code == 200, up.text
    body = up.json()
    assert set(body) == {"job", "state", "estimate"} and body["state"] == "queued"
    est = body["estimate"]
    assert (est["resolution"], est["seconds"], est["frames"], est["width"], est["height"]) == ("480p", 5.0, 124, 864, 480)
    assert est["swap_minutes"] is None and "Not measured yet" in est["basis"]
    assert r.calls == {"film": 1, "swap": 0, "faces": 0, "film_weights": 0}
    job = body["job"]
    st = r.c.get(f"/status/{job}").json()
    assert st["kind"] == "film" and st["swap"]["state"] == "done" and st["check"]["state"] == "idle"
    assert st["model"] == "fl2va" and st["model_label"] == "MiniMax H3" and st["estimate"] == est
    assert st["request"]["end_picture"] is True
    res = r.c.get(f"/result/{job}")
    assert res.status_code == 200 and res.headers["content-type"] == "video/mp4"
    assert f"syok-h3-film-{job}.mp4" in res.headers["content-disposition"]
    assert "x-syok-h3-model" not in res.headers
    meta = svc.read_meta(r.root / job)
    assert meta["h3_territory"] == "yes" and meta["country"] == "MY" and meta["territory_record"]
    assert r.c.delete(f"/job/{job}").json() == {"deleted": True} and r.jobs() == []


def test_result_is_409_until_done_and_the_swap_routes_refuse_a_film_job(tmp_path):
    r = Rig(tmp_path, runs=False)
    job = r.post().json()["job"]
    assert r.c.get(f"/result/{job}").status_code == 409
    for path in ("generate", "fixfaces"):
        s = r.c.post(f"/{path}/{job}", headers=OK)
        assert s.status_code == 409 and "film clip job" in s.json()["error"], path
    assert r.calls["swap"] == 0 and r.calls["faces"] == 0


@pytest.mark.parametrize("headers", [{}, {"X-Syok-Country": "US"}, {"X-Syok-Country": "DE"}, {"X-Syok-Country": "GB"},
                                     {"X-Syok-Country": "KR"}, {"X-Syok-Country": "XX"}, {"X-Syok-Country": "T1"}])
def test_territory_fails_closed(tmp_path, headers):
    r = Rig(tmp_path, film_weights="missing")
    s = r.post(headers=headers, country="MY")
    assert s.status_code == 451 and s.json()["error"] == "territory"
    assert r.jobs() == [] and r.calls["film"] == 0 and r.calls["film_weights"] == 0


@pytest.mark.parametrize("tick", ["", "no", "YES", "true", " yes"])
def test_without_the_tick_nothing_happens(tmp_path, tick):
    r = Rig(tmp_path, film_weights="missing")
    s = r.post(territory=tick)
    assert s.status_code == 400 and s.json()["message"] == h3_api.TICK_ERROR
    assert r.jobs() == [] and r.calls["film"] == 0 and r.calls["film_weights"] == 0


@pytest.mark.parametrize("kwargs,match", [
    ({"start": False}, "start picture"), ({"start": b"not a picture"}, "start picture"),
    ({"start": b"GIF89a" + b"0" * 20}, "start picture"), ({"end": b"junk"}, "end picture"),
    ({"start": picture(1000, 100)}, "too wide"), ({"prompt": "  a "}, "characters"), ({"prompt": "x" * 2001}, "characters"),
    ({"resolution": "640x480"}, "Resolution"), ({"length": "2"}, "Length"), ({"length": "16"}, "Length"),
    ({"length": "abc"}, "Length"), ({"length": "nan"}, "Length"), ({"seed": "-1"}, "Seed"), ({"seed": "1.5"}, "Seed"),
    ({"seed": "4294967296"}, "Seed")])
def test_a_bad_field_is_400_and_nothing_is_stored_downloaded_or_started(tmp_path, kwargs, match):
    r = Rig(tmp_path, film_weights="missing")
    s = r.post(**kwargs)
    assert s.status_code == 400 and match in s.json()["message"] and s.json()["error"] == s.json()["message"]
    assert r.jobs() == [] and r.calls["film"] == 0 and r.calls["film_weights"] == 0


def test_a_picture_over_the_size_limit_is_refused(tmp_path):
    r = Rig(tmp_path)
    s = r.post(start=b"\x89PNG\r\n\x1a\n" + b"0" * svc.MAX_PHOTO_BYTES)
    assert s.status_code == 400 and "larger than" in s.json()["message"] and r.jobs() == []


def test_missing_model_files_are_409_and_the_download_starts_once(tmp_path):
    r = Rig(tmp_path, film_weights="missing")
    s = r.post()
    assert s.status_code == 409 and s.json()["weights"] == "downloading" and s.json()["message"]
    r.film_weights = "downloading"
    assert r.post().status_code == 409
    assert r.calls["film_weights"] == 1 and r.calls["film"] == 0 and r.jobs() == []


def test_a_run_that_cannot_start_is_marked_failed(tmp_path):
    r = Rig(tmp_path, spawn_fails=True)
    s = r.post()
    assert s.status_code == 500 and "modal down" not in s.text
    (job,) = r.jobs()
    assert h3.status(r.root, job)["swap"]["state"] == "error"


def test_health_says_whether_film_is_ready(tmp_path):
    r = Rig(tmp_path, film_weights="missing")
    assert r.c.get("/health").json()["film"] == {"ready": False, "resolutions": list(h3.PRESETS),
                                                 "seconds": {"min": 2.5, "max": 15, "default": 5}}
    r.film_weights = "ready"
    assert r.c.get("/health").json()["film"]["ready"] is True


def test_without_the_film_wiring_it_is_501_and_health_has_no_film(tmp_path):
    r = Rig(tmp_path, wired=False)
    assert r.post().status_code == 501 and "film" not in r.c.get("/health").json()


def test_a_swap_job_says_kind_swap(tmp_path):
    root = tmp_path / "jobs"
    root.mkdir()
    job = h3.new_h3_job(root, make_video(tmp_path / "v.mp4", SKIN, n=4, fps=24, w=32, h=32).read_bytes(), photo_bytes(),
                        ".png", "yes", lambda p: {"duration": 8.0, "has_audio": True})
    assert h3.status(root, job)["kind"] == "swap"


def test_the_modal_app_wires_the_film_job_and_its_download():
    app = (ROOT / "h3_app.py").read_text()
    web = app[app.index("def web("):].split("\n# ----", 1)[0]
    assert "spawn_film=film_job.spawn" in web and "spawn_film_weights=fetch_film_models.spawn" in web
    assert "eng.film_weights_state(MODELS)" in web
    job = app[app.index("def film_job("):app.index("def fetch_models(")]
    assert "eng.film_graph_for(JOBS, job)" in job and 'eng.finish(JOBS, job, "swap", produced)' in job
    head = app[:app.index("def film_job(")].rsplit("@app.function", 1)[1]
    assert "gpu=GPU_SWAP" in head and "scaledown_window=GPU_IDLE_SECONDS" in head and "max_containers=1" in head
    fetch = app[app.index("def fetch_film_models("):app.index("def model_sizes(")]
    assert "gpu" not in fetch and "eng.verify_download(p, s)" in fetch and "flag.unlink(missing_ok=True)" in fetch
    assert '.add_local_dir(HERE / "workflows" / "film", "/opt/syok/workflows/film")' in app
    entry = app[app.index("def fetch(sources"):app.index("def sizes(")]
    assert "film: bool = True" in entry and "fetch_film_models.remote()" in entry


# ---------------------------------------------------------------- the speed test (recipe=compare)

FIXTURES = ROOT / "fixtures"


def compare_settings(**kw):
    return settings(recipe="compare", **kw)


@pytest.mark.parametrize("recipe", [None, "", "usual"])
def test_the_usual_recipe_is_the_same_request_as_before(recipe):
    s = h3.normalize_film("A boat leaves.", "480p", 5, 7, recipe)
    assert s == {"prompt": "A boat leaves.", "resolution": "480p", "length": 5.0, "seed": 7}
    s.update(width=864, height=480, frames=124)
    g, want = h3.film_graph(s, "a.png", "b.png"), h3.load_film_workflow()
    want["1"]["inputs"]["image"], want["2"]["inputs"]["image"] = "a.png", "b.png"
    want["8"]["inputs"].update(prompt="A boat leaves.", width=864, height=480, length=124)
    want["9"]["inputs"]["noise_seed"] = 7
    assert g == want


def test_the_speed_test_keeps_the_usual_shot_and_adds_two_more():
    usual, g = h3.film_graph(settings(), "a.png", "b.png"), h3.film_graph(compare_settings(), "a.png", "b.png")
    h3.check_links(g)
    assert sorted(set(g) - set(usual), key=int) == [str(n) for n in range(18, 34)]
    for nid in usual:                                              # only the joined frames and sound change
        if nid != "16":
            assert g[nid] == usual[nid], nid
    assert g["16"]["inputs"] == {"images": ["31", 0], "fps": 24, "audio": ["33", 0]}
    kinds = [g[str(n)]["class_type"] for n in range(18, 34)]
    assert kinds == ["MiniMaxH3SigmaShift", "KSamplerSelect", "BasicScheduler", "BasicGuider", "SamplerCustomAdvanced",
                     "VAEDecode", "VAEDecodeAudio", "BlockSparseAttention", "BasicGuider", "SamplerCustomAdvanced",
                     "VAEDecode", "VAEDecodeAudio", "ImageBatch", "ImageBatch", "AudioConcat", "AudioConcat"]
    # half the steps: the same LoRA'd model through the shift node, 4 steps, euler, simple
    assert g["18"]["inputs"] == {"model": ["4", 0], "shift_video": 12.0, "shift_audio": 3.0}
    assert g["19"]["inputs"] == {"sampler_name": "euler"}
    assert g["20"]["inputs"] == {"model": ["18", 0], "scheduler": "simple", "steps": 4, "denoise": 1}
    assert g["21"]["inputs"] == {"model": ["18", 0], "conditioning": ["8", 0]}
    assert g["22"]["inputs"] == {"noise": ["9", 0], "guider": ["21", 0], "sampler": ["19", 0], "sigmas": ["20", 0],
                                 "latent_image": ["8", 1]}
    # sparse: as usual (same sampler and schedule nodes), the model patched
    assert g["25"]["inputs"] == {"model": ["4", 0], "selection": "sol-attn", "selection.tau": 1.3, "start_percent": 0.2,
                                 "end_percent": 1.0, "dense_blocks": "", "min_tokens": 0, "extra_tokens": 256,
                                 "sink_conditioning": "exact_kv", "verbose": True}
    assert g["26"]["inputs"] == {"model": ["25", 0], "conditioning": ["8", 0]}
    assert g["27"]["inputs"] == {"noise": ["9", 0], "guider": ["26", 0], "sampler": ["10", 0], "sigmas": ["11", 0],
                                 "latent_image": ["8", 1]}
    # one seed node for all three; each shot is decoded and the three are joined usual, half, sparse
    assert [n for n in g.values() if n["class_type"] == "RandomNoise"] == [g["9"]] and g["9"]["inputs"]["noise_seed"] == 7
    for sample, frames, sound in (("22", "23", "24"), ("27", "28", "29")):
        assert g[frames]["inputs"] == {"samples": [sample, 0], "vae": ["6", 0]}
        assert g[sound]["inputs"] == {"samples": [sample, 0], "vae": ["7", 0]}
    assert g["30"]["inputs"] == {"image1": ["14", 0], "image2": ["23", 0]}
    assert g["31"]["inputs"] == {"image1": ["30", 0], "image2": ["28", 0]}
    assert g["32"]["inputs"] == {"audio1": ["15", 0], "audio2": ["24", 0], "direction": "after"}
    assert g["33"]["inputs"] == {"audio1": ["32", 0], "audio2": ["29", 0], "direction": "after"}
    loaders = ("UNETLoader", "LoraLoaderModelOnly", "CLIPLoader", "VAELoader", "MiniMaxH3ImageToVideo", "SaveVideo")
    assert sorted(n["class_type"] for n in g.values() if n["class_type"] in loaders) == sorted(
        n["class_type"] for n in usual.values() if n["class_type"] in loaders)


def test_the_speed_test_without_an_end_picture():
    g = h3.film_graph(compare_settings(), "a.png")
    assert "2" not in g and "last_frame" not in g["8"]["inputs"] and "33" in g


@pytest.mark.parametrize("data,match", [
    ({"recipe": "fast"}, 'How to film it must be "usual" or "compare"'), ({"recipe": "Compare"}, "How to film it"),
    ({"recipe": "compare", "resolution": "768p"}, "480p and at most 5 seconds"),
    ({"recipe": "compare", "length": "6"}, "480p and at most 5 seconds")])
def test_a_bad_recipe_or_a_too_big_speed_test_is_refused_before_anything(tmp_path, data, match):
    r = Rig(tmp_path, film_weights="missing")
    s = r.post(**data)
    assert s.status_code == 400 and match in s.json()["message"]
    assert r.jobs() == [] and r.calls["film"] == 0 and r.calls["film_weights"] == 0


def test_a_speed_test_is_one_job_and_one_run(tmp_path):
    r = Rig(tmp_path, runs=False)
    job = r.post(recipe="compare", seed="9").json()["job"]
    assert r.calls["film"] == 1
    st = r.c.get(f"/status/{job}").json()
    assert st["request"]["recipe"] == "compare" and "speeds" not in st     # not finished: no timings yet
    g = h3.film_graph_for(r.root, job)
    assert g["25"]["class_type"] == "BlockSparseAttention" and g == json.loads((r.root / job / "graph_swap.json").read_text())


@pytest.mark.parametrize("recipe", ["", "usual"])
def test_a_usual_post_stores_no_recipe(tmp_path, recipe):
    r = Rig(tmp_path, runs=False)
    job = r.post(recipe=recipe).json()["job"]
    assert "recipe" not in svc.read_meta(r.root / job)["request"]
    assert "18" not in h3.film_graph_for(r.root, job)


# ---------------------------------------------------------------- reading ComfyUI's log

def cpu_log():
    """Real: ComfyUI b53f77a on a CPU ran the compare graph's samplers with a tiny random H3 model (stand-ins for the text
    encoder and VAEs). It ran them sparse first, then half, then usual. The sparse node stayed dense: there is no GPU."""
    return (FIXTURES / "film_compare_cpu_log.txt").read_text(errors="replace")


def aimdo_bar():
    """Real: ComfyUI's model_trange with dynamic loading on (as on a GPU): 8 steps of 2 s, the first one 6 s longer. It
    rewrites the elapsed time at the second step so the loading is not counted."""
    return (FIXTURES / "film_compare_aimdo_log.txt").read_text(errors="replace")


def test_the_timings_of_a_real_run_are_named_whatever_order_it_ran_in():
    speeds, ran = h3.film_speeds(cpu_log())
    assert speeds == [{"name": "usual", "steps": 8, "seconds": 10, "perStep": 1.33},
                      {"name": "half", "steps": 4, "seconds": 5, "perStep": 1.5},
                      {"name": "sparse", "steps": 8, "seconds": 11, "perStep": 1.5}]
    assert ran is False                                            # "dense (...): not on CUDA" is not running


def test_loading_the_model_does_not_count_in_the_time_per_step():
    sparse = "\n[INFO] BlockSparseAttention: sparse producer path: 40000 tokens, sinks (0, 5)/(0, 0)\n"
    head, mid, tail = aimdo_bar().partition(" 38%")                  # the sparse node's line, inside the second bar
    assert mid
    marked = head + sparse + mid + tail
    speeds, ran = h3.film_speeds(aimdo_bar() + marked)
    assert ran is True
    assert speeds == [{"name": "usual", "steps": 8, "seconds": 16, "perStep": 2.0},
                      {"name": "sparse", "steps": 8, "seconds": 16, "perStep": 2.0}]


def test_slow_steps_and_hours_are_read():
    bar = "".join(f"\r x%|##  | {n}/4 [{t}<00:10, 90.00s/it]" for n, t in enumerate(["00:00", "05:00", "59:00", "1:00:30", "1:02:00"]))
    assert h3.film_speeds(bar)[0] == [{"name": "half", "steps": 4, "seconds": 3720, "perStep": 90.0}]


def test_what_cannot_be_told_apart_is_not_named():
    log = cpu_log()
    no_lines = re.sub(r"\x1b\[32m\[INFO\]\x1b\[0m BlockSparseAttention[^\r\n]*", "", log)
    assert [x["name"] for x in h3.film_speeds(no_lines)[0]] == ["half"]
    cut = log[:log.rindex("| 3/8 [")]                              # the last sampler never finished
    assert [x["name"] for x in h3.film_speeds(cut)[0]] == ["half"]
    assert h3.film_speeds("") == ([], False) and h3.film_speeds("no bars here [00:01<") == ([], False)


def finished_film(tmp_path, recipe):
    job = h3.new_film_job(tmp_path, picture(), None, "A boat leaves.", recipe=recipe)
    h3.start_film(tmp_path, job)
    return job


def test_status_returns_the_speed_tests_timings(tmp_path):
    job = finished_film(tmp_path, "compare")
    log = tmp_path / "comfy.log"
    log.write_text(cpu_log())
    h3.record_film_speeds(tmp_path, job, log)
    st = h3.status(tmp_path, job)
    assert [x["name"] for x in st["speeds"]] == ["usual", "half", "sparse"] and st["sparse_ran"] is False
    assert "BlockSparse" not in json.dumps(st) and "it/s" not in json.dumps(st)     # no log text reaches the user
    assert st["swap"]["state"] == "queued"                          # recording touches nothing else


def test_a_log_that_cannot_be_read_never_fails_the_job(tmp_path):
    job = finished_film(tmp_path, "compare")
    h3.record_film_speeds(tmp_path, job, tmp_path / "no-such.log")
    st = h3.status(tmp_path, job)
    assert st["speeds"] == [] and st["sparse_ran"] is None
    (tmp_path / "bad.log").write_bytes(b"\xff\xfe\x00 | 4/4 [99<")
    h3.record_film_speeds(tmp_path, job, tmp_path / "bad.log")
    h3.record_film_speeds(tmp_path, "0" * 16, tmp_path / "bad.log")               # no such job: still no error


def test_a_usual_clip_records_no_timings(tmp_path):
    job = finished_film(tmp_path, "usual")
    (tmp_path / "comfy.log").write_text(cpu_log())
    h3.record_film_speeds(tmp_path, job, tmp_path / "comfy.log")
    st = h3.status(tmp_path, job)
    assert "speeds" not in st and "sparse_ran" not in st


def test_the_app_records_the_timings_before_the_job_is_done():
    app = (ROOT / "h3_app.py").read_text()
    job = app[app.index("def film_job("):app.index("def fetch_models(")]
    assert job.index("_run_graph(") < job.index("eng.record_film_speeds(JOBS, job)") < job.index('eng.finish(JOBS, job, "swap"')
