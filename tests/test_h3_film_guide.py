"""Film clip from a guide clip and pictures (POST /film with `guide` + `picture`): the graph, the clip's conversion, the job and
the route. No Modal, no GPU, no network. Needs ffmpeg for the conversion."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_engine as h3
import swapkit
import texture_service as svc
from texture_service import JobError
from test_h3_film import OK, fill, picture
from test_swapkit import make_video
from test_texture_service import SKIN

REF2VA = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
WORDS = "<Picture 1> and <Picture 2> run through the rain. Follow the movement of <Video 1>."


def clip(tmp_path, seconds=3.0, fps=24, w=320, h=180, name="g.mp4"):
    p = tmp_path / name
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={w}x{h}:rate={fps}:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=duration={seconds}", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(p)], check=True)
    return p.read_bytes()


# ---------------------------------------------------------------- model files

def test_the_reference_model_is_pinned_and_is_the_swaps_own_file(tmp_path):
    ((m, s),) = h3.film_downloads(guide=True)
    assert (m["folder"], m["file"]) == ("diffusion_models", REF2VA) and m["file"] == h3.BASE_DIFFUSION_FILE
    assert s["size"] == 20970379616 and re.fullmatch(r"[0-9a-f]{64}", s["sha256"]) and s["revision"] == h3.FILM_REVISION
    names = [m["file"] for m, _ in h3.film_fetch_list(guide=True)]
    assert sorted(names) == sorted([*h3.FILM_SHARED_FILES, REF2VA])
    fill(tmp_path, names)
    assert h3.film_weights_state(tmp_path, guide=True) == "ready" and h3.film_weights_state(tmp_path) == "missing"


def test_weights_state_downloading_while_the_swaps_fetch_brings_the_same_file(tmp_path):
    assert h3.film_weights_state(tmp_path, guide=True) == "missing"
    (tmp_path / h3.FETCH_FLAG).write_text("1000")
    assert h3.film_weights_state(tmp_path, now=1001, guide=True) == "downloading"
    assert h3.film_weights_state(tmp_path, now=1001) == "missing"          # it does not bring the first-and-last-frame files
    (tmp_path / h3.FETCH_FLAG).unlink()
    (tmp_path / h3.FILM_FETCH_FLAG).write_text("1000")
    assert h3.film_weights_state(tmp_path, now=1001, guide=True) == "downloading"


# ---------------------------------------------------------------- the graph

def test_the_graph_follows_the_guide_with_the_pictures_in_order():
    src = json.loads(h3.GUIDE_WORKFLOW.read_text())
    before = json.dumps(src)
    s = {"prompt": WORDS, "width": 864, "height": 480, "frames": 124, "seed": 7}
    g = h3.guide_graph(s, "guide.mp4", ["a.png", "b.png"], source=src)
    assert json.dumps(src) == before
    v = g["8"]["inputs"]
    assert g["8"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    assert (v["prompt"], v["width"], v["height"], v["length"]) == (WORDS, 864, 480, 124)
    assert v["ref_videos.ref_video_0"] == ["2", 0] and g["2"]["inputs"]["video"] == ["1", 0]
    assert g["1"]["inputs"]["file"] == "guide.mp4"
    assert [g[v[f"ref_images.ref_image_{i}"][0]]["inputs"]["image"] for i in (0, 1)] == ["a.png", "b.png"]
    assert "ref_images.ref_image_2" not in v and g["9"]["inputs"]["noise_seed"] == 7
    assert g["11"]["inputs"]["steps"] == h3.GUIDE_STEPS and g["16"]["inputs"]["fps"] == h3.FPS
    named = {x for n in g.values() for x in n["inputs"].values() if str(x).endswith(".safetensors")}
    assert named == {REF2VA, *h3.FILM_SHARED_FILES}                        # no turbo LoRA made for the other model


def test_one_to_nine_pictures():
    s = {"prompt": WORDS, "width": 864, "height": 480, "frames": 124, "seed": 7}
    assert len([n for n in h3.guide_graph(s, "g", ["p"] * 9).values() if n["class_type"] == "LoadImage"]) == 9
    for n in (0, 10):
        with pytest.raises(ValueError):
            h3.guide_graph(s, "g", ["p"] * n)


# ---------------------------------------------------------------- words and clip

def test_tags_are_written_the_models_way():
    assert h3.normalize_guide_prompt("< picture 1 > moves like <VIDEO 1>", 1) == "<Picture 1> moves like <Video 1>"


@pytest.mark.parametrize("words,match", [("A man runs.", "<Video 1>"), ("<Picture 3> <Video 1>", "<Picture 3>"),
                                         ("<Picture 0> <Video 1>", "<Picture 0>"), ("<Video 1> <Video 2>", "<Video 2>"),
                                         ("<Video 1> <Audio 1>", "<Audio 1>")])
def test_words_that_do_not_fit_the_files_are_refused(words, match):
    with pytest.raises(JobError, match=re.escape(match)):
        h3.normalize_guide_prompt(words, 2)


@pytest.mark.parametrize("seconds,fps,frames", [(3.0, 24, 56), (5.2, 24, 124), (5.2, 30, 124), (4.0, 24, 90), (3.0, 12, 56)])
def test_the_guide_is_saved_at_24_fps_the_outputs_size_no_sound_and_the_outputs_frame_count(tmp_path, seconds, fps, frames):
    out, w, h, n = h3.read_guide(clip(tmp_path, seconds, fps), "480p", tmp_path)
    assert (w, h, n) == (864, 480, frames) and n % 17 == 5
    p = swapkit.probe(out)
    assert (p["width"], p["height"], p["has_audio"]) == (864, 480, False) and p["fps"] == 24
    assert sum(1 for _ in swapkit.frames(out)) == frames


def test_a_phone_clip_stored_lying_down_keeps_the_shape_it_is_shown_in(tmp_path):
    (tmp_path / "flat.mp4").write_bytes(clip(tmp_path))
    turned = tmp_path / "turned.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-display_rotation", "90", "-i", str(tmp_path / "flat.mp4"), "-c", "copy", str(turned)], check=True)
    assert h3.read_guide(turned.read_bytes(), "480p", tmp_path)[1:3] == (480, 864)


def test_an_untouched_file_box_is_no_file(tmp_path):
    r = Rig(tmp_path)
    empty = 'Content-Type: application/octet-stream\r\n\r\n\r\n'
    body = "".join(f'--b\r\nContent-Disposition: form-data; name="{n}"; filename=""\r\n{empty}' for n in ("guide", "picture"))
    body += '--b\r\nContent-Disposition: form-data; name="territory"\r\n\r\nyes\r\n--b--\r\n'
    s = r.c.post("/film", content=body.encode(), headers={**OK, "Content-Type": "multipart/form-data; boundary=b"})
    assert s.status_code == 400 and "guide" not in s.json()["message"] and r.quiet()     # read as a start picture request


def test_a_guide_that_cannot_be_used_is_refused(tmp_path):
    for data, match in [(b"", "Add the guide"), (b"#EXTM3U\nhttp://x/", "could not be read"), (b"\0\0\0\x20ftypisom" + b"0" * 99, "could not be read"),
                        (clip(tmp_path, 1.0), "2.5 to 15"), (clip(tmp_path, 17.0, 8), "2.5 to 15"), (clip(tmp_path, 3, w=1000, h=100), "too wide")]:
        with pytest.raises(JobError, match=match):
            h3.read_guide(data, "480p", tmp_path)


def test_a_job_keeps_the_files_and_makes_the_graph(tmp_path):
    root = tmp_path / "jobs"
    root.mkdir()
    job = h3.new_guide_job(root, clip(tmp_path), [picture(), picture(ext=".jpg")], WORDS, "480p", "5")
    d = root / job
    g = h3.film_graph_for(root, job)
    assert {p.name for p in (d / "comfy_in").iterdir()} == {"guide.mp4", "picture_1.png", "picture_2.png"}
    assert g == json.loads((d / "graph_swap.json").read_text()) and g["8"]["inputs"]["length"] == 56
    st = h3.status(root, job)
    assert (st["kind"], st["model"], st["request"]["pictures"], st["request"]["steps"]) == ("film", "ref2va", 2, 20)
    assert h3.is_guide_job(root, job)
    plain = h3.new_film_job(root, picture(), None, "A boat leaves.")
    assert not h3.is_guide_job(root, plain) and h3.status(root, plain)["model"] == "fl2va"


# ---------------------------------------------------------------- the HTTP API

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
import h3_api
from test_h3_api import RouterClient


class Rig:
    def __init__(self, tmp_path, weights="ready", wired=True):
        self.root, self.tmp, self.weights = tmp_path / "jobs", tmp_path, weights
        self.root.mkdir()
        self.calls = {"film": 0, "film_weights": 0, "guide_weights": 0}
        kw = dict(guide_weights_state=lambda: self.weights, spawn_guide_weights=self.count("guide_weights")) if wired else {}
        self.c = RouterClient(h3_api.build_h3_app(
            self.root, lambda j: None, lambda j: None, lambda: None, lambda: "missing", spawn_film=self.film,
            film_weights_state=lambda: "missing", spawn_film_weights=self.count("film_weights"), **kw))
        self.guide = clip(tmp_path)

    def count(self, name):
        def go(*a):
            self.calls[name] += 1
        return go

    def film(self, job):
        self.calls["film"] += 1
        h3.begin(self.root, job, "swap")
        h3.finish(self.root, job, "swap", make_video(self.tmp / "out.mp4", SKIN, n=8, fps=24, w=32, h=32))

    def post(self, guide=True, pictures=2, start=False, headers=OK, **data):
        files = [("guide", ("g.mp4", self.guide if guide is True else guide, "video/mp4"))] if guide else []
        files += [("picture", (f"p{i}.png", picture(), "image/png")) for i in range(pictures)]
        if start:
            files.append(("start", ("s.png", picture(), "image/png")))
        return self.c.post("/film", files=files, data={"prompt": WORDS, "territory": "yes", **data}, headers=headers)

    def quiet(self):
        return not any(self.calls.values()) and list(self.root.iterdir()) == []


def test_a_guide_clip_starts_one_run_on_the_same_route(tmp_path):
    r = Rig(tmp_path)
    up = r.post()
    assert up.status_code == 200, up.text
    est, job = up.json()["estimate"], up.json()["job"]
    assert (est["steps"], est["frames"], est["width"], est["height"], est["swap_minutes"]) == (20, 56, 864, 480, None)
    assert r.calls == {"film": 1, "film_weights": 0, "guide_weights": 0}
    st = r.c.get(f"/status/{job}").json()
    assert st["swap"]["state"] == "done" and st["request"]["guide"] is True
    assert f"syok-h3-film-{job}.mp4" in r.c.get(f"/result/{job}").headers["content-disposition"]
    meta = svc.read_meta(r.root / job)
    assert meta["h3_territory"] == "yes" and meta["country"] == "MY" and meta["territory_record"]


@pytest.mark.parametrize("headers", [{}, {"X-Syok-Country": "US"}, {"X-Syok-Country": "DE"}, {"X-Syok-Country": "XX"}])
def test_territory_comes_first(tmp_path, headers):
    r = Rig(tmp_path, weights="missing")
    assert r.post(headers=headers).status_code == 451 and r.quiet()


@pytest.mark.parametrize("kwargs,match", [
    ({"territory": ""}, "Tick"), ({"start": True}, "not both"), ({"pictures": 0}, "1 to 9 pictures"), ({"pictures": 10}, "1 to 9 pictures"),
    ({"guide": False}, "Add the guide"), ({"length": "5"}, "length out"), ({"prompt": "Two men run."}, "<Video 1>"),
    ({"prompt": WORDS + "<Picture 3>"}, "<Picture 3>"), ({"resolution": "9p"}, "Resolution"), ({"resolution": "1080p"}, "480p, 576p"), ({"seed": "-1"}, "Seed"),
    ({"recipe": "compare"}, "start picture"), ({"recipe": "x"}, "start picture")])
def test_a_bad_field_starts_nothing_not_even_a_download(tmp_path, kwargs, match):
    r = Rig(tmp_path, weights="missing")
    s = r.post(**kwargs)
    assert s.status_code == 400 and match in s.json()["message"] and r.quiet()


def test_a_bad_file_stores_and_starts_nothing(tmp_path):
    r = Rig(tmp_path)
    assert r.post(guide=b"junk").status_code == 400 and r.quiet()


def test_missing_files_start_the_guide_download_once(tmp_path):
    r = Rig(tmp_path, weights="missing")
    s = r.post()
    assert s.status_code == 409 and s.json()["weights"] == "downloading"
    r.weights = "downloading"
    assert r.post().status_code == 409 and r.calls == {"film": 0, "film_weights": 0, "guide_weights": 1}


def test_health_and_an_app_without_the_guide_wiring(tmp_path):
    assert Rig(tmp_path).c.get("/health").json()["film"]["guide"] == {"ready": True, "pictures": 9, "resolutions": ["480p", "576p"]}
    other = tmp_path / "other"
    other.mkdir()
    r = Rig(other, wired=False)
    assert r.post().status_code == 501 and "guide" not in r.c.get("/health").json()["film"]


def test_the_modal_app_wires_the_guide_run():
    app = (ROOT / "h3_app.py").read_text()
    assert "eng.film_weights_state(MODELS, guide=True)" in app and "spawn_guide_weights=lambda: fetch_film_models.spawn(True)" in app
    job = app[app.index("def film_job("):app.index("def mesh_job(")]
    assert "eng.film_missing(MODELS, guide)" in job and "eng.GUIDE_STOP_MINUTES" in job and "eng.GUIDE_NODES" in job
