"""New words on a video (TBDub): the weights rules, the upload rules, the face check that comes before any graphics card, the
command, the "AI" mark, POST /lips and the SAFETY RULE. No Modal, no graphics card, no network; ffmpeg is the real one."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_engine as h3
import lips_core as lc
import texture_service as svc
from texture_service import JobError

NO_COUNTRY = {}
BAD_COUNTRIES = ["US", "DE", "GB", "KR", "XX", "T1", "", "usa"]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg is not installed")


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], check=True)


def frames_report(n=100, width=220, second=0, missing=0, **kw):
    rows = [{"frame": i, "detected_faces": 2 if i < second else 1, "detection_box": [10, 10, width, width]} for i in range(n)]
    return {"success": True, "frame_diagnostics": rows, "interpolated_frames": list(range(missing)), **kw}


# ---------------------------------------------------------------- weights

def test_every_file_is_pinned_and_from_an_allowed_repository():
    got = h3.lips_downloads()
    assert len(got) == 7 and {s["repo_id"] for s in got} == {"TaoLiveAIGC/TBDub", "KlingTeam/X-Dub", "facebook/hubert-large-ll60k"}
    for s in got:
        assert re.fullmatch(r"[0-9a-f]{40}", s["revision"]) and re.fullmatch(r"[0-9a-f]{64}", s["sha256"]) and s["size"] > 0
    assert 15.2e9 < sum(s["size"] for s in got) < 15.4e9                 # its authors say about 15.27 GB
    assert len({(s["folder"], s["file"]) for s in got}) == 7             # two config.json, in two folders


@pytest.mark.parametrize("change", [{"repo_id": "someone/else"}, {"sha256": ""}, {"revision": None}])
def test_another_source_stops_the_download(monkeypatch, change):
    monkeypatch.setattr(h3, "LIPS_FILES", [{**h3.LIPS_FILES[0], **change}])
    with pytest.raises(ValueError):
        h3.lips_downloads()


def test_the_weights_state_follows_its_own_flag(tmp_path):
    assert h3.lips_weights_state(tmp_path) == "missing"
    (tmp_path / h3.SCAN_FETCH_FLAG).write_text("1000")
    assert h3.lips_weights_state(tmp_path, now=1001) == "missing"
    (tmp_path / h3.LIPS_FETCH_FLAG).write_text("1000")
    assert h3.lips_weights_state(tmp_path, now=1001) == "downloading"
    for s in h3.LIPS_FILES:
        p = tmp_path / s["folder"] / s["file"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    assert h3.lips_weights_state(tmp_path) == "ready"


# ---------------------------------------------------------------- the face, before any money is spent

def test_a_good_face_passes_with_its_measurements():
    assert lc.face_verdict(frames_report(missing=3)) == {"frames": 100, "face_pixels": 220, "filled_frames": 3}


@pytest.mark.parametrize("report,message", [
    ({"success": False, "error": "/secret/path: gap"}, lc.NO_FACE), ({}, lc.NO_FACE), (frames_report(0), lc.NO_FACE),
    ({"success": True, "frame_diagnostics": [{"detected_faces": 0}]}, lc.NO_FACE),
    (frames_report(second=11), lc.TWO_FACES), (frames_report(width=99), lc.SMALL_FACE)])
def test_a_bad_face_is_refused_in_plain_words(report, message):
    with pytest.raises(JobError) as e:
        lc.face_verdict(report)
    assert str(e.value) == message


def test_somebody_passing_for_a_moment_is_allowed_and_an_unreadable_report_is_not_a_yes(tmp_path):
    assert lc.face_verdict(frames_report(second=10))["face_pixels"] == 220
    (tmp_path / "r.json").write_text("{")
    assert lc.read_report(tmp_path / "r.json") == {"success": False} == lc.read_report(tmp_path / "none.json")


# ---------------------------------------------------------------- lengths and commands

GOOD = {"duration": 8.0, "width": 720, "height": 1280, "has_video": True, "has_audio": True}


def test_the_result_is_as_long_as_the_voice():
    assert lc.check_media(GOOD, {**GOOD, "duration": 9.987}) == 9.99


@pytest.mark.parametrize("video,voice,word", [
    ({"duration": 0.5}, {}, "too short"), ({"width": 200}, {}, "too small"), ({"has_video": False}, {}, "no picture"),
    ({}, {"has_audio": False}, "no sound"), ({}, {"duration": 0.4}, "too short"), ({}, {"duration": 15.2}, "The most")])
def test_media_limits(video, voice, word):
    with pytest.raises(JobError, match=word):
        lc.check_media({**GOOD, **video}, {**GOOD, **voice})


def test_the_face_step_never_makes_a_video_and_both_steps_share_one_cache(tmp_path):
    face = lc.program(tmp_path, "/w/tbdub", "/f.task", 7, face_only=True)
    paid = lc.program(tmp_path, "/w/tbdub", "/f.task", 7, face_only=False)
    assert "--preprocess-only" in face and "--preprocess-only" not in paid and "--audio" not in face
    assert face[face.index("--preprocess-cache") + 1] == paid[paid.index("--preprocess-cache") + 1]
    for c in (face, paid):
        assert c[c.index("--inference-mode") + 1] == "student" and "--cropped-input" not in c
    assert paid[paid.index("--num-student-steps") + 1] == "2" and paid[paid.index("--seed") + 1] == "7"


@needs_ffmpeg
@pytest.mark.parametrize("size,want", [("1080x1920", (720, 1280)), ("1920x1080", (1280, 720)), ("641x481", (642, 482)), ("480x640", (480, 640))])
def test_the_video_is_made_ready_for_real(tmp_path, size, want):
    ff("-f", "lavfi", "-i", f"testsrc=s={size}:r=30:d=3", "-pix_fmt", "yuv444p", tmp_path / "a.mp4")
    subprocess.run(lc.video_command(tmp_path / "a.mp4", tmp_path / "b.mp4", 2.0), check=True)
    cap = cv2.VideoCapture(str(tmp_path / "b.mp4"))
    w, h, fps, n = (cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT))
    assert abs(w - want[0]) <= 2 and abs(h - want[1]) <= 2 and w % 2 == h % 2 == 0 and fps == 25 and n == 50


@needs_ffmpeg
def test_a_browser_recording_without_a_length_is_still_measured(tmp_path):
    live = tmp_path / "live.webm"
    ff("-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=3", "-f", "lavfi", "-i", "sine=d=3", "-c:v", "libvpx", "-c:a", "libopus",
       "-f", "webm", "-live", "1", live)
    head = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_format", "-of", "json", str(live)], capture_output=True, text=True).stdout)
    assert "duration" not in head["format"]                              # the case this is about
    m = lc.measure(live)
    assert 2.8 < m["duration"] < 3.1 and (m["width"], m["height"]) == (320, 240) and m["has_audio"] and m["has_video"]


@needs_ffmpeg
@pytest.mark.skipif(not Path(FONT).is_file(), reason="font not installed")
def test_every_result_carries_a_mark_that_can_be_seen_and_a_note(tmp_path):
    ff("-f", "lavfi", "-i", "color=c=0x808080:s=720x1280:r=25:d=1", "-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac", "-shortest", tmp_path / "a.mp4")
    subprocess.run(lc.mark_command(tmp_path / "a.mp4", tmp_path / "b.mp4", FONT, 1280), check=True)
    cap = cv2.VideoCapture(str(tmp_path / "b.mp4"))
    seen = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        corner, rest = f[1100:, 540:].astype(int), f[:900].astype(int)
        assert corner.max() > 220 and corner.min() < 100 and np.ptp(rest) < 12
        seen += 1
    assert seen == 25
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(tmp_path / "b.mp4")],
                                     capture_output=True, text=True).stdout)
    assert info["format"]["tags"]["comment"] == lc.AI_COMMENT and {s["codec_type"] for s in info["streams"]} == {"video", "audio"}


# ---------------------------------------------------------------- the HTTP API

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient

import h3_api
from test_h3_mesh import READS, h3_jobs


class Rig:
    def __init__(self, tmp_path, weights="ready", face=None, run="ok", wired=True, media=None):
        self.root = tmp_path / "jobs"
        self.root.mkdir()
        self.weights, self.face, self.run = weights, face or frames_report(), run
        self.media = media or {"in_video": GOOD, "in_voice": {**GOOD, "duration": 6.0}}
        self.calls = {k: 0 for k in ("lips", "paid", "lips_weights", "swap", "faces", "film", "check", "weights", "mesh", "scan")}
        kw = dict(spawn_lips=self.lips, lips_weights_state=lambda: self.weights, spawn_lips_weights=self.counter("lips_weights"),
                  measure=self.measure) if wired else {}
        app = h3_api.build_h3_app(self.root, self.counter("check"), self.counter("swap"), self.counter("weights"),
                                  lambda: "ready", probe=lambda p: {"duration": 8.0, "has_audio": True},
                                  spawn_faces=self.counter("faces"), faces_weights_state=lambda: "ready",
                                  spawn_film=self.counter("film"), film_weights_state=lambda: "ready",
                                  spawn_film_weights=self.counter("weights"), spawn_mesh=self.counter("mesh"),
                                  mesh_weights_state=lambda: "ready", spawn_mesh_weights=self.counter("weights"),
                                  spawn_scan=self.counter("scan"), scan_weights_state=lambda: "ready",
                                  spawn_scan_weights=self.counter("weights"), **kw)
        self.c = TestClient(app)

    def counter(self, name):
        def spawn(*a):
            self.calls[name] += 1
        return spawn

    def measure(self, path):
        m = self.media[Path(path).stem]
        if m is None:
            raise ValueError("ffprobe says /secret")
        return m

    def lips(self, job):
        """What h3_app.lips_check and lips_job do to the job folder, without the programs."""
        self.calls["lips"] += 1
        if self.run == "no spawn":
            raise RuntimeError("modal down")
        if self.run == "queued":
            return
        h3.begin(self.root, job, "check")
        d, s = h3.lips_job_inputs(self.root, job)
        (d / lc.SOURCE).write_bytes((d / s["video"]).read_bytes())
        (d / lc.CACHE).write_bytes(b"face")
        try:
            h3.lips_face_ok(self.root, job, lc.face_verdict(self.face))
        except JobError as e:
            h3.lips_no_face(self.root, job, str(e))
            return
        self.calls["paid"] += 1
        h3.begin(self.root, job, "swap")
        made = d.parent.parent / "made.mp4"
        made.write_bytes(b"mp4 with a mark")
        h3.finish(self.root, job, "swap", made)
        h3.lips_clean(self.root, job)

    def send(self, headers=NO_COUNTRY, video=("me.webm", b"video"), audio=("words.wav", b"voice"), **data):
        files = {k: (*v, "application/octet-stream") for k, v in (("video", video), ("audio", audio)) if v}
        return self.c.post("/lips", files=files, data={"consent": "yes", **data}, headers=headers)

    def jobs(self):
        return sorted(p.name for p in self.root.iterdir())


@pytest.mark.parametrize("headers", [NO_COUNTRY, {"X-Syok-Country": "MY"}] + [{"X-Syok-Country": c} for c in BAD_COUNTRIES])
def test_a_video_is_made_read_fetched_and_deleted_from_any_country_or_none(tmp_path, headers):
    r = Rig(tmp_path)
    up = r.send(headers=headers)
    assert up.status_code == 200, up.text
    job, est = up.json()["job"], up.json()["estimate"]
    assert est["seconds"] == 6.0 and "Not measured" in est["basis"] and est["limit_minutes"] == 20
    assert r.calls["lips"] == r.calls["paid"] == 1 and sum(r.calls.values()) == 2
    st = r.c.get(f"/status/{job}", headers=headers).json()
    assert (st["kind"], st["engine"], st["model_label"]) == ("lips", "tbdub", "TBDub")
    assert st["check"]["state"] == "ready" and st["check"]["face"]["face_pixels"] == 220 and st["swap"]["state"] == "done"
    res = r.c.get(f"/result/{job}", headers=headers)
    assert res.content == b"mp4 with a mark" and res.headers["content-type"] == "video/mp4" and res.headers["x-syok-kind"] == "lips"
    assert "x-syok-h3-model" not in res.headers and f"syok-avatar-{job}.mp4" in res.headers["content-disposition"]
    assert sorted(p.name for p in (r.root / job).iterdir()) == ["h3.mp4", "meta.json"]       # their video and voice are gone
    assert "country" not in svc.read_meta(r.root / job)
    assert r.c.delete(f"/job/{job}", headers=headers).json() == {"deleted": True} and r.jobs() == []


@pytest.mark.parametrize("face,message", [(frames_report(second=60), lc.TWO_FACES), (frames_report(width=40), lc.SMALL_FACE), ({"success": False}, lc.NO_FACE)])
def test_a_bad_face_never_reaches_the_graphics_card(tmp_path, face, message):
    r = Rig(tmp_path, face=face)
    job = r.send().json()["job"]
    st = r.c.get(f"/status/{job}").json()
    assert st["check"]["state"] == st["swap"]["state"] == "error" and st["swap"]["message"] == st["check"]["message"] == message
    assert r.calls["paid"] == 0 and [p.name for p in (r.root / job).iterdir()] == ["meta.json"]
    assert r.c.get(f"/result/{job}").status_code == 409


@pytest.mark.parametrize("kw", [
    dict(consent="no"), dict(consent=""), dict(video=None), dict(audio=None), dict(video=("a.exe", b"x")), dict(audio=("a.txt", b"x")),
    dict(video=("a.mp4", b"")), dict(audio=("a.wav", b"")), dict(seed="-1"), dict(seed="abc")])
def test_a_bad_field_is_400_and_nothing_is_stored_downloaded_or_started(tmp_path, kw):
    r = Rig(tmp_path, weights="missing")
    s = r.send(**kw)
    assert s.status_code == 400 and s.json()["error"] == s.json()["message"], s.text
    assert r.jobs() == [] and sum(r.calls.values()) == 0


@pytest.mark.parametrize("media", [{"in_video": None, "in_voice": GOOD}, {"in_video": GOOD, "in_voice": None},
                                   {"in_video": GOOD, "in_voice": {**GOOD, "duration": 40}}])
def test_unreadable_or_too_long_is_400_without_the_reason_from_the_tool(tmp_path, media):
    r = Rig(tmp_path, weights="missing", media=media)
    s = r.send()
    assert s.status_code == 400 and "secret" not in s.text and r.jobs() == [] and sum(r.calls.values()) == 0


def test_size_limits(tmp_path, monkeypatch):
    r = Rig(tmp_path)
    monkeypatch.setattr(lc, "MAX_VIDEO_BYTES", 4)
    assert r.send().status_code == 413
    monkeypatch.setattr(lc, "MAX_REQUEST_BYTES", 100)
    assert r.send().status_code == 413 and r.jobs() == [] and sum(r.calls.values()) == 0


def test_missing_weights_are_409_the_download_starts_once_and_nothing_is_kept(tmp_path):
    r = Rig(tmp_path, weights="missing")
    s = r.send()
    assert s.status_code == 409 and s.json()["weights"] == "downloading" and "15 GB" in s.json()["message"]
    r.weights = "downloading"
    assert r.send().status_code == 409
    assert r.calls["lips_weights"] == 1 and r.calls["lips"] == 0 and r.jobs() == []


def test_a_run_that_cannot_start_is_marked_failed_and_keeps_no_upload(tmp_path):
    r = Rig(tmp_path, run="no spawn")
    s = r.send()
    assert s.status_code == 500 and "modal down" not in s.text
    (job,) = r.jobs()
    assert h3.status(r.root, job)["swap"]["state"] == "error" and [p.name for p in (r.root / job).iterdir()] == ["meta.json"]


def test_one_press_is_one_run_and_a_dead_run_reads_as_failed(tmp_path):
    r = Rig(tmp_path, run="queued")
    job = r.send().json()["job"]
    with pytest.raises(JobError, match="already started"):
        h3.start_lips(r.root, job)
    at = svc.read_meta(r.root / job)["check"]["at"]
    assert h3.status(r.root, job, now=at + 800)["check"]["state"] == "queued"
    assert h3.status(r.root, job, now=at + 901)["check"]["message"] == h3.LIPS_STUCK_MESSAGE
    for path in ("generate", "fixfaces"):
        assert r.c.post(f"/{path}/{job}", headers={"X-Syok-Country": "MY"}).status_code == 409
    assert r.calls["swap"] == r.calls["faces"] == r.calls["paid"] == 0


def test_health_and_an_engine_without_it(tmp_path):
    r = Rig(tmp_path, weights="missing")
    assert r.c.get("/health").json()["lips"] == {"ready": False, "seconds": 15}
    (tmp_path / "b").mkdir()
    old = Rig(tmp_path / "b", wired=False)
    assert old.send().status_code == 501 and "lips" not in old.c.get("/health").json()


# ---------------------------------------------------------------- the SAFETY RULE

@pytest.mark.parametrize("headers", [NO_COUNTRY] + [{"X-Syok-Country": c} for c in BAD_COUNTRIES])
def test_h3_swap_and_film_jobs_stay_closed(tmp_path, headers):
    r = Rig(tmp_path)
    for job in h3_jobs(r, tmp_path):
        for method, path in READS:
            for url in (path.format(job), path.format(job) + "?kind=lips"):
                assert getattr(r.c, method)(url, headers=headers).status_code == (404 if not headers else 451), (method, url)


def test_post_lips_makes_only_a_lips_job_and_only_its_own_record_says_so(tmp_path):
    r = Rig(tmp_path)
    job = r.send(task="film", kind="swap", territory="yes").json()["job"]
    assert r.c.get(f"/status/{job}").json()["kind"] == "lips" and r.calls["film"] == r.calls["swap"] == 0
    assert h3.is_lips_job(r.root, job) and not h3.is_scan_job(r.root, job)
    (r.root / job / "meta.json").write_text("{")
    assert h3.is_lips_job(r.root, job) is False and r.c.delete(f"/job/{job}").status_code == 404


# ---------------------------------------------------------------- the Modal wiring

def test_the_modal_app_checks_the_face_on_a_cpu_and_marks_before_it_finishes():
    app = (ROOT / "h3_app.py").read_text()
    head = lambda name: app[:app.index(f"def {name}(")].rsplit("@app.function", 1)[1]
    assert "gpu" not in head("lips_check") and "image=lips_image" in head("lips_check")
    paid = head("lips_job")
    assert "gpu=GPU_LIPS" in paid and "timeout=LIPS_MINUTES * 60" in paid and "max_containers=1" in paid and "retries" not in paid
    assert "\nLIPS_MINUTES = 20 " in app and h3.LIPS_CAP_MINUTES == 20
    check = app[app.index("def lips_check("):app.index("def lips_job(")]
    assert check.index("lc.face_verdict(") < check.index("eng.lips_face_ok(") < check.index("lips_job.spawn(job)")
    job = app[app.index("def lips_job("):app.index("def fetch_models(")]
    assert job.index("lc.mark_command(") < job.index('eng.finish(JOBS, job, "swap", marked)') and "eng.lips_clean(JOBS, job)" in job
    assert "HF_HUB_OFFLINE" in job
    fetch = app[app.index("def fetch_lips_models("):app.index("def model_sizes(")]
    assert "gpu" not in fetch and "eng.verify_download(p, s)" in fetch
    web = app[app.index("def web("):].split("\n# ----", 1)[0]
    assert "spawn_lips=lips_check.spawn" in web and "lips_job" not in web          # no request can start the paid step itself
    pins = [x for x in (ROOT / "requirements-lips.txt").read_text().splitlines() if not x.startswith("#")]
    assert all(re.fullmatch(r"[a-z0-9._-]+==[0-9][a-z0-9.+]*", x) for x in pins) and "mediapipe==0.10.21" in pins
    assert "torch==2.9.0+cu128" in pins and not [x for x in pins if x.startswith(("insightface", "ultralytics"))]
    image = app[app.index("\nlips_image = ("):app.index("\nlight = (")]
    assert "{TBDUB_REF}" in image and "sha256sum -c" in image and re.search(r'\nTBDUB_REF = "[0-9a-f]{40}"', app)
    assert app.count('HERE / "lips_core.py"') == app.count('HERE / "h3_engine.py"') == 4    # every image with the engine has it


def test_modal_accepts_every_image():
    """Modal 1.7.0 and later refuse to deploy an image on Python 3.10 or older."""
    versions = re.findall(r'debian_slim\(python_version="3\.(\d+)"\)', (ROOT / "h3_app.py").read_text())
    assert len(versions) >= 3 and min(map(int, versions)) >= 11
