"""H3 web API: the model choice (ref2va default / hybrid-b25 / hybrid-b20) through FastAPI's TestClient, fake GPU steps.

POST /swap takes the choice as the query parameter `model` (the Syok router checks it against the same allow-list and
passes it on; the multipart body is streamed through untouched, so the router could not check a form field). Anything not
on the allow-list is a 400 and nothing is stored or started. A hybrid whose file is not on the Modal Volume yet is a 409 and
its download (CPU only) starts once. POST /fixfaces takes {"mode", "model"?}: no model = the swap's model. The chosen model
shows in GET /status and on GET /result and GET /faces (header X-Syok-H3-Model)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_engine as h3
from test_swapkit import make_video
from test_texture_service import SKIN, photo_bytes

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient
import h3_api

OK = {"X-Syok-Country": "MY"}
B25 = "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors"
BAD = ["fl2va", "hybrid-b30", "HYBRID-B25", "hybrid_b25", "../x", B25, "ref2va "]


class Rig:
    def __init__(self, tmp_path, model_weights=None, with_models=True):
        self.root = tmp_path / "jobs"
        self.root.mkdir()
        self.tmp = tmp_path
        self.model_weights = dict(model_weights or {"hybrid-b25": "ready", "hybrid-b20": "ready"})
        self.calls = {"check": 0, "swap": 0, "faces": 0, "weights": 0, "model_weights": []}
        kw = dict(model_weights_state=lambda m: self.model_weights[m], spawn_model_weights=self.fetch_model) if with_models else {}
        app = h3_api.build_h3_app(self.root, self.check, self.swap, self.fetch, lambda: "ready",
                                  probe=lambda p: {"duration": 8.0, "has_audio": True}, spawn_faces=self.faces,
                                  faces_weights_state=lambda: "ready", **kw)
        self.c = TestClient(app)

    def check(self, job):
        self.calls["check"] += 1
        h3.begin(self.root, job, "check")
        h3.finish(self.root, job, "check", make_video(self.tmp / "c.mp4", SKIN, n=4, fps=24, w=32, h=32))

    def swap(self, job):
        self.calls["swap"] += 1
        h3.begin(self.root, job, "swap")
        h3.finish(self.root, job, "swap", make_video(self.tmp / "s.mp4", SKIN, n=8, fps=24, w=32, h=32))

    def faces(self, job):
        self.calls["faces"] += 1
        h3.begin(self.root, job, "faces")
        h3.finish(self.root, job, "faces", make_video(self.tmp / "f.mp4", SKIN, n=8, fps=24, w=32, h=32))

    def fetch(self):
        self.calls["weights"] += 1

    def fetch_model(self, model):
        self.calls["model_weights"].append(model)

    def upload(self, model=None, query=None):
        files = {"video": ("v.mp4", make_video(self.tmp / "src.mp4", SKIN, n=4, fps=24, w=32, h=32).read_bytes(), "video/mp4"),
                 "photo": ("p.png", photo_bytes(), "image/png")}
        params = query if query is not None else ({} if model is None else {"model": model})
        return self.c.post("/swap", params=params, files=files, data={"consent": "yes", "territory": "yes"}, headers=OK)

    def jobs(self):
        return sorted(p.name for p in self.root.iterdir())


def test_no_model_is_the_original_and_status_shows_it(tmp_path):
    r = Rig(tmp_path)
    up = r.upload()
    assert up.status_code == 200, up.text
    st = r.c.get(f"/status/{up.json()['job']}").json()
    assert st["model"] == "ref2va" and st["model_label"] == "Model A"
    assert r.calls["model_weights"] == []


@pytest.mark.parametrize("model", ["ref2va", "hybrid-b25", "hybrid-b20"])
def test_each_allowed_model_is_stored_and_shown(tmp_path, model):
    r = Rig(tmp_path)
    up = r.upload(model)
    assert up.status_code == 200, up.text
    job = up.json()["job"]
    assert r.c.get(f"/status/{job}").json()["model"] == model
    assert r.c.post(f"/generate/{job}", headers=OK).status_code == 200
    res = r.c.get(f"/result/{job}")
    assert res.status_code == 200 and res.headers["x-syok-h3-model"] == model


@pytest.mark.parametrize("model", BAD)
def test_a_model_not_on_the_allow_list_is_a_400_and_nothing_is_stored(tmp_path, model):
    r = Rig(tmp_path)
    up = r.upload(model)
    assert up.status_code == 400 and "Model must be ref2va, hybrid-b25 or hybrid-b20" in up.json()["error"]
    assert r.jobs() == [] and r.calls["check"] == 0 and r.calls["model_weights"] == []


def test_a_repeated_model_parameter_is_refused(tmp_path):
    r = Rig(tmp_path)
    up = r.upload(query=[("model", "ref2va"), ("model", "hybrid-b25")])
    assert up.status_code == 400 and r.jobs() == []


def test_a_model_form_field_is_never_read(tmp_path):
    """Only the query parameter counts (the router checks it); a form field of that name is ignored."""
    r = Rig(tmp_path)
    files = {"video": ("v.mp4", make_video(tmp_path / "x.mp4", SKIN, n=4, fps=24, w=32, h=32).read_bytes(), "video/mp4"),
             "photo": ("p.png", photo_bytes(), "image/png")}
    up = r.c.post("/swap", files=files, data={"consent": "yes", "territory": "yes", "model": "hybrid-b25"}, headers=OK)
    assert up.status_code == 200 and r.c.get(f"/status/{up.json()['job']}").json()["model"] == "ref2va"


@pytest.mark.parametrize("state", ["missing", "downloading"])
def test_a_hybrid_not_downloaded_yet_is_a_409_and_its_download_starts_once(tmp_path, state):
    r = Rig(tmp_path, model_weights={"hybrid-b25": state, "hybrid-b20": "ready"})
    up = r.upload("hybrid-b25")
    err = up.json()["error"]
    assert up.status_code == 409 and err.startswith("Model B ") and "pick Model A" in err
    assert not any(w in err for w in ("Hybrid", "hybrid", "ref2va", "b25", "b20", "Original"))   # display names only
    assert r.jobs() == [] and r.calls["check"] == 0
    assert r.calls["model_weights"] == (["hybrid-b25"] if state == "missing" else [])
    assert r.upload("hybrid-b20").status_code == 200                           # the other one is unaffected


def test_without_model_wiring_only_the_original_is_offered(tmp_path):
    r = Rig(tmp_path, with_models=False)
    assert r.upload().status_code == 200
    up = r.upload("hybrid-b25")
    assert up.status_code == 409 and r.calls["check"] == 1
    assert up.json()["error"] == "Model B is not set up on this engine. Pick Model A."


def test_territory_still_comes_first(tmp_path):
    r = Rig(tmp_path)
    files = {"video": ("v.mp4", b"x", "video/mp4"), "photo": ("p.png", b"x", "image/png")}
    up = r.c.post("/swap", params={"model": "junk"}, files=files, data={"consent": "yes", "territory": "yes"},
                  headers={"X-Syok-Country": "US"})
    assert up.status_code == 451


def _done(r, model=None):
    job = r.upload(model).json()["job"]
    assert r.c.post(f"/generate/{job}", headers=OK).status_code == 200
    return job


def test_fix_faces_uses_the_swaps_model_by_default_and_shows_it(tmp_path):
    r = Rig(tmp_path)
    job = _done(r, "hybrid-b20")
    assert r.c.post(f"/fixfaces/{job}", json={"mode": "photo"}, headers=OK).status_code == 200
    st = r.c.get(f"/status/{job}").json()
    assert st["faces"]["model"] == "hybrid-b20" and st["model"] == "hybrid-b20"
    f = r.c.get(f"/faces/{job}")
    assert f.status_code == 200 and f.headers["x-syok-h3-model"] == "hybrid-b20"


def test_fix_faces_takes_another_allowed_model(tmp_path):
    r = Rig(tmp_path)
    job = _done(r, "hybrid-b25")
    assert r.c.post(f"/fixfaces/{job}", json={"mode": "mouth", "model": "ref2va"}, headers=OK).status_code == 200
    assert r.c.get(f"/status/{job}").json()["faces"]["model"] == "ref2va"
    assert r.c.get(f"/faces/{job}").headers["x-syok-h3-model"] == "ref2va"


@pytest.mark.parametrize("model", BAD + [25, ["ref2va"], None])
def test_fix_faces_refuses_a_bad_model_with_a_400(tmp_path, model):
    r = Rig(tmp_path)
    job = _done(r)
    body = {"mode": "photo", "model": model}
    if model is None:
        body["model"] = {"x": 1}
    f = r.c.post(f"/fixfaces/{job}", json=body, headers=OK)
    assert f.status_code == 400 and r.calls["faces"] == 0
    assert r.c.get(f"/status/{job}").json()["faces"]["state"] == "idle"


def test_fix_faces_with_a_hybrid_not_downloaded_is_a_409_and_starts_its_download(tmp_path):
    r = Rig(tmp_path)
    job = _done(r)
    r.model_weights["hybrid-b25"] = "missing"
    f = r.c.post(f"/fixfaces/{job}", json={"mode": "photo", "model": "hybrid-b25"}, headers=OK)
    assert f.status_code == 409 and r.calls["faces"] == 0 and r.calls["model_weights"] == ["hybrid-b25"]


# ---------------------------------------------------------------- the Modal wiring (h3_app.py) and the deploy workflow

H3_APP = (ROOT / "h3_app.py").read_text()
DEPLOY = (ROOT / ".github" / "workflows" / "deploy-h3.yml").read_text()


def test_h3_app_wires_the_model_choice_and_setup_still_fetches_only_the_original_files():
    body = H3_APP[H3_APP.index("def web("):].split("\n# ----", 1)[0]
    assert "lambda: fetch_models.spawn({})" in body                          # /setup: unchanged, no hybrids
    assert "model_weights_state=lambda m: eng.weights_state(MODELS, model=m)" in body
    assert "spawn_model_weights=lambda m: fetch_models.spawn({}, [m])" in body
    stage = H3_APP[H3_APP.index("def _stage("):H3_APP.index("@app.function")]
    assert "eng.models_missing(MODELS, stage, eng.stage_model(JOBS, job, stage))" in stage


def test_fetch_models_downloads_the_asked_hybrids_at_the_pinned_revision_and_checks_them():
    fetch = H3_APP[H3_APP.index("def fetch_models("):H3_APP.index("def model_sizes(")]
    assert "def fetch_models(sources: dict, hybrids: list = None):" in fetch
    assert "models: list" not in fetch          # `models` is the Volume object; a parameter of that name would hide it
    alt = fetch[fetch.index("eng.alt_downloads(hybrids)"):]
    assert 'revision=s["revision"]' in alt and "eng.verify_download(p, s)" in alt
    assert alt.index("eng.verify_download(p, s)") < alt.index("shutil.move(")    # checked before it is put in place
    entry = H3_APP[H3_APP.index("def fetch(sources"):H3_APP.index("def sizes(")]
    assert 'models: str = "hybrid-b25,hybrid-b20"' in entry and "fetch_models.remote(override, chosen)" in entry


def test_model_sizes_reports_the_hybrids_their_sha256_and_the_volume_total():
    sizes = H3_APP[H3_APP.index("def model_sizes("):H3_APP.index("def model_missing_faces(")]
    assert "eng.ALT_MODEL_FILES" in sizes and "eng.sha256_of(f)" in sizes and "volume_bytes" in sizes


def test_the_deploy_workflow_reports_the_volume_before_and_after_and_checks_the_hybrids():
    assert "modal run h3_app.py::sizes 2>&1 | tee sizes-before.log" in DEPLOY
    assert "modal run h3_app.py::fetch 2>&1 | tee fetch.log" in DEPLOY
    assert "modal run h3_app.py::sizes --sha 2>&1 | tee sizes-after.log" in DEPLOY
    assert DEPLOY.index("sizes-before.log") < DEPLOY.index("fetch.log") < DEPLOY.index("sizes-after.log")
    assert "modal run h3_app.py::health 2>&1 | tee health.log" in DEPLOY


TEST_WF = (ROOT / ".github" / "workflows" / "test-h3.yml").read_text()


def test_the_cli_and_the_test_workflow_can_pick_the_model_for_an_a_b_test():
    new = H3_APP[H3_APP.index("def new(video"):H3_APP.index("def check(job")]
    assert 'model: str = "ref2va"' in new and "consent, settings, model)" in new
    job = H3_APP[H3_APP.index("def new_job("):H3_APP.index("def job_status(")]
    assert "def new_job(video: bytes, photo: bytes, photo_ext: str, consent: str, settings: dict, model: str = \"ref2va\"):" in job
    assert "model=model, **settings" in job
    assert "options: [ref2va, hybrid-b25, hybrid-b20]" in TEST_WF
    assert '--length 6 --model "${{ inputs.model }}"' in TEST_WF
