"""Mesh job (one picture -> one textured .glb, TRELLIS.2): the pure graph and model-file rules, POST /mesh, the routes that
read the job, and the SAFETY RULE (a mesh job is served without the country header; a MiniMax H3 swap or film job is not).
No Modal, no GPU, no network."""
import json
import re
import struct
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

FILES = {("diffusion_models", "trellis_2_int8_convrot.safetensors"): 5253048192,
         ("vae", "trellis_2_shape_vae_bf16.safetensors"): 1095844024,
         ("vae", "trellis_2_texture_vae_bf16.safetensors"): 948461364,
         ("clip_vision", "dino_v3_vit_l.safetensors"): 1212559776,
         ("background_removal", "birefnet.safetensors"): 444473596}
OK = {"X-Syok-Country": "MY"}
NO_COUNTRY = {}
BAD_COUNTRIES = ["US", "DE", "GB", "KR", "XX", "T1", "", "usa"]
GLB = b"glTF" + struct.pack("<II", 2, 12)


def picture(w=300, h=200, ext=".png"):
    return cv2.imencode(ext, np.full((h, w, 3), 90, np.uint8))[1].tobytes()


def fill(d, names):
    for m in h3.MODEL_FILES + h3.FILM_MODEL_FILES + h3.MESH_MODEL_FILES:
        if m["file"] in names:
            (d / m["folder"]).mkdir(parents=True, exist_ok=True)
            (d / m["folder"] / m["file"]).write_bytes(b"x")


# ---------------------------------------------------------------- model files

def test_the_mesh_files_are_pinned_with_size_and_sha256():
    got = h3.mesh_downloads()
    assert {(m["folder"], m["file"]): s["size"] for m, s in got} == FILES
    assert h3.MESH_TOTAL_BYTES == 8_954_386_952
    for m, s in got:
        assert s["repo_id"] in ("Comfy-Org/TRELLIS.2", "Comfy-Org/BiRefNet")
        assert s["path_in_repo"] == f"{m['folder']}/{m['file']}"
        assert re.fullmatch(r"[0-9a-f]{40}", s["revision"]) and re.fullmatch(r"[0-9a-f]{64}", s["sha256"])
    assert len({s["sha256"] for _, s in got}) == len(FILES)


def test_nothing_unwanted_is_fetched_or_loaded():
    text = (json.dumps(h3.MESH_MODEL_SOURCES) + h3.MESH_WORKFLOW.read_text()).lower()
    for word in ("pixal3d", "moge", "rmbg", "nvdiffrast", "nvdiffrec", "kaolin", "pytorch3d", "pymeshlab"):
        assert word not in text, word


def test_the_mesh_job_shares_no_file_with_the_swap_or_film(tmp_path):
    ours = {m["file"] for m in h3.MESH_MODEL_FILES}
    assert not ours & {m["file"] for m in h3.MODEL_FILES + h3.FILM_MODEL_FILES}
    fill(tmp_path, ours)
    assert h3.mesh_missing(tmp_path) == [] and h3.mesh_weights_state(tmp_path) == "ready"
    assert h3.weights_state(tmp_path) == "missing" and h3.film_weights_state(tmp_path) == "missing"


def test_mesh_weights_state_follows_its_own_fetch_flag(tmp_path):
    assert h3.mesh_weights_state(tmp_path) == "missing"
    (tmp_path / h3.FETCH_FLAG).write_text("1000")
    (tmp_path / h3.FILM_FETCH_FLAG).write_text("1000")                 # the other fetches do not bring these files
    assert h3.mesh_weights_state(tmp_path, now=1001) == "missing"
    (tmp_path / h3.MESH_FETCH_FLAG).write_text("1000")
    assert h3.mesh_weights_state(tmp_path, now=1001) == "downloading"
    assert h3.mesh_weights_state(tmp_path, now=1000 + h3.FETCH_STALE_SECONDS + 1) == "missing"


# ---------------------------------------------------------------- the graph

CLASSES = {
    "LoadImage", "LoadBackgroundRemovalModel", "RemoveBackground", "ImageCropToMask", "CLIPVisionLoader",
    "Trellis2Conditioning", "UNETLoader", "CFGOverride", "RescaleCFG", "ModelSamplingSD3", "VAELoader",
    "EmptyTrellis2LatentStructure", "KSampler", "VaeDecodeStructureTrellis2", "Trellis2ShapeStage",
    "Trellis2UpsampleStage", "Trellis2TextureStage", "VaeDecodeShapeTrellis", "VaeDecodeTextureTrellis", "RemeshMesh",
    "DecimateMesh", "MeshSmoothNormals", "UnwrapMesh", "BakeTextureFromVoxel", "BakeNormalMapFromMesh",
    "BakeAmbientOcclusion", "ApplyTextureToMesh", "SaveGLB"}


def test_the_bundled_graph_is_core_trellis2_from_picture_to_one_textured_glb():
    g = h3.load_mesh_workflow()
    h3.check_links(g)
    assert {n["class_type"] for n in g.values()} == CLASSES
    named = {v for n in g.values() for v in n["inputs"].values() if str(v).endswith(".safetensors")}
    assert named == {f for _, f in FILES}
    assert [n for n, v in g.items() if v["class_type"] == "SaveGLB"] == [h3.MESH_NODES["save"]]
    applied = next(n for n in g.values() if n["class_type"] == "ApplyTextureToMesh")["inputs"]
    assert set(applied) == {"mesh", "base_color", "metallic", "roughness", "occlusion", "normal_map"}
    assert [n for n, v in g.items() if v["class_type"] == "KSampler"] == h3.MESH_NODES["samplers"]
    assert g[h3.MESH_NODES["crop"]]["inputs"]["pad_factor"] == 1.0


@pytest.mark.parametrize("detail,resolution,faces", [("standard", 1024, 100_000), ("high", 1536, 300_000)])
def test_the_graph_is_filled_with_the_picture_seed_and_detail(detail, resolution, faces):
    src = h3.load_mesh_workflow()
    before = json.dumps(src)
    g = h3.mesh_graph({"detail": detail, "seed": 11}, "p.png", source=src)
    assert json.dumps(src) == before
    assert g["1"]["inputs"]["image"] == "p.png"
    assert [g[n]["inputs"]["seed"] for n in h3.MESH_NODES["samplers"]] == [11] * 4
    assert g[h3.MESH_NODES["upsample"]]["inputs"]["target_resolution"] == resolution
    assert g[h3.MESH_NODES["decimate"]]["inputs"]["target_face_count"] == faces
    changed = {(n, k) for n in g for k in g[n]["inputs"] if g[n]["inputs"][k] != src[n]["inputs"][k]}
    assert changed <= {("1", "image"), ("20", "target_resolution"), ("27", "target_face_count"),
                       ("16", "seed"), ("19", "seed"), ("21", "seed"), ("23", "seed")}


def test_a_see_through_background_is_laid_on_white():
    rgba = np.zeros((20, 30, 4), np.uint8)                              # black, fully transparent
    rgba[5:15, 5:15] = (10, 20, 30, 255)
    out = h3.read_mesh_picture(cv2.imencode(".png", rgba)[1].tobytes())
    img = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.shape == (20, 30, 3) and list(img[0, 0]) == [255, 255, 255] and list(img[8, 8]) == [10, 20, 30]


def test_a_picture_up_to_10_mb_is_read_and_the_film_limit_is_unchanged():
    data = picture() + b"\0" * (9 * 1024 * 1024)
    assert h3.read_mesh_picture(data).startswith(b"\x89PNG")
    with pytest.raises(JobError, match="larger than 8 MB"):
        h3.read_picture(data, "start")


def test_the_stuck_cap_matches_the_apps_default_time_limit():
    app = (ROOT / "h3_app.py").read_text()
    assert f'os.environ.get("SYOK_H3_MESH_MINUTES", "{h3.MESH_CAP_MINUTES}")' in app


def test_a_mesh_run_that_died_reads_as_failed_after_its_own_cap(tmp_path):
    job = h3.new_mesh_job(tmp_path, picture())
    h3.start_mesh(tmp_path, job)
    at = svc.read_meta(tmp_path / job)["swap"]["at"]
    assert h3.status(tmp_path, job, now=at + 1800)["swap"]["state"] == "queued"
    st = h3.status(tmp_path, job, now=at + h3.MESH_CAP_MINUTES * 60 + 301)["swap"]
    assert st["state"] == "error" and st["message"] == h3.MESH_STUCK_MESSAGE


def test_the_swaps_and_films_steps_never_run_on_a_mesh_job(tmp_path):
    job = h3.new_mesh_job(tmp_path, picture())
    for step in (h3.start_check, h3.start_swap, h3.start_faces, h3.start_film, h3.film_graph_for):
        with pytest.raises(JobError):
            step(tmp_path, job)
    h3.start_mesh(tmp_path, job)
    with pytest.raises(JobError, match="already started"):
        h3.start_mesh(tmp_path, job)


def test_the_graph_for_a_job_copies_the_picture_into_comfys_input_folder(tmp_path):
    job = h3.new_mesh_job(tmp_path, picture(), "high", "3")
    g = h3.mesh_graph_for(tmp_path, job)
    d = tmp_path / job
    assert (d / "comfy_in" / "picture.png").is_file()
    assert g == json.loads((d / "graph_swap.json").read_text()) and g["16"]["inputs"]["seed"] == 3


# ---------------------------------------------------------------- the HTTP API

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient
import h3_api


class Rig:
    """Every engine wired with fakes. The client sends NO header of its own, like the router's mesh routes."""

    def __init__(self, tmp_path, mesh_weights="ready", runs=True, spawn_fails=False, wired=True):
        self.root = tmp_path / "jobs"
        self.root.mkdir()
        self.tmp = tmp_path
        self.mesh_weights, self.runs, self.spawn_fails = mesh_weights, runs, spawn_fails
        self.calls = {"mesh": 0, "mesh_weights": 0, "swap": 0, "faces": 0, "film": 0, "check": 0, "weights": 0}
        kw = dict(spawn_mesh=self.mesh, mesh_weights_state=lambda: self.mesh_weights,
                  spawn_mesh_weights=self.counter("mesh_weights")) if wired else {}
        app = h3_api.build_h3_app(self.root, self.counter("check"), self.counter("swap"), self.counter("weights"),
                                  lambda: "ready", probe=lambda p: {"duration": 8.0, "has_audio": True},
                                  spawn_faces=self.counter("faces"), faces_weights_state=lambda: "ready",
                                  spawn_film=self.counter("film"), film_weights_state=lambda: "ready",
                                  spawn_film_weights=self.counter("weights"), **kw)
        self.c = TestClient(app)

    def counter(self, name):
        def spawn(*a):
            self.calls[name] += 1
        return spawn

    def mesh(self, job):
        self.calls["mesh"] += 1
        if self.spawn_fails:
            raise RuntimeError("modal down")
        if self.runs:
            h3.begin(self.root, job, "swap")
            (self.tmp / "out.glb").write_bytes(GLB)
            h3.finish(self.root, job, "swap", self.tmp / "out.glb")

    def post(self, pic=True, headers=NO_COUNTRY, **data):
        files = {"picture": ("p.png", picture() if pic is True else pic, "image/png")} if pic else {"x": ("x", b"x")}
        return self.c.post("/mesh", files=files, data=data, headers=headers)

    def jobs(self):
        return sorted(p.name for p in self.root.iterdir())


@pytest.mark.parametrize("headers", [NO_COUNTRY, OK] + [{"X-Syok-Country": c} for c in BAD_COUNTRIES])
def test_a_mesh_job_is_started_read_fetched_and_deleted_from_any_country_or_none(tmp_path, headers):
    r = Rig(tmp_path)
    up = r.post(headers=headers)                                        # no territory field
    assert up.status_code == 200, up.text
    body = up.json()
    assert set(body) == {"job", "state", "estimate"} and body["state"] == "queued"
    est = body["estimate"]
    assert (est["detail"], est["resolution"], est["faces"], est["texture_size"]) == ("standard", 1024, 100_000, 2048)
    assert est["swap_minutes"] is None and "Not measured yet" in est["basis"]
    assert r.calls["mesh"] == 1 and sum(r.calls.values()) == 1
    job = body["job"]
    st = r.c.get(f"/status/{job}", headers=headers).json()
    assert st["kind"] == "mesh" and st["swap"]["state"] == "done" and st["check"]["state"] == "idle"
    assert (st["engine"], st["model"], st["model_label"]) == ("trellis.2", "trellis2", "TRELLIS.2")
    assert st["estimate"] == est and st["request"]["detail"] == "standard"
    res = r.c.get(f"/result/{job}", headers=headers)
    assert res.status_code == 200 and res.headers["content-type"] == "model/gltf-binary" and res.content == GLB
    assert f"syok-mesh-{job}.glb" in res.headers["content-disposition"]
    assert "x-syok-h3-model" not in res.headers
    meta = svc.read_meta(r.root / job)
    assert "country" not in meta and "h3_territory" not in meta
    assert r.c.delete(f"/job/{job}", headers=headers).json() == {"deleted": True} and r.jobs() == []


def test_high_detail_and_a_seed(tmp_path):
    r = Rig(tmp_path)
    body = r.post(detail="high", seed="42").json()
    assert body["estimate"]["faces"] == 300_000 and body["estimate"]["resolution"] == 1536
    assert svc.read_meta(r.root / body["job"])["request"] == {"detail": "high", "seed": 42}


@pytest.mark.parametrize("kwargs,match", [
    ({"pic": None}, "object picture"), ({"pic": b"not a picture"}, "object picture"),
    ({"pic": b"GIF89a" + b"0" * 20}, "object picture"), ({"detail": "ultra"}, "standard or high"),
    ({"detail": "HIGH"}, "standard or high"), ({"seed": "-1"}, "Seed"), ({"seed": "1.5"}, "Seed"),
    ({"seed": "4294967296"}, "Seed")])
def test_a_bad_field_is_400_and_nothing_is_stored_downloaded_or_started(tmp_path, kwargs, match):
    r = Rig(tmp_path, mesh_weights="missing")
    s = r.post(**kwargs)
    assert s.status_code == 400 and match in s.json()["message"] and s.json()["error"] == s.json()["message"]
    assert r.jobs() == [] and sum(r.calls.values()) == 0


def test_a_picture_over_10_mb_is_refused(tmp_path):
    r = Rig(tmp_path)
    s = r.post(pic=b"\x89PNG\r\n\x1a\n" + b"0" * h3.MESH_MAX_PICTURE_BYTES)
    assert s.status_code == 400 and "larger than 10 MB" in s.json()["message"] and r.jobs() == []


def test_missing_model_files_are_409_and_the_download_starts_once(tmp_path):
    r = Rig(tmp_path, mesh_weights="missing")
    s = r.post()
    assert s.status_code == 409 and s.json()["weights"] == "downloading" and s.json()["message"]
    r.mesh_weights = "downloading"
    assert r.post().status_code == 409
    assert r.calls["mesh_weights"] == 1 and r.calls["mesh"] == 0 and r.jobs() == []


def test_result_is_409_until_done_and_the_swap_routes_refuse_a_mesh_job(tmp_path):
    r = Rig(tmp_path, runs=False)
    job = r.post().json()["job"]
    assert r.c.get(f"/result/{job}").status_code == 409
    assert r.c.get(f"/mask/{job}").status_code == 409 and r.c.get(f"/faces/{job}").status_code == 409
    for path in ("generate", "fixfaces"):
        s = r.c.post(f"/{path}/{job}", headers=OK)
        assert s.status_code == 409 and "3D model job" in s.json()["error"], path
    assert r.calls["swap"] == 0 and r.calls["faces"] == 0


def test_a_run_that_cannot_start_is_marked_failed(tmp_path):
    r = Rig(tmp_path, spawn_fails=True)
    s = r.post()
    assert s.status_code == 500 and "modal down" not in s.text
    (job,) = r.jobs()
    assert h3.status(r.root, job)["swap"]["state"] == "error"


def test_health_says_whether_mesh_is_ready(tmp_path):
    r = Rig(tmp_path, mesh_weights="missing")
    assert r.c.get("/health").json()["mesh"] == {"ready": False, "details": ["standard", "high"]}
    r.mesh_weights = "ready"
    assert r.c.get("/health").json()["mesh"]["ready"] is True


def test_without_the_mesh_wiring_it_is_501_and_health_has_no_mesh(tmp_path):
    r = Rig(tmp_path, wired=False)
    assert r.post().status_code == 501 and "mesh" not in r.c.get("/health").json()


# ---------------------------------------------------------------- the SAFETY RULE: no H3 job without the country header

def h3_jobs(r, tmp_path):
    """A swap job with every result there (mask check, swap, Fix faces) and a finished film job."""
    clip = make_video(tmp_path / "v.mp4", SKIN, n=4, fps=24, w=32, h=32)
    swap = h3.new_h3_job(r.root, clip.read_bytes(), photo_bytes(), ".png", "yes",
                         lambda p: {"duration": 8.0, "has_audio": True})
    for stage, start in (("check", h3.start_check), ("swap", h3.start_swap), ("faces", h3.start_faces)):
        start(r.root, swap)
        h3.begin(r.root, swap, stage)
        h3.finish(r.root, swap, stage, clip)
    film = h3.new_film_job(r.root, picture(), None, "A boat leaves.")
    h3.start_film(r.root, film)
    h3.begin(r.root, film, "swap")
    h3.finish(r.root, film, "swap", clip)
    return swap, film


READS = [("get", "/status/{}"), ("get", "/mask/{}"), ("get", "/result/{}"), ("get", "/faces/{}"), ("delete", "/job/{}")]


def test_every_route_that_takes_a_job_is_covered_here(tmp_path):
    """A new job route has to be added to the safety tests."""
    routes = {(m.lower(), p) for p, ops in Rig(tmp_path).c.app.openapi()["paths"].items() for m in ops
              if "{job}" in p}
    assert routes == {(m, p.format("{job}")) for m, p in READS} | {("post", "/generate/{job}"),
                                                                  ("post", "/fixfaces/{job}")}


def test_a_swap_or_film_job_cannot_be_read_fetched_or_deleted_without_the_country_header(tmp_path):
    r = Rig(tmp_path)
    for job in h3_jobs(r, tmp_path):
        for method, path in READS:
            s = getattr(r.c, method)(path.format(job))
            assert s.status_code == 404 and s.json() == {"error": "Unknown job."}, (method, path)
            for extra in ("?country=MY", "?X-Syok-Country=MY", "?kind=mesh"):      # nothing else stands in for it
                assert getattr(r.c, method)(path.format(job) + extra).status_code == 404
    assert len(r.jobs()) == 2                                                      # nothing was deleted


@pytest.mark.parametrize("code", BAD_COUNTRIES)
def test_a_swap_or_film_job_is_451_from_a_blocked_or_malformed_country(tmp_path, code):
    r = Rig(tmp_path)
    for job in h3_jobs(r, tmp_path):
        for method, path in READS:
            s = getattr(r.c, method)(path.format(job), headers={"X-Syok-Country": code})
            assert s.status_code == 451 and s.json()["error"] == "territory", (method, path)
    assert len(r.jobs()) == 2


@pytest.mark.parametrize("headers", [NO_COUNTRY] + [{"X-Syok-Country": c} for c in BAD_COUNTRIES])
def test_no_swap_or_film_job_can_be_started_without_an_allowed_country(tmp_path, headers):
    r = Rig(tmp_path)
    swap, film = h3_jobs(r, tmp_path)
    for job in (swap, film):
        for path in ("generate", "fixfaces"):
            assert r.c.post(f"/{path}/{job}", headers=headers).status_code == 451
    video = make_video(tmp_path / "s.mp4", SKIN, n=4, fps=24, w=32, h=32).read_bytes()
    up = r.c.post("/swap", files={"video": ("v.mp4", video), "photo": ("p.png", photo_bytes())},
                  data={"consent": "yes", "territory": "yes"}, headers=headers)
    f = r.c.post("/film", files={"start": ("s.png", picture())}, data={"prompt": "A boat leaves.", "territory": "yes"},
                 headers=headers)
    assert up.status_code == 451 and f.status_code == 451
    assert r.c.post("/setup", headers=headers).status_code == 451
    assert len(r.jobs()) == 2 and sum(r.calls.values()) == 0


def test_post_mesh_cannot_make_any_other_kind_of_job(tmp_path):
    r = Rig(tmp_path)
    job = r.post(task="film", kind="swap", prompt="A boat leaves.", territory="yes").json()["job"]
    assert r.c.get(f"/status/{job}").json()["kind"] == "mesh" and r.calls["film"] == 0 and r.calls["swap"] == 0


def test_a_job_whose_record_cannot_be_read_is_not_taken_for_a_mesh_job(tmp_path):
    r = Rig(tmp_path)
    job = r.post().json()["job"]
    (r.root / job / "meta.json").write_text("{")
    assert h3.is_mesh_job(r.root, job) is False
    assert r.c.delete(f"/job/{job}").status_code == 404 and r.jobs() == [job]


# ---------------------------------------------------------------- the Modal wiring

def test_the_modal_app_wires_the_mesh_job_and_its_download():
    app = (ROOT / "h3_app.py").read_text()
    web = app[app.index("def web("):].split("\n# ----", 1)[0]
    assert "spawn_mesh=mesh_job.spawn" in web and "spawn_mesh_weights=fetch_mesh_models.spawn" in web
    assert "eng.mesh_weights_state(MODELS)" in web
    job = app[app.index("def mesh_job("):app.index("def fetch_models(")]
    assert "eng.mesh_graph_for(JOBS, job)" in job and 'eng.finish(JOBS, job, "swap", produced)' in job
    assert '"--disable-all-custom-nodes", "--disable-metadata"' in job and 'suffix=".glb"' in job
    head = app[:app.index("def mesh_job(")].rsplit("@app.function", 1)[1]
    assert "gpu=GPU_SWAP" in head and "scaledown_window=GPU_IDLE_SECONDS" in head and "max_containers=1" in head
    fetch = app[app.index("def fetch_mesh_models("):app.index("def model_sizes(")]
    assert "gpu" not in fetch and "eng.verify_download(p, s)" in fetch and "flag.unlink(missing_ok=True)" in fetch
    assert "MESH_LICENCE_FILE" in fetch and (ROOT / "licenses" / h3.MESH_LICENCE_FILE).is_file()
    assert '.add_local_dir(HERE / "workflows" / "mesh", "/opt/syok/workflows/mesh")' in app
    assert '"/opt/syok/licenses/DINOv3-LICENSE.md"' in app
    entry = app[app.index("def fetch(sources"):app.index("def sizes(")]
    assert "mesh: bool = True" in entry and "fetch_mesh_models.remote()" in entry
