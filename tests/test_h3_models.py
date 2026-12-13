"""MiniMax H3 model choice: the original ref2va checkpoint (the default) or one of two fl2va+ref2va hybrids
(smhfacct/Minimax-H3-fl2va-ref2va-hybrid-models, b25-49 and b20-49). No GPU, no network, no Modal.

Pinned here:
  - the allow-list (ref2va / hybrid-b25 / hybrid-b20) and that anything else is refused with a 400, before anything is stored;
  - the ONE loader node (UNETLoader titled "H3 Diffusion Model", field unet_name) is rewritten, in the swap and the Fix faces
    graphs, and nothing else in the graph changes;
  - the default is unchanged (ref2va, the same graph as before, the same files needed, the same downloads by /setup);
  - the hybrid download sources carry the pinned repo revision, the exact size and the LFS sha256 (read from the Hub API
    on 14 Dec 2026), and the download is checked against them;
  - the chosen model shows in the job status and on the result downloads (X-Syok-H3-Model);
  - Fix faces uses the swap's model unless told otherwise.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_engine as h3
import texture_service as svc
from texture_service import JobError
from test_swapkit import make_video
from test_texture_service import SKIN, photo_bytes

BASE = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
B25 = "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors"
B20 = "minimax_h3_hybrid_fl2va_ref2va_b20-49-int8.safetensors"
REPO = "smhfacct/Minimax-H3-fl2va-ref2va-hybrid-models"
REV = "a36feb17fbd1f20ff4bdd509ccd07e2b7b585a38"
SHA = {B25: "a629cfea8d89a071b140c6e1935dc9a23e72de6badc18975a2bb9e6d1423d76d",
       B20: "8320246da06e5aae94988dc1ab336b19ebf2491b4393a330fb33bafca39f9d9a"}
SIZE = 20970379632
FILE_OF = {"ref2va": BASE, "hybrid-b25": B25, "hybrid-b20": B20}
BAD_MODELS = ["fl2va", "hybrid-b30", "hybrid-b15", "HYBRID-B25", " hybrid-b25", "hybrid_b25", "../x", "ref2va.safetensors",
              B25, 25, ["ref2va"], {"m": 1}, True]


def swap_settings(**kw):
    base = dict(role="", resolution="480p", motion=512, hat_fix=False, no_lip_sync=True, margin="normal", target="person",
                seed=0, clip_seconds=6, start=0.0, length=0.0)
    base.update(kw)
    return h3.normalize_settings(**base)


def loaders(g):
    return [(nid, n) for nid, n in g.items() if n["class_type"] == "UNETLoader"]


# ---------------------------------------------------------------- the allow-list

def test_the_allow_list_is_exactly_three_choices_with_ref2va_the_default():
    assert list(h3.MODEL_CHOICES) == ["ref2va", "hybrid-b25", "hybrid-b20"]
    assert h3.DEFAULT_MODEL == "ref2va"
    assert {k: v["file"] for k, v in h3.MODEL_CHOICES.items()} == FILE_OF
    # what users see (Lau, 14 Dec 2026): Model A / B / C; the internal values above stay as they are
    assert {k: v["label"] for k, v in h3.MODEL_CHOICES.items()} == {"ref2va": "Model A", "hybrid-b25": "Model B",
                                                                    "hybrid-b20": "Model C"}
    assert [h3.model_label(k) for k in ("ref2va", "hybrid-b25", "hybrid-b20")] == ["Model A", "Model B", "Model C"]


@pytest.mark.parametrize("value", [None, ""])
def test_no_model_means_the_original(value):
    assert h3.normalize_model(value) == "ref2va"


@pytest.mark.parametrize("value", ["ref2va", "hybrid-b25", "hybrid-b20"])
def test_each_allowed_model_is_kept(value):
    assert h3.normalize_model(value) == value


@pytest.mark.parametrize("value", BAD_MODELS)
def test_anything_else_is_refused_with_a_400(value):
    with pytest.raises(JobError, match="Model must be ref2va, hybrid-b25 or hybrid-b20") as e:
        h3.normalize_model(value)
    assert e.value.status == 400


# ---------------------------------------------------------------- the workflow loader node

@pytest.mark.parametrize("model", ["ref2va", "hybrid-b25", "hybrid-b20"])
def test_the_swap_graph_loads_the_chosen_file_in_the_one_diffusion_loader(model):
    g = h3.swap_graph(swap_settings(), "v.mp4", "p.png", model=model)
    (nid, node), = loaders(g)
    assert nid == "15" and node["_meta"]["title"] == "H3 Diffusion Model"
    assert node["inputs"] == {"unet_name": FILE_OF[model], "weight_dtype": "default"}


@pytest.mark.parametrize("model", ["ref2va", "hybrid-b25", "hybrid-b20"])
def test_the_fix_faces_graph_loads_the_chosen_file_in_the_one_diffusion_loader(model):
    g = h3.face_graph("photo", 0, "v.mp4", "p.png", model=model)
    (nid, node), = loaders(g)
    assert nid == "13" and node["_meta"]["title"] == "H3 Diffusion Model"
    assert node["inputs"] == {"unet_name": FILE_OF[model], "weight_dtype": "default"}


@pytest.mark.parametrize("model", ["hybrid-b25", "hybrid-b20"])
def test_only_the_loader_file_name_changes(model):
    for make in (lambda m: h3.swap_graph(swap_settings(), "v.mp4", "p.png", model=m),
                 lambda m: h3.face_graph("mouth", 3, "v.mp4", "p.png", model=m)):
        a, b = make("ref2va"), make(model)
        assert set(a) == set(b)
        diff = [(nid, k) for nid in a for k in set(a[nid]["inputs"]) | set(b[nid]["inputs"])
                if a[nid]["inputs"].get(k) != b[nid]["inputs"].get(k)]
        assert len(diff) == 1 and diff[0][1] == "unet_name"


def test_the_default_graph_is_unchanged():
    s = swap_settings()
    assert h3.swap_graph(s, "v.mp4", "p.png") == h3.swap_graph(s, "v.mp4", "p.png", model="ref2va")
    assert loaders(h3.swap_graph(s, "v.mp4", "p.png"))[0][1]["inputs"]["unet_name"] == BASE
    assert h3.face_graph("photo", 0, "v.mp4", "p.png") == h3.face_graph("photo", 0, "v.mp4", "p.png", model="ref2va")


def test_the_source_export_is_never_modified():
    src = h3.load_workflow("simple")
    h3.set_model(src, "ref2va")
    out = h3.set_model(src, "hybrid-b25")
    assert src["15"]["inputs"]["unet_name"] == BASE and out["15"]["inputs"]["unet_name"] == B25


def test_set_model_needs_exactly_one_diffusion_loader_that_names_the_original_file():
    g = h3.load_workflow("simple")
    two = dict(g, extra={"class_type": "UNETLoader", "inputs": {"unet_name": BASE, "weight_dtype": "default"},
                         "_meta": {"title": "H3 Diffusion Model"}})
    with pytest.raises(ValueError, match="one H3 Diffusion Model loader"):
        h3.set_model(two, "hybrid-b25")
    none = {k: v for k, v in g.items() if k != "15"}
    with pytest.raises(ValueError, match="one H3 Diffusion Model loader"):
        h3.set_model(none, "hybrid-b25")
    renamed = h3.load_workflow("simple")
    renamed["15"]["_meta"]["title"] = "Something else"
    with pytest.raises(ValueError, match="one H3 Diffusion Model loader"):
        h3.set_model(renamed, "hybrid-b25")
    other_file = h3.load_workflow("simple")
    other_file["15"]["inputs"]["unet_name"] = "unknown.safetensors"
    with pytest.raises(ValueError, match="does not load the original"):
        h3.set_model(other_file, "hybrid-b25")
    with pytest.raises(JobError):
        h3.set_model(h3.load_workflow("simple"), "fl2va")


# ---------------------------------------------------------------- model files, sources and downloads

def test_the_hybrid_sources_are_pinned_with_size_and_sha256():
    assert set(h3.ALT_MODEL_SOURCES) == {B25, B20}
    for f in (B25, B20):
        assert h3.ALT_MODEL_SOURCES[f] == {"repo_id": REPO, "path_in_repo": f, "revision": REV, "size": SIZE, "sha256": SHA[f]}
    assert [(m["folder"], m["file"], m["model"], m["for"]) for m in h3.ALT_MODEL_FILES] == [
        ("diffusion_models", B25, "hybrid-b25", ("swap", "faces")), ("diffusion_models", B20, "hybrid-b20", ("swap", "faces"))]


def test_the_original_file_and_its_source_stay():
    assert any(m["file"] == BASE and m["folder"] == "diffusion_models" for m in h3.MODEL_FILES)
    assert h3.MODEL_SOURCES[BASE]["repo_id"] == "Comfy-Org/MiniMax-H3"
    assert B25 not in h3.MODEL_SOURCES and B20 not in h3.MODEL_SOURCES       # /setup (resolve_sources) does not fetch them


def test_alt_downloads_lists_only_the_asked_models_and_refuses_unknown_ones():
    assert h3.alt_downloads(None) == [] and h3.alt_downloads([]) == []
    got = h3.alt_downloads(["hybrid-b25", "hybrid-b20"])
    assert [(m["file"], s["sha256"]) for m, s in got] == [(B25, SHA[B25]), (B20, SHA[B20])]
    assert [m["file"] for m, _ in h3.alt_downloads(["hybrid-b20"])] == [B20]
    assert h3.alt_downloads(["ref2va"]) == []                                 # the original is a base file
    with pytest.raises(JobError):
        h3.alt_downloads(["hybrid-b30"])


def test_an_alt_source_without_a_pinned_revision_size_or_sha256_is_refused():
    old = dict(h3.ALT_MODEL_SOURCES)
    try:
        for key in ("revision", "size", "sha256"):
            h3.ALT_MODEL_SOURCES[B25] = {k: v for k, v in old[B25].items() if k != key}
            with pytest.raises(ValueError, match="pinned revision, size and sha256"):
                h3.alt_downloads(["hybrid-b25"])
    finally:
        h3.ALT_MODEL_SOURCES.clear()
        h3.ALT_MODEL_SOURCES.update(old)


def test_a_downloaded_hybrid_is_checked_against_size_and_sha256(tmp_path):
    f = tmp_path / B25
    f.write_bytes(b"not the model")
    _, src = h3.alt_downloads(["hybrid-b25"])[0]
    with pytest.raises(ValueError, match="size does not match"):
        h3.verify_download(f, src)
    assert not f.exists()
    f.write_bytes(b"abc")
    with pytest.raises(ValueError, match="sha256 does not match"):
        h3.verify_download(f, dict(src, size=3))
    assert not f.exists()


def _fill(d, files):
    for m in files:
        (d / m["folder"]).mkdir(parents=True, exist_ok=True)
        (d / m["folder"] / m["file"]).write_bytes(b"x")


def test_models_missing_follows_the_chosen_model(tmp_path):
    assert h3.models_missing(tmp_path, "swap") == h3.models_missing(tmp_path, "swap", "ref2va")
    _fill(tmp_path, h3.MODEL_FILES)
    assert h3.models_missing(tmp_path, "swap") == [] and h3.models_missing(tmp_path, "faces") == []
    assert h3.models_missing(tmp_path, "swap", "hybrid-b25") == [f"diffusion_models/{B25}"]
    assert h3.models_missing(tmp_path, "faces", "hybrid-b20") == [f"diffusion_models/{B20}"]
    assert h3.models_missing(tmp_path, "check", "hybrid-b20") == []             # the mask check loads no H3 model
    (tmp_path / "diffusion_models" / BASE).unlink()
    _fill(tmp_path, h3.ALT_MODEL_FILES)
    assert h3.models_missing(tmp_path, "swap", "hybrid-b25") == []             # a hybrid job does not need the original
    assert h3.models_missing(tmp_path, "swap") == [f"diffusion_models/{BASE}"]


def test_weights_state_per_model_and_the_default_is_unchanged(tmp_path):
    _fill(tmp_path, h3.MODEL_FILES)
    assert h3.weights_state(tmp_path) == "ready"                                # hybrids missing never block the original
    assert h3.weights_state(tmp_path, model="hybrid-b25") == "missing"
    (tmp_path / h3.FETCH_FLAG).write_text("1000")
    assert h3.weights_state(tmp_path, now=1060, model="hybrid-b25") == "downloading"
    _fill(tmp_path, h3.ALT_MODEL_FILES[:1])
    assert h3.weights_state(tmp_path, model="hybrid-b25") == "ready"
    assert h3.weights_state(tmp_path, now=1060, model="hybrid-b20") == "downloading"


# ---------------------------------------------------------------- the job

@pytest.fixture
def clip_bytes(tmp_path):
    return make_video(tmp_path / "orig.mp4", SKIN, n=12, fps=24, w=64, h=64).read_bytes()


def fake_probe(seconds):
    return lambda p: {"duration": seconds, "has_audio": True}


def new_job(tmp_path, clip_bytes, **kw):
    root = tmp_path / "jobs"
    root.mkdir(exist_ok=True)
    return root, h3.new_h3_job(root, clip_bytes, photo_bytes(), ".png", "yes", fake_probe(8.0), **kw)


def done_swap(tmp_path, root, job):
    h3.start_check(root, job); h3.begin(root, job, "check")
    h3.finish(root, job, "check", make_video(tmp_path / "c.mp4", SKIN, n=4, fps=24, w=32, h=32))
    h3.start_swap(root, job); h3.begin(root, job, "swap")
    h3.finish(root, job, "swap", make_video(tmp_path / "s.mp4", SKIN, n=8, fps=24, w=32, h=32))


def test_a_new_job_defaults_to_the_original_and_shows_it_in_the_status(tmp_path, clip_bytes):
    root, job = new_job(tmp_path, clip_bytes)
    assert svc.read_meta(svc.job_dir(root, job))["model"] == "ref2va"
    st = h3.status(root, job)
    assert st["model"] == "ref2va" and "model" not in st["request"]            # the frozen settings are as before
    assert st["model_label"] == "Model A"


@pytest.mark.parametrize("model", ["hybrid-b25", "hybrid-b20"])
def test_the_chosen_model_is_frozen_in_the_job_and_used_by_the_swap(tmp_path, clip_bytes, model):
    root, job = new_job(tmp_path, clip_bytes, model=model)
    assert h3.status(root, job)["model"] == model
    assert h3.status(root, job)["model_label"] == {"hybrid-b25": "Model B", "hybrid-b20": "Model C"}[model]
    g = h3.graph_for(root, job, "swap")
    assert g["15"]["inputs"]["unet_name"] == FILE_OF[model]
    assert h3.stage_model(root, job, "swap") == model


@pytest.mark.parametrize("model", BAD_MODELS[:6])
def test_a_bad_model_stores_nothing(tmp_path, clip_bytes, model):
    root = tmp_path / "jobs"
    root.mkdir()
    with pytest.raises(JobError) as e:
        h3.new_h3_job(root, clip_bytes, photo_bytes(), ".png", "yes", fake_probe(8.0), model=model)
    assert e.value.status == 400 and list(root.iterdir()) == []


def test_a_job_made_before_the_model_choice_reads_as_the_original(tmp_path, clip_bytes):
    root, job = new_job(tmp_path, clip_bytes)
    d = svc.job_dir(root, job)
    meta = svc.read_meta(d)
    del meta["model"]
    svc.write_meta(d, meta)
    assert h3.status(root, job)["model"] == "ref2va"
    assert h3.graph_for(root, job, "swap")["15"]["inputs"]["unet_name"] == BASE


def test_fix_faces_uses_the_swaps_model_by_default(tmp_path, clip_bytes):
    root, job = new_job(tmp_path, clip_bytes, model="hybrid-b20")
    done_swap(tmp_path, root, job)
    assert h3.faces_model(root, job, None) == "hybrid-b20" and h3.faces_model(root, job, "") == "hybrid-b20"
    h3.start_faces(root, job, "photo")
    assert h3.status(root, job)["faces"]["model"] == "hybrid-b20"
    assert h3.stage_model(root, job, "faces") == "hybrid-b20"
    assert h3.graph_for(root, job, "faces")["13"]["inputs"]["unet_name"] == B20


def test_fix_faces_can_be_told_another_model_and_refuses_junk(tmp_path, clip_bytes):
    root, job = new_job(tmp_path, clip_bytes, model="hybrid-b25")
    done_swap(tmp_path, root, job)
    with pytest.raises(JobError) as e:
        h3.start_faces(root, job, "photo", "fl2va")
    assert e.value.status == 400 and h3.status(root, job)["faces"]["state"] == "idle"
    h3.start_faces(root, job, "mouth", "ref2va")
    assert h3.status(root, job)["faces"]["model"] == "ref2va"
    assert h3.graph_for(root, job, "faces")["13"]["inputs"]["unet_name"] == BASE


def test_the_mask_check_does_not_depend_on_the_model(tmp_path, clip_bytes):
    root, job = new_job(tmp_path, clip_bytes, model="hybrid-b25")
    g = h3.graph_for(root, job, "check")
    assert loaders(g) == []
    assert h3.stage_model(root, job, "check") == "hybrid-b25"
