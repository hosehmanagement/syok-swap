"""Syok Swap H3 engine: Openjutsu's 'Simple' swap, 'Check mask' and 'Fix faces' workflows run headlessly in ComfyUI (pure Python here).

No Modal, no GPU, no network in this file, so every rule is unit-testable. h3_app.py is the Modal side (image, Volumes,
the ComfyUI process).

Workflows (copied from D3voz/openjutsu, MIT, see workflows/openjutsu/LICENSE and THIRD-PARTY.md):
    workflows/openjutsu/simple.api.json   the swap: SAM 3.1 tracks the main person, MiniMax H3 redraws them, clip by clip,
                                          through the Context Loop (checkpoints per clip, so a rerun resumes)
    workflows/openjutsu/mask.api.json     the mask check: same SAM + mask settings over the section, cyan/orange preview MP4
    workflows/openjutsu/face.api.json     Fix faces (optional, opt-in): the photo's face is tracked over the FINISHED swap,
                                          cropped to 512x512, redrawn by H3 in overlapping chunks and pasted back

The patching below is a Python port of openjutsu lib/simple.ts (pruneSimple, pruneMask, setSection, setResolution,
cropSource, dropNoLipSync, setMotionSize, suffixRunName), lib/clips.ts (clip plan estimate) and lib/face.ts (pruneFace,
faceChunkCount), same node ids / titles, same rules. lib/model.ts is NOT ported: with the default model files it changes
nothing in the exports' values (the exports already name them; for face.api.json it would only retitle "DMAD LoRA").

A job is a folder under a root directory (on Modal: the `syok-h3-jobs` Volume), with the job folder
helpers (texture_service.new_job / read_meta / write_meta / set_stage). meta.json carries three H3 stages:

    check   "idle" -> "queued" -> "running" -> "ready" | "error"         small GPU: SAM only, writes check.mp4
    swap    "idle" -> "queued" -> "generating" -> "done" | "error"      big GPU, the paid step: writes h3.mp4
    faces   "idle" -> "queued" -> "generating" -> "done" | "error"      optional paid step after swap "done": writes faces.mp4

Resume: ComfyUI's output folder for a job is <job>/comfy_out on the Volume. The Context Loop saves each finished clip and
a checkpoint there, keyed by the Swap Plan's run name, which depends on the inputs. Starting the swap again on the SAME job
after an error (same files, same settings) therefore continues from the last finished clip (openjutsu README: "Running the
same inputs again resumes from the last finished clip"). The settings are frozen at upload, so a resume cannot change them.

A mesh job (meta["task"] == "mesh": one picture -> a textured .glb with TRELLIS.2) also uses the "swap" stage for its one
paid run and writes mesh.glb. Its files: picture.png, mesh.glb, graph_swap.json.

A scan job (meta["task"] == "scan": a zip of photos, or one picture -> a Gaussian splat) uses the "swap" stage for its one
paid run. Its files: photos/0000.jpg... (deleted when the run succeeds), splat.spz, splat.ply, scan.json.

A new-words job (meta["task"] == "lips": a video of one person and a voice -> the same video with the mouth redrawn, TBDub)
uses "check" for the face check on a CPU and "swap" for its one paid run, and writes h3.mp4. The person's video and voice are
deleted as soon as the run ends, well or badly.

A film job (meta["task"] == "film": start picture, optional end picture, one sentence -> a clip) uses the "swap" stage for its
one paid run and writes h3.mp4; it has no mask check or Fix faces. Its files: start.png, end.png, h3.mp4, graph_swap.json.

Files:  raw.mp4 (source video)  ref.<ext> (new person)  comfy_in/ (ComfyUI input folder)  comfy_out/ (outputs + checkpoints)
        check.mp4 (mask check preview)  h3.mp4 (swap result)  faces.mp4 (Fix faces result)
        graph_check.json / graph_swap.json / graph_faces.json (the exact graph submitted)

Fix faces has no checkpoints (openjutsu: the chunks are independent, not chained through the Context Loop), so starting it
again after an error runs it again from the start.
"""
import copy
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

import lips_core
import swapkit
import texture_service as tsvc
from texture_service import JobError

HERE = Path(__file__).resolve().parent
WORKFLOW_DIR = HERE / "workflows" / "openjutsu"

# ---------------------------------------------------------------- constants from openjutsu lib/simple.ts

PRESETS = ("480p", "576p", "736p", "768p", "1080p")
CUSTOM_SIZE = {"min": 256, "max": 2048, "step": 32}
CLIP_SECONDS = {"min": 2.5, "max": 15.0, "default": 6.0}
MAX_SEED = 0xFFFFFFFF
MARGINS = {"tight": 20, "normal": 40, "loose": 60}        # GrowMaskWithBlur expand, px at SAM's 1008 px canvas
MOTION_SIZES = (512, 768, 1376)
MIN_SECTION_SECONDS = 2.0
FPS = 24                                                 # every export loads the video at force_rate 24
DEFAULT_TARGET = "person"

# Our own limits (not from openjutsu): 30 s per job, to keep one run's cost bounded.
MAX_SECTION_SECONDS = 30.0
DEFAULT_RESOLUTION = "480p"   # openjutsu's page defaults to 736p; 480p is the cheapest preset

# Node ids in workflows/openjutsu/simple.api.json (openjutsu NODES).
NODES = {"picture": "2", "video": "5", "plan": "11", "target": "24", "loopStart": "28", "peopleMask": "39",
         "growMask": "42", "loopEnd": "66", "final": "67", "hat": ["47", "48", "49", "50", "51", "52"]}
# Node ids in workflows/openjutsu/mask.api.json (openjutsu MASK_NODES), plus the preview writer.
MASK_NODES = {"video": "1", "target": "3", "peopleMask": "7", "growMask": "9", "hat": ["10", "11", "12", "13", "19", "20"],
              "preview": "18"}

# The No lip-sync nodes, matched by title like openjutsu's MUTE / NO_LIP_SYNC regexes.
MUTE = re.compile(r"^Mute the (clip|reference) audio H3 hears$")
NO_LIP_SYNC = re.compile(r"^(No lip-sync in the prompt|SAM: faces|SAM 3\.1 track faces|Faces \(shown on the mannequins?\))$")

# Fix faces (openjutsu lib/face.ts). Nodes are found by their title, as openjutsu does.
FACE_STYLES = ("photo", "mouth")          # "Match the photo" (closest likeness) / "Follow the mouth" (keeps the expressions)
DEFAULT_FACE_STYLE = "photo"
FACE_VIDEO, FACE_PICTURE = "Video to fix", "Picture 1"
FACE_CHUNK_SECONDS = {"min": 2.5, "max": 15.0, "default": 6.5}
FACE_OVERLAP = 24                         # frames (1 s at 24 fps); mirrors H3FaceChunks in comfyui-h3-oneclick-swap

# Model files the workflows load, by ComfyUI models/ subfolder (openjutsu README "Models" table: Simple, Check mask, Fix faces).
# repo_id / path_in_repo: where each file is downloaded from on Hugging Face. Verified on 21 Nov 2026 by listing each repo's
# files (names and sizes match the openjutsu README table); the Comfy-Org repos are the official ComfyUI repackages.
# The files themselves were not downloaded or hash-checked here. fetch still takes --sources to override any of them.
# The three Fix faces files (21 Nov 2026) carry a sha256 that fetch checks after the download:
#   face_yolov8m.pt, person_yolov8m-seg.pt: Bingsu/adetailer at a pinned revision, sha256 = the repo's LFS sha256 (HF API).
#   sam_vit_b_01ec64.pth: Meta's official segment-anything download (the URL in facebookresearch/segment-anything's README
#   and in Impact Pack's install.py). Downloaded once here: 375042383 bytes, sha256 below, md5 01ec64d2... (the name's suffix).
# Licences: the YOLO weights are AGPL-3.0 (Ultralytics; openjutsu README), SAM is Apache-2.0. Fix faces also needs InsightFace
# buffalo_l, which InsightFace downloads into models/insightface on first use: NON-COMMERCIAL research use only.
MODEL_FILES = [
    {"folder": "diffusion_models", "file": "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "for": ("swap", "faces")},
    {"folder": "loras", "file": "minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors", "for": ("swap", "faces")},
    {"folder": "text_encoders", "file": "qwen3vl_32b_minimax_h3_int4_convrot.safetensors", "for": ("swap", "faces")},
    {"folder": "text_encoders", "file": "qwen3vl_8b_int8_convrot.safetensors", "for": ("swap", "faces")},
    {"folder": "vae", "file": "minimax_h3_video_vae_int8_convrot.safetensors", "for": ("swap", "faces")},
    {"folder": "vae", "file": "minimax_h3_audio_vae_fp32.safetensors", "for": ("swap", "faces")},
    {"folder": "ultralytics/bbox", "file": "face_yolov8m.pt", "for": ("faces",)},
    {"folder": "ultralytics/segm", "file": "person_yolov8m-seg.pt", "for": ("faces",)},
    {"folder": "sams", "file": "sam_vit_b_01ec64.pth", "for": ("faces",)},
    {"folder": "checkpoints", "file": "sam3.1_multiplex_fp16.safetensors", "for": ("swap", "check")},
]
MODEL_SOURCES = {
    "minimax_h3_ref2va_pruned_int8_convrot.safetensors": {"repo_id": "Comfy-Org/MiniMax-H3", "path_in_repo": "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", "revision": None},  # 21.0 GB
    "minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors": {"repo_id": "Kijai/MiniMax-H3-experimental", "path_in_repo": "loras/minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors", "revision": None},  # 366.6 MB
    "qwen3vl_32b_minimax_h3_int4_convrot.safetensors": {"repo_id": "Merserk/MiniMax-H3-INT4-ConvRot", "path_in_repo": "qwen3vl_32b_minimax_h3_int4_convrot.safetensors", "revision": None},  # 15.0 GB
    "qwen3vl_8b_int8_convrot.safetensors": {"repo_id": "Comfy-Org/Qwen3-VL", "path_in_repo": "text_encoders/qwen3vl_8b_int8_convrot.safetensors", "revision": None},  # 9.4 GB
    "minimax_h3_video_vae_int8_convrot.safetensors": {"repo_id": "Comfy-Org/MiniMax-H3", "path_in_repo": "vae/minimax_h3_video_vae_int8_convrot.safetensors", "revision": None},  # 2.8 GB
    "minimax_h3_audio_vae_fp32.safetensors": {"repo_id": "Comfy-Org/MiniMax-H3", "path_in_repo": "vae/minimax_h3_audio_vae_fp32.safetensors", "revision": None},  # 605 MB
    "sam3.1_multiplex_fp16.safetensors": {"repo_id": "Comfy-Org/sam3.1", "path_in_repo": "checkpoints/sam3.1_multiplex_fp16.safetensors", "revision": None},  # 1.7 GB
    "face_yolov8m.pt": {"repo_id": "Bingsu/adetailer", "path_in_repo": "face_yolov8m.pt",
                        "revision": "53cc19de382014514d9d4038601d261a7faa9b7b", "size": 52026019,
                        "sha256": "717923c19b3f4bbf5250b728f1fa6b2cb72a33aed1d236ea9caf0e21ad943e5f"},
    "person_yolov8m-seg.pt": {"repo_id": "Bingsu/adetailer", "path_in_repo": "person_yolov8m-seg.pt",
                              "revision": "53cc19de382014514d9d4038601d261a7faa9b7b", "size": 54827683,
                              "sha256": "c8ab26f517173b1fe8342d336a09f443eb61cb08dcbfc78d53fff4c2547ae81e"},
    "sam_vit_b_01ec64.pth": {"url": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth", "size": 375042383,
                             "sha256": "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"},
}
OFFICIAL_URL_HOSTS = ("dl.fbaipublicfiles.com",)     # the only non-Hugging-Face host a built-in source may use

# ---------------------------------------------------------------- model choice (the H3 diffusion model a job loads)
# "ref2va" is the original file above (the default: a job without a choice runs exactly as before). The two hybrids are
# smhfacct/Minimax-H3-fl2va-ref2va-hybrid-models (licence "other": it inherits the MiniMax H3 Community License, so the same
# Excluded Territories apply and the same territory gate covers them). Checked on 14 Dec 2026 (see docs/H3.md, "Model choice"):
#   - built from the pruned int8-convrot fl2va and ref2va bases: fl2va weights everywhere except the per-block adaln_proj of
#     the later blocks (b25: blocks 25-49, b20: blocks 20-49), which come from ref2va;
#   - safetensors headers read with HTTP Range requests (no download): the same 932 tensors, names, dtypes, shapes and data
#     offsets as minimax_h3_ref2va_pruned_int8_convrot.safetensors, the same comfy_quant layer configs
#     ({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}); the only header difference is an empty
#     "__metadata__" ({}), which ComfyUI v0.41.2 reads the same as none. So UNETLoader loads them the same way.
#   - size and sha256 below = the Hub API's LFS size / sha256 at the pinned revision; fetch checks both after the download.
# The quality claims (b25: sharper picture and sound; b20: stronger reference likeness) are the author's own, subjective; the
# 14 Dec 2026 A/B test (docs/ab-2026-12-14) did not confirm them. Users see only "Model A" / "Model B" / "Model C" (the
# label below, Lau's naming of 14 Dec 2026); the values (ref2va, hybrid-b25, hybrid-b20) stay the API and allow-list names.
DEFAULT_MODEL = "ref2va"
DIFFUSION_LOADER_TITLE = "H3 Diffusion Model"           # the one UNETLoader in simple.api.json (node 15) and face.api.json (13)
BASE_DIFFUSION_FILE = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
HYBRID_REPO = "smhfacct/Minimax-H3-fl2va-ref2va-hybrid-models"
HYBRID_REVISION = "a36feb17fbd1f20ff4bdd509ccd07e2b7b585a38"
MODEL_CHOICES = {
    "ref2va": {"file": BASE_DIFFUSION_FILE, "label": "Model A"},
    "hybrid-b25": {"file": "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
                   "label": "Model B"},
    "hybrid-b20": {"file": "minimax_h3_hybrid_fl2va_ref2va_b20-49-int8.safetensors",
                   "label": "Model C"},
}
ALT_MODEL_FILES = [{"folder": "diffusion_models", "file": v["file"], "for": ("swap", "faces"), "model": k}
                   for k, v in MODEL_CHOICES.items() if k != DEFAULT_MODEL]
ALT_MODEL_SOURCES = {
    "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors": {
        "repo_id": HYBRID_REPO, "path_in_repo": "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
        "revision": HYBRID_REVISION, "size": 20970379632,
        "sha256": "a629cfea8d89a071b140c6e1935dc9a23e72de6badc18975a2bb9e6d1423d76d"},
    "minimax_h3_hybrid_fl2va_ref2va_b20-49-int8.safetensors": {
        "repo_id": HYBRID_REPO, "path_in_repo": "minimax_h3_hybrid_fl2va_ref2va_b20-49-int8.safetensors",
        "revision": HYBRID_REVISION, "size": 20970379632,
        "sha256": "8320246da06e5aae94988dc1ab336b19ebf2491b4393a330fb33bafca39f9d9a"},
}
MODEL_ERROR = "Model must be ref2va, hybrid-b25 or hybrid-b20."


def normalize_model(value):
    """None or "" = the original (ref2va). Only the exact allow-listed names are accepted; anything else is a 400."""
    if value is None or value == "":
        return DEFAULT_MODEL
    if not isinstance(value, str) or value not in MODEL_CHOICES:
        raise JobError(MODEL_ERROR)
    return value


def model_label(model):
    return MODEL_CHOICES[normalize_model(model)]["label"]


def model_files(model=DEFAULT_MODEL):
    """The files a job with this model needs: MODEL_FILES with the original diffusion file swapped for the chosen one."""
    model = normalize_model(model)
    if model == DEFAULT_MODEL:
        return list(MODEL_FILES)
    alt = [m for m in ALT_MODEL_FILES if m["model"] == model]
    return [m for m in MODEL_FILES if m["file"] != BASE_DIFFUSION_FILE] + alt


def alt_downloads(models):
    """[(file entry, source)] for the hybrid models asked for (None or [] = none; "ref2va" is a base file, not listed here).
    Every source must carry a pinned revision, its exact size and its sha256, or nothing is downloaded."""
    wanted = [normalize_model(m) for m in (models or [])]
    out = []
    for m in ALT_MODEL_FILES:
        if m["model"] not in wanted:
            continue
        s = ALT_MODEL_SOURCES.get(m["file"]) or {}
        if not (s.get("revision") and s.get("size") and s.get("sha256") and s.get("repo_id")):
            raise ValueError(f"{m['file']}: a hybrid source needs a pinned revision, size and sha256.")
        out.append((m, s))
    return out


# ---------------------------------------------------------------- graph helpers (port of lib/simple.ts)

def load_workflow(name):
    """The bundled API export: "simple", "mask" or "face"."""
    if name not in ("simple", "mask", "face"):
        raise ValueError("Workflow must be simple, mask or face.")
    return json.loads((WORKFLOW_DIR / f"{name}.api.json").read_text())


def is_link(value):
    """[node_id, output_index], as in the API export (isLink)."""
    return (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
            and isinstance(value[1], int) and not isinstance(value[1], bool))


def check_links(graph):
    """Every link must point at a node that still exists (the check maskSettings ends with)."""
    for nid, node in graph.items():
        for name, value in node["inputs"].items():
            if is_link(value) and value[0] not in graph:
                raise ValueError(f"Node {nid}.{name} still links to removed node {value[0]}.")


def canvas_size(width, height, preset):
    """Canvas the Swap Plan makes for a source of this size (canvasSize). Math.round == floor(x + 0.5) for these values."""
    scale = int(preset[:-1]) / min(width, height)
    return [max(32, math.floor(side * scale / 32 + 0.5) * 32) for side in (width, height)]


def crop_source(graph, video, size):
    """Scale and centre-crop the source frames before anything reads them (cropSource)."""
    for node in graph.values():
        for name, value in list(node["inputs"].items()):
            if is_link(value) and value[0] == video and value[1] == 0:
                node["inputs"][name] = ["custom_size", 0]
    graph["custom_size"] = {"class_type": "ImageScale",
                            "inputs": {"image": [video, 0], "upscale_method": "bilinear", "width": size["width"],
                                       "height": size["height"], "crop": "center"},
                            "_meta": {"title": "Custom size (centre crop)"}}


def set_resolution(graph, plan, video, resolution):
    """A preset name is the short edge (keeps the source shape); a {"width", "height"} dict is the exact canvas (setResolution).
    The custom size needs the Swap Plan's `short_edge` input (a recent comfyui-h3-oneclick-swap)."""
    if isinstance(resolution, str):
        graph[plan]["inputs"]["resolution"] = resolution
        return
    crop_source(graph, video, resolution)
    graph[plan]["inputs"]["short_edge"] = min(resolution["width"], resolution["height"])


def set_section(graph, video, start, length):
    """Part of the source in seconds; length 0 runs to the end. VHS cuts the soundtrack to the same part (setSection)."""
    graph[video]["inputs"]["skip_first_frames"] = round_half_up(start * FPS)
    graph[video]["inputs"]["frame_load_cap"] = round_half_up(length * FPS)


def round_half_up(x):
    """JavaScript's Math.round for the non-negative values used here (Python's round() is banker's rounding)."""
    return int(math.floor(x + 0.5))


def suffix_run_name(graph, nid, suffix, title):
    """Settings the Swap Plan's run name does not know get their own run, so a rerun never resumes from clips made without
    them (suffixRunName)."""
    plans = [n for n in graph.values() if n["class_type"] == "MiniMaxH3ChainPlanModern"]
    if len(plans) != 1:
        raise ValueError(f"Expected one Production Plan node in the workflow, found {len(plans)}.")
    graph[nid] = {"class_type": "StringConcatenate",
                  "inputs": {"string_a": plans[0]["inputs"]["run_name"], "string_b": suffix, "delimiter": ""},
                  "_meta": {"title": title}}
    plans[0]["inputs"]["run_name"] = [nid, 0]


def set_motion_size(graph, size):
    """Long edge of the grey-mannequin motion reference (setMotionSize); non-default sizes get their own run name."""
    nodes = [n for n in graph.values() if n["class_type"] == "ImageScaleToMaxDimension"
             and re.search("motion reference", (n.get("_meta") or {}).get("title", ""), re.I)]
    if not nodes:
        raise ValueError("Expected a motion reference resize in the workflow.")
    for n in nodes:
        n["inputs"]["largest_size"] = size
    if size == MOTION_SIZES[0]:
        return
    suffix_run_name(graph, "motion_run_name", f"_motion{size}", "Run name for this motion reference size")


def drop_no_lip_sync(graph):
    """No lip-sync off: the nodes go, H3 hears the soundtrack again and the mannequins get no faces (dropNoLipSync)."""
    through = {}
    for nid, node in graph.items():
        title = (node.get("_meta") or {}).get("title", "")
        if MUTE.match(title):
            through[nid] = node["inputs"].get("audio")
        elif NO_LIP_SYNC.match(title):
            through[nid] = None
    for nid in through:
        del graph[nid]
    for nid, node in graph.items():
        for name, value in list(node["inputs"].items()):
            if not is_link(value) or value[0] not in through:
                continue
            if through[value[0]]:
                node["inputs"][name] = through[value[0]]
            elif name in ("no_lip_sync", "faces", "face_size"):
                del node["inputs"][name]
            else:
                raise ValueError(f"Node {nid}.{name} still links to removed node {value[0]}.")


def _mask_settings(source, hat_fix, margin, target, nodes):
    graph = copy.deepcopy(source)
    graph[nodes["target"]]["inputs"]["text"] = target
    graph[nodes["growMask"]]["inputs"]["expand"] = MARGINS[margin]
    if not hat_fix:
        for nid in nodes["hat"]:
            del graph[nid]
        graph[nodes["growMask"]]["inputs"]["mask"] = [nodes["peopleMask"], 0]
    check_links(graph)
    return graph


def prune_simple(source, s):
    """The swap graph for settings `s` (see normalize_settings). The source graph is not modified (pruneSimple)."""
    graph = _mask_settings(source, s["hat_fix"], s["margin"], s["target"], NODES)
    if not s["no_lip_sync"]:
        drop_no_lip_sync(graph)
    set_motion_size(graph, s["motion"])
    set_resolution(graph, NODES["plan"], NODES["video"], s["resolution"])
    plan = graph[NODES["plan"]]["inputs"]
    plan["seed"] = s["seed"]
    plan["clip_seconds"] = s["clip_seconds"]
    plan["roles"] = re.sub(r"\s+", " ", s["role"]).strip()
    check_links(graph)
    return graph


def prune_mask(source, hat_fix, margin, target):
    """The mask-check graph (pruneMask)."""
    return _mask_settings(source, hat_fix, margin, target, MASK_NODES)


def bind_inputs(graph, video_node, video_name, picture_node=None, picture_name=None):
    """Put the uploaded files' names (inside ComfyUI's input folder) on the loaders, as lib/comfy.ts setInput does."""
    if graph[video_node]["class_type"] != "VHS_LoadVideo":
        raise ValueError("The video node is not a VHS_LoadVideo.")
    graph[video_node]["inputs"]["video"] = video_name
    if picture_node is not None:
        if graph[picture_node]["class_type"] != "LoadImage":
            raise ValueError("The picture node is not a LoadImage.")
        graph[picture_node]["inputs"]["image"] = picture_name
    return graph


def set_model(source, model):
    """The graph with the chosen H3 diffusion model: only the unet_name of the ONE UNETLoader titled "H3 Diffusion Model"
    changes. That loader must still name the original file (the bundled export); anything else is refused, never guessed.
    The source graph is not modified."""
    file = MODEL_CHOICES[normalize_model(model)]["file"]
    graph = copy.deepcopy(source)
    ids = [nid for nid, n in graph.items() if n.get("class_type") == "UNETLoader"
           and (n.get("_meta") or {}).get("title") == DIFFUSION_LOADER_TITLE]
    others = [nid for nid, n in graph.items() if n.get("class_type") == "UNETLoader"]
    if len(ids) != 1 or len(others) != 1:
        raise ValueError(f"Expected one {DIFFUSION_LOADER_TITLE} loader (UNETLoader) in the workflow, found {len(others)}.")
    inputs = graph[ids[0]]["inputs"]
    if inputs.get("unet_name") != BASE_DIFFUSION_FILE:
        raise ValueError(f"The {DIFFUSION_LOADER_TITLE} loader does not load the original file; refusing to change it.")
    inputs["unet_name"] = file
    return graph


def swap_graph(s, video_name, picture_name, source=None, model=DEFAULT_MODEL):
    """Everything the swap submits: pruned, section set, files bound, the chosen H3 model on the loader."""
    g = set_model(prune_simple(source or load_workflow("simple"), s), model)
    set_section(g, NODES["video"], s["start"], s["length"])
    return bind_inputs(g, NODES["video"], video_name, NODES["picture"], picture_name)


def check_graph(s, video_name, source=None):
    """Everything the mask check submits. The check uses the same section as the swap (openjutsu: "Check mask uses it too")."""
    g = prune_mask(source or load_workflow("mask"), s["hat_fix"], s["margin"], s["target"])
    set_section(g, MASK_NODES["video"], s["start"], s["length"])
    return bind_inputs(g, MASK_NODES["video"], video_name)


# ---------------------------------------------------------------- Fix faces (port of lib/face.ts)

def node_by_title(graph, title):
    """The one node with this title (openjutsu nodeByTitle)."""
    ids = [nid for nid, n in graph.items() if (n.get("_meta") or {}).get("title") == title]
    if len(ids) != 1:
        raise ValueError(f'Expected one "{title}" node in the workflow, found {len(ids)}.')
    return ids[0]


def face_chunk_count(duration, chunk_seconds):
    """How many H3 face chunks a video takes, before chunks with only close-ups are dropped (faceChunkCount)."""
    total = math.floor(duration * FPS)
    length = (math.floor(chunk_seconds * FPS) - 5) // 17 * 17 + 5
    return 1 if total <= length else math.ceil((total - FACE_OVERLAP) / (length - FACE_OVERLAP))


def prune_face(source, style, seed, chunk_seconds=FACE_CHUNK_SECONDS["default"]):
    """The Fix faces graph (pruneFace). Match the photo ("photo"): no blurred face to follow, so H3 draws the expressions and
    mouth anew from the picture. Follow the mouth ("mouth"): the export as is. The source graph is not modified."""
    if style not in FACE_STYLES:
        raise ValueError("Face style must be photo or mouth.")
    graph = copy.deepcopy(source)
    chunks = graph[node_by_title(graph, "Face Fix Chunks")]["inputs"]
    if style == "photo":
        del graph[node_by_title(graph, "Blurred face (follow the mouth)")]
        del chunks["follow_mouth"]
        del graph[node_by_title(graph, "Reference Conditioning")]["inputs"]["ref_videos.ref_video_0"]
    chunks["chunk_seconds"] = chunk_seconds
    graph[node_by_title(graph, "Seed")]["inputs"]["noise_seed"] = seed
    check_links(graph)
    return graph


def posix_model_names(graph):
    """The export was written on Windows ("bbox\\face_yolov8m.pt"). On Linux ComfyUI lists the files of the `ultralytics`
    model folder as "bbox/face_yolov8m.pt" and refuses a value that is not in the list exactly, so the detector names get
    forward slashes (openjutsu's own setup check compares them the same way, lib/setup.ts inspectSetup)."""
    for node in graph.values():
        if node["class_type"] != "H3FaceTrackCrop":
            continue
        for name in ("detector", "fallback_detector"):
            value = node["inputs"].get(name)
            if isinstance(value, str) and value != "none":
                node["inputs"][name] = value.replace("\\", "/")
    return graph


def face_graph(style, seed, video_name, picture_name, chunk_seconds=FACE_CHUNK_SECONDS["default"], source=None,
               model=DEFAULT_MODEL):
    """Everything Fix faces submits: pruned, detector names for Linux, files bound, the chosen H3 model on the loader. The
    whole finished video is fixed (the swap result already is the chosen part), so the loader keeps the export's skip 0 / cap 0."""
    g = set_model(posix_model_names(prune_face(source or load_workflow("face"), style, seed, chunk_seconds)), model)
    return bind_inputs(g, node_by_title(g, FACE_VIDEO), video_name, node_by_title(g, FACE_PICTURE), picture_name)


# ---------------------------------------------------------------- clip plan estimate (port of lib/clips.ts)

OVERLAP = 39


def _grid_floor(frames):
    return (frames - 5) // 17 * 17 + 5


def _clip_plan(duration, clip_seconds):
    try:
        total = math.floor(duration * FPS)
        longest = _grid_floor(math.floor(clip_seconds * FPS))
    except (OverflowError, ValueError):
        return []
    if total < 5 or longest <= OVERLAP:
        return []
    clips, end, context = [], 0, 0
    while True:
        start = end - context
        length = _grid_floor(min(longest, total - start))
        if clips and length - context < 17:
            return clips
        clips.append((length, context))
        end = start + length
        context = min(OVERLAP, _grid_floor(length - context))


def clip_count(duration, clip_seconds):
    """About how many H3 clips a run takes (exact for a video without hard cuts)."""
    return len(_clip_plan(duration, clip_seconds))


def clip_starts(duration, clip_seconds):
    starts, end = [], 0
    for length, context in _clip_plan(duration, clip_seconds):
        starts.append(end - context)
        end = starts[-1] + length
    return starts or [0]


# ---------------------------------------------------------------- settings

def _number(v, name, lo=None, hi=None):
    try:
        n = float(v)
    except (TypeError, ValueError):
        raise JobError(f"{name} must be a number.")
    if n != n or n in (float("inf"), float("-inf")) or (lo is not None and n < lo) or (hi is not None and n > hi):
        raise JobError(f"{name} must be between {lo} and {hi}." if hi is not None else f"{name} must be {lo} or more.")
    return n


def parse_resolution(value):
    """"480p" (a preset) or "WIDTHxHEIGHT" / {"width", "height"} (custom, 256 to 2048 px a side, rounded to 32)."""
    if value is None or value == "":
        return DEFAULT_RESOLUTION
    if isinstance(value, str) and value in PRESETS:
        return value
    if isinstance(value, str):
        m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", value)
        if not m:
            raise JobError("Resolution must be " + ", ".join(PRESETS) + " or WIDTHxHEIGHT.")
        value = {"width": int(m.group(1)), "height": int(m.group(2))}
    if not isinstance(value, dict):
        raise JobError("Resolution must be a preset or a width and height.")
    out = {}
    for side in ("width", "height"):
        n = _number(value.get(side), side.capitalize(), CUSTOM_SIZE["min"], CUSTOM_SIZE["max"])
        out[side] = int(round_half_up(n / CUSTOM_SIZE["step"]) * CUSTOM_SIZE["step"])
    return out


def normalize_settings(margin="normal", start=0.0, length=0.0, seed=0, resolution=DEFAULT_RESOLUTION, role="",
                       target=DEFAULT_TARGET, hat_fix=False, no_lip_sync=False, motion=512,
                       clip_seconds=CLIP_SECONDS["default"]):
    """Check and normalise every setting BEFORE anything is stored. Start/length are checked against the video later."""
    margin = (margin or "normal").strip().lower()
    if margin not in MARGINS:
        raise JobError("Margin must be tight, normal or loose.")
    seed_f = _number(seed if seed not in (None, "") else 0, "Seed", 0, MAX_SEED)
    if seed_f != int(seed_f):
        raise JobError("Seed must be a whole number.")
    motion_f = _number(motion, "Motion reference size")
    if motion_f not in MOTION_SIZES:
        raise JobError("Motion reference size must be 512, 768 or 1376.")
    target = re.sub(r"\s+", " ", target or "").strip() or DEFAULT_TARGET
    if len(target) > 80:
        raise JobError("What to replace must be a short description.")
    role = role or ""
    if len(role) > 200:
        raise JobError("Who they replace must be short.")
    return {"margin": margin, "start": _number(start or 0, "Start", 0, 86400), "length": _number(length or 0, "Length", 0, 86400),
            "seed": int(seed_f), "resolution": parse_resolution(resolution), "role": role, "target": target,
            "hat_fix": bool(hat_fix), "no_lip_sync": bool(no_lip_sync), "motion": int(motion_f),
            "clip_seconds": _number(clip_seconds, "Clip length", CLIP_SECONDS["min"], CLIP_SECONDS["max"])}


def plan_section(duration, start, length):
    """Clamp a (start, length) request to the video. length 0 = to the end. Returns (start, length) in seconds."""
    if not duration or duration <= 0:
        raise JobError("That video has no duration.")
    start = float(start)
    if start > duration - MIN_SECTION_SECONDS:
        raise JobError(f"The part must start at least {MIN_SECTION_SECONDS:g} seconds before the end of the video.")
    end = duration if not length else min(duration, start + float(length))
    length = end - start
    if length < MIN_SECTION_SECONDS:
        raise JobError(f"The part must be at least {MIN_SECTION_SECONDS:g} seconds long.")
    if length > MAX_SECTION_SECONDS:
        raise JobError(f"The part is {length:.1f} s; the limit is {MAX_SECTION_SECONDS:.0f} s per job.")
    return round(start, 3), round(length, 3)


# ---------------------------------------------------------------- film job (start picture, optional end picture, one sentence)
# MiniMax H3's first-and-last-frame model (fl2va) through ComfyUI's own nodes (MiniMaxH3ImageToVideo and core samplers), no
# custom node pack. The graph and where each part comes from: workflows/film/. Text encoder and both VAEs are the files the
# swap already uses. The two film files come from a pinned revision of Comfy-Org/MiniMax-H3 (licence "other": the MiniMax H3
# Community License, so the same Excluded Territories and the same territory gate), with size and sha256 (= the Hub API's LFS
# values at that revision, read 26 Dec 2026) checked after the download.
# The turbo LoRA is the official template's own "turbo_mode" (8 steps instead of 20), chosen so a paid run is shorter.

FILM_WORKFLOW = Path(__file__).resolve().parent / "workflows" / "film" / "film.api.json"
FILM_FETCH_FLAG = ".h3-film-fetch-started"     # in the models Volume root while h3_app.fetch_film_models runs
FILM_DIFFUSION_FILE = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
FILM_LORA_FILE = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
FILM_REPO = "Comfy-Org/MiniMax-H3"
FILM_REVISION = "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e"
FILM_MODEL_FILES = [{"folder": "diffusion_models", "file": FILM_DIFFUSION_FILE, "for": ("film",)},
                    {"folder": "loras", "file": FILM_LORA_FILE, "for": ("film",)}]
FILM_MODEL_SOURCES = {
    FILM_DIFFUSION_FILE: {"repo_id": FILM_REPO, "path_in_repo": "diffusion_models/" + FILM_DIFFUSION_FILE,
                          "revision": FILM_REVISION, "size": 20970379616,
                          "sha256": "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"},
    FILM_LORA_FILE: {"repo_id": FILM_REPO, "path_in_repo": "loras/" + FILM_LORA_FILE,
                     "revision": FILM_REVISION, "size": 1956193000,
                     "sha256": "2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e"},
}
# A film job made from a GUIDE CLIP (POST /film with `guide` and 1 to 9 `picture`): H3's reference model follows the clip's
# movement and takes the people's looks from the pictures. It loads the swap's original model file, not the two files above.
GUIDE_WORKFLOW = Path(__file__).resolve().parent / "workflows" / "film" / "guide.api.json"
GUIDE_DIFFUSION_FILE = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"     # = BASE_DIFFUSION_FILE, already used by the swap
GUIDE_MODEL_FILES = [{"folder": "diffusion_models", "file": GUIDE_DIFFUSION_FILE, "for": ("film",)}]
GUIDE_MODEL_SOURCES = {
    GUIDE_DIFFUSION_FILE: {"repo_id": FILM_REPO, "path_in_repo": "diffusion_models/" + GUIDE_DIFFUSION_FILE,
                           "revision": FILM_REVISION, "size": 20970379616,
                           "sha256": "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779"},
}
GUIDE_MODEL = "ref2va"
GUIDE_STEPS = 20                              # the official template's setting without its turbo LoRA
GUIDE_MAX_PICTURES = 9                        # the node's own limit
GUIDE_STOP_MINUTES = 30                       # a guide run that is not done by then is stopped, so one press has a bounded cost
GUIDE_NODES = {"guide": "1", "frames": "2", "unet": "3", "clip": "5", "videoVae": "6", "audioVae": "7", "video": "8",
               "noise": "9", "scheduler": "11", "createVideo": "16", "save": "17"}
FILM_SHARED_FILES = ("qwen3vl_32b_minimax_h3_int4_convrot.safetensors", "minimax_h3_video_vae_int8_convrot.safetensors",
                     "minimax_h3_audio_vae_fp32.safetensors")
FILM_MODEL = "fl2va"                          # what GET /status reports as a film job's model
FILM_MODEL_LABEL = "MiniMax H3"
FILM_SECONDS = {"min": 2.5, "max": 15.0, "default": 5.0}
FILM_PROMPT = {"min": 3, "max": 2000}
FILM_STEPS = 8
# POST /film `recipe`: "" / "usual" = the graph above. "compare" = the speed test (film_compare): one run, one mp4 with the same
# shot three times (usual, half the steps, sparse attention), sharing loaders, pictures, words and seed.
FILM_RECIPES = ("usual", "compare")
FILM_COMPARE_SECONDS = 5.0                     # the speed test's longest length
FILM_COMPARE_RESOLUTION = "480p"               # and its only picture size
FILM_HALF_STEPS = 4                            # the LoRA maker's table allows 8 or 4 steps for this file
FILM_SIGMA_SHIFT = {"shift_video": 12.0, "shift_audio": 3.0}
# The core BlockSparseAttention node's inputs (comfy_extras/nodes_sparse_attention.py). Every one is written out: a value left
# out of an API graph takes execute()'s default, which is not the schema's (extra_tokens: 0 there, 256 in the schema).
# "selection.tau" is how the API spells the input of the chosen DynamicCombo option.
FILM_SPARSE = {"selection": "sol-attn", "selection.tau": 1.3, "start_percent": 0.2, "end_percent": 1.0, "dense_blocks": "",
               "min_tokens": 0, "extra_tokens": 256, "sink_conditioning": "exact_kv", "verbose": True}
FILM_MAX_LONG_EDGE = 2048
FILM_MAX_ASPECT = 4.0
FILM_MAX_PIXELS = 50_000_000
GUIDE_MAX_PIXELS = 3840 * 2160
GUIDE_CONVERT_SECONDS = 20                    # each ffmpeg step: the router gives a request up after 45 s
GUIDE_RESOLUTIONS = ("480p", "576p")          # larger ones only after one run has been timed (memory, cost)
GUIDE_BAD = "The guide clip could not be read. Send an .mp4, .mov or .webm video."
# Node ids in workflows/film/film.api.json.
FILM_NODES = {"start": "1", "end": "2", "unet": "3", "lora": "4", "clip": "5", "videoVae": "6", "audioVae": "7",
              "video": "8", "noise": "9", "scheduler": "11", "sample": "13", "decode": "14", "decodeAudio": "15",
              "createVideo": "16", "save": "17"}
FILM_CAP_MINUTES = 60                         # h3_app.FILM_MINUTES default: the hard cap on the paid run
FILM_STUCK_MESSAGE = ("The film clip stopped without finishing (Modal's time limit, a restart, or no credit left). Press "
                      "again to make a new one.")


def film_own_files(guide=False):
    """The model files only this kind of film job loads (the text encoder and the two VAEs are shared)."""
    return GUIDE_MODEL_FILES if guide else FILM_MODEL_FILES


def film_downloads(guide=False):
    """[(file entry, source)] of film_own_files. A source without a pinned revision, size and sha256 is refused."""
    out = []
    for m in film_own_files(guide):
        s = (GUIDE_MODEL_SOURCES if guide else FILM_MODEL_SOURCES).get(m["file"]) or {}
        if not (s.get("revision") and s.get("size") and s.get("sha256") and s.get("repo_id")):
            raise ValueError(f"{m['file']}: a film source needs a pinned revision, size and sha256.")
        out.append((m, s))
    return out


def film_fetch_list(guide=False):
    """[(file entry, source)] of everything a film run needs: the shared files (MODEL_SOURCES) and its own files."""
    shared = [(m, MODEL_SOURCES[m["file"]]) for m in MODEL_FILES if m["file"] in FILM_SHARED_FILES]
    return shared + film_downloads(guide)


def film_missing(models_dir, guide=False):
    """Files a film run needs (shared text encoder and VAEs + its own files) that are not on the Volume."""
    need = [m for m in MODEL_FILES if m["file"] in FILM_SHARED_FILES] + film_own_files(guide)
    return [f"{m['folder']}/{m['file']}" for m in need if not (Path(models_dir) / m["folder"] / m["file"]).is_file()]


def film_weights_state(models_dir, now=None, stale=None, guide=False):
    """"ready" | "downloading" | "missing". downloading = the film fetch (either kind, one at a time) holds its start flag,
    or everything missing is brought by the swap's fetch, which is running."""
    missing = film_missing(models_dir, guide)
    if not missing:
        return "ready"
    stale = FETCH_STALE_SECONDS if stale is None else stale
    if fetch_running(models_dir, now, stale, FILM_FETCH_FLAG):
        return "downloading"
    swap_brings = {f"{m['folder']}/{m['file']}" for m in MODEL_FILES}
    if set(missing) <= swap_brings and fetch_running(models_dir, now, stale):
        return "downloading"
    return "missing"


def film_frames(seconds):
    """Frames at 24 fps on the model's 17k+5 grid, rounded up (the official template's formula), so the clip can run a
    little longer than asked; never trimmed, because the end picture sits on the last frame."""
    n = max(5, round_half_up(float(seconds) * FPS))
    while n % 17 != 5:
        n += 1
    return n


def film_size(width, height, resolution):
    """[width, height] of the clip: the preset is the short edge, the shape is the START picture's (the node stretches the
    first frame to the canvas, so the shape must match), both on a 32 px grid, the long edge at most 2048."""
    if not width or not height or max(width, height) / min(width, height) > FILM_MAX_ASPECT:
        raise JobError("That start picture is too wide or too tall (at most 4 to 1).")
    w, h = canvas_size(width, height, resolution)
    if max(w, h) > FILM_MAX_LONG_EDGE:
        scale = FILM_MAX_LONG_EDGE / max(w, h)
        w, h = (max(32, round_half_up(v * scale / 32) * 32) for v in (w, h))
    return [w, h]


def normalize_film(prompt, resolution=None, length=None, seed=None, recipe=None):
    """Check the text fields of POST /film. No seed = a random one, so pressing again gives a new take. Only the speed test
    adds a "recipe" key: the usual clip's settings are the same with the field empty, "usual" or absent."""
    recipe = recipe or "usual"
    if recipe not in FILM_RECIPES:
        raise JobError('How to film it must be "usual" or "compare".')
    prompt = (prompt or "").strip()
    if not FILM_PROMPT["min"] <= len(prompt) <= FILM_PROMPT["max"]:
        raise JobError(f"Describe the clip in {FILM_PROMPT['min']} to {FILM_PROMPT['max']} characters.")
    resolution = resolution or DEFAULT_RESOLUTION
    if resolution not in PRESETS:
        raise JobError("Resolution must be one of " + ", ".join(PRESETS) + ".")
    if length is None or length == "":
        length = FILM_SECONDS["default"]
    length = _number(length, "Length", FILM_SECONDS["min"], FILM_SECONDS["max"])
    compare = recipe == "compare"
    if compare and (resolution != FILM_COMPARE_RESOLUTION or length > FILM_COMPARE_SECONDS):
        raise JobError(f"The speed test is filmed at {FILM_COMPARE_RESOLUTION} and at most {FILM_COMPARE_SECONDS:g} seconds.")
    s = {"prompt": prompt, "resolution": resolution, "length": length, "seed": _seed(seed)}
    if compare:
        s["recipe"] = recipe
    return s


GUIDE_TAG = re.compile(r"<\s*(picture|video|audio)\s*(\d+)\s*>", re.I)


def normalize_guide_prompt(prompt, pictures):
    """The sentence of a guide clip job, its tags written the way the model reads them. The words must say what the guide clip
    is for (<Video 1>) and may only name pictures that were sent (<Picture 1> is the first one)."""
    used = set()

    def tidy(m):
        used.add((m[1].capitalize(), int(m[2])))
        return f"<{m[1].capitalize()} {int(m[2])}>"

    prompt = GUIDE_TAG.sub(tidy, prompt)
    if len(prompt) > FILM_PROMPT["max"]:
        raise JobError(f"Describe the clip in {FILM_PROMPT['min']} to {FILM_PROMPT['max']} characters.")
    if ("Video", 1) not in used:
        raise JobError("Say in the words what to take from the guide clip, and call it <Video 1>.")
    for kind, n in sorted(used):
        if kind == "Picture" and not 1 <= n <= pictures:
            raise JobError(f"The words name <Picture {n}>, but {pictures} picture(s) were sent.")
        if kind == "Audio" or (kind == "Video" and n != 1):
            raise JobError(f"The words name <{kind} {n}>, but there is only <Video 1>.")
    return prompt


def guide_frames(frames):
    """Frames of the finished clip: the guide's own count, rounded DOWN to the model's 17k+5 grid, so both have the same
    length (the node cuts a guide the same way)."""
    return _grid_floor(int(frames))


def read_guide(data, resolution, tmp_dir, probe=None):
    """Check the uploaded guide clip and re-save it for the model: 24 frames a second, the output's size, no sound, exactly the
    output's frame count. Returns (mp4 path in tmp_dir, width, height, frames). CPU only, before anything is stored or started."""
    if not data:
        raise JobError("Add the guide clip.")
    if len(data) > tsvc.MAX_VIDEO_BYTES:
        raise JobError(f"The guide clip is larger than {tsvc.MAX_VIDEO_BYTES // 2**20} MB.")
    if data[4:8] != b"ftyp" and data[:4] != b"\x1a\x45\xdf\xa3":        # mp4 / mov, or webm: never a playlist ffmpeg would follow
        raise JobError(GUIDE_BAD)
    raw, out = Path(tmp_dir) / "guide_in", Path(tmp_dir) / "guide.mp4"
    raw.write_bytes(data)
    safe = ["ffmpeg", "-y", "-v", "error", "-protocol_whitelist", "file"]
    lo, hi = FILM_SECONDS["min"], FILM_SECONDS["max"]
    try:
        info = (probe or swapkit.probe)(raw)
        duration = float(info["duration"])
        if int(info["width"]) * int(info["height"]) > GUIDE_MAX_PIXELS:
            raise JobError("The guide clip's picture is too large (4K at most).")
        if not lo <= duration <= hi + 0.5:                 # a 15 s clip often says 15.02
            raise JobError(f"The guide clip must be {lo:g} to {hi:g} seconds long. This one is {duration:.1f} s.")
        # the shape is read from a frame as it is SHOWN: a phone clip is stored lying down with a "turn me" note
        still = Path(tmp_dir) / "guide_still.png"
        swapkit.sh([*safe, "-i", str(raw), "-map", "0:v:0", "-vf", "scale=iw*sar:ih,setsar=1", "-frames:v", "1", str(still)],
                   timeout=GUIDE_CONVERT_SECONDS)
        h, w = cv2.imread(str(still)).shape[:2]
        if max(w, h) / min(w, h) > FILM_MAX_ASPECT:
            raise JobError("The guide clip is too wide or too tall (at most 4 to 1).")
        width, height = film_size(w, h, resolution)
        whole = Path(tmp_dir) / "guide_whole.mp4"
        swapkit.sh([*safe, "-i", str(raw), "-map", "0:v:0", "-an", "-vf",
                    f"fps={FPS},scale={width}:{height}:flags=lanczos,setsar=1", "-frames:v", str(film_frames(hi)), "-c:v", "libx264",
                    "-preset", "ultrafast", "-crf", "10", "-bf", "0", "-pix_fmt", "yuv420p", str(whole)], timeout=GUIDE_CONVERT_SECONDS)
        count = sum(1 for _ in swapkit.frames(whole))
        frames = guide_frames(count) if count >= 5 else 0
        if frames < guide_frames(lo * FPS):
            raise JobError(GUIDE_BAD)
        # no B-frames above, so the clip can be cut to the exact count without encoding it again
        swapkit.sh([*safe, "-i", str(whole), "-c", "copy", "-frames:v", str(frames), str(out)], timeout=GUIDE_CONVERT_SECONDS)
    except subprocess.TimeoutExpired:
        raise JobError("The guide clip took too long to prepare. Send a shorter or smaller one.") from None
    except (RuntimeError, StopIteration, KeyError, ValueError, TypeError, AttributeError, ZeroDivisionError) as e:
        raise (e if isinstance(e, JobError) else JobError(GUIDE_BAD)) from None
    return out, width, height, frames


def _seed(seed):
    """The seed field of POST /film and /mesh: empty = a random one."""
    if seed is None or str(seed).strip() == "":
        return uuid.uuid4().int & MAX_SEED
    text = str(seed).strip()
    if not re.fullmatch(r"\d{1,10}", text) or int(text) > MAX_SEED:
        raise JobError(f"Seed must be a whole number from 0 to {MAX_SEED}.")
    return int(text)


def read_picture(data, name, max_bytes=None):
    """(png bytes, width, height) of an uploaded jpg / png / webp. Re-saved as PNG with the camera's rotation applied, so
    the size measured here is the size ComfyUI loads."""
    if not data:
        raise JobError(f"Add the {name} picture.")
    max_bytes = max_bytes or tsvc.MAX_PHOTO_BYTES
    if len(data) > max_bytes:
        raise JobError(f"The {name} picture is larger than {max_bytes // 2**20} MB.")
    kind = (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"
            or (data[:4] == b"RIFF" and data[8:12] == b"WEBP"))
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if kind else None
    if img is None or img.shape[0] * img.shape[1] > FILM_MAX_PIXELS:
        raise JobError(f"The {name} picture must be a jpg, png or webp image.")
    ok, out = cv2.imencode(".png", img)
    if not ok:
        raise JobError(f"The {name} picture could not be read.")
    return out.tobytes(), int(img.shape[1]), int(img.shape[0])


def load_film_workflow():
    return json.loads(FILM_WORKFLOW.read_text())


def film_graph(s, start_name, end_name=None, source=None):
    """The graph a film run submits: pictures, sentence, size, frames and seed filled in. Without an end picture its loader
    and the node's optional last_frame input are removed. The source graph is not modified."""
    g = copy.deepcopy(source or load_film_workflow())
    video = g[FILM_NODES["video"]]["inputs"]
    video.update(prompt=s["prompt"], width=s["width"], height=s["height"], length=s["frames"])
    g[FILM_NODES["start"]]["inputs"]["image"] = start_name
    if end_name:
        g[FILM_NODES["end"]]["inputs"]["image"] = end_name
    else:
        del g[FILM_NODES["end"]]
        del video["last_frame"]
    g[FILM_NODES["noise"]]["inputs"]["noise_seed"] = s["seed"]
    if s.get("recipe") == "compare":
        film_compare(g)
    check_links(g)
    return g


def guide_graph(s, guide_name, picture_names, source=None):
    """The graph a guide clip run submits. One LoadImage is added per picture, in the order sent, so <Picture 1> is the first."""
    if not 1 <= len(picture_names) <= GUIDE_MAX_PICTURES:
        raise ValueError("a guide clip run needs 1 to 9 pictures")
    g = copy.deepcopy(source or json.loads(GUIDE_WORKFLOW.read_text()))
    g[GUIDE_NODES["guide"]]["inputs"]["file"] = guide_name
    video = g[GUIDE_NODES["video"]]["inputs"]
    video.update(prompt=s["prompt"], width=s["width"], height=s["height"], length=s["frames"])
    for i, name in enumerate(picture_names):
        node = str(20 + i)
        g[node] = {"inputs": {"image": name}, "class_type": "LoadImage", "_meta": {"title": f"Picture {i + 1}"}}
        video[f"ref_images.ref_image_{i}"] = [node, 0]
    g[GUIDE_NODES["noise"]]["inputs"]["noise_seed"] = s["seed"]
    check_links(g)
    return g


def film_compare(g):
    """Turn a filled film graph into the speed test, in place. The usual shot's nodes stay as they are. Added: the same shot
    at half the steps (nodes 18-24) and with sparse attention (25-29), then the frames and the sound joined end to end in that
    order (30-33). The order ComfyUI runs the samplers in does not change the order of the film."""
    def node(nid, class_type, title, **inputs):
        g[nid] = {"inputs": inputs, "class_type": class_type, "_meta": {"title": title}}

    n = FILM_NODES
    lora, video, noise = [n["lora"], 0], n["video"], [n["noise"], 0]
    usual = g[n["scheduler"]]["inputs"]
    schedule = {"scheduler": usual["scheduler"], "denoise": usual["denoise"]}

    def decode(sample, frames, sound, label):
        node(frames, "VAEDecode", f"Decode video ({label})", samples=[sample, 0], vae=[n["videoVae"], 0])
        node(sound, "VAEDecodeAudio", f"Decode audio ({label})", samples=[sample, 0], vae=[n["audioVae"], 0])

    node("18", "MiniMaxH3SigmaShift", "Shift for half the steps", model=list(lora), **FILM_SIGMA_SHIFT)
    node("19", "KSamplerSelect", "Sampler (half the steps)", sampler_name="euler")
    node("20", "BasicScheduler", "Schedule (half the steps)", model=["18", 0], steps=FILM_HALF_STEPS, **schedule)
    node("21", "BasicGuider", "Guider (half the steps)", model=["18", 0], conditioning=[video, 0])
    node("22", "SamplerCustomAdvanced", "Sample (half the steps)", noise=list(noise), guider=["21", 0], sampler=["19", 0],
         sigmas=["20", 0], latent_image=[video, 1])
    decode("22", "23", "24", "half the steps")

    node("25", "BlockSparseAttention", "Sparse attention", model=list(lora), **FILM_SPARSE)
    node("26", "BasicGuider", "Guider (sparse)", model=["25", 0], conditioning=[video, 0])
    usual_sample = g[n["sample"]]["inputs"]
    node("27", "SamplerCustomAdvanced", "Sample (sparse)", noise=list(noise), guider=["26", 0],
         sampler=list(usual_sample["sampler"]), sigmas=list(usual_sample["sigmas"]), latent_image=[video, 1])
    decode("27", "28", "29", "sparse")

    node("30", "ImageBatch", "Frames: usual, half", image1=[n["decode"], 0], image2=["23", 0])
    node("31", "ImageBatch", "Frames: and sparse", image1=["30", 0], image2=["28", 0])
    node("32", "AudioConcat", "Sound: usual, half", audio1=[n["decodeAudio"], 0], audio2=["24", 0], direction="after")
    node("33", "AudioConcat", "Sound: and sparse", audio1=["32", 0], audio2=["29", 0], direction="after")
    g[n["createVideo"]]["inputs"].update(images=["31", 0], audio=["33", 0])


# ---------------------------------------------------------------- the speed test's timings, read from ComfyUI's own log
# tqdm's line, e.g. " 38%|###8      | 3/8 [00:15<00:25,  5.02s/it]" (steps done / steps [time so far<time left, rate]).
_PROGRESS = re.compile(r"\|\s*(\d+)/(\d+)\s*\[((?:\d+:)?\d+:\d\d)<")


def film_speeds(log):
    """(speeds, sparse_ran) from the log of one speed-test run. speeds: [{name, steps, seconds, perStep}] in the film's order,
    only for samplers that can be told apart for certain. The half-step sampler is the one with 4 steps; of the two with 8, the
    sparse one is the one whose progress has the sparse node's own lines inside it, so without such a line neither is named.
    seconds: tqdm's time at the last step (whole seconds; model loading is before the bar, or taken off by ComfyUI itself).
    perStep: from the 3rd step on, because the first one can also load the model and ComfyUI rewrites the time at the second.
    sparse_ran: the node said it used its sparse kernel (a "dense (...): reason" line alone means it did not)."""
    bars, bar, ran = [], None, False
    for line in re.split(r"[\r\n]+", log):
        if "BlockSparseAttention: sparse " in line:
            ran = True
        if "BlockSparseAttention: " in line and bar and bar["done"] < bar["total"]:
            bar["sparse"] = True
        for done, total, clock in _PROGRESS.findall(line):
            done, total, t = int(done), int(total), 0
            for part in clock.split(":"):
                t = t * 60 + int(part)
            if bar is None or total != bar["total"] or done < bar["done"]:
                bar = {"total": total, "done": done, "at": {}, "sparse": False}
                bars.append(bar)
            bar["done"] = done
            bar["at"].setdefault(done, t)           # the first line of a step: later ones also count what follows it

    full = [b for b in bars if b["done"] == b["total"] and b["total"] in (FILM_STEPS, FILM_HALF_STEPS)]
    half = [b for b in full if b["total"] == FILM_HALF_STEPS]
    whole = [b for b in full if b["total"] == FILM_STEPS]
    named = {}
    if len(half) == 1:
        named["half"] = half[0]
    if len(whole) == 2 and whole[0]["sparse"] != whole[1]["sparse"]:
        named["sparse"], named["usual"] = sorted(whole, key=lambda b: not b["sparse"])
    speeds = []
    for name in ("usual", "half", "sparse"):
        if name in named:
            b = named[name]
            n, at = b["total"], b["at"]
            per = (at[n] - at[2]) / (n - 2) if 2 in at else at[n] / n
            speeds.append({"name": name, "steps": n, "seconds": at[n], "perStep": round(per, 2)})
    return speeds, ran


def record_film_speeds(root, job, log_path="/tmp/comfy.log"):
    """After a speed-test run: keep the timings in the job's meta.json ("speeds", "sparse_ran"; None = the log could not be
    read). Any other job is left alone. Never raises: the clip is made and paid for, whatever the log says."""
    try:
        d, meta = _h3_meta(root, job)
        if meta["request"].get("recipe") != "compare":
            return
        try:
            speeds, ran = film_speeds(Path(log_path).read_text(errors="replace"))
        except Exception:
            speeds, ran = [], None
        meta.update(speeds=speeds, sparse_ran=ran)
        tsvc.write_meta(d, meta)
    except Exception:
        pass


# ---------------------------------------------------------------- mesh job (POST /mesh): one picture -> one textured 3D object
# TRELLIS.2 as ComfyUI's OWN built-in nodes (core only, no node pack). NOT the official microsoft/TRELLIS.2 code, which needs
# NVIDIA's non-commercial nvdiffrast / nvdiffrec; NOT Pixal3D and NOT MoGe. TRELLIS.2 is MIT, so no country limit applies.
# Graph: workflows/mesh/mesh.api.json (sources in workflows/mesh/README.md). Sizes and sha256 below are the Hugging Face API's
# LFS values at the pinned revisions, read on 27 Dec 2026; no weights were downloaded.

MESH_TASK = "mesh"                              # meta["task"]; GET /status says "kind": "mesh"
MESH_WORKFLOW = Path(__file__).resolve().parent / "workflows" / "mesh" / "mesh.api.json"
MESH_FETCH_FLAG = ".h3-mesh-fetch-started"      # in the models Volume root while h3_app.fetch_mesh_models runs
MESH_REPO, MESH_REVISION = "Comfy-Org/TRELLIS.2", "430a9d09b2416687018c8fe8edced2ad4858a439"
MESH_BG_REPO, MESH_BG_REVISION = "Comfy-Org/BiRefNet", "884af709e9b795d89dafbf97f29c8d6a2386f5c6"


def _mesh_file(folder, file, size, sha256, repo=MESH_REPO, revision=MESH_REVISION):
    return ({"folder": folder, "file": file, "for": ("mesh",)},
            {"repo_id": repo, "path_in_repo": f"{folder}/{file}", "revision": revision, "size": size, "sha256": sha256})


_MESH = [
    _mesh_file("diffusion_models", "trellis_2_int8_convrot.safetensors", 5253048192,
               "d01952ad137213f6a868f86b6b877026276f84af5eec23069217475a0bad3a31"),
    _mesh_file("vae", "trellis_2_shape_vae_bf16.safetensors", 1095844024,
               "de0cb4949a76c59ee5c091a995a69bcc8c51d5aeda939f0c641a50d2a72341f4"),
    _mesh_file("vae", "trellis_2_texture_vae_bf16.safetensors", 948461364,
               "714e5ebf094a610e12a8e3b5175c18a62f37f6ea4218acb6073644456b73ab0e"),
    _mesh_file("clip_vision", "dino_v3_vit_l.safetensors", 1212559776,       # Meta's DINOv3 licence: licenses/
               "5cb785e458de7c460579082418af81f5c62380c181599344bdc60898c63468ee"),
    _mesh_file("background_removal", "birefnet.safetensors", 444473596,
               "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154", MESH_BG_REPO, MESH_BG_REVISION),
]
MESH_MODEL_FILES = [m for m, _ in _MESH]
MESH_MODEL_SOURCES = {m["file"]: s for m, s in _MESH}
MESH_TOTAL_BYTES = sum(s["size"] for s in MESH_MODEL_SOURCES.values())
MESH_LICENCE_FILE = "DINOv3-LICENSE.md"         # in licenses/; copied beside the DINOv3 weights on the Volume
MESH_ENGINE = "trellis.2"
MESH_MODEL = "trellis2"                         # what GET /status reports as a mesh job's model
MESH_MODEL_LABEL = "TRELLIS.2"
# resolution: Trellis2UpsampleStage.target_resolution (the node's own range is 1024 to 2048; the template uses 1536).
# remesh: RemeshMesh.resolution. faces: DecimateMesh.target_face_count (the template uses 700,000). Why these (the first real run,
# remesh 768 and 100,000 faces, came out crumpled): a decoded shape has many tiny holes, RemeshMesh turns each into a tunnel,
# DecimateMesh cannot remove tunnels, and a target under what they need makes it take any collapse at all. A coarser remesh
# closes the small holes and a higher target leaves room for the rest. Chosen on made-up shapes on a CPU
# (workflows/mesh/README.md), not yet on a real run. Textures stay 2048 px: the .glb must stay under Open World's 50 MB.
MESH_DETAILS = {"standard": {"resolution": 1024, "remesh": 512, "faces": 400_000},
                "high": {"resolution": 1536, "remesh": 640, "faces": 500_000}}
MESH_DEFAULT_DETAIL = "standard"
MESH_TEXTURE_SIZE = 2048
MESH_MAX_PICTURE_BYTES = 10 * 1024 * 1024
# Node ids in workflows/mesh/mesh.api.json.
MESH_NODES = {"picture": "1", "bgModel": "2", "crop": "4", "dino": "5", "unet": "7", "shapeVae": "13", "textureVae": "14",
              "samplers": ["16", "19", "21", "23"], "upsample": "20", "shape": "24", "colours": "25", "keep": "36",
              "remesh": "26", "decimate": "27", "save": "35"}
MESH_CAP_MINUTES = 45                           # h3_app.MESH_MINUTES default: the hard cap on the paid run
MESH_STUCK_MESSAGE = ("The 3D model stopped without finishing (Modal's time limit, a restart, or no credit left). Press "
                      "again to make a new one.")


def mesh_downloads():
    """[(file entry, source)] of the mesh job's files. A source without a pinned revision, size and sha256 is refused."""
    out = []
    for m in MESH_MODEL_FILES:
        s = MESH_MODEL_SOURCES.get(m["file"]) or {}
        if not (s.get("revision") and s.get("size") and s.get("sha256") and s.get("repo_id")):
            raise ValueError(f"{m['file']}: a mesh source needs a pinned revision, size and sha256.")
        out.append((m, s))
    return out


def mesh_missing(models_dir):
    return [f"{m['folder']}/{m['file']}" for m in MESH_MODEL_FILES
            if not (Path(models_dir) / m["folder"] / m["file"]).is_file()]


def mesh_weights_state(models_dir, now=None, stale=None):
    """"ready" | "downloading" (the mesh fetch holds its start flag) | "missing"."""
    if not mesh_missing(models_dir):
        return "ready"
    stale = FETCH_STALE_SECONDS if stale is None else stale
    return "downloading" if fetch_running(models_dir, now, stale, MESH_FETCH_FLAG) else "missing"


def normalize_mesh(detail=None, seed=None):
    """Check the text fields of POST /mesh. No seed = a random one, so pressing again gives a new take."""
    detail = detail or MESH_DEFAULT_DETAIL
    if detail not in MESH_DETAILS:
        raise JobError("Detail must be standard or high.")
    return {"detail": detail, "seed": _seed(seed)}


def read_mesh_picture(data):
    """PNG bytes of the uploaded picture (checked like a film picture, up to 10 MB). A see-through background is laid on
    white first: ComfyUI's loader drops transparency and would show whatever colour hides under it."""
    png, w, h = read_picture(data, "object", MESH_MAX_PICTURE_BYTES)
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw.ndim == 3 and raw.shape[2] == 4 and raw.shape[:2] == (h, w) and raw.dtype in (np.uint8, np.uint16):
        a = raw.astype(np.float32) / np.iinfo(raw.dtype).max
        flat = a[:, :, :3] * a[:, :, 3:] + (1.0 - a[:, :, 3:])
        ok, out = cv2.imencode(".png", (flat * 255 + 0.5).astype(np.uint8))
        if not ok:
            raise JobError("The object picture could not be read.")
        png = out.tobytes()
    return png


def load_mesh_workflow():
    return json.loads(MESH_WORKFLOW.read_text())


def mesh_graph(s, picture_name, source=None):
    """The graph a mesh run submits: picture, seed and the detail setting filled in. The source graph is not modified."""
    g = copy.deepcopy(source or load_mesh_workflow())
    d = MESH_DETAILS[s["detail"]]
    g[MESH_NODES["picture"]]["inputs"]["image"] = picture_name
    for nid in MESH_NODES["samplers"]:
        g[nid]["inputs"]["seed"] = s["seed"]
    g[MESH_NODES["upsample"]]["inputs"]["target_resolution"] = d["resolution"]
    g[MESH_NODES["remesh"]]["inputs"]["resolution"] = d["remesh"]
    g[MESH_NODES["decimate"]]["inputs"]["target_face_count"] = d["faces"]
    check_links(g)
    return g


# ---------------------------------------------------------------- 3D scan job (photos or one picture -> a Gaussian splat)
#
# MapAnything (Apache-2.0 code AND the facebook/map-anything-apache weights: the other weights repo, facebook/map-anything,
# is non-commercial and is refused) plus gsplat (Apache-2.0). No country limit. The pure maths, the upload rules and the
# file formats are in scan_core.py, the graphics-card steps in scan_gpu.py. Size and sha256 below are the Hugging Face API's
# values for the pinned revision, read on 27 Dec 2026 (config.json is small: its sha256 was computed from the file itself);
# no weights were downloaded.

SCAN_TASK = "scan"                              # meta["task"]; GET /status says "kind": "scan"
SCAN_FETCH_FLAG = ".h3-scan-fetch-started"      # in the models Volume root while h3_app.fetch_scan_models runs
SCAN_REPO, SCAN_REVISION = "facebook/map-anything-apache", "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"
SCAN_FOLDER = "map-anything-apache"             # on the models Volume
SCAN_MODEL = "map-anything-apache"              # what GET /status reports as a scan job's model
SCAN_MODEL_LABEL = "MapAnything"
_SCAN = [("config.json", 5776, "65701d09d99ed37a21d295f0d138978b3d584ab3bccdbcb4a2853da212b676c5"),
         ("model.safetensors", 4914062480, "fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201")]
SCAN_MODEL_FILES = [{"folder": SCAN_FOLDER, "file": f, "for": ("scan",)} for f, _, _ in _SCAN]
SCAN_MODEL_SOURCES = {f: {"repo_id": SCAN_REPO, "path_in_repo": f, "revision": SCAN_REVISION, "size": n, "sha256": h}
                      for f, n, h in _SCAN}
SCAN_TOTAL_BYTES = sum(s["size"] for s in SCAN_MODEL_SOURCES.values())
SCAN_CAP_MINUTES = 45                           # h3_app.SCAN_MINUTES: the hard cap on the paid run
SCAN_TRAIN_STOP_MINUTES = 36                    # training stops here (from the run's start) and keeps what it has
SCAN_STUCK_MESSAGE = ("The 3D scan stopped without finishing (Modal's time limit, a restart, or no credit left). Send it "
                      "again to make a new one.")
SCAN_DIR, SCAN_SPZ, SCAN_PLY, SCAN_SUMMARY = "photos", "splat.spz", "splat.ply", "scan.json"


def check_scan_repo(repo_id):
    """The one weights repository a scan may use."""
    if repo_id != SCAN_REPO:
        raise ValueError(f"{repo_id!r} is not allowed for 3D scans: only {SCAN_REPO} (Apache-2.0).")
    return repo_id


def scan_downloads():
    """[(file entry, source)] of the scan job's weights, from the allowed repository at a pinned revision."""
    out = []
    for m in SCAN_MODEL_FILES:
        s = SCAN_MODEL_SOURCES.get(m["file"]) or {}
        check_scan_repo(s.get("repo_id"))
        if not (s.get("revision") and s.get("size") and s.get("sha256")):
            raise ValueError(f"{m['file']}: a scan source needs a pinned revision, size and sha256.")
        out.append((m, s))
    return out


def scan_missing(models_dir):
    return [f"{m['folder']}/{m['file']}" for m in SCAN_MODEL_FILES
            if not (Path(models_dir) / m["folder"] / m["file"]).is_file()]


def scan_weights_state(models_dir, now=None, stale=None):
    """"ready" | "downloading" (the scan fetch holds its start flag) | "missing"."""
    if not scan_missing(models_dir):
        return "ready"
    stale = FETCH_STALE_SECONDS if stale is None else stale
    return "downloading" if fetch_running(models_dir, now, stale, SCAN_FETCH_FLAG) else "missing"


# ---------------------------------------------------------------- movement job (sentences -> a person's movement)

# NVIDIA Kimodo (nv-tlabs/kimodo, Apache-2.0) with the nvidia/Kimodo-SOMA-RP-v1.2 weights (NVIDIA Open Model License:
# commercial use, no country limit; never the SMPL-X model, which is for research only) and a small text reader
# (Qwen/Qwen3-Embedding-0.6B with ubaada/kimodo-qwen3-0.6b-adapter, both Apache-2.0) in place of the gated Llama one, so no
# Hugging Face token is needed. The pure logic is in motion_core.py, the graphics-card steps in motion_gpu.py. Size and sha256
# below are the Hugging Face API's values for the pinned revision, read on 29 Dec 2026; for the small files that have none
# there the sha256 was computed from the file, after checking it against Hugging Face's own git id. No weights were downloaded.

MOTION_TASK = "motion"                          # meta["task"]; GET /status says "kind": "motion"
MOTION_ENGINE = "kimodo"
MOTION_FETCH_FLAG = ".h3-motion-fetch-started"  # in the models Volume root while h3_app.fetch_motion_models runs
MOTION_FOLDER = "motion"                        # on the models Volume; one folder per repository inside it
MOTION_MODEL = "kimodo-soma-rp-v1.2"            # what GET /status reports as a movement job's model
MOTION_MODEL_LABEL = "Kimodo"
MOTION_CAP_MINUTES = 10                         # h3_app.MOTION_MINUTES: the hard cap on the paid run
MOTION_FILE, MOTION_SUMMARY = "motion.json", "motion_summary.json"
MOTION_STUCK_MESSAGE = ("The movement stopped without finishing (Modal's time limit, a restart, or no credit left). Send it "
                        "again to make a new one.")
# The one notice NVIDIA's licence asks for, written beside the weights (with its LICENSE file).
MOTION_NOTICE = "Licensed by NVIDIA Corporation under the NVIDIA Open Model License"
MOTION_KIMODO_REPO, MOTION_KIMODO_REVISION = "nvidia/Kimodo-SOMA-RP-v1.2", "0e3c89024d896064b6851201373f7834784a386b"
_MOTION_KIMODO = [
    ("Kimodo-SOMA-RP-v1.2", "config.yaml", 675, "82f1e9f44d0df517d8ebde03d2e9396fd0bf372360714757901c1d97a2626599"),
    ("Kimodo-SOMA-RP-v1.2", "LICENSE", 10229, "11ccdcb47db87ac30b63765b5e5154403026c4fbb52c19919d99d912ec454e19"),
    ("Kimodo-SOMA-RP-v1.2", "model.safetensors", 1133177724, "fdcef624140a12c0a4840192ce0b75cafb4e73228a893da3864b4a990d3e919e"),
    ("Kimodo-SOMA-RP-v1.2", "stats/motion/body/mean.npy", 3040, "d42f35f8bb7ef52fdec66ae29c5cf590bd038f4f1aabd2d560d1d0f78663ed6f"),
    ("Kimodo-SOMA-RP-v1.2", "stats/motion/body/std.npy", 3040, "965bbad497726ef4e6c46b519827e2cbcb29f974214b25718d20a725b82279ed"),
    ("Kimodo-SOMA-RP-v1.2", "stats/motion/global_root/mean.npy", 168, "6c110980f9a0386e57a8c186f8eac7f55dc05bade92f44c4b391450ada598da1"),
    ("Kimodo-SOMA-RP-v1.2", "stats/motion/global_root/std.npy", 168, "fb15aeed7143f5f0754611f0acf5fa5f55d1f6492a49c23e490fc62f7bf11fb0"),
    ("Kimodo-SOMA-RP-v1.2", "stats/motion/local_root/mean.npy", 160, "4c36e8e33d6d51e6c8206ac796a52b7b3a4da7f0dc49ebdbb4f130178e3e9d31"),
    ("Kimodo-SOMA-RP-v1.2", "stats/motion/local_root/std.npy", 160, "5f57b41f51ced7832cffa81702f6e04d8694e16475c184baec6c8be0e98c8dba"),
]
MOTION_ADAPTER_REPO, MOTION_ADAPTER_REVISION = "ubaada/kimodo-qwen3-0.6b-adapter", "96a6b9eb31a396d2c3600e874cada0a82a0ea94d"
_MOTION_ADAPTER = [
    ("kimodo-qwen3-0.6b-adapter", "config.json", 582, "8f4e78460bf10faad5ae709091c104a4aa94c3df405d290cba3563e4081808c6"),
    ("kimodo-qwen3-0.6b-adapter", "adapter.safetensors", 69815960, "f629c5ce870ee4ab36db9b9351abe981495c73ca71982a77dcdfa95b59ff6bf2"),
]
MOTION_READER_REPO, MOTION_READER_REVISION = "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
_MOTION_READER = [
    ("Qwen3-Embedding-0.6B", "config.json", 727, "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9"),
    ("Qwen3-Embedding-0.6B", "model.safetensors", 1191586416, "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"),
    ("Qwen3-Embedding-0.6B", "tokenizer.json", 11423705, "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a"),
    ("Qwen3-Embedding-0.6B", "tokenizer_config.json", 9706, "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"),
    ("Qwen3-Embedding-0.6B", "vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    ("Qwen3-Embedding-0.6B", "merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
]
_MOTION = [(repo, rev, row) for repo, rev, rows in ((MOTION_KIMODO_REPO, MOTION_KIMODO_REVISION, _MOTION_KIMODO),
                                                   (MOTION_ADAPTER_REPO, MOTION_ADAPTER_REVISION, _MOTION_ADAPTER),
                                                   (MOTION_READER_REPO, MOTION_READER_REVISION, _MOTION_READER))
           for row in rows]
MOTION_REPOS = (MOTION_KIMODO_REPO, MOTION_ADAPTER_REPO, MOTION_READER_REPO)
MOTION_MODEL_FILES = [{"folder": f"{MOTION_FOLDER}/{d}", "file": f, "for": ("motion",)} for _, _, (d, f, _, _) in _MOTION]
MOTION_MODEL_SOURCES = {f"{d}/{f}": {"repo_id": repo, "path_in_repo": f, "revision": rev, "size": n, "sha256": h}
                        for repo, rev, (d, f, n, h) in _MOTION}
MOTION_TOTAL_BYTES = sum(s["size"] for s in MOTION_MODEL_SOURCES.values())


def check_motion_repo(repo_id):
    """The only weights repositories a movement may use."""
    if repo_id not in MOTION_REPOS:
        raise ValueError(f"{repo_id!r} is not allowed for movements: only {', '.join(MOTION_REPOS)}.")
    return repo_id


def motion_downloads():
    """[(file entry, source)] of the movement job's weights, from the allowed repositories at pinned revisions."""
    out = []
    for m in MOTION_MODEL_FILES:
        s = MOTION_MODEL_SOURCES.get(f"{m['folder'].split('/', 1)[1]}/{m['file']}") or {}
        check_motion_repo(s.get("repo_id"))
        if not (s.get("revision") and s.get("size") and s.get("sha256")):
            raise ValueError(f"{m['file']}: a movement source needs a pinned revision, size and sha256.")
        out.append((m, s))
    return out


def motion_missing(models_dir):
    return [f"{m['folder']}/{m['file']}" for m in MOTION_MODEL_FILES
            if not (Path(models_dir) / m["folder"] / m["file"]).is_file()]


def motion_weights_state(models_dir, now=None, stale=None):
    """"ready" | "downloading" (the movement fetch holds its start flag) | "missing"."""
    if not motion_missing(models_dir):
        return "ready"
    stale = FETCH_STALE_SECONDS if stale is None else stale
    return "downloading" if fetch_running(models_dir, now, stale, MOTION_FETCH_FLAG) else "missing"


# ---------------------------------------------------------------- new words on a video (TBDub)

# One video of one person + a voice -> the same video with the mouth redrawn to the voice. TBDub, Apache-2.0 code and weights
# (its base X-Dub and the speech model HuBERT too); see lips_core.py. No country limit: no MiniMax H3 file is used.
LIPS_TASK = "lips"                              # meta["task"]; GET /status says "kind": "lips"
LIPS_FETCH_FLAG = ".h3-lips-fetch-started"
LIPS_FOLDER = "tbdub"                           # on the models Volume; laid out as TBDub's --checkpoint-dir
LIPS_MODEL, LIPS_MODEL_LABEL = "tbdub-student", "TBDub"
_TBDUB = ("TaoLiveAIGC/TBDub", "b1ac43698859d35bca475301834be9d6133472e2")
_XDUB = ("KlingTeam/X-Dub", "c84e9612b7c1160f06ea609882e12efd83cacbbe")
_HUBERT = ("facebook/hubert-large-ll60k", "ff022d095678a2995f3c49bab18a96a9e553f782")
_HUBERT_DIR = LIPS_FOLDER + "/hubert-large-ll60k"
LIPS_REPOS = (_TBDUB[0], _XDUB[0], _HUBERT[0])
LIPS_FILES = [{"folder": folder, "file": f, "repo_id": repo[0], "revision": repo[1], "path_in_repo": f, "size": n, "sha256": h}
              for folder, repo, f, n, h in (
    (LIPS_FOLDER, _TBDUB, "config.json", 1855, "6d4cab684c9173ac024d0e5a26c05d555fc819521ddb43beae83e8c6efdf499e"),
    (LIPS_FOLDER, _TBDUB, "null_prompt_emb.pt", 4195524, "57d6955bbb65afb6f013189edc7db55dd4f55a9964d8d5fc2c77524147386cb1"),
    (LIPS_FOLDER, _TBDUB, "tbdub_student.safetensors", 12591523048,
     "4e86900f9744b3650bfe58451ae89b3afba758233a3edf5947516268c1ea11e6"),
    (LIPS_FOLDER, _XDUB, "Wan2.2_VAE.safetensors", 1409401152,
     "0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996"),
    (_HUBERT_DIR, _HUBERT, "config.json", 1600, "52e48f7f44bf7f1be327cc3e82368681acf0cc8c5538d757eae9e6685bfe2b16"),
    (_HUBERT_DIR, _HUBERT, "preprocessor_config.json", 212,
     "a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335"),
    (_HUBERT_DIR, _HUBERT, "pytorch_model.bin", 1261920069,
     "45a299050945479a68cffe2ab7a63fd08931718ba18f05a42dbb86a5164178e0"))]
LIPS_CHECK_MINUTES = 10                         # h3_app: the face check, on a CPU
LIPS_CAP_MINUTES = 20                           # h3_app.LIPS_MINUTES: the hard cap on the paid run
LIPS_STUCK_MESSAGE = ("The video stopped without finishing (Modal's time limit, a restart, or no credit left). Press again to "
                      "make a new one.")


def lips_downloads():
    """The files of this job, only from the three allowed repositories, each with a pinned revision, size and sha256."""
    for s in LIPS_FILES:
        if s["repo_id"] not in LIPS_REPOS or not (s["revision"] and s["size"] and s["sha256"]):
            raise ValueError(f"{s['file']}: not an allowed, pinned source.")
    return list(LIPS_FILES)


def lips_missing(models_dir):
    return [f"{m['folder']}/{m['file']}" for m in LIPS_FILES if not (Path(models_dir) / m["folder"] / m["file"]).is_file()]


def lips_weights_state(models_dir, now=None, stale=None):
    """"ready" | "downloading" (this job's own fetch holds its start flag) | "missing"."""
    if not lips_missing(models_dir):
        return "ready"
    stale = FETCH_STALE_SECONDS if stale is None else stale
    return "downloading" if fetch_running(models_dir, now, stale, LIPS_FETCH_FLAG) else "missing"


# ---------------------------------------------------------------- mesh quality, and redoing the reduction on a CPU

MESH_KEEP_FILE = "pre_reduction.pt"          # comfy_out/keep/ (comfy_nodes/syok_keep): shape and colours before the reduction
MESH_MAX_TRIANGLES, MESH_MAX_BYTES = 1_000_000, 50 * 1024 * 1024        # what Open World's import accepts
MESH_LONG_EDGE = 0.05                        # of the object's largest side
MESH_CRUMPLED_LONG_SHARE = 0.25               # crumpled first real run: 0.83; smooth made-up results at 44,000+: under 0.02
MESH_CRUMPLED_FOLD_SHARE = 0.30               # crumpled first real run: 0.43; smooth made-up results: under 0.12


def _glb_geometry(data):
    """(vertices, faces) of the first primitive of a .glb as SaveGLB writes it."""
    if data[:4] != b"glTF":
        raise ValueError("not a .glb")
    n = struct.unpack("<I", data[12:16])[0]
    j, blob = json.loads(data[20:20 + n]), memoryview(data)[28 + n:]
    types = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}

    def read(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        width = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        offset = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(blob, types[a["componentType"]], a["count"] * width, offset).reshape(-1, width)

    p = j["meshes"][0]["primitives"][0]
    return read(p["attributes"]["POSITION"]).astype(np.float64), read(p["indices"]).reshape(-1, 3).astype(np.int64)


def mesh_quality(path, triangles_before=None):
    """What can be measured on the finished .glb without the true surface. `long_edge_area_share`: the part of the surface in
    triangles with an edge longer than 5% of the object. `fold_share`: the part of the shared edges whose two faces differ by
    more than 60 degrees. A smooth result has both near 0. `crumpled`: many folds, or, at 100,000 triangles or more (a mesh
    with few triangles has long edges anyway), much of the surface in long triangles."""
    data = Path(path).read_bytes()
    v, f = _glb_geometry(data)
    _, first, inv = np.unique(np.round(v, 5), axis=0, return_index=True, return_inverse=True)   # weld the UV seams
    v, f = v[first], inv.reshape(-1)[f]
    size = float((v.max(0) - v.min(0)).max()) or 1.0
    t = v[f]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    double_area = np.linalg.norm(normal, axis=1)
    longest = np.linalg.norm(t - t[:, [1, 2, 0]], axis=2).max(1) / size
    share = float(double_area[longest > MESH_LONG_EDGE].sum() / max(double_area.sum(), 1e-30))
    normal /= np.maximum(double_area, 1e-30)[:, None]
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    key = edges[:, 0] * len(v) + edges[:, 1]
    order = np.argsort(key, kind="stable")
    key, owner = key[order], np.tile(np.arange(len(f)), 3)[order]
    _, start, count = np.unique(key, return_index=True, return_counts=True)
    two = start[count == 2]
    folds = (normal[owner[two]] * normal[owner[two + 1]]).sum(1) < 0.5 if len(two) else np.zeros(1, bool)
    fold = float(folds.mean())
    q = {"triangles": int(len(f)), "longest_edge": round(float(longest.max()), 4), "long_edge_area_share": round(share, 4),
         "fold_share": round(fold, 4), "edges_over_two_faces": int((count > 2).sum()), "bytes": len(data),
         "crumpled": bool(fold > MESH_CRUMPLED_FOLD_SHARE or (share > MESH_CRUMPLED_LONG_SHARE and len(f) >= 100_000)),
         "within_limits": bool(len(f) <= MESH_MAX_TRIANGLES and len(data) <= MESH_MAX_BYTES)}
    if triangles_before is not None:
        q["triangles_before"] = int(triangles_before)
    return q


def record_mesh_quality(root, job):
    """Measure the job's finished .glb and record it as meta["quality"]. A failed measurement never fails a paid run."""
    d, meta = _h3_meta(root, job)
    try:
        try:
            before = json.loads((d / OUT_DIR / "keep" / "pre_reduction.json").read_text())["triangles"]
        except (OSError, ValueError, KeyError):
            before = None
        meta["quality"] = mesh_quality(d / MESH_FILE, before)
    except Exception:
        meta["quality"] = {"error": "not measured"}
    tsvc.write_meta(d, meta)
    return meta["quality"]


def mesh_redo_graph(root, job, faces=0, remesh=0):
    """Nodes 26 to 35 again from the kept shape and colours, for ComfyUI on a CPU. 0 = the value of the job's detail. Nodes 1
    to 25 (the models) need a graphics card and are not in this graph. The result replaces nothing until `finish` is called."""
    d, meta = _h3_meta(root, job)
    if not is_mesh(meta):
        raise JobError("This is not a 3D model job.", 409)
    if meta["swap"].get("state") in ACTIVE["swap"]:
        raise JobError("This 3D model is still being made.", 409)
    kept = d / OUT_DIR / "keep" / MESH_KEEP_FILE
    if not kept.is_file():
        raise JobError("This job has no shape kept from before the reduction.", 409)
    faces, remesh = int(faces), int(remesh)
    if not (faces == 0 or 1000 <= faces <= MESH_MAX_TRIANGLES) or not (remesh == 0 or 128 <= remesh <= 1024):
        raise JobError("Triangles must be 1,000 to 1,000,000 and the remesh resolution 128 to 1024.")
    g = mesh_graph(meta["request"], "picture.png")
    if faces:
        g[MESH_NODES["decimate"]]["inputs"]["target_face_count"] = faces
    if remesh:
        g[MESH_NODES["remesh"]]["inputs"]["resolution"] = remesh
    for nid in [n for n in g if int(n) < int(MESH_NODES["remesh"])]:
        del g[nid]
    g[MESH_NODES["keep"]] = {"class_type": "SyokLoadMesh", "inputs": {"file": MESH_KEEP_FILE},
                             "_meta": {"title": "The kept shape and colours"}}
    check_links(g)
    (d / IN_DIR).mkdir(exist_ok=True)
    shutil.copyfile(kept, d / IN_DIR / MESH_KEEP_FILE)
    return g


def finish_mesh_redo(root, job, produced):
    """Put a redone .glb in place of the job's result (the first one stays as mesh.first.glb) and measure it."""
    d, _ = _h3_meta(root, job)
    if (d / MESH_FILE).is_file() and not (d / "mesh.first.glb").exists():
        shutil.copyfile(d / MESH_FILE, d / "mesh.first.glb")
    finish(root, job, "swap", produced)
    tsvc.set_stage(d, "swap", message=None)
    return record_mesh_quality(root, job)


# ---------------------------------------------------------------- job folder (meta.json, texture_service helpers)

KIND = "h3"
VIDEO_NAME = "raw.mp4"
IN_DIR, OUT_DIR = "comfy_in", "comfy_out"
CHECK_FILE, SWAP_FILE, FACES_FILE = "check.mp4", "h3.mp4", "faces.mp4"
MESH_FILE = "mesh.glb"                   # a mesh job's "swap" stage result
FILES = {"check": CHECK_FILE, "swap": SWAP_FILE, "faces": FACES_FILE}
DONE = {"check": "ready", "swap": "done", "faces": "done"}
SWAPPED_INPUT = "swapped.mp4"            # h3.mp4 as Fix faces' loader sees it in comfy_in/
ACTIVE = {"check": ("queued", "running"), "swap": ("queued", "generating"), "faces": ("queued", "generating")}
STUCK_AFTER_SECONDS = {"check": 3600 + 300, "swap": 4 * 3600 + 300,       # the Modal timeouts in h3_app.py plus a margin
                       "faces": 2 * 3600 + 300}
STUCK_MESSAGE = {
    "check": "The mask check stopped without finishing (Modal's time limit, a restart, or no credit left). Try again.",
    "swap": "The swap stopped without finishing (Modal's time limit, a restart, or no credit left). Start it again on the "
            "same job: it resumes from the last finished clip.",
    "faces": "Fix faces stopped without finishing (Modal's time limit, a restart, or no credit left). Try again: it runs "
             "again from the start."}
IDLE_FACES = {"state": "idle", "attempts": 0}


def add_silent_audio(path, probe, run=subprocess.run):
    """VHS_LoadVideo always pulls the audio track and fails on a silent clip (found in the first live run). If the
    source has no audio, mux in a silent AAC track (video stream copied, nothing re-encoded). Returns True if it changed the file."""
    if probe(path).get("has_audio"):
        return False
    path = Path(path)
    tmp = path.with_name("with_audio_" + path.name)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", str(tmp)]
    r = run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        raise JobError("That video has no sound and a silent track could not be added. Use an MP4 with audio.")
    tmp.replace(path)
    return True


def new_h3_job(root, video, photo, photo_ext, consent, probe, model=DEFAULT_MODEL, **settings):
    """Store the source video and the new person's photo, freeze the settings and the H3 model choice (meta["model"]),
    return the job id. Nothing runs yet. `probe(path) -> {"duration": seconds, ...}` reads the video (swapkit.probe in
    production; a fake in tests)."""
    model = normalize_model(model)
    s = normalize_settings(**settings)
    job = tsvc.new_job(root, video, photo, photo_ext, consent, video_name=VIDEO_NAME,
                       meta={"kind": KIND, "engine": "minimax-h3", "prepare": {"state": "idle"}})
    d = tsvc.job_dir(root, job)
    try:
        try:
            duration = float(probe(d / VIDEO_NAME)["duration"])
        except JobError:
            raise
        except Exception:
            raise JobError("That video could not be read. Use an MP4.")
        s["start"], s["length"] = plan_section(duration, s["start"], s["length"])
        add_silent_audio(d / VIDEO_NAME, probe)
        meta = tsvc.read_meta(d)
        meta.update(request=s, model=model, duration=duration, clips=clip_count(s["length"], s["clip_seconds"]),
                    check={"state": "idle"}, swap={"state": "idle", "attempts": 0}, faces=dict(IDLE_FACES))
        tsvc.write_meta(d, meta)
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return job


def _h3_meta(root, job):
    d = tsvc.job_dir(root, job)
    meta = tsvc.read_meta(d)
    if meta.get("kind") != KIND:
        raise JobError("This is not an H3 job.", 409)
    return d, meta


def is_film(meta):
    return meta.get("task") == "film"


def is_mesh(meta):
    return meta.get("task") == MESH_TASK


def is_scan(meta):
    return meta.get("task") == SCAN_TASK


def is_lips(meta):
    return meta.get("task") == LIPS_TASK


def is_motion(meta):
    return meta.get("task") == MOTION_TASK


def refuse_one_shot(meta):
    """The swap's steps never run on a film, mesh, scan, new-words or movement job."""
    if is_motion(meta):
        raise JobError("This is a movement job: it has no mask check, swap or Fix faces.", 409)
    if is_lips(meta):
        raise JobError("This is a new-words job: it has no mask check, swap or Fix faces.", 409)
    if is_film(meta):
        raise JobError("This is a film clip job: it has no mask check, swap or Fix faces.", 409)
    if is_mesh(meta):
        raise JobError("This is a 3D model job: it has no mask check, swap or Fix faces.", 409)
    if is_scan(meta):
        raise JobError("This is a 3D scan job: it has no mask check, swap or Fix faces.", 409)


def is_mesh_job(root, job):
    """True ONLY for a job whose own meta.json records it as a mesh job. An unknown id is a 404; a meta that cannot be read
    is not a mesh job. The web API lets nothing else be read or deleted without the country header."""
    d = tsvc.job_dir(root, job)
    try:
        meta = tsvc.read_meta(d)
        return meta.get("kind") == KIND and is_mesh(meta)
    except Exception:
        return False


def is_scan_job(root, job):
    """True ONLY for a job whose own meta.json records it as a 3D scan job (like is_mesh_job)."""
    d = tsvc.job_dir(root, job)
    try:
        meta = tsvc.read_meta(d)
        return meta.get("kind") == KIND and is_scan(meta)
    except Exception:
        return False


def is_motion_job(root, job):
    """True ONLY for a job whose own meta.json records it as a movement job (like is_mesh_job)."""
    d = tsvc.job_dir(root, job)
    try:
        meta = tsvc.read_meta(d)
        return meta.get("kind") == KIND and is_motion(meta)
    except Exception:
        return False


def is_lips_job(root, job):
    """True ONLY for a job whose own meta.json records it as a new-words job (like is_mesh_job)."""
    d = tsvc.job_dir(root, job)
    try:
        meta = tsvc.read_meta(d)
        return meta.get("kind") == KIND and is_lips(meta)
    except Exception:
        return False


def is_other_engine_job(root, job):
    """A job folder that is readably NOT an H3 job (no MiniMax H3 licence on it)."""
    d = tsvc.job_dir(root, job)
    try:
        return tsvc.read_meta(d).get("kind") != KIND
    except Exception:
        return False


def new_mesh_job(root, picture, detail=None, seed=None):
    """Store the picture and freeze the settings; returns the job id. Nothing runs yet. Everything is checked before anything
    is stored. No country is recorded: TRELLIS.2 has no country limit. The paid run uses the "swap" stage."""
    s = normalize_mesh(detail, seed)
    png = read_mesh_picture(picture)
    job = uuid.uuid4().hex[:16]
    d = Path(root) / job
    d.mkdir(parents=True)
    try:
        (d / "picture.png").write_bytes(png)
        tsvc.write_meta(d, {"job": job, "created": time.time(), "kind": KIND, "engine": MESH_ENGINE, "task": MESH_TASK,
                            "request": s, "clips": 1, "check": {"state": "idle"},
                            "swap": {"state": "idle", "attempts": 0}, "faces": dict(IDLE_FACES)})
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return job


def start_mesh(root, job):
    """Queue the paid mesh run. One press = one run: only a fresh job can be queued."""
    d, meta = _h3_meta(root, job)
    if not is_mesh(meta):
        raise JobError("This is not a 3D model job.", 409)
    if meta["swap"].get("state", "idle") != "idle":
        raise JobError("This 3D model was already started.", 409)
    tsvc.set_stage(d, "swap", state="queued", message=None, attempts=1, resume=False, started=time.time())


def mesh_graph_for(root, job):
    """The exact graph the mesh run submits (also saved as graph_swap.json), with the picture copied to comfy_in/."""
    d, meta = _h3_meta(root, job)
    if not is_mesh(meta):
        raise JobError("This is not a 3D model job.", 409)
    inp = d / IN_DIR
    inp.mkdir(exist_ok=True)
    shutil.copyfile(d / "picture.png", inp / "picture.png")
    g = mesh_graph(meta["request"], "picture.png")
    (d / "graph_swap.json").write_text(json.dumps(g, indent=1))
    return g


def new_scan_job(root, mode, quality, pictures):
    """Store the already checked pictures (scan_core.read_photo_zip / read_image) and freeze the settings; returns the job
    id. Nothing runs yet. No country is recorded: a scan has no country limit. The paid run uses the "swap" stage."""
    job = uuid.uuid4().hex[:16]
    d = Path(root) / job
    (d / SCAN_DIR).mkdir(parents=True)
    try:
        for i, data in enumerate(pictures):
            (d / SCAN_DIR / f"{i:04d}.jpg").write_bytes(data)
        tsvc.write_meta(d, {"job": job, "created": time.time(), "kind": KIND, "engine": "mapanything", "task": SCAN_TASK,
                            "request": {"mode": mode, "quality": quality, "photos": len(pictures)}, "clips": 1,
                            "check": {"state": "idle"}, "swap": {"state": "idle", "attempts": 0},
                            "faces": dict(IDLE_FACES)})
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return job


def start_scan(root, job):
    """Queue the paid scan run. One press = one run: only a fresh job can be queued."""
    d, meta = _h3_meta(root, job)
    if not is_scan(meta):
        raise JobError("This is not a 3D scan job.", 409)
    if meta["swap"].get("state", "idle") != "idle":
        raise JobError("This 3D scan was already started.", 409)
    tsvc.set_stage(d, "swap", state="queued", message=None, step="Waiting for a graphics card", attempts=1, resume=False,
                   started=time.time())


def scan_job_inputs(root, job):
    """(settings, [photo paths]) of a scan job."""
    d, meta = _h3_meta(root, job)
    if not is_scan(meta):
        raise JobError("This is not a 3D scan job.", 409)
    return dict(meta["request"]), sorted((d / SCAN_DIR).glob("*.jpg"))


def scan_step(root, job, text):
    """The plain line GET /status shows while the run is on."""
    d, _ = _h3_meta(root, job)
    tsvc.set_stage(d, "swap", step=text)


def finish_scan(root, job, ply, spz, summary):
    """Store the results (.ply, and .spz unless it could not be written), scan.json, and mark the run finished. The photos
    are deleted: nothing reads them again."""
    d, _ = _h3_meta(root, job)
    (d / SCAN_PLY).write_bytes(ply)
    if spz is not None:
        (d / SCAN_SPZ).write_bytes(spz)
    (d / SCAN_SUMMARY).write_text(json.dumps(summary))
    shutil.rmtree(d / SCAN_DIR, ignore_errors=True)
    tsvc.set_stage(d, "swap", state=DONE["swap"], message=None, step=None)


def scan_result(root, job, wanted=None):
    """(path, "spz" | "ply"): the .spz when there is one, else the .ply; `wanted` = "ply" asks for the .ply."""
    d, meta = _h3_meta(root, job)
    if not is_scan(meta):
        raise JobError("This is not a 3D scan job.", 409)
    if (meta.get("swap") or {}).get("state") != DONE["swap"]:
        raise JobError("The swap result is not ready yet.", 409)
    for fmt, name in (("spz", SCAN_SPZ), ("ply", SCAN_PLY)):
        if (wanted or fmt) == fmt and (d / name).is_file():
            return d / name, fmt
    raise JobError("The swap result is not ready yet.", 409)


def new_motion_job(root, settings):
    """Store the already checked settings (motion_core.normalize) and return the job id. No seed = a random one, so pressing
    again gives a new take. Nothing runs yet. No country is recorded: a movement has no country limit. The paid run uses the
    "swap" stage."""
    job = uuid.uuid4().hex[:16]
    d = Path(root) / job
    d.mkdir(parents=True)
    try:
        request = {**settings, "seed": _seed(settings["seed"])}
        tsvc.write_meta(d, {"job": job, "created": time.time(), "kind": KIND, "engine": MOTION_ENGINE, "task": MOTION_TASK,
                            "request": request, "clips": 1, "check": {"state": "idle"},
                            "swap": {"state": "idle", "attempts": 0}, "faces": dict(IDLE_FACES)})
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return job


def start_motion(root, job):
    """Queue the paid movement run. One press = one run: only a fresh job can be queued."""
    d, meta = _h3_meta(root, job)
    if not is_motion(meta):
        raise JobError("This is not a movement job.", 409)
    if meta["swap"].get("state", "idle") != "idle":
        raise JobError("This movement was already started.", 409)
    tsvc.set_stage(d, "swap", state="queued", message=None, step="Waiting for a graphics card", attempts=1, resume=False,
                   started=time.time())


def motion_job_inputs(root, job):
    """The frozen settings of a movement job."""
    d, meta = _h3_meta(root, job)
    if not is_motion(meta):
        raise JobError("This is not a movement job.", 409)
    return dict(meta["request"])


def motion_step(root, job, text):
    """The plain line GET /status shows while the run is on."""
    d, _ = _h3_meta(root, job)
    tsvc.set_stage(d, "swap", step=text)


def finish_motion(root, job, data, summary):
    """Store the result JSON (bytes) and its summary, and mark the run finished."""
    d, _ = _h3_meta(root, job)
    (d / MOTION_FILE).write_bytes(data)
    (d / MOTION_SUMMARY).write_text(json.dumps(summary))
    tsvc.set_stage(d, "swap", state=DONE["swap"], message=None, step=None)


def motion_result(root, job):
    d, meta = _h3_meta(root, job)
    if not is_motion(meta):
        raise JobError("This is not a movement job.", 409)
    if (meta.get("swap") or {}).get("state") != DONE["swap"] or not (d / MOTION_FILE).is_file():
        raise JobError("The movement is not ready yet.", 409)
    return d / MOTION_FILE


def new_lips_job(root, video, video_name, audio, audio_name, consent, measure, seed=None):
    """Store one video and one voice and freeze the settings; returns the job id. Nothing runs yet, and nothing stays stored
    when anything is refused. `measure(path)` = lips_core.measure."""
    if consent != "yes":
        raise JobError(lips_core.CONSENT_ERROR)
    s = {"seed": _seed(seed)}
    vext = lips_core.extension(video_name, lips_core.VIDEO_EXTS, "video")
    aext = lips_core.extension(audio_name, lips_core.AUDIO_EXTS, "voice")
    if not video or not audio:
        raise JobError("Send a video and a voice.")
    if len(video) > lips_core.MAX_VIDEO_BYTES or len(audio) > lips_core.MAX_AUDIO_BYTES:
        raise JobError("That upload is too big: 60 MB for the video, 20 MB for the voice.", 413)
    job = uuid.uuid4().hex[:16]
    d = Path(root) / job
    d.mkdir(parents=True)
    try:
        (d / ("in_video" + vext)).write_bytes(video)
        (d / ("in_voice" + aext)).write_bytes(audio)
        try:
            seen, heard = measure(d / ("in_video" + vext)), measure(d / ("in_voice" + aext))
        except Exception:
            raise JobError("The video or the voice could not be read. Record it again.")
        s.update(seconds=lips_core.check_media(seen, heard), video_seconds=round(float(seen["duration"]), 2),
                 video="in_video" + vext, voice="in_voice" + aext)
        tsvc.write_meta(d, {"job": job, "created": time.time(), "kind": KIND, "engine": "tbdub", "task": LIPS_TASK,
                            "consent": "yes", "request": s, "clips": 1, "check": {"state": "idle"},
                            "swap": {"state": "idle", "attempts": 0}, "faces": dict(IDLE_FACES)})
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return job


def start_lips(root, job):
    """Queue the face check (CPU). One press = one run: only a fresh job can be queued. The paid step is queued by
    lips_face_ok, never by a request."""
    d, meta = _h3_meta(root, job)
    if not is_lips(meta):
        raise JobError("This is not a new-words job.", 409)
    if meta["check"].get("state", "idle") != "idle" or meta["swap"].get("state", "idle") != "idle":
        raise JobError("This video was already started.", 409)
    tsvc.set_stage(d, "check", state="queued", message=None, started=time.time())


def lips_job_inputs(root, job):
    """(job folder, settings) of a new-words job."""
    d, meta = _h3_meta(root, job)
    if not is_lips(meta):
        raise JobError("This is not a new-words job.", 409)
    return d, dict(meta["request"])


def lips_face_ok(root, job, verdict):
    """The face is good: remember what was measured and queue the paid step."""
    d, _ = lips_job_inputs(root, job)
    tsvc.set_stage(d, "check", state=DONE["check"], message=None, face=verdict)
    tsvc.set_stage(d, "swap", state="queued", message=None, attempts=1, resume=False, started=time.time())


def lips_no_face(root, job, message):
    """Refused before any graphics card: both steps say why, and the uploads are deleted."""
    fail(root, job, "check", message)
    fail(root, job, "swap", message)
    lips_clean(root, job)


def lips_clean(root, job):
    """Everything but the result and the record goes: the person's own video and voice are not kept."""
    d, _ = _h3_meta(root, job)
    for p in d.iterdir():
        if p.name.startswith(("in_", "lips_")):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)


def new_film_job(root, start, end, prompt, resolution=None, length=None, seed=None, recipe=None):
    """Store the picture(s) and freeze the settings; returns the job id. Nothing runs yet. `start` / `end` are the uploaded
    bytes (end may be None). Everything is checked before anything is stored. The paid run uses the "swap" stage, so status,
    result and delete work as for a swap."""
    s = normalize_film(prompt, resolution, length, seed, recipe)
    start_png, w, h = read_picture(start, "start")
    end_png = read_picture(end, "end")[0] if end is not None else None
    s["width"], s["height"] = film_size(w, h, s["resolution"])
    s["frames"] = film_frames(s["length"])
    s["end_picture"] = end_png is not None
    job = uuid.uuid4().hex[:16]
    d = Path(root) / job
    d.mkdir(parents=True)
    try:
        (d / "start.png").write_bytes(start_png)
        if end_png is not None:
            (d / "end.png").write_bytes(end_png)
        tsvc.write_meta(d, {"job": job, "created": time.time(), "kind": KIND, "engine": "minimax-h3", "task": "film",
                            "request": s, "clips": 1, "check": {"state": "idle"},
                            "swap": {"state": "idle", "attempts": 0}, "faces": dict(IDLE_FACES)})
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return job


def check_guide_fields(prompt, pictures, resolution=None, seed=None):
    """The text fields of a guide clip job and the number of pictures, before any file is read. Returns the settings."""
    s = normalize_film(prompt, resolution, None, seed)
    if not 1 <= pictures <= GUIDE_MAX_PICTURES:
        raise JobError(f"Add 1 to {GUIDE_MAX_PICTURES} pictures with the guide clip.")
    if s["resolution"] not in GUIDE_RESOLUTIONS:
        raise JobError("With a guide clip the resolution must be one of " + ", ".join(GUIDE_RESOLUTIONS) + ".")
    s["prompt"] = normalize_guide_prompt(s["prompt"], pictures)
    return s


def new_guide_job(root, guide, pictures, prompt, resolution=None, seed=None, probe=None):
    """A film job made from a guide clip and 1 to 9 pictures (uploaded bytes, in order). Everything is checked before anything
    is stored. The clip is as long as the guide."""
    s = check_guide_fields(prompt, len(pictures), resolution, seed)
    pngs = [read_picture(p, f"number {i}")[0] for i, p in enumerate(pictures, 1)]
    with tempfile.TemporaryDirectory() as tmp:
        clip, s["width"], s["height"], s["frames"] = read_guide(guide, s["resolution"], tmp, probe)
        s.update(length=round(s["frames"] / FPS, 3), end_picture=False, guide=True, pictures=len(pngs), steps=GUIDE_STEPS)
        job = uuid.uuid4().hex[:16]
        d = Path(root) / job
        d.mkdir(parents=True)
        try:
            shutil.copyfile(clip, d / "guide.mp4")
            for i, png in enumerate(pngs, 1):
                (d / f"picture_{i}.png").write_bytes(png)
            tsvc.write_meta(d, {"job": job, "created": time.time(), "kind": KIND, "engine": "minimax-h3", "task": "film",
                                "request": s, "clips": 1, "check": {"state": "idle"},
                                "swap": {"state": "idle", "attempts": 0}, "faces": dict(IDLE_FACES)})
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
    return job


def is_guide(meta):
    """A film job made from a guide clip."""
    return is_film(meta) and bool((meta.get("request") or {}).get("guide"))


def is_guide_job(root, job):
    return is_guide(_h3_meta(root, job)[1])


def start_film(root, job):
    """Queue the paid film run. One press = one run: only a fresh job can be queued."""
    d, meta = _h3_meta(root, job)
    if not is_film(meta):
        raise JobError("This is not a film clip job.", 409)
    if meta["swap"].get("state", "idle") != "idle":
        raise JobError("This film clip was already started.", 409)
    tsvc.set_stage(d, "swap", state="queued", message=None, attempts=1, resume=False, started=time.time())


def film_graph_for(root, job):
    """The exact graph the film run submits (also saved as graph_swap.json), with the pictures copied to comfy_in/."""
    d, meta = _h3_meta(root, job)
    if not is_film(meta):
        raise JobError("This is not a film clip job.", 409)
    inp = d / IN_DIR
    inp.mkdir(exist_ok=True)
    guide = is_guide(meta)
    if guide:
        names = ["guide.mp4"] + [f"picture_{i}.png" for i in range(1, meta["request"]["pictures"] + 1)]
    else:
        names = ["start.png"] + (["end.png"] if meta["request"]["end_picture"] else [])
    for name in names:
        shutil.copyfile(d / name, inp / name)
    if guide:
        g = guide_graph(meta["request"], names[0], names[1:])
    else:
        g = film_graph(meta["request"], "start.png", "end.png" if meta["request"]["end_picture"] else None)
    (d / "graph_swap.json").write_text(json.dumps(g, indent=1))
    return g


def start_check(root, job):
    """Queue the mask check (cheap, SAM only). May run again any time the swap is not running."""
    d, meta = _h3_meta(root, job)
    refuse_one_shot(meta)
    if meta["check"].get("state") in ACTIVE["check"]:
        raise JobError("The mask check is already running.", 409)
    if meta["swap"].get("state") in ACTIVE["swap"]:
        raise JobError("The swap is running. Wait for it to finish.", 409)
    tsvc.set_stage(d, "check", state="queued", message=None, started=time.time())


def start_swap(root, job, require_check=True):
    """Queue the paid swap. Allowed from "idle" (first run) or "error" (a RESUME: the same job keeps its comfy_out folder,
    so the Context Loop continues from the last finished clip). Refused while running or once done (no double billing).
    Returns True when this is a resume."""
    d, meta = _h3_meta(root, job)
    refuse_one_shot(meta)
    state = meta["swap"].get("state", "idle")
    if state in ACTIVE["swap"]:
        raise JobError("The swap is already running for this clip.", 409)
    if state == "done":
        raise JobError("This clip is already swapped. Start a new job to swap again.", 409)
    if require_check and meta["check"].get("state") != "ready":
        raise JobError("Check the mask first: the swap needs it.", 409)
    attempts = int(meta["swap"].get("attempts", 0))
    resume = state == "error" and attempts > 0
    tsvc.set_stage(d, "swap", state="queued", message=None, attempts=attempts + 1, resume=resume, started=time.time())
    return resume


def check_faces_start(root, job, mode=DEFAULT_FACE_STYLE):
    """Every rule start_faces applies, without writing anything (the web API checks these before the model files).
    Returns (job folder, normalised mode, current faces stage)."""
    if mode is None or mode == "":
        mode = DEFAULT_FACE_STYLE
    if not isinstance(mode, str) or mode not in FACE_STYLES:
        raise JobError("Mode must be photo (Match the photo) or mouth (Follow the mouth).")
    d, meta = _h3_meta(root, job)
    refuse_one_shot(meta)
    if meta["swap"].get("state") != "done":
        raise JobError("Fix faces works on the finished swap. Wait for the swap to finish.", 409)
    faces = meta.get("faces") or dict(IDLE_FACES)
    state = faces.get("state", "idle")
    if state in ACTIVE["faces"]:
        raise JobError("Fix faces is already running for this clip.", 409)
    if state == "done":
        raise JobError("The faces of this clip are already fixed. Start a new job to fix them again.", 409)
    return d, mode, faces


def job_model(meta):
    """The H3 model a job was made with. Jobs made before the choice existed have none: the original (ref2va)."""
    return normalize_model(meta.get("model"))


def faces_model(root, job, value=None):
    """The model Fix faces will load: the one given (allow-listed, else 400) or, by default, the swap's own."""
    _, meta = _h3_meta(root, job)
    return job_model(meta) if value is None or value == "" else normalize_model(value)


def stage_model(root, job, stage):
    """The model a stage loads (the mask check loads none, so it reads as the job's model)."""
    _, meta = _h3_meta(root, job)
    if stage == "faces":
        return normalize_model((meta.get("faces") or {}).get("model") or job_model(meta))
    return job_model(meta)


def start_faces(root, job, mode=DEFAULT_FACE_STYLE, model=None):
    """Queue the optional paid Fix faces step on the finished swap. Allowed from "idle" or after an "error" (it then runs
    again from the start: there are no checkpoints). Refused before the swap is done, while queued or running, and once done
    (no double billing). `mode` is "photo" (Match the photo) or "mouth" (Follow the mouth). `model`: None = the swap's model.
    Returns True when it is a retry."""
    d, mode, faces = check_faces_start(root, job, mode)
    model = faces_model(root, job, model)
    state, attempts = faces.get("state", "idle"), int(faces.get("attempts", 0))
    retry = state == "error" and attempts > 0
    tsvc.set_stage(d, "faces", state="queued", message=None, mode=mode, model=model, attempts=attempts + 1, resume=retry,
                   started=time.time())
    return retry


def begin(root, job, stage):
    """The GPU function picked the job up."""
    d, meta = _h3_meta(root, job)
    if (meta.get(stage) or {}).get("state") != "queued":
        raise JobError(f"The {stage} step is not queued.", 409)
    tsvc.set_stage(d, stage, state="running" if stage == "check" else "generating")


def stage_file(meta, stage):
    """The result's file name in the job folder."""
    return MESH_FILE if is_mesh(meta) and stage == "swap" else FILES[stage]


def finish(root, job, stage, produced):
    """Store the file ComfyUI made as check.mp4 / h3.mp4 / faces.mp4 in the job folder and mark the stage finished."""
    d, meta = _h3_meta(root, job)
    name = stage_file(meta, stage)
    tmp = d / (name + ".tmp")
    shutil.copyfile(produced, tmp)
    tmp.replace(d / name)
    tsvc.set_stage(d, stage, state=DONE[stage], file=name,
                   bytes=(d / name).stat().st_size, finished=time.time())


def fail(root, job, stage, message):
    """`message` must be safe to show (no paths, no internals)."""
    d, _ = _h3_meta(root, job)
    tsvc.set_stage(d, stage, state="error", message=message)


def _expire_stuck(d, meta, now):
    for stage, active in ACTIVE.items():
        st = meta.get(stage) or {}
        limit, message = STUCK_AFTER_SECONDS[stage], STUCK_MESSAGE[stage]
        if is_film(meta) and stage == "swap":
            limit, message = FILM_CAP_MINUTES * 60 + 300, FILM_STUCK_MESSAGE
        if is_mesh(meta) and stage == "swap":
            limit, message = MESH_CAP_MINUTES * 60 + 300, MESH_STUCK_MESSAGE
        if is_scan(meta) and stage == "swap":
            limit, message = SCAN_CAP_MINUTES * 60 + 300, SCAN_STUCK_MESSAGE
        if is_motion(meta) and stage == "swap":
            limit, message = MOTION_CAP_MINUTES * 60 + 300, MOTION_STUCK_MESSAGE
        if is_lips(meta) and stage != "faces":
            limit = (LIPS_CAP_MINUTES if stage == "swap" else LIPS_CHECK_MINUTES) * 60 + 300
            message = LIPS_STUCK_MESSAGE
        if st.get("state") in active and now - (st.get("at") or meta["created"]) > limit:
            meta = tsvc.set_stage(d, stage, state="error", message=message)
    return meta


def status(root, job, now=None):
    d, _ = _h3_meta(root, job)
    m = _expire_stuck(d, tsvc.read_meta(d), time.time() if now is None else now)
    extra = {}
    if is_motion(m):
        kind, model, label = "motion", MOTION_MODEL, MOTION_MODEL_LABEL
        try:
            extra["motion"] = json.loads((d / MOTION_SUMMARY).read_text())
        except (OSError, ValueError):
            extra["motion"] = None
    elif is_scan(m):
        kind, model, label = "scan", SCAN_MODEL, SCAN_MODEL_LABEL
        try:
            extra["scan"] = json.loads((d / SCAN_SUMMARY).read_text())
        except (OSError, ValueError):
            extra["scan"] = None
    elif is_lips(m):
        kind, model, label = "lips", LIPS_MODEL, LIPS_MODEL_LABEL
    elif is_mesh(m):
        kind, model, label = "mesh", MESH_MODEL, MESH_MODEL_LABEL
    elif is_film(m):
        kind, model, label = "film", GUIDE_MODEL if is_guide(m) else FILM_MODEL, FILM_MODEL_LABEL
        if "speeds" in m:                              # a finished speed test
            extra.update(speeds=m["speeds"], sparse_ran=m.get("sparse_ran"))
    else:
        kind, model, label = "swap", job_model(m), model_label(job_model(m))
    return {**extra, "job": job, "kind": kind, "engine": m.get("engine"), "model": model, "model_label": label,
            "check": m["check"], "swap": m["swap"],
            "faces": m.get("faces") or dict(IDLE_FACES), "request": m["request"],
            "clips": m.get("clips"), "expires_at": m["created"] + tsvc.JOB_TTL_SECONDS,
            **({"quality": m.get("quality")} if kind == "mesh" else {})}


def result_path(root, job, stage):
    d, meta = _h3_meta(root, job)
    name = stage_file(meta, stage)
    if (meta.get(stage) or {}).get("state") != DONE[stage] or not (d / name).exists():
        raise JobError(f"The {stage} result is not ready yet.", 409)
    return d / name


def stage_inputs(d, meta):
    """Copy the uploads into the job's ComfyUI input folder. Returns (video_name, picture_name) as the loaders see them."""
    inp = Path(d) / IN_DIR
    inp.mkdir(exist_ok=True)
    video_name, picture_name = "source.mp4", "picture" + Path(meta["ref"]).suffix
    for src, dst in ((VIDEO_NAME, video_name), (meta["ref"], picture_name)):
        if not (inp / dst).exists() or (inp / dst).stat().st_size != (Path(d) / src).stat().st_size:
            shutil.copyfile(Path(d) / src, inp / dst)
    return video_name, picture_name


def stage_swapped(d):
    """Copy the finished swap (h3.mp4) into the ComfyUI input folder for Fix faces. Returns its name there."""
    src, dst = Path(d) / SWAP_FILE, Path(d) / IN_DIR / SWAPPED_INPUT
    if not src.is_file():
        raise JobError("The swap result is missing.", 409)
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        shutil.copyfile(src, dst)
    return SWAPPED_INPUT


def graph_for(root, job, stage):
    """The exact graph a stage submits, also saved as graph_<stage>.json in the job folder for debugging. Fix faces reads
    the finished swap and the same photo, with the job's seed and the mode chosen when it was queued."""
    d, meta = _h3_meta(root, job)
    video_name, picture_name = stage_inputs(d, meta)
    s = meta["request"]
    if stage == "faces":
        g = face_graph((meta.get("faces") or {}).get("mode", DEFAULT_FACE_STYLE), s["seed"], stage_swapped(d), picture_name,
                       model=stage_model(root, job, "faces"))
    elif stage == "check":
        g = check_graph(s, video_name)
    else:
        g = swap_graph(s, video_name, picture_name, model=job_model(meta))
    (d / f"graph_{stage}.json").write_text(json.dumps(g, indent=1))
    return g


# ---------------------------------------------------------------- ComfyUI results

def history_state(entry):
    """"running" | "success" | "error" for one /history/<prompt_id> entry (None = not in history yet)."""
    if not entry:
        return "running"
    st = entry.get("status") or {}
    if st.get("status_str") == "error":
        return "error"
    if st.get("completed") or st.get("status_str") == "success":
        return "success"
    return "running"


def history_error(entry):
    """A short reason from an errored history entry (for logs only; never shown to the user as is)."""
    for msg in (entry.get("status") or {}).get("messages") or []:
        if isinstance(msg, list) and len(msg) == 2 and msg[0] == "execution_error":
            info = msg[1] or {}
            return f"{info.get('node_type', '?')} ({info.get('node_id', '?')}): {info.get('exception_message', '')}"[:500]
    return "ComfyUI reported an error."


def output_files(entry, node_id, folders):
    """Files a node reported in its history outputs ("images" / "gifs" / "videos" lists of {filename, subfolder, type}),
    resolved against `folders` = {"output": Path, "temp": Path}. Only existing files inside those folders are returned."""
    out = []
    for items in ((entry or {}).get("outputs") or {}).get(str(node_id), {}).values():
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict) or "filename" not in it:
                continue
            base = Path(folders.get(it.get("type", "output"), folders["output"])).resolve()
            p = (base / (it.get("subfolder") or "") / it["filename"]).resolve()
            if base in p.parents and p.is_file():
                out.append(p)
    return out


def newest_mp4(folder, since=0.0, suffix=".mp4"):
    """Fallback when a node does not report its file: the newest .mp4 (or `suffix`) under `folder` written after `since`."""
    folder = Path(folder)
    cands = [p for p in folder.rglob("*" + suffix) if p.stat().st_mtime >= since] if folder.is_dir() else []
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def models_missing(models_dir, stage, model=DEFAULT_MODEL):
    """Model files a stage needs that are not in the models Volume yet: ["folder/file", ...]. `model` picks the H3 diffusion
    file (the original by default)."""
    return [f"{m['folder']}/{m['file']}" for m in model_files(model)
            if stage in m["for"] and not (Path(models_dir) / m["folder"] / m["file"]).is_file()]


def resolve_sources(overrides=None):
    """Download sources per model file: MODEL_SOURCES with `overrides` ({file: {"repo_id", "path_in_repo"?, "revision"?}})
    on top. Raises listing every file that still has no source: nothing is guessed."""
    src = dict(MODEL_SOURCES)
    for k, v in (overrides or {}).items():
        if k not in src:
            raise ValueError(f"Unknown model file: {k}")
        if not isinstance(v, dict) or not isinstance(v.get("repo_id"), str) or "/" not in v["repo_id"]:
            raise ValueError(f"Source for {k} needs a repo_id like owner/name.")
        src[k] = {"repo_id": v["repo_id"], "path_in_repo": v.get("path_in_repo") or k, "revision": v.get("revision")}
    missing = [k for k, v in src.items() if not v]
    if missing:
        raise ValueError("No verified download source for: " + ", ".join(missing)
                         + ". Pass them with --sources (see docs/H3.md); they are not guessed.")
    return src


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_download(path, source):
    """Raise (and delete the file) when a downloaded file does not match the size / sha256 its source records."""
    path = Path(path)
    want_size, want_sha = source.get("size"), source.get("sha256")
    if want_size is not None and path.stat().st_size != want_size:
        path.unlink(missing_ok=True)
        raise ValueError(f"{path.name}: downloaded size does not match the verified source.")
    if want_sha and sha256_of(path) != want_sha:
        path.unlink(missing_ok=True)
        raise ValueError(f"{path.name}: sha256 does not match the verified source.")


def download_url(source, dest_dir, name, opener=None):
    """Download a built-in URL source (an official host only, with a recorded sha256) into dest_dir/name; checked after.
    `opener(url)` returns a file-like response (urllib.request.urlopen by default; a fake in tests)."""
    from urllib.parse import urlparse
    url = source.get("url") or ""
    parts = urlparse(url)
    if parts.scheme != "https" or parts.hostname not in OFFICIAL_URL_HOSTS or not source.get("sha256"):
        raise ValueError(f"{name}: a URL source must be https on an official host and carry a sha256.")
    if opener is None:
        import urllib.request
        opener = lambda u: urllib.request.urlopen(u, timeout=60)  # noqa: E731
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / name
    with opener(url) as r, open(out, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    verify_download(out, source)
    return out


FETCH_FLAG = ".h3-fetch-started"            # in the models Volume root while h3_app.fetch_models runs
FETCH_STALE_SECONDS = 4 * 3600 + 300        # fetch_models' Modal timeout plus a margin: a flag older than this is a dead fetch


def weights_state(models_dir, now=None, stale=FETCH_STALE_SECONDS, stages=("swap", "check"), model=DEFAULT_MODEL):
    """"ready" | "downloading" | "missing" for the H3 model files (the web API's /health and /setup).
    ready = no file is missing for any of `stages` (models_missing; the swap and the check by default, so the optional
    Fix faces files never hold up a swap; POST /fixfaces asks with stages=("faces",)). downloading = files are missing but a fetch wrote its
    start flag less than `stale` seconds ago. Anything else (no flag, unreadable flag, a fetch that died) is missing,
    so /setup can start the fetch again; files already on the Volume are not downloaded twice. `model` = which H3 diffusion
    file counts (the original by default, so a missing hybrid never holds up an original-model swap)."""
    if not any(models_missing(models_dir, st, model) for st in stages):
        return "ready"
    return "downloading" if fetch_running(models_dir, now, stale) else "missing"


def fetch_running(models_dir, now=None, stale=FETCH_STALE_SECONDS, name=FETCH_FLAG):
    """True while a fetch holds a start flag younger than `stale` seconds."""
    flag = Path(models_dir) / name
    if flag.is_file():
        now = time.time() if now is None else now
        try:
            started = float(flag.read_text())
        except (OSError, ValueError):
            started = flag.stat().st_mtime
        return 0 <= now - started < stale
    return False
