"""Syok Swap H3: openjutsu's 'Simple' swap, 'Check mask' and optional 'Fix faces' run headlessly in ComfyUI on the user's own
Modal account.

Modal app "syok-swap-h3" with its own two Volumes. Deployed and live-tested (21 Nov 2026, 6 s at 480p); see docs/H3.md
for what is measured and what is not. The web endpoint (web(), h3_api.py) is the one the Syok router calls.

    modal run h3_app.py::fetch                                 # once: model files into the syok-h3-models Volume (see docs);
                                                               # also the two hybrid H3 models (--models "" to skip them)
    modal run h3_app.py::sizes [--sha]                         # free: every model file's size (+ hybrid sha256), Volume total
    modal run h3_app.py::health                                # free: the weights states /health reports, per model
    modal run h3_app.py::new --video v.mp4 --photo p.png --consent yes [--margin normal --start 0 --length 6 --seed 0 --resolution 480p --model ref2va]
    modal run h3_app.py::check --job <id> [--out check.mp4]    # small GPU: SAM 3.1 mask preview (cyan = regenerated)
    modal run h3_app.py::swap  --job <id> [--out h3.mp4]       # big GPU, the paid step; run it again after an error to RESUME
    modal run h3_app.py::fixfaces --job <id> [--mode photo|mouth] [--out faces.mp4]   # OPTIONAL paid step on the finished swap
    modal run h3_app.py::status --job <id>

Film clips (POST /film -> film_job): start picture, optional end picture and a sentence -> a clip with MiniMax H3's
first-and-last-frame model, or a guide clip and 1 to 9 pictures -> a clip with its reference model, on the swap's GPU. `fetch` downloads its two files too (--no-film to skip them).

3D models (POST /mesh -> mesh_job): one picture -> one textured .glb with TRELLIS.2 (ComfyUI's own nodes), on the swap's GPU
type. `fetch` downloads its files too (--no-mesh to skip them).

3D scans (POST /scan -> scan_job): a zip of photos, or one picture -> a Gaussian splat (.spz and .ply) with MapAnything
(facebook/map-anything-apache) and gsplat, in its OWN image (scan_image; the ComfyUI image is not used). `fetch` downloads
its weights too (--no-scan to skip them).

Movements (POST /motion -> motion_job): one to five sentences, and optionally a walking path -> a person's movement (JSON)
with NVIDIA Kimodo and a small Qwen3 text reader, in its OWN image (motion_image). `fetch` downloads its weights too (about
2.4 GB, --no-motion to skip them); POST /motion also starts that download when they are missing.

New words on a video (POST /lips -> lips_check on a CPU, then lips_job): a video of one person and a voice -> the same video
with the mouth redrawn to the voice, by TBDub (Apache-2.0) in its OWN image (lips_image). `fetch` downloads its weights too
(about 15 GB, --no-lips to skip them); POST /lips also starts that download when they are missing.

Settings chosen at deploy/run time through environment variables (read where `modal deploy` / `modal run` runs):
    SYOK_H3_GPU          GPU for the swap (default "L40S"; openjutsu was only tested on a 16 GB RTX 4060 Ti + 64 GB RAM)
    SYOK_H3_CHECK_GPU    GPU for the mask check (default "L4")
    SYOK_H3_FACES_GPU    GPU for Fix faces (default: the swap's GPU, see faces_job)
    SYOK_H3_FACES_MINUTES  hard cap on one Fix faces run (default 120)
    SYOK_H3_FILM_MINUTES   hard cap on one film clip run (default 60)
    SYOK_H3_MESH_MINUTES   hard cap on one 3D model run (default 45)
    SYOK_H3_SCAN_GPU     GPU for 3D scans (default: the swap's GPU, L40S). The hard cap on one scan run is 45 minutes, fixed.
    SYOK_H3_MOTION_GPU   GPU for movements (default "L4"; not measured yet). The hard cap on one run is 10 minutes, fixed.
    SYOK_H3_LIPS_GPU     GPU for new words on a video (default: the swap's GPU, L40S; about 28 GB are used)
    SYOK_H3_REGION       optional Modal region(s), comma separated, e.g. "ap" or "ap-southeast". Unset = no pin (Modal picks).
                         Modal bills a region pin at 1.15x (broad, e.g. "ap") or 1.75x (narrow, e.g. "ap-southeast") of the
                         base price, and whether the user's Modal plan may pin a region at all is NOT verified: see docs/H3.md.
    SYOK_H3_HF_SECRET    optional name of a Modal Secret holding HF_TOKEN, only if a model repo turns out to be gated.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import modal

HERE = Path(__file__).parent

# ComfyUI core: openjutsu needs 0.41.2 or newer (README "Requirements"). Pinned to that documented minimum; tag verified to exist
# (refs/tags/v0.41.2 = b53f77a74e21091cbdebfdf7b85fc80326932646 on 21 Nov 2026).
COMFYUI_REPO = "https://github.com/Comfy-Org/ComfyUI.git"
COMFYUI_REF = "b53f77a74e21091cbdebfdf7b85fc80326932646"   # v0.41.2

# Only the packs the Simple, Check mask and Fix faces workflows need (openjutsu CUSTOM_NODES_REPORT.md section 1). Revisions:
#   recorded in CUSTOM_NODES_REPORT.md section 4 as a commit: Fantastic PromptBuilder 01b6d8d (1.8.1), VideoHelperSuite 115de7a (1.7.9)
#   recorded only as a version, resolved here to the commit whose pyproject.toml first carries that version:
#       Context Loop 0.7.3 -> 293ed6b, KJNodes 1.5.2 -> d3cfe21
#   NOT recorded (TODO): comfyui-h3-oneclick-swap -> pinned to its HEAD as seen on 21 Nov 2026 (e44a56e), not a tested revision
#       (it has H3FaceChunks / H3FaceJoin, the Fix faces chunk nodes, with every input face.api.json sets)
#   Fix faces only (added 21 Nov 2026):
#       H3-FaceRefine: recorded in the report as 1.0.0 (79a97ce). Its H3FaceTrackCrop / H3FaceMaskSAM / H3FaceStitch take
#           exactly the inputs face.api.json sets (1.1.x adds more track inputs); checked against the source at that commit.
#       Impact Pack (SAMLoader only): recorded as 8.28.3 only, resolved to the commit that set version 8.28.3 (5bed9d5).
PACKS = [
    ("ComfyUI-MiniMaxH3-Context-Loop", "https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop.git",
     "293ed6b6255ff684598302090f1411a4a1eb5648"),
    ("ComfyUI-Fantastic-MiniMaxH3-PromptBuilder", "https://github.com/Adudeguyman/ComfyUI-Fantastic-MiniMaxH3-PromptBuilder.git",
     "01b6d8d91180c6994840e34312a65febe02cc4f5"),
    ("ComfyUI-KJNodes", "https://github.com/kijai/ComfyUI-KJNodes.git", "d3cfe21625e5170126ce06fbfcfe1d88108688c3"),
    ("ComfyUI-VideoHelperSuite", "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
     "115de7a9d9e34410cffb9ecfd268e993b11a50fb"),
    ("comfyui-h3-oneclick-swap", "https://github.com/D3voz/comfyui-h3-oneclick-swap.git",
     "e44a56e92920000e675d14be484aea0d7498d63e"),
    ("ComfyUI-H3-FaceRefine", "https://github.com/Carasibana/ComfyUI-H3-FaceRefine.git",
     "79a97ce5ee4b393ce26313bd1280b706fe8b4f2c"),
    ("ComfyUI-Impact-Pack", "https://github.com/ltdrdata/ComfyUI-Impact-Pack.git",
     "5bed9d5545ef430406a5d6d7233e5c0a5e75051a"),
]
# InsightFace for H3-FaceRefine's identity tracking, installed BEFORE the packs so the pack's unpinned "insightface" line is
# already satisfied: 0.7.3 is the long-standing release with the FaceAnalysis(name, root, allowed_modules, providers) API the
# pack calls (it builds a small C extension, hence build-essential). onnxruntime (CPU) runs it; the pack asks for CUDA first
# and onnxruntime falls back to CPU, which only slows the few frames where identity is checked.
FACE_PIP = ("insightface==0.7.3", "onnxruntime")
# ComfyUI has no `ultralytics` model folder of its own (Impact Subpack would add one). This file registers models/ultralytics
# on the models Volume, so H3FaceTrackCrop lists "bbox/face_yolov8m.pt" and "segm/person_yolov8m-seg.pt".
EXTRA_MODEL_PATHS = "/opt/syok/comfy_extra_models.yaml"

MODELS = "/h3models"        # syok-h3-models Volume: ComfyUI's models directory (--models-directory)
JOBS = "/h3jobs"            # syok-h3-jobs Volume: job folders (meta.json, uploads, ComfyUI output + Context Loop checkpoints)
COMFY = "/opt/ComfyUI"
PORT = 8188

GPU_SWAP = os.environ.get("SYOK_H3_GPU", "L40S")
GPU_CHECK = os.environ.get("SYOK_H3_CHECK_GPU", "L4")
# Fix faces loads the same H3 model, 32B text encoder and VAEs as the swap, on 512x512 face crops (smaller than any swap
# canvas), so the swap's GPU is the one known to fit (the live 480p swap ran on it). Not measured on Modal yet.
GPU_FACES = os.environ.get("SYOK_H3_FACES_GPU", GPU_SWAP)
# A GPU machine stays on (and billed) this many seconds after its job ends, then switches off. Pinned here so a Modal default change cannot lengthen it.
GPU_IDLE_SECONDS = int(os.environ.get("SYOK_H3_GPU_IDLE_SECONDS", "60"))
SWAP_MINUTES = int(os.environ.get("SYOK_H3_SWAP_MINUTES", "240"))   # hard cap on the paid GPU step (the first live test sets 45)
FACES_MINUTES = int(os.environ.get("SYOK_H3_FACES_MINUTES", "120"))  # openjutsu: 17 s at 768p took ~28 min on a 4060 Ti
FILM_MINUTES = int(os.environ.get("SYOK_H3_FILM_MINUTES", "60"))     # hard cap on one film clip run (not measured yet)
MESH_MINUTES = int(os.environ.get("SYOK_H3_MESH_MINUTES", "45"))     # hard cap on one 3D model run (not measured yet)
# L40S (48 GB): the geometry model alone is 4.9 GB of weights and looks at up to 120 photos at once; no smaller GPU has been
# tried, so none clearly fits.
GPU_SCAN = os.environ.get("SYOK_H3_SCAN_GPU", GPU_SWAP)
SCAN_MINUTES = 45                                                    # hard cap on one 3D scan run (not measured yet)

# The 3D scan image's pins (licences: THIRD-PARTY.md). Code only; no weights are in the image.
MAPANYTHING_REF = "b9e220cd778b8559e8a868a553bc6890e684ae94"         # facebookresearch/map-anything, Apache-2.0
GSPLAT_REF = "937e29912570c372bed6747a5c9bf85fed877bae"              # nerfstudio-project/gsplat v1.5.3, Apache-2.0
DINOV2_REF = "b8931f7bf91576930313be2c6d6af376033b35f0"              # facebookresearch/dinov2 BEFORE its non-commercial

# The movement model and its small text reader need under 3 GB of graphics memory (the adapter's own figure, 2.43 GB).
GPU_MOTION = os.environ.get("SYOK_H3_MOTION_GPU", "L4")
MOTION_MINUTES = 10                                                  # hard cap on one movement run (not measured yet)
KIMODO_REF = "e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954"              # nv-tlabs/kimodo, Apache-2.0
KIMODO_QWEN_REF = "9d78389a1478e1e622adf80adf9448e449cb5973"         # ubaada/kimodo-qwen-adapter, Apache-2.0

GPU_LIPS = os.environ.get("SYOK_H3_LIPS_GPU", GPU_SWAP)
LIPS_MINUTES = 20                                                    # hard cap on one new-words run (not measured yet)
TBDUB_REPO = "https://github.com/TaoLiveAIGC/TBDub.git"
TBDUB_REF = "19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3"               # 12 Sep 2026 (V1.1), Apache-2.0
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
                  "face_landmarker.task")                            # Google MediaPipe; the address TBDub's own guide gives
FACE_MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
TBDUB = "/opt/tbdub"
FACE_MODEL = "/opt/face/face_landmarker.task"
MARK_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
#                                                                      Cell-DINO / XRay-DINO files (cd6f305, a73aeb7)

# ComfyUI's own nodes and the repository's two keep/load nodes; --disable-metadata keeps the graph out of the .glb
MESH_COMFY_ARGS = ("--disable-all-custom-nodes", "--disable-metadata", "--whitelist-custom-nodes", "syok_keep")
REGION = [r.strip() for r in os.environ.get("SYOK_H3_REGION", "").split(",") if r.strip()] or None
HF_SECRET = os.environ.get("SYOK_H3_HF_SECRET", "").strip()
SECRETS = [modal.Secret.from_name(HF_SECRET)] if HF_SECRET else []

app = modal.App("syok-swap-h3")
models = modal.Volume.from_name("syok-h3-models", create_if_missing=True)
jobs = modal.Volume.from_name("syok-h3-jobs", create_if_missing=True)


def _pack_cmd(name, url, rev):
    d = f"{COMFY}/custom_nodes/{name}"
    return (f"git clone -q {url} {d} && cd {d} && git checkout -q {rev} "
            f"&& if [ -f requirements.txt ]; then pip install -r requirements.txt; fi")


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0",       # ffmpeg on PATH: Context Loop's final assembly needs it
                 "build-essential")                                # insightface 0.7.3 compiles a small extension
    .run_commands(f"git clone -q {COMFYUI_REPO} {COMFY} && cd {COMFY} && git checkout -q {COMFYUI_REF}")
    .run_commands(f"pip install -r {COMFY}/requirements.txt")
    .run_commands("pip install " + " ".join(FACE_PIP))
    .run_commands(*[_pack_cmd(*p) for p in PACKS])
    .pip_install("huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    # the 3D job's keep/load nodes: copied in before the check below, so that check covers them too
    .add_local_dir(HERE / "comfy_nodes" / "syok_keep", f"{COMFY}/custom_nodes/syok_keep", copy=True)
    # Fail the cheap CPU build, not a paid GPU run, when a pack does not import (ComfyUI only logs "IMPORT FAILED").
    .run_commands(f"cd {COMFY} && python main.py --cpu --quick-test-for-ci > /tmp/qt.log 2>&1; cat /tmp/qt.log | tail -40; "
                  "! grep -q 'IMPORT FAILED' /tmp/qt.log")
    .add_local_file(HERE / "comfy_extra_models.yaml", EXTRA_MODEL_PATHS)           # models/ultralytics (Fix faces)
    .add_local_file(HERE / "h3_engine.py", "/opt/syok/h3_engine.py")
    .add_local_file(HERE / "lips_core.py", "/opt/syok/lips_core.py")
    .add_local_file(HERE / "texture_service.py", "/opt/syok/texture_service.py")     # job folder + meta.json helpers
    .add_local_file(HERE / "texture_transfer.py", "/opt/syok/texture_transfer.py")   # imported by texture_service
    .add_local_file(HERE / "swapkit.py", "/opt/syok/swapkit.py")                     # probe() (ffprobe)
    .add_local_dir(HERE / "workflows" / "openjutsu", "/opt/syok/workflows/openjutsu")
    .add_local_dir(HERE / "workflows" / "film", "/opt/syok/workflows/film")
    .add_local_dir(HERE / "workflows" / "mesh", "/opt/syok/workflows/mesh")
)
# The 3D scan's own image. NVIDIA's CUDA base image brings nvcc, so gsplat's kernels are compiled while the image is built
# (on a CPU builder, for the GPU generations below). requirements-scan.txt is the COMPLETE pip list, installed with
# --no-deps: MapAnything's own dependency list is not used (it would bring GPL packages the scan never imports).
scan_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential", "clang", "libgl1", "libglib2.0-0")
    .add_local_file(HERE / "requirements-scan.txt", "/opt/syok/requirements-scan.txt", copy=True)
    .run_commands("python -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 "
                  "-r /opt/syok/requirements-scan.txt")
    # CC to LDCXXSHARED: Modal's Python was built with clang and would call clang++, which is not in this image
    .env({"CUDA_HOME": "/usr/local/cuda", "FORCE_CUDA": "1", "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9;9.0",
          "CC": "gcc", "CXX": "g++", "LDSHARED": "gcc -shared", "LDCXXSHARED": "g++ -shared"})
    .run_commands(f"python -m pip install --no-deps --no-build-isolation "
                  f"git+https://github.com/nerfstudio-project/gsplat.git@{GSPLAT_REF} "
                  f"git+https://github.com/facebookresearch/map-anything.git@{MAPANYTHING_REF}")
    .run_commands(f"git clone -q https://github.com/facebookresearch/dinov2.git /opt/dinov2 && cd /opt/dinov2 "
                  f"&& git checkout -q {DINOV2_REF}")
    # Fail the cheap CPU build, not a paid GPU run, when something does not import or gsplat did not compile.
    .run_commands("python -c 'import gsplat.csrc; from gsplat import rasterization; from gsplat.strategy import MCMCStrategy; "
                  "from mapanything.models import MapAnything; import torch; "
                  "torch.hub.load(\"/opt/dinov2\", \"dinov2_vits14\", source=\"local\", pretrained=False)'")
    .add_local_file(HERE / "h3_engine.py", "/opt/syok/h3_engine.py")
    .add_local_file(HERE / "lips_core.py", "/opt/syok/lips_core.py")
    .add_local_file(HERE / "scan_core.py", "/opt/syok/scan_core.py")
    .add_local_file(HERE / "scan_gpu.py", "/opt/syok/scan_gpu.py")
    .add_local_file(HERE / "texture_service.py", "/opt/syok/texture_service.py")
    .add_local_file(HERE / "texture_transfer.py", "/opt/syok/texture_transfer.py")
    .add_local_file(HERE / "swapkit.py", "/opt/syok/swapkit.py")
)
# New words on a video: TBDub as its authors run it, but on Python 3.11 (Modal 1.7 and later refuse 3.10; same pins, torch 2.9.0 for CUDA 12.8, their pinned requirements).
lips_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "ffmpeg", "fonts-dejavu-core", "libgl1", "libglib2.0-0", "libegl1", "libgles2")
    .run_commands(f"git clone -q {TBDUB_REPO} {TBDUB} && cd {TBDUB} && git checkout -q {TBDUB_REF}")
    .add_local_file(HERE / "requirements-lips.txt", "/opt/syok/requirements-lips.txt", copy=True)
    .run_commands("python -m pip install --no-deps --only-binary :all: --extra-index-url https://download.pytorch.org/whl/cu128 "
                  "-r /opt/syok/requirements-lips.txt && python -m pip check")
    .run_commands(f"mkdir -p /opt/face && curl -fsSL {FACE_MODEL_URL} -o {FACE_MODEL} "
                  f"&& echo '{FACE_MODEL_SHA256}  {FACE_MODEL}' | sha256sum -c -")
    # Fail the cheap CPU build, not a paid GPU run, when something does not import or the face finder cannot start.
    .run_commands(f"cd {TBDUB} && python inference.py --help > /dev/null && python -c \"import mediapipe as mp; "
                  "from mediapipe.tasks import python as p; from mediapipe.tasks.python import vision as v; "
                  "v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(base_options=p.BaseOptions("
                  f"model_asset_path='{FACE_MODEL}'), num_faces=1)).close(); "
                  "mp.solutions.face_detection.FaceDetection(model_selection=1).close()\"")
    .add_local_file(HERE / "h3_engine.py", "/opt/syok/h3_engine.py")
    .add_local_file(HERE / "lips_core.py", "/opt/syok/lips_core.py")
    .add_local_file(HERE / "texture_service.py", "/opt/syok/texture_service.py")
    .add_local_file(HERE / "texture_transfer.py", "/opt/syok/texture_transfer.py")
    .add_local_file(HERE / "swapkit.py", "/opt/syok/swapkit.py")
)
# The movement job's own image. Kimodo is used from its pinned checkout (its skeleton files are read from there);
# requirements-motion.txt is the COMPLETE pip list, installed with --no-deps. Kimodo's foot clean-up is a small C++ extension
# (Eigen from apt, pybind11 from pip): if it does not compile the image is still made, and every movement says it was made
# without the clean-up.
motion_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "cmake", "libeigen3-dev", "libgl1", "libglib2.0-0")
    .add_local_file(HERE / "requirements-motion.txt", "/opt/syok/requirements-motion.txt", copy=True)
    .run_commands("python -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 "
                  "-r /opt/syok/requirements-motion.txt")
    .run_commands(f"git clone -q https://github.com/nv-tlabs/kimodo.git /opt/kimodo && cd /opt/kimodo "
                  f"&& git checkout -q {KIMODO_REF}")
    .run_commands(f"git clone -q https://github.com/ubaada/kimodo-qwen-adapter.git /opt/kimodo-qwen && cd /opt/kimodo-qwen "
                  f"&& git checkout -q {KIMODO_QWEN_REF}")
    .run_commands("CC=gcc CXX=g++ CMAKE_PREFIX_PATH=$(python -m pybind11 --cmakedir) python -m pip install --no-deps "
                  "--no-build-isolation /opt/kimodo/MotionCorrection "
                  "|| echo 'MotionCorrection did not build: movements will be made without the foot clean-up'")
    # Fail the cheap CPU build, not a paid GPU run, when something does not import.
    .run_commands("PYTHONPATH=/opt/kimodo:/opt/kimodo-qwen python -c 'import kimodo.model, kimodo.constraints, "
                  "kimodo.postprocess; from kimodo_qwen_encoder import QwenKimodoEncoder'")
    .add_local_file(HERE / "h3_engine.py", "/opt/syok/h3_engine.py")
    .add_local_file(HERE / "lips_core.py", "/opt/syok/lips_core.py")
    .add_local_file(HERE / "motion_core.py", "/opt/syok/motion_core.py")
    .add_local_file(HERE / "motion_gpu.py", "/opt/syok/motion_gpu.py")
    .add_local_file(HERE / "texture_service.py", "/opt/syok/texture_service.py")
    .add_local_file(HERE / "texture_transfer.py", "/opt/syok/texture_transfer.py")
    .add_local_file(HERE / "swapkit.py", "/opt/syok/swapkit.py")
)
light = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("numpy<2", "opencv-python-headless<5", "huggingface_hub[hf_transfer]", "fastapi[standard]", "pillow")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_file(HERE / "h3_engine.py", "/opt/syok/h3_engine.py")
    .add_local_file(HERE / "lips_core.py", "/opt/syok/lips_core.py")
    .add_local_file(HERE / "h3_api.py", "/opt/syok/h3_api.py")                       # the web endpoint (web() below)
    .add_local_file(HERE / "h3_territory.py", "/opt/syok/h3_territory.py")           # the licence territory gate
    .add_local_file(HERE / "scan_core.py", "/opt/syok/scan_core.py")                 # POST /scan's upload checks
    .add_local_file(HERE / "motion_core.py", "/opt/syok/motion_core.py")             # POST /motion's request checks
    .add_local_file(HERE / "texture_service.py", "/opt/syok/texture_service.py")
    .add_local_file(HERE / "texture_transfer.py", "/opt/syok/texture_transfer.py")
    .add_local_file(HERE / "swapkit.py", "/opt/syok/swapkit.py")
    .add_local_dir(HERE / "workflows" / "openjutsu", "/opt/syok/workflows/openjutsu")
    .add_local_file(HERE / "licenses" / "DINOv3-LICENSE.md", "/opt/syok/licenses/DINOv3-LICENSE.md")   # fetch_mesh_models
)


def _eng():
    if "/opt/syok" not in sys.path:
        sys.path.insert(0, "/opt/syok")
    import h3_engine
    return h3_engine


# ---------------------------------------------------------------- ComfyUI process (one per call, per job folders)

def _http(method, path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def _start_comfy(job_dir, extra_args=()):
    """Start ComfyUI with this job's input/output folders on the jobs Volume (so the Context Loop's per-clip checkpoints
    survive a crash and a rerun resumes) and the models Volume as its models directory."""
    out, inp, tmp = job_dir / "comfy_out", job_dir / "comfy_in", Path("/tmp/comfy_temp")
    for p in (out, inp, tmp):
        p.mkdir(parents=True, exist_ok=True)
    log = open("/tmp/comfy.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(PORT), "--disable-auto-launch",
         "--models-directory", MODELS, "--extra-model-paths-config", EXTRA_MODEL_PATHS, "--input-directory", str(inp),
         "--output-directory", str(out), "--temp-directory", str(tmp), *extra_args], cwd=COMFY, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):                                          # custom nodes can take a while to import
        if proc.poll() is not None:
            raise RuntimeError("ComfyUI exited at start:\n" + Path("/tmp/comfy.log").read_text()[-3000:])
        try:
            _http("GET", "/system_stats", timeout=5)
            return proc, {"output": out, "temp": tmp / "temp"}   # ComfyUI v0.41.2 main.py: <--temp-directory>/temp
        except (urllib.error.URLError, ConnectionError, OSError):
            time.sleep(1)
    proc.kill()
    raise RuntimeError("ComfyUI did not start within 10 minutes.")


def _run_graph(eng, job_dir, graph, node_id, timeout_s, extra_args=(), suffix=".mp4"):
    """Submit, wait, return the `suffix` file the node made. Commits the jobs Volume every minute so checkpoints are kept."""
    proc, folders = _start_comfy(job_dir, extra_args)
    since = time.time()
    try:
        try:
            r = _http("POST", "/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex})
        except urllib.error.HTTPError as e:                     # ComfyUI refused the graph (missing node/model, bad input)
            raise RuntimeError("ComfyUI refused the workflow: " + e.read().decode(errors="replace")[:3000]) from None
        pid = r["prompt_id"]
        last_commit, deadline = time.time(), time.time() + timeout_s
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("ComfyUI stopped during the run:\n" + Path("/tmp/comfy.log").read_text()[-3000:])
            entry = (_http("GET", f"/history/{pid}") or {}).get(pid)
            state = eng.history_state(entry)
            if state == "error":
                raise RuntimeError("ComfyUI error: " + eng.history_error(entry))
            if state == "success":
                files = [p for p in eng.output_files(entry, node_id, folders) if p.suffix.lower() == suffix]
                found = files[0] if files else (eng.newest_mp4(folders["output"], since, suffix)
                                                or eng.newest_mp4(folders["temp"], since, suffix))
                if not found:
                    raise RuntimeError(f"ComfyUI finished but no {suffix} file was found for node {node_id}")
                return found
            if time.time() - last_commit > 60:
                jobs.commit()
                last_commit = time.time()
            time.sleep(5)
        raise RuntimeError("The run did not finish in time.")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def _stage(job, stage, node_id, timeout_s, failure):
    eng = _eng()
    jobs.reload()
    models.reload()
    d = Path(JOBS) / job
    eng.begin(JOBS, job, stage)
    jobs.commit()
    try:
        missing = eng.models_missing(MODELS, stage, eng.stage_model(JOBS, job, stage))
        if missing:
            raise ValueError("Model files are missing on your Modal account: " + ", ".join(missing) + ". Run the fetch step.")
        import swapkit
        if eng.add_silent_audio(d / eng.VIDEO_NAME, swapkit.probe):   # jobs made before this fix may hold a silent clip
            jobs.commit()
        graph = eng.graph_for(JOBS, job, stage)
        produced = _run_graph(eng, d, graph, node_id, timeout_s)
        eng.finish(JOBS, job, stage, produced)
    except Exception as e:
        eng.fail(JOBS, job, stage, str(e) if isinstance(e, ValueError) else failure)
        raise
    finally:
        jobs.commit()
        if stage == "faces":
            try:
                models.commit()     # InsightFace downloads buffalo_l into models/insightface on the first Fix faces run
            except Exception:
                pass
    return eng.status(JOBS, job)


@app.function(image=image, gpu=GPU_CHECK, region=REGION, memory=32768, volumes={MODELS: models, JOBS: jobs},
              timeout=3600, max_containers=2, scaledown_window=GPU_IDLE_SECONDS)
def check_job(job: str):
    """The mask check: SAM 3.1 + the edit mask over the section, cyan/orange preview next to the grey mannequin."""
    eng = _eng()
    return _stage(job, "check", eng.MASK_NODES["preview"], 3300,
                  "The mask check failed. Nothing was swapped and no swap was charged.")


@app.function(image=image, gpu=GPU_SWAP, region=REGION, memory=65536, volumes={MODELS: models, JOBS: jobs},
              timeout=SWAP_MINUTES * 60, max_containers=1, scaledown_window=GPU_IDLE_SECONDS)
def swap_job(job: str):
    """The paid step. Run it again on the same job after an error: the Context Loop resumes from the last finished clip."""
    eng = _eng()
    return _stage(job, "swap", eng.NODES["final"], SWAP_MINUTES * 60 - 300,
                  "The swap failed. Start it again on the same job: it resumes from the last finished clip.")


@app.function(image=image, gpu=GPU_FACES, region=REGION, memory=65536, volumes={MODELS: models, JOBS: jobs},
              timeout=FACES_MINUTES * 60, max_containers=1, scaledown_window=GPU_IDLE_SECONDS)
def faces_job(job: str):
    """Optional paid step, only when the user asks (POST /fixfaces): openjutsu Fix faces on the finished swap (h3.mp4) with
    the same photo. Starting it again after an error runs it again from the start (no checkpoints)."""
    eng = _eng()
    return _stage(job, "faces", eng.node_by_title(eng.load_workflow("face"), "Fixed video"), FACES_MINUTES * 60 - 300,
                  "Fix faces failed. Try again: it runs again from the start.")


@app.function(image=image, gpu=GPU_SWAP, region=REGION, memory=65536, volumes={MODELS: models, JOBS: jobs},
              timeout=FILM_MINUTES * 60, max_containers=1, scaledown_window=GPU_IDLE_SECONDS)
def film_job(job: str):
    """The paid film clip run (POST /film): one press = one run, no checkpoints, the clip is the job's "swap" result."""
    eng = _eng()
    jobs.reload()
    models.reload()
    d = Path(JOBS) / job
    eng.begin(JOBS, job, "swap")
    jobs.commit()
    try:
        guide = eng.is_guide_job(JOBS, job)
        missing = eng.film_missing(MODELS, guide)
        if missing:
            raise ValueError("Model files are missing on your Modal account: " + ", ".join(missing) + ". Run the fetch step.")
        graph = eng.film_graph_for(JOBS, job)
        # the film graph is ComfyUI's own nodes only: no node pack is loaded, so none can change how the model runs
        minutes = min(FILM_MINUTES - 5, eng.GUIDE_STOP_MINUTES) if guide else FILM_MINUTES - 5
        produced = _run_graph(eng, d, graph, (eng.GUIDE_NODES if guide else eng.FILM_NODES)["save"], minutes * 60,
                              extra_args=("--disable-all-custom-nodes",))
        eng.record_film_speeds(JOBS, job)     # speed test only; before finish, so "done" always comes with its timings
        eng.finish(JOBS, job, "swap", produced)
    except Exception as e:
        eng.fail(JOBS, job, "swap", str(e) if isinstance(e, ValueError)
                 else "The film clip failed. Press again to make a new one.")
        raise
    finally:
        jobs.commit()
    return eng.status(JOBS, job)


@app.function(image=image, gpu=GPU_SWAP, region=REGION, memory=32768, volumes={MODELS: models, JOBS: jobs},
              timeout=MESH_MINUTES * 60, max_containers=1, scaledown_window=GPU_IDLE_SECONDS)
def mesh_job(job: str):
    """The paid 3D model run (POST /mesh): one press = one run, the .glb is the job's "swap" result."""
    eng = _eng()
    jobs.reload()
    models.reload()
    d = Path(JOBS) / job
    eng.begin(JOBS, job, "swap")
    jobs.commit()
    try:
        missing = eng.mesh_missing(MODELS)
        if missing:
            raise ValueError("Model files are missing on your Modal account: " + ", ".join(missing) + ". Run the fetch step.")
        graph = eng.mesh_graph_for(JOBS, job)
        produced = _run_graph(eng, d, graph, eng.MESH_NODES["save"], MESH_MINUTES * 60 - 300,
                              extra_args=MESH_COMFY_ARGS, suffix=".glb")
        eng.finish(JOBS, job, "swap", produced)
        eng.record_mesh_quality(JOBS, job)
    except Exception as e:
        eng.fail(JOBS, job, "swap", str(e) if isinstance(e, ValueError)
                 else "The 3D model failed. Press again to make a new one.")
        raise
    finally:
        jobs.commit()
    return eng.status(JOBS, job)


@app.function(image=image, cpu=8, memory=65536, volumes={JOBS: jobs}, timeout=3 * 3600, max_containers=1)
def redo_mesh_job(job: str, faces: int = 0, remesh: int = 0):
    """CPU only, no graphics card: remesh, reduce, unwrap and bake a finished (or failed) 3D job again from its kept shape and
    colours, with another triangle count or remesh resolution. Not timed on a real shape yet; Modal bills CPU and memory."""
    eng = _eng()
    jobs.reload()
    d = Path(JOBS) / job
    graph = eng.mesh_redo_graph(JOBS, job, faces, remesh)
    produced = _run_graph(eng, d, graph, eng.MESH_NODES["save"], 3 * 3600 - 300,
                          extra_args=("--cpu", *MESH_COMFY_ARGS), suffix=".glb")
    quality = eng.finish_mesh_redo(JOBS, job, produced)
    (d / eng.IN_DIR / eng.MESH_KEEP_FILE).unlink(missing_ok=True)     # the copy; the kept file stays in comfy_out
    jobs.commit()
    return quality


@app.local_entrypoint()
def redo_mesh(job: str, faces: int = 0, remesh: int = 0):
    """modal run h3_app.py::redo_mesh --job <id> [--faces 600000] [--remesh 384]"""
    print(redo_mesh_job.remote(job, faces, remesh))


@app.function(image=scan_image, gpu=GPU_SCAN, region=REGION, memory=32768, volumes={MODELS: models, JOBS: jobs},
              timeout=SCAN_MINUTES * 60, max_containers=1, scaledown_window=GPU_IDLE_SECONDS)
def scan_job(job: str):
    """The paid 3D scan run (POST /scan): one press = one run, the splat is the job's "swap" result."""
    eng = _eng()
    import scan_core as sc
    started = time.time()
    os.environ["HF_HUB_OFFLINE"] = "1"                    # no other weights can be fetched, whatever a library tries
    jobs.reload()
    models.reload()
    eng.begin(JOBS, job, "swap")
    jobs.commit()

    def progress(text):
        eng.scan_step(JOBS, job, text)
        jobs.commit()

    try:
        missing = eng.scan_missing(MODELS)
        if missing:
            raise sc.ScanError("Model files are missing on your Modal account: " + ", ".join(missing)
                               + ". Run the fetch step.")
        import numpy as np
        from PIL import Image

        import scan_gpu
        settings, paths = eng.scan_job_inputs(JOBS, job)
        images = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
        progress("Loading the model")
        holder = {"model": scan_gpu.load_model(Path(MODELS) / eng.SCAN_FOLDER)}

        def geometry(net):
            out = scan_gpu.geometry(holder["model"], net)
            holder.clear()                                # the geometry model is done: its memory goes to the training
            import torch
            torch.cuda.empty_cache()
            return out

        def train(cameras, init, quality, report):
            return scan_gpu.train(cameras, init, quality, report, deadline=started + eng.SCAN_TRAIN_STOP_MINUTES * 60)

        splats, summary = sc.run_scan(images, settings, scan_gpu.size_for, geometry, train, progress)
        progress("Writing the file")
        splats = sc.clean(splats, sc.QUALITY[settings["quality"]]["cap"] if settings["mode"] == "photos" else None)
        ply = sc.ply_bytes(splats)
        try:
            spz = sc.spz_bytes(splats)
        except Exception as e:                            # the .ply is still a result
            print("the .spz could not be written:", repr(e))
            spz = None
        summary.update(splats=len(splats["xyz"]), format="spz" if spz is not None else "ply",
                       seconds=round(time.time() - started))
        eng.finish_scan(JOBS, job, ply, spz, summary)
    except Exception as e:
        if isinstance(e, sc.ScanError):                   # our own plain reasons; a library's text is never shown
            message = str(e)
        elif "out of memory" in str(e).lower():
            message = "The graphics card ran out of memory. Send fewer photos, or use the quick setting."
        else:
            message = "The 3D scan failed. Send it again to make a new one."
        eng.fail(JOBS, job, "swap", message)
        raise
    finally:
        jobs.commit()
    return eng.status(JOBS, job)


@app.function(image=motion_image, gpu=GPU_MOTION, region=REGION, memory=16384, volumes={MODELS: models, JOBS: jobs},
              timeout=MOTION_MINUTES * 60, max_containers=1, scaledown_window=GPU_IDLE_SECONDS)
def motion_job(job: str):
    """The paid movement run (POST /motion): one press = one run, the JSON is the job's "swap" result."""
    eng = _eng()
    import motion_core as mc
    started = time.time()
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"    # no other weights, whatever a library tries
    jobs.reload()
    models.reload()
    eng.begin(JOBS, job, "swap")
    jobs.commit()

    def progress(text):
        eng.motion_step(JOBS, job, text)
        jobs.commit()

    try:
        missing = eng.motion_missing(MODELS)
        if missing:
            raise mc.JobError("Model files are missing on your Modal account. Send it again to fetch them.")
        for p in ("/opt/kimodo", "/opt/kimodo-qwen"):
            if p not in sys.path:
                sys.path.insert(0, p)
        import motion_gpu
        settings = eng.motion_job_inputs(JOBS, job)
        progress("Loading the model")
        model = motion_gpu.load(Path(MODELS) / eng.MOTION_FOLDER)
        names, neutral = motion_gpu.skeleton_of(model)
        cleanup = motion_gpu.has_foot_cleanup()

        def run(with_cleanup):
            motion_gpu.seed(settings["seed"])
            return mc.generate(model, settings, motion_gpu.path_constraint, with_cleanup)

        progress("Making the movement")
        try:
            output = run(cleanup)
        except Exception as e:
            if not cleanup:
                raise
            print("the foot clean-up failed, making the movement without it:", repr(e))
            cleanup = False
            output = run(cleanup)
        data = mc.result(output, names, neutral, cleanup)
        summary = {"frames": data["frames"], "fps": data["fps"], "foot_cleanup": data["foot_cleanup"],
                   "seed": settings["seed"], "run_seconds": round(time.time() - started)}
        eng.finish_motion(JOBS, job, mc.encode(data), summary)
    except Exception as e:
        if isinstance(e, mc.JobError):                   # our own plain reasons; a library's text is never shown
            message = str(e)
        else:
            message = "The movement could not be made. Press again to try once more."
        eng.fail(JOBS, job, "swap", message)
        raise
    finally:
        jobs.commit()
    return eng.status(JOBS, job)


def _run(cmd, cwd=None, minutes=5):
    """A program whose text goes to the Modal log only, never to the person."""
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=minutes * 60)
    print(r.stdout[-6000:])
    return r.returncode


@app.function(image=lips_image, cpu=4, memory=16384, volumes={JOBS: jobs}, timeout=10 * 60, max_containers=2)
def lips_check(job: str):
    """New words, step 1, no graphics card: make the video and voice ready and look at the face. Only a good face goes on to
    the paid step, which is started from here."""
    eng = _eng()
    import lips_core as lc
    jobs.reload()
    eng.begin(JOBS, job, "check")
    jobs.commit()
    try:
        d, s = eng.lips_job_inputs(JOBS, job)
        for cmd in (lc.video_command(d / s["video"], d / lc.SOURCE, s["seconds"]), lc.voice_command(d / s["voice"], d / lc.VOICE)):
            if _run(cmd):
                raise lc.JobError("The video or the voice could not be read. Record it again.")
        code = _run(lc.program(d, f"{MODELS}/{eng.LIPS_FOLDER}", FACE_MODEL, s["seed"], face_only=True), cwd=TBDUB, minutes=8)
        verdict = lc.face_verdict(lc.read_report(d / lc.REPORT))
        if code or not (d / lc.CACHE).is_file():
            raise lc.JobError(lc.NO_FACE)
        eng.lips_face_ok(JOBS, job, verdict)
        jobs.commit()
    except Exception as e:
        eng.lips_no_face(JOBS, job, str(e) if isinstance(e, lc.JobError) else "The video could not be made ready. Send it again.")
        jobs.commit()
        if isinstance(e, lc.JobError):
            return eng.status(JOBS, job)
        raise
    try:
        lips_job.spawn(job)
    except Exception:
        eng.fail(JOBS, job, "swap", "The video could not start: nothing was made. Send it again.")
        eng.lips_clean(JOBS, job)
        jobs.commit()
        raise
    return eng.status(JOBS, job)


@app.function(image=lips_image, gpu=GPU_LIPS, region=REGION, memory=49152, volumes={MODELS: models, JOBS: jobs},
              timeout=LIPS_MINUTES * 60, max_containers=1, scaledown_window=GPU_IDLE_SECONDS)
def lips_job(job: str):
    """New words, step 2, the paid run: one press = one run. The result carries the "AI" mark before it can be fetched."""
    eng = _eng()
    import lips_core as lc
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"      # no other weights, whatever a library tries
    started = time.time()
    jobs.reload()
    models.reload()
    eng.begin(JOBS, job, "swap")
    jobs.commit()
    try:
        missing = eng.lips_missing(MODELS)
        if missing:
            raise lc.JobError("Model files are missing on your Modal account. Send the video again to fetch them.")
        d, s = eng.lips_job_inputs(JOBS, job)
        code = _run(lc.program(d, f"{MODELS}/{eng.LIPS_FOLDER}", FACE_MODEL, s["seed"], face_only=False), cwd=TBDUB,
                    minutes=LIPS_MINUTES - 2)
        if code or not lc.raw_result(d).is_file():
            raise RuntimeError("TBDub made no video")
        marked = Path("/tmp") / f"{job}.mp4"
        if _run(lc.mark_command(lc.raw_result(d), marked, MARK_FONT, lc.measure(lc.raw_result(d))["height"])):
            raise RuntimeError("the AI mark could not be put on the video")    # an unmarked video is never a result
        eng.finish(JOBS, job, "swap", marked)
        eng.tsvc.set_stage(d, "swap", seconds=round(time.time() - started))
    except Exception as e:
        eng.fail(JOBS, job, "swap", str(e) if isinstance(e, lc.JobError) else "The video could not be made. Send it again to try once more.")
        raise
    finally:
        eng.lips_clean(JOBS, job)
        jobs.commit()
    return eng.status(JOBS, job)


@app.function(image=light, volumes={MODELS: models}, secrets=SECRETS, cpu=4, timeout=4 * 3600)
def fetch_models(sources: dict, hybrids: list = None):
    """Download each model file straight into the models Volume (huggingface_hub, inside Modal; nothing on any PC).
    `sources` = {file: {"repo_id", "path_in_repo"?, "revision"?}}. Refuses files without a source: nothing is guessed.
    `hybrids`: hybrid H3 models to fetch as well (h3_engine.MODEL_CHOICES, e.g. ["hybrid-b25"]); None = none, so /setup
    keeps downloading only the original files. A hybrid comes from its pinned revision and is size- and sha256-checked
    before it is put in place."""
    eng = _eng()
    from huggingface_hub import hf_hub_download
    src = eng.resolve_sources(sources)
    flag = Path(MODELS) / eng.FETCH_FLAG             # lets the web endpoint say "downloading" (h3_engine.weights_state)
    flag.write_text(str(time.time()))
    models.commit()
    got = []
    try:
        for m in eng.MODEL_FILES:
            dest = Path(MODELS) / m["folder"] / m["file"]
            if dest.is_file():
                got.append(f"{m['folder']}/{m['file']} (already there)")
                continue
            s = src[m["file"]]
            tmp = Path(MODELS) / ".partial"
            if s.get("url"):                         # an official non-HF download (SAM vit_b from Meta), sha256-checked
                p = eng.download_url(s, tmp, m["file"])
            else:
                p = Path(hf_hub_download(s["repo_id"], s["path_in_repo"], revision=s.get("revision"), local_dir=str(tmp)))
                eng.verify_download(p, s)            # only sources that record a size / sha256 are checked
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dest)
            models.commit()
            got.append(f"{m['folder']}/{m['file']}")
        for m, s in eng.alt_downloads(hybrids):       # the hybrids asked for (pinned revision, size, sha256)
            dest = Path(MODELS) / m["folder"] / m["file"]
            if dest.is_file():
                got.append(f"{m['folder']}/{m['file']} (already there)")
                continue
            tmp = Path(MODELS) / ".partial"
            p = Path(hf_hub_download(s["repo_id"], s["path_in_repo"], revision=s["revision"], local_dir=str(tmp)))
            eng.verify_download(p, s)                # wrong size or sha256: the file is deleted and the fetch fails
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dest)
            models.commit()
            got.append(f"{m['folder']}/{m['file']} (size and sha256 checked)")
        shutil.rmtree(Path(MODELS) / ".partial", ignore_errors=True)
    finally:
        flag.unlink(missing_ok=True)                 # a failed fetch reads as "missing" again, so /setup can retry it
        models.commit()
    return got


@app.function(image=light, volumes={MODELS: models}, secrets=SECRETS, cpu=4, timeout=4 * 3600)
def fetch_film_models(guide: bool = False):
    """Download what a film clip run needs and is not on the Volume yet (CPU only): the two film files, or with guide=True the
    reference model a guide clip run loads, from their pinned revision (size and sha256 checked) and, on a new setup, the text
    encoder and VAEs the swap also uses."""
    eng = _eng()
    from huggingface_hub import hf_hub_download
    models.reload()
    flag = Path(MODELS) / eng.FILM_FETCH_FLAG
    flag.write_text(str(time.time()))
    models.commit()
    tmp = Path(MODELS) / ".partial-film"             # its own folder: fetch_models removes ".partial" when it ends
    got = []
    try:
        for m, s in eng.film_fetch_list(guide):
            dest = Path(MODELS) / m["folder"] / m["file"]
            if dest.is_file():
                got.append(f"{m['folder']}/{m['file']} (already there)")
                continue
            p = Path(hf_hub_download(s["repo_id"], s["path_in_repo"], revision=s.get("revision"), local_dir=str(tmp)))
            eng.verify_download(p, s)                # wrong size or sha256: the file is deleted and the fetch fails
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dest)
            models.commit()
            got.append(f"{m['folder']}/{m['file']}")
        shutil.rmtree(tmp, ignore_errors=True)
    finally:
        flag.unlink(missing_ok=True)
        models.commit()
    return got


@app.function(image=light, volumes={MODELS: models}, secrets=SECRETS, cpu=4, timeout=4 * 3600)
def fetch_mesh_models():
    """Download what a 3D model run needs and is not on the Volume yet (CPU only): each file from its pinned revision, size
    and sha256 checked. The DINOv3 licence is put beside the DINOv3 weights."""
    eng = _eng()
    from huggingface_hub import hf_hub_download
    models.reload()
    flag = Path(MODELS) / eng.MESH_FETCH_FLAG
    flag.write_text(str(time.time()))
    models.commit()
    tmp = Path(MODELS) / ".partial-mesh"             # its own folder: the other fetches remove theirs when they end
    got = []
    try:
        licence = Path(MODELS) / "clip_vision" / eng.MESH_LICENCE_FILE
        licence.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path("/opt/syok/licenses") / eng.MESH_LICENCE_FILE, licence)
        for m, s in eng.mesh_downloads():
            dest = Path(MODELS) / m["folder"] / m["file"]
            if dest.is_file():
                got.append(f"{m['folder']}/{m['file']} (already there)")
                continue
            p = Path(hf_hub_download(s["repo_id"], s["path_in_repo"], revision=s["revision"], local_dir=str(tmp)))
            eng.verify_download(p, s)                # wrong size or sha256: the file is deleted and the fetch fails
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dest)
            models.commit()
            got.append(f"{m['folder']}/{m['file']} (size and sha256 checked)")
        shutil.rmtree(tmp, ignore_errors=True)
    finally:
        flag.unlink(missing_ok=True)
        models.commit()
    return got


@app.function(image=light, volumes={MODELS: models}, secrets=SECRETS, cpu=4, timeout=4 * 3600)
def fetch_scan_models():
    """Download the 3D scan's weights (facebook/map-anything-apache only) if they are not on the Volume yet (CPU only):
    pinned revision, size and sha256 checked."""
    eng = _eng()
    from huggingface_hub import hf_hub_download
    models.reload()
    flag = Path(MODELS) / eng.SCAN_FETCH_FLAG
    flag.write_text(str(time.time()))
    models.commit()
    tmp = Path(MODELS) / ".partial-scan"             # its own folder: the other fetches remove theirs when they end
    got = []
    try:
        for m, s in eng.scan_downloads():
            dest = Path(MODELS) / m["folder"] / m["file"]
            if dest.is_file():
                got.append(f"{m['folder']}/{m['file']} (already there)")
                continue
            p = Path(hf_hub_download(s["repo_id"], s["path_in_repo"], revision=s["revision"], local_dir=str(tmp)))
            eng.verify_download(p, s)                # wrong size or sha256: the file is deleted and the fetch fails
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dest)
            models.commit()
            got.append(f"{m['folder']}/{m['file']} (size and sha256 checked)")
        shutil.rmtree(tmp, ignore_errors=True)
    finally:
        flag.unlink(missing_ok=True)
        models.commit()
    return got


@app.function(image=light, volumes={MODELS: models}, secrets=SECRETS, cpu=4, timeout=4 * 3600)
def fetch_motion_models():
    """Download the movement weights (about 2.4 GB) if they are not on the Volume yet (CPU only): pinned revisions, sizes and
    sha256 checked. NVIDIA's licence file comes with its model, and its notice is written beside it."""
    eng = _eng()
    from huggingface_hub import hf_hub_download
    models.reload()
    flag = Path(MODELS) / eng.MOTION_FETCH_FLAG
    flag.write_text(str(time.time()))
    models.commit()
    tmp = Path(MODELS) / ".partial-motion"           # its own folder: the other fetches remove theirs when they end
    got = []
    try:
        for m, s in eng.motion_downloads():
            dest = Path(MODELS) / m["folder"] / m["file"]
            if dest.is_file():
                got.append(f"{m['folder']}/{m['file']} (already there)")
                continue
            # one folder per repository: two of them have a config.json
            p = Path(hf_hub_download(s["repo_id"], s["path_in_repo"], revision=s["revision"],
                                     local_dir=str(tmp / s["repo_id"].split("/")[1])))
            eng.verify_download(p, s)                # wrong size or sha256: the file is deleted and the fetch fails
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dest)
            models.commit()
            got.append(f"{m['folder']}/{m['file']} (size and sha256 checked)")
        notice = Path(MODELS) / eng.MOTION_FOLDER / eng.MOTION_KIMODO_REPO.split("/")[1] / "Notice"
        notice.parent.mkdir(parents=True, exist_ok=True)
        notice.write_text(eng.MOTION_NOTICE + "\n")
        shutil.rmtree(tmp, ignore_errors=True)
    finally:
        flag.unlink(missing_ok=True)
        models.commit()
    return got


@app.function(image=light, volumes={MODELS: models}, secrets=SECRETS, cpu=4, timeout=4 * 3600)
def fetch_lips_models():
    """Download the new-words weights (about 15 GB) if they are not on the Volume yet (CPU only): pinned revisions, sizes and
    sha256 checked."""
    eng = _eng()
    from huggingface_hub import hf_hub_download
    models.reload()
    flag = Path(MODELS) / eng.LIPS_FETCH_FLAG
    flag.write_text(str(time.time()))
    models.commit()
    tmp = Path(MODELS) / ".partial-lips"             # its own folder: the other fetches remove theirs when they end
    got = []
    try:
        for s in eng.lips_downloads():
            dest = Path(MODELS) / s["folder"] / s["file"]
            if dest.is_file():
                got.append(f"{s['folder']}/{s['file']} (already there)")
                continue
            p = Path(hf_hub_download(s["repo_id"], s["path_in_repo"], revision=s["revision"],
                                     local_dir=str(tmp / s["repo_id"].replace("/", "--"))))
            eng.verify_download(p, s)                # wrong size or sha256: the file is deleted and the fetch fails
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), dest)
            models.commit()
            got.append(f"{s['folder']}/{s['file']} (size and sha256 checked)")
        shutil.rmtree(tmp, ignore_errors=True)
    finally:
        flag.unlink(missing_ok=True)
        models.commit()
    return got


@app.function(image=light, volumes={MODELS: models}, cpu=2, timeout=1800)
def model_sizes(sha: bool = False):
    """Size of every expected model file on the Volume (bytes), the hybrids and film files included, so a short or missing download is
    visible; with sha=True also the sha256 of each hybrid file on the Volume (reads ~21 GB each). volume_bytes = every file
    on the models Volume added up."""
    eng = _eng()
    models.reload()
    files = []
    for m in eng.MODEL_FILES + eng.ALT_MODEL_FILES + eng.FILM_MODEL_FILES + eng.MESH_MODEL_FILES + eng.SCAN_MODEL_FILES \
            + eng.MOTION_MODEL_FILES:
        f = Path(MODELS) / m["folder"] / m["file"]
        row = {"name": f"{m['folder']}/{m['file']}", "bytes": f.stat().st_size if f.is_file() else None}
        if m.get("model"):
            want = eng.ALT_MODEL_SOURCES[m["file"]]
            row.update(model=m["model"], want_bytes=want["size"], want_sha256=want["sha256"])
            if sha and f.is_file():
                row["sha256"] = eng.sha256_of(f)
        elif m["file"] in eng.FILM_MODEL_SOURCES:
            want = eng.FILM_MODEL_SOURCES[m["file"]]
            row.update(model=eng.FILM_MODEL, want_bytes=want["size"], want_sha256=want["sha256"])
            if sha and f.is_file():
                row["sha256"] = eng.sha256_of(f)
        elif m["file"] in eng.MESH_MODEL_SOURCES:
            want = eng.MESH_MODEL_SOURCES[m["file"]]
            row.update(model=eng.MESH_MODEL, want_bytes=want["size"], want_sha256=want["sha256"])
            if sha and f.is_file():
                row["sha256"] = eng.sha256_of(f)
        elif m["file"] in eng.SCAN_MODEL_SOURCES:
            want = eng.SCAN_MODEL_SOURCES[m["file"]]
            row.update(model=eng.SCAN_MODEL, want_bytes=want["size"], want_sha256=want["sha256"])
            if sha and f.is_file():
                row["sha256"] = eng.sha256_of(f)
        files.append(row)
    volume_bytes = sum(p.stat().st_size for p in Path(MODELS).rglob("*") if p.is_file())
    return {"files": files, "volume_bytes": volume_bytes}


@app.function(image=light, volumes={MODELS: models}, cpu=1, timeout=300)
def weights_report():
    """What /health reads, per model: "ready" | "downloading" | "missing" (free, CPU only)."""
    eng = _eng()
    models.reload()
    out = {"app": "syok-swap-h3", "weights": eng.weights_state(MODELS), "faces": eng.weights_state(MODELS, stages=("faces",))}
    out["models"] = {k: eng.weights_state(MODELS, model=k) for k in eng.MODEL_CHOICES}
    out["film"] = eng.film_weights_state(MODELS)
    out["film_guide"] = eng.film_weights_state(MODELS, guide=True)
    out["mesh"] = eng.mesh_weights_state(MODELS)
    out["scan"] = eng.scan_weights_state(MODELS)
    out["motion"] = eng.motion_weights_state(MODELS)
    return out


@app.function(image=light, volumes={MODELS: models}, cpu=1, timeout=120)
def model_missing_faces():
    models.reload()
    return _eng().models_missing(MODELS, "faces")


@app.function(image=light, volumes={JOBS: jobs}, cpu=2, timeout=600)
def new_job(video: bytes, photo: bytes, photo_ext: str, consent: str, settings: dict, model: str = "ref2va"):
    eng = _eng()
    import swapkit
    jobs.reload()
    job = eng.new_h3_job(JOBS, video, photo, photo_ext, consent, swapkit.probe, model=model, **settings)
    jobs.commit()
    return eng.status(JOBS, job)


@app.function(image=light, volumes={JOBS: jobs}, cpu=1, timeout=120)
def job_status(job: str):
    jobs.reload()
    return _eng().status(JOBS, job)


@app.function(image=light, volumes={JOBS: jobs}, cpu=1, timeout=300)
def queue(job: str, stage: str):
    """Mark a stage queued (refuses a second paid run, or a swap before the mask check). Returns True for a resume."""
    eng = _eng()
    jobs.reload()
    out = eng.start_check(JOBS, job) if stage == "check" else eng.start_swap(JOBS, job)
    jobs.commit()
    return bool(out)


@app.function(image=light, volumes={JOBS: jobs}, cpu=1, timeout=600)
def read_result(job: str, stage: str):
    jobs.reload()
    return _eng().result_path(JOBS, job, stage).read_bytes()


@app.function(image=light, volumes={JOBS: jobs}, schedule=modal.Period(hours=6), timeout=600)
def sweep_old_jobs():
    """Job folders (uploads, ComfyUI outputs and checkpoints, results) are deleted after 3 days."""
    eng = _eng()
    jobs.reload()
    n = eng.tsvc.sweep(JOBS)
    jobs.commit()
    return n


@app.function(image=light, volumes={MODELS: models, JOBS: jobs}, cpu=2, timeout=600, max_containers=3)
@modal.concurrent(max_inputs=4)
@modal.asgi_app(requires_proxy_auth=True)
def web():
    """The HTTP API (h3_api.py) the Syok router calls with the user's Modal proxy token. The router adds X-Syok-Country
    (from Cloudflare's request.cf.country) and strips any client-sent copy; the API fails closed without it."""
    eng = _eng()
    import h3_api

    def reload():
        for vol in (jobs, models):
            try:
                vol.reload()
            except Exception:  # a volume with files open by a concurrent request cannot reload; the next request will
                pass

    def weights_state():
        return eng.weights_state(MODELS)

    def faces_weights_state():
        return eng.weights_state(MODELS, stages=("faces",))

    return h3_api.build_h3_app(JOBS, check_job.spawn, swap_job.spawn, lambda: fetch_models.spawn({}), weights_state,
                               before_read=reload, after_write=jobs.commit, spawn_faces=faces_job.spawn,
                               faces_weights_state=faces_weights_state,
                               model_weights_state=lambda m: eng.weights_state(MODELS, model=m),
                               spawn_model_weights=lambda m: fetch_models.spawn({}, [m]), spawn_film=film_job.spawn,
                               film_weights_state=lambda: eng.film_weights_state(MODELS),
                               spawn_film_weights=fetch_film_models.spawn,
                               guide_weights_state=lambda: eng.film_weights_state(MODELS, guide=True),
                               spawn_guide_weights=lambda: fetch_film_models.spawn(True), spawn_mesh=mesh_job.spawn,
                               mesh_weights_state=lambda: eng.mesh_weights_state(MODELS),
                               spawn_mesh_weights=fetch_mesh_models.spawn, spawn_scan=scan_job.spawn,
                               scan_weights_state=lambda: eng.scan_weights_state(MODELS),
                               spawn_scan_weights=fetch_scan_models.spawn, spawn_lips=lips_check.spawn,
                               lips_weights_state=lambda: eng.lips_weights_state(MODELS),
                               spawn_lips_weights=fetch_lips_models.spawn, spawn_motion=motion_job.spawn,
                               motion_weights_state=lambda: eng.motion_weights_state(MODELS),
                               spawn_motion_weights=fetch_motion_models.spawn)


# ---------------------------------------------------------------- local entry points

@app.local_entrypoint()
def fetch(sources: str = "", models: str = "hybrid-b25,hybrid-b20", film: bool = True, mesh: bool = True, scan: bool = True,
          lips: bool = True, motion: bool = True):
    """--sources (optional): a JSON file {file: {"repo_id": "owner/name", "path_in_repo": "...", "revision": "..."}} that
    overrides the verified sources built into h3_engine.MODEL_SOURCES. Without it the built-in sources are used.
    --models: the hybrid H3 models to fetch too (comma separated; "" = none). Default: both hybrids (about 42 GB).
    --film (default) / --no-film: the film clip files too (about 23 GB).
    --mesh (default) / --no-mesh: the 3D model files too (about 9 GB).
    --scan (default) / --no-scan: the 3D scan weights too (about 5 GB).
    --lips (default) / --no-lips: the new-words weights too (about 15 GB).
    --motion (default) / --no-motion: the movement weights too (about 2.4 GB)."""
    override = json.loads(Path(sources).read_text()) if sources else {}
    chosen = [m.strip() for m in models.split(",") if m.strip()]
    print("\n".join(fetch_models.remote(override, chosen)))
    if film:
        print("\n".join(fetch_film_models.remote()))
    if mesh:
        print("\n".join(fetch_mesh_models.remote()))
    if scan:
        print("\n".join(fetch_scan_models.remote()))
    if lips:
        print("\n".join(fetch_lips_models.remote()))
    if motion:
        print("\n".join(fetch_motion_models.remote()))


@app.local_entrypoint()
def sizes(sha: bool = False):
    """Every model file's size (and with --sha the sha256 of each hybrid on the Volume), plus the whole Volume's size."""
    r = model_sizes.remote(sha)
    total = 0
    for row in r["files"]:
        n = row["bytes"]
        line = f"{row['name']}: {'MISSING' if n is None else f'{n} bytes ({n / 1e9:.2f} GB)'}"
        if row.get("model"):
            line += f" [model {row['model']}; expected {row['want_bytes']} bytes, size {'OK' if n == row['want_bytes'] else 'NOT OK'}"
            if "sha256" in row:
                line += f"; sha256 {row['sha256']} {'OK' if row['sha256'] == row['want_sha256'] else 'NOT OK'}"
            line += "]"
        print(line)
        total += n or 0
    print(f"model files total {total} bytes ({total / 1e9:.1f} GB)")
    print(f"VOLUME syok-h3-models total {r['volume_bytes']} bytes ({r['volume_bytes'] / 1e9:.2f} GB)")
    bad = [row["name"] for row in r["files"] if row.get("model") and row["bytes"] is not None
           and (row["bytes"] != row["want_bytes"] or ("sha256" in row and row["sha256"] != row["want_sha256"]))]
    if bad:
        raise SystemExit("Wrong size or sha256: " + ", ".join(bad))


@app.local_entrypoint()
def health():
    """Free check (CPU only): the same weights states /health reports, for the original model, Fix faces and each model."""
    print(json.dumps(weights_report.remote(), indent=1))


@app.local_entrypoint()
def new(video: str, photo: str, consent: str = "", margin: str = "normal", start: float = 0.0, length: float = 0.0,
        seed: int = 0, resolution: str = "480p", role: str = "", target: str = "person", hat_fix: bool = False,
        no_lip_sync: bool = False, motion: int = 512, clip_seconds: float = 6.0, model: str = "ref2va"):
    """--model: the H3 model (ref2va = the original, hybrid-b25, hybrid-b20); the job keeps it for the swap and Fix faces."""
    if consent != "yes":
        raise SystemExit("Only use photos and videos of people who agreed to it (or fictional characters). Re-run with --consent yes.")
    settings = dict(margin=margin, start=start, length=length, seed=seed, resolution=resolution, role=role, target=target,
                    hat_fix=hat_fix, no_lip_sync=no_lip_sync, motion=motion, clip_seconds=clip_seconds)
    st = new_job.remote(Path(video).read_bytes(), Path(photo).read_bytes(), Path(photo).suffix, consent, settings, model)
    print(json.dumps(st, indent=1))
    print(f"Next: modal run h3_app.py::check --job {st['job']}")


@app.local_entrypoint()
def check(job: str, out: str = "check.mp4"):
    queue.remote(job, "check")
    print(json.dumps(check_job.remote(job), indent=1))
    Path(out).write_bytes(read_result.remote(job, "check"))
    print("Saved", out)


@app.local_entrypoint()
def swap(job: str, out: str = "h3.mp4"):
    if queue.remote(job, "swap"):
        print("Resuming from the last finished clip.")
    print(json.dumps(swap_job.remote(job), indent=1))
    Path(out).write_bytes(read_result.remote(job, "swap"))
    print("Saved", out)


@app.function(image=light, volumes={JOBS: jobs}, cpu=1, timeout=300)
def queue_faces(job: str, mode: str):
    """Mark Fix faces queued (refuses it before the swap is done, while running, or once done)."""
    eng = _eng()
    jobs.reload()
    out = eng.start_faces(JOBS, job, mode)
    jobs.commit()
    return bool(out)


@app.local_entrypoint()
def fixfaces(job: str, mode: str = "photo", out: str = "faces.mp4"):
    """Optional and paid. Uses the InsightFace buffalo_l face model: non-commercial research use only (see docs/H3.md)."""
    missing = model_missing_faces.remote()
    if missing:
        raise SystemExit("Fix faces model files are missing: " + ", ".join(missing) + ". Run: modal run h3_app.py::fetch")
    queue_faces.remote(job, mode)
    print(json.dumps(faces_job.remote(job), indent=1))
    Path(out).write_bytes(read_result.remote(job, "faces"))
    print("Saved", out)


@app.local_entrypoint()
def status(job: str):
    print(json.dumps(job_status.remote(job), indent=1))
