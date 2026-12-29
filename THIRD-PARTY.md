# Third party

- H3 engine (`h3_engine.py`, `h3_app.py`): `workflows/openjutsu/simple.api.json`, `mask.api.json` and `face.api.json` are
  verbatim copies of D3voz/openjutsu's workflow exports (commit 7fe118b, 7fe118bb5a61fcfac0148e1bfea3dd29884dbf26), and the
  graph patching in `h3_engine.py` is a Python port of openjutsu's `lib/simple.ts`, `lib/clips.ts` and `lib/face.ts`. MIT, Copyright (c) 2026 D3voz; the licence text is in `workflows/openjutsu/LICENSE`.
- The H3 engine installs at build time (not stored here): ComfyUI (GPL-3.0) and the custom-node packs listed in `h3_app.py`
  (check each pack's own licence), and loads MiniMax H3, Qwen3-VL and SAM 3.1 weights whose licences are separate. MiniMax
  H3's licence has regional restrictions (see README); check it before any commercial use.
- Ideas only (no code copied) from abdullayevziyodulla/open-genjutsu (MIT): delivering the original soundtrack untouched
  (`swapkit.mux_original_audio`).
- Fix faces (optional, opt-in only; `face.api.json`, `h3_engine.prune_face`, `h3_app.faces_job`), installed or downloaded at
  build / fetch / first-run time, not stored here:
  - Node packs: Carasibana/ComfyUI-H3-FaceRefine at 79a97ce (MIT) and ltdrdata/ComfyUI-Impact-Pack at 5bed9d5 (GPL-3.0; only
    its SAMLoader is used); D3voz/comfyui-h3-oneclick-swap (MIT, already installed) supplies H3 Face Fix Chunks / Join.
  - InsightFace (Python package 0.7.3; the code is MIT) and its `buffalo_l` face model, which InsightFace downloads into the
    models Volume on the first Fix faces run. **`buffalo_l` is licensed for non-commercial research use only.**
  - `face_yolov8m.pt` and `person_yolov8m-seg.pt` from Bingsu/adetailer (revision 53cc19d): Ultralytics YOLO weights,
    **AGPL-3.0** (openjutsu's README; the Hugging Face card says Apache-2.0 for the repo).
  - `sam_vit_b_01ec64.pth` from Meta's segment-anything (Apache-2.0), downloaded from the official
    `dl.fbaipublicfiles.com` URL and checked against its sha256.
  - Because of the `buffalo_l` and AGPL terms, Fix faces is never automatic: the user starts it, and the web card says so.
- Film clip job (`workflows/film/film.api.json`): node chain and settings follow ComfyUI's official template
  `video_minimax_h3_i2v.json` (Comfy-Org/workflow_templates, MIT, Copyright (c) Comfy Org). It loads MiniMax H3's
  first-and-last-frame weights and the lightx2v turbo LoRA (both from Comfy-Org/MiniMax-H3, MiniMax H3 Community License).
  Details: `workflows/film/README.md`.
- 3D model job (`workflows/mesh/mesh.api.json`, ComfyUI's own nodes only): node chain follows ComfyUI's official template
  `3d_pixal3d_trellis2_image_to_model.json` (Comfy-Org/workflow_templates, MIT, Copyright (c) Comfy Org). The official
  microsoft/TRELLIS.2 code is NOT used (it needs NVIDIA's non-commercial nvdiffrast and nvdiffrec). Weights, downloaded into
  the user's own Modal Volume, not stored here (licences read 27 Dec 2026):
  - TRELLIS.2 (`Comfy-Org/TRELLIS.2`, from `microsoft/TRELLIS.2-4B`): MIT, <https://huggingface.co/microsoft/TRELLIS.2-4B>.
  - BiRefNet (`Comfy-Org/BiRefNet`, from `ZhengPeng7/BiRefNet`): MIT, <https://huggingface.co/Comfy-Org/BiRefNet> and
    <https://github.com/ZhengPeng7/BiRefNet>.
  - DINOv3 ViT-L (`clip_vision/dino_v3_vit_l.safetensors`): Meta's **DINOv3 License**,
    <https://ai.meta.com/resources/models-and-libraries/dinov3-license/>, copied in `licenses/DINOv3-LICENSE.md` and put
    beside the weights on the Volume. Worldwide and royalty-free, no non-commercial limit; it forbids military or warfare
    uses and the development or use of guns or illegal weapons (and other uses Trade Controls prohibit); whoever passes the
    weights on must pass the licence on and show "Built with DINOv3". **Built with DINOv3.**
- New words on a video (`lips_core.py`), installed at build or fetch time, not stored here (licences read 29 Dec 2026):
  - TaoLiveAIGC/TBDub at 19e18e4b, code and weights: Apache-2.0, "software derived from X-Dub and DiffSynth-Studio" (its NOTICE).
  - Wan2.2 VAE from `KlingTeam/X-Dub`: Apache-2.0. `facebook/hubert-large-ll60k`: Apache-2.0.
  - MediaPipe 0.10.21 (Apache-2.0) and Google's `face_landmarker.task`, downloaded from Google when the image is built. The
    model file's own licence card has not been read. InsightFace is not used.
  - DejaVu Sans Bold (Bitstream Vera licence) draws the "AI" mark.
- 3D scan job (`scan_core.py`, `scan_gpu.py`, image from `requirements-scan.txt`), installed at build or fetch time, not
  stored here (package licences as PyPI states them, read 27 Dec 2026):
  - Code: facebookresearch/map-anything at b9e220cd (Apache-2.0); nerfstudio-project/gsplat at 937e2991 (Apache-2.0, with the
    GLM submodule, MIT); facebookresearch/dinov2 at b8931f7b (Apache-2.0). `.spz` is written by our own code following
    nianticlabs/spz (MIT). The Inria 3DGS code, COLMAP / SiftGPU, MoGe-2, DUSt3R / MASt3R / VGGT and SHARP are not used.
  - Weights: `facebook/map-anything-apache` (Apache-2.0) only, never `facebook/map-anything` (non-commercial).
  - Python packages: Apache-2.0: hf-xet, huggingface-hub, opencv-python-headless (its wheel bundles FFmpeg, LGPL), requests,
    safetensors, timm, wadler-lindig. MIT: charset-normalizer, einops, filelock, hydra-core, jaxtyping, markdown-it-py,
    mdurl, pyyaml, rich, setuptools, triton, urllib3, wheel. BSD: antlr4-python3-runtime, fsspec, idna, jinja2, markupsafe,
    mpmath, networkx, numpy (its wheel bundles OpenBLAS, BSD, and libgfortran, GPL with the runtime exception), omegaconf,
    pygments, sympy, torch, torchvision, uniception. Other: certifi (MPL-2.0), tqdm (MPL-2.0 and MIT), ninja (Apache-2.0 and
    BSD), packaging (Apache-2.0 or BSD-2), pillow (MIT-CMU), typing-extensions (PSF-2.0).
  - NVIDIA proprietary (NVIDIA's licence, installed with torch): nvidia-cublas, -cuda-cupti, -cuda-nvrtc, -cuda-runtime,
    -cudnn, -cufft, -curand, -cusolver, -cusparse, -cusparselt, -nccl, -nvjitlink, -nvtx.
  - System: base image `nvidia/cuda:12.4.1-devel` (NVIDIA CUDA EULA), with git (GPL-2.0), build-essential, libgl1 and
    libglib2.0-0 (LGPL) from apt.
- Movement job (`motion_core.py`, `motion_gpu.py`, image from `requirements-motion.txt`), installed at build or fetch
  time, not stored here (licences read 29 Dec 2026):
  - Code: nv-tlabs/kimodo at e1c219c9 (Apache-2.0), with its MotionCorrection extension (Apache-2.0), which compiles against
    Eigen (MPL-2.0, Debian's `libeigen3-dev`) and pybind11 (BSD); ubaada/kimodo-qwen-adapter at 9d78389a (Apache-2.0).
  - Weights: `nvidia/Kimodo-SOMA-RP-v1.2` under the **NVIDIA Open Model License** (commercial use allowed; whoever passes the
    weights on must pass the licence on with the notice "Licensed by NVIDIA Corporation under the NVIDIA Open Model
    License"; both are put beside the weights on the Volume). The SMPL-X models of Kimodo are research-only and are NOT used.
    `ubaada/kimodo-qwen3-0.6b-adapter` and `Qwen/Qwen3-Embedding-0.6B`: Apache-2.0. They stand in for the gated Llama text
    reader, so no Hugging Face token is needed.
  - Python packages (as PyPI states them): Apache-2.0: accelerate, hf-xet, huggingface-hub, opencv-python-headless (its wheel
    bundles FFmpeg, LGPL), peft, safetensors, tokenizers, transformers. MIT: annotated-doc, annotated-types, anyio, einops,
    filelock, h11, hydra-core, markdown-it-py, mdurl, pydantic, pydantic-core, pyyaml, rich, setuptools, triton, typer,
    typer-slim, typing-inspection, wheel. BSD: antlr4-python3-runtime, fsspec, httpcore, httpx, idna, jinja2, markupsafe,
    mpmath, networkx, numpy, omegaconf, psutil, pybind11, pygments, scipy, sympy, torch. Other: certifi (MPL-2.0), tqdm
    (MPL-2.0 and MIT), packaging (Apache-2.0 or BSD-2), regex (Apache-2.0 and CNRI-Python), shellingham (ISC),
    typing-extensions (PSF-2.0).
  - NVIDIA proprietary (NVIDIA's licence, installed with torch): the same nvidia-*-cu12 packages as the 3D scan job.
  - System: base image `python:3.12` (Debian), with git (GPL-2.0), build-essential, cmake (BSD), libgl1 and libglib2.0-0
    (LGPL) from apt.
