# Film clip graph (`film.api.json`)

Start picture, optional end picture and one sentence -> a clip with sound, with MiniMax H3's first-and-last-frame model.
ComfyUI API format. `h3_engine.film_graph` fills in the pictures, sentence, size, frame count and seed, and removes the end
picture loader and `last_frame` when there is no end picture.

## Where each part comes from

| Part | Source | Licence |
|---|---|---|
| Node chain and settings: `MiniMaxH3ImageToVideo`, `RandomNoise`, `KSamplerSelect` (`res_multistep`), `BasicScheduler` (`simple`, 8 steps), `BasicGuider`, `SamplerCustomAdvanced`, `VAEDecode`, `VAEDecodeAudio`, `CreateVideo` (24 fps), turbo LoRA at strength 1 | ComfyUI's official template [`video_minimax_h3_i2v.json`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_i2v.json) with its `turbo_mode` on (read 26 Dec 2026), rewritten by hand in API form; its upscale and context-window branches are left out | MIT, Copyright (c) Comfy Org |
| Node classes and input names | ComfyUI v0.41.2 (`b53f77a`, the revision `h3_app.py` pins): `comfy_extras/nodes_minimax_h3.py`, `nodes_video.py`, `nodes.py`. Core nodes only; `film_job` starts ComfyUI with `--disable-all-custom-nodes` | ComfyUI is GPL-3.0 (installed at build time, not stored here) |
| `minimax_h3_fl2va_pruned_int8_convrot.safetensors`, `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | `Comfy-Org/MiniMax-H3` at `7361244d` (the LoRA is lightx2v's Turbo) | MiniMax H3 Community License: not in the US, EU, UK or South Korea |
| Text encoder `qwen3vl_32b_minimax_h3_int4_convrot.safetensors` and the two VAEs | the files the swap already uses (the template names an `nvfp4` encoder instead) | see `docs/H3.md` |

## Checked without a GPU (26 Dec 2026)

ComfyUI `b53f77a` on CPU, no custom node packs, with empty placeholder model files: `POST /prompt` accepted the graph with and without the end
picture (`node_errors: {}`); the run then stopped at the first empty file (`VAELoader (7): Error while deserializing header:
header too small`), as expected. A wrong file name, a wrong class name, a removed `vae` input and a wrong sampler name were
each refused with 400. `CreateVideo` + `SaveVideo` (nodes 16 and 17) were also run for real on blank frames and silence and
wrote an H.264 + AAC MP4. **Never run with the real weights.**
