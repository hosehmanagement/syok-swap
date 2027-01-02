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

## Speed test (`recipe=compare`, added 31 Dec 2026)

One graph, one run, one mp4 holding the same shot three times, one after the other: **usual, half the steps, sparse**.
`h3_engine.film_compare` adds nodes 18-33 to the filled graph; nodes 1-17 are the usual clip's (only `CreateVideo` takes the
joined frames and sound). Loaders, pictures, words, `MiniMaxH3ImageToVideo` and the seed node are shared. No new model file.
Held at 480p and at most 5 s. The order ComfyUI runs the three samplers in is its own and does not change the film.

| Part | Nodes | Settings |
|---|---|---|
| usual | 10-15 | as above: 8 steps, `res_multistep`, `simple` |
| half the steps | 18-24 | the same LoRA file through `MiniMaxH3SigmaShift` (`shift_video` 12, `shift_audio` 3), 4 steps, `euler`, `simple`. The LoRA maker's table allows 8 or 4 steps for this file |
| sparse | 25-29 | the usual sampler and schedule with the model patched by ComfyUI's core `BlockSparseAttention` (`comfy_extras/nodes_sparse_attention.py`): `selection` `sol-attn`, `selection.tau` 1.3, `start_percent` 0.2, `end_percent` 1, `min_tokens` 0, `extra_tokens` 256, `sink_conditioning` `exact_kv`, `verbose` true |
| join | 30-33 | core `ImageBatch` for the frames, core `AudioConcat` for the sound |

**Timings.** After the run, `h3_engine.record_film_speeds` reads the progress bars in ComfyUI's log and puts
`speeds: [{name, steps, seconds, perStep}]` and `sparse_ran` in the job (`GET /status`); no log text is returned. The 4-step bar
is `half`; of the two 8-step bars, `sparse` is the one with the sparse node's lines inside it. A sampler that cannot be told
apart for certain is left out. `seconds` is the bar's time in whole seconds; `perStep` is measured from the third step on.
`sparse_ran` is true only if the node logged that it used its sparse kernel (`null`: the log could not be read).

**Checked without a GPU (31 Dec 2026):** ComfyUI `b53f77a` on CPU with empty model files accepted the compare graph with and
without the end picture (`node_errors: {}`); wrong or missing inputs on the added nodes were refused, except an unknown
`selection` name, which submit does not check. With a tiny random H3 model and stand-ins for the text encoder and VAEs, the
three samplers (shift node and sparse node included) ran for real; the joining nodes and `SaveVideo` ran on stand-in shots and
made the three in order. **Never run on a GPU or with the real weights:** whether sparse attention really runs there, and how
fast each shot is, are not known.

## Checked without a GPU (26 Dec 2026)

ComfyUI `b53f77a` on CPU, no custom node packs, with empty placeholder model files: `POST /prompt` accepted the graph with and without the end
picture (`node_errors: {}`); the run then stopped at the first empty file (`VAELoader (7): Error while deserializing header:
header too small`), as expected. A wrong file name, a wrong class name, a removed `vae` input and a wrong sampler name were
each refused with 400. `CreateVideo` + `SaveVideo` (nodes 16 and 17) were also run for real on blank frames and silence and
wrote an H.264 + AAC MP4. **Never run with the real weights.**

# Guide clip graph (`guide.api.json`)

A guide clip, 1 to 9 pictures and words -> a clip with sound, with MiniMax H3's reference model. `h3_engine.guide_graph` adds
one `LoadImage` per picture (`ref_images.ref_image_0` is `<Picture 1>`) and fills in the words, size, frame count and seed.

| Part | Source | Licence |
|---|---|---|
| `MiniMaxH3ReferenceToVideo` (`ref_image_size` `match`), `res_multistep`, `simple`, 20 steps, `BasicGuider`, no LoRA | ComfyUI's official template [`video_minimax_h3_r2v.json`](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_r2v.json) with its turbo mode, context windows and upscale off (read 31 Dec 2026), rewritten by hand in API form | MIT, Copyright (c) Comfy Org |
| `LoadVideo` -> `GetVideoComponents` -> `ref_videos.ref_video_0` | ComfyUI v0.41.2 core nodes (`comfy_extras/nodes_video.py`) | GPL-3.0 (installed at build time) |
| `minimax_h3_ref2va_pruned_int8_convrot.safetensors`, text encoder, VAEs | the files the swap already uses | MiniMax H3 Community License: not in the US, EU, UK or South Korea |

Checked on 31 Dec 2026 in ComfyUI v0.41.2 on a CPU, with empty stand-in model files: the graph with a guide clip and two pictures is
accepted without a node error and stops only at the first (empty) model file; a wrong link, a missing prompt or a wrong model name is
refused. The part that reads the guide clip (`LoadVideo` -> `GetVideoComponents`) ran and gave back 124 frames of 864x480 at 24 fps.
**One real clip on a GPU (31 Dec 2026):** 480p, 124 frames, two people, about 5 minutes and roughly US$0.33; see `docs/H3.md`.
**Not checked yet:** 576p, memory, larger groups, fast movement.
