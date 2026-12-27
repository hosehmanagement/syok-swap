# 3D object graph (`mesh.api.json`)

One picture -> one `.glb` with its textures inside (base colour; ambient occlusion, roughness and metallic in one map; a
normal map), with TRELLIS.2. ComfyUI API format. `h3_engine.mesh_graph` fills in the picture, the seed and the detail
setting. Built with DINOv3.

## Where each part comes from

| Part | Source | Licence |
|---|---|---|
| Node chain and settings | ComfyUI's official template `3d_pixal3d_trellis2_image_to_model.json` (Comfy-Org/workflow_templates) as packaged in `comfyui-workflow-templates` 0.11.86, the version ComfyUI v0.41.2 requires: its TRELLIS.2 branch, rewritten by hand in API form. The copy on the repository's `main` is newer than v0.41.2 (its `RemeshMesh` values do not exist there) | MIT, Copyright (c) Comfy Org |
| Node classes and input names | ComfyUI v0.41.2 (`b53f77a`): `comfy_extras/nodes_trellis2.py`, `nodes_mesh_postprocess.py`, `nodes_save_3d.py`, `nodes_bg_removal.py`, `nodes_images.py`. Core nodes, and the two keep/load nodes of `comfy_nodes/syok_keep` (this repository); `mesh_job` starts ComfyUI with `--disable-all-custom-nodes --disable-metadata --whitelist-custom-nodes syok_keep` | ComfyUI is GPL-3.0 (installed at build time, not stored here) |
| `trellis_2_int8_convrot.safetensors`, `trellis_2_shape_vae_bf16.safetensors`, `trellis_2_texture_vae_bf16.safetensors` | `Comfy-Org/TRELLIS.2` at `430a9d09`, a repackage of `microsoft/TRELLIS.2-4B` | MIT (the model cards of both, read 27 Dec 2026: <https://huggingface.co/microsoft/TRELLIS.2-4B>) |
| `dino_v3_vit_l.safetensors` | the same repository (its card says MIT, but this file is Meta's DINOv3) | DINOv3 License: [`licenses/DINOv3-LICENSE.md`](../../licenses/DINOv3-LICENSE.md) |
| `birefnet.safetensors` (background removal) | `Comfy-Org/BiRefNet` at `884af709`, a repackage of `ZhengPeng7/BiRefNet` | MIT (<https://huggingface.co/Comfy-Org/BiRefNet>, <https://github.com/ZhengPeng7/BiRefNet>, read 27 Dec 2026) |

Left out of the template on purpose: Pixal3D and MoGe (not wanted here), the previews, and the switch that skips background
removal.

## Differences from the template

| Setting | Template | Here | Why |
|---|---|---|---|
| DINOv3 file | `dino_v3_L_naf_fp32` (Pixal3D's, with the NAF upsampler) | `dino_v3_vit_l` | the TRELLIS.2 repository's own file; TRELLIS.2 does not use NAF |
| Crop padding | 1.1 | 1.0 | `Trellis2Conditioning`'s own note: 1.0 for TRELLIS.2 |
| Shape resolution | 1536 | standard 1024, high 1536 | |
| Triangles | 700,000 | standard 400,000, high 500,000 | see "Surface settings" below; Open World imports up to 1,000,000 triangles and 50 MB |
| Remesh resolution | 768 | standard 512, high 640 | see "Surface settings" below |
| Node 36 `SyokKeepMesh` | not there | between the decoders (24, 25) and node 26 | keeps the shape and colours from before the reduction |
| Texture size | 4096 (base colour, metallic, roughness), 2048 (normal) | 2048 | to stay under 50 MB (not measured with real output) |
| Seeds | 56, 42, 42, 43 | the job's seed in all four samplers | one seed per job |

## Surface settings (27 Dec 2026)

The first real run (Standard, a helmet; remesh 768, 100,000 triangles) came out crumpled: 214,645 triangles, so the target was
never reached, longest edge 0.68 of a 1 m object, 13,045 edges in more than two triangles, Euler number -26,459.

**Reproduced on a CPU with made-up shapes** (thin double shells built with TRELLIS.2's own `flexible_dual_grid_to_mesh`, with
thousands of small holes punched in them), running ComfyUI's own `RemeshMesh` and `DecimateMesh`. Each hole that the remesh
band does not close becomes a tunnel; decimation cannot remove tunnels, and once the legal cheap collapses are used up it
raises its cost threshold without limit and takes any collapse. The same shapes without holes reduce cleanly. The sizes were
scaled down to fit a small CPU (resolutions by a third, triangles by a ninth). Helmet, current -> new settings: distance to the
true surface (99th percentile) 0.28 -> 0.008, longest edge 0.85 -> 0.06, edges in more than two triangles 21 -> 0.

Each change alone also helped (coarser remesh; higher target). Did not help: `FillHoles` first, `smooth_iters` 0,
`project_back` 0.9, `sign_mode` sdf (much worse). Decimating without a remesh keeps the holes open.

**Not proven:** that the real run's holes are the same kind and size; the new settings on a real run; their run time and file
size (an estimate from the first run's bytes per triangle is 35 to 45 MB). `quality` in the job's status says how a run came out
(`long_edge_area_share` and `fold_share`: 0.83 and 0.43 on the crumpled run).

## Redo without a graphics card

Node 36 writes `comfy_out/keep/pre_reduction.pt` in the job folder (deleted with the job). `modal run h3_app.py::redo_mesh
--job <id> [--faces N] [--remesh N]` runs nodes 26 to 35 again on a CPU and replaces the job's result (the first stays as
`mesh.first.glb`). Nodes 1 to 25 (the models) need a graphics card and are not run. Time on a real shape is not measured; baking
on a CPU is expected to be slow, and Modal bills the CPU and memory.

## Code the TRELLIS.2 nodes use (checked at `b53f77a`, 27 Dec 2026)

Outside ComfyUI itself and Python's standard library, the files above and `comfy/ldm/trellis2`, `comfy_extras/mesh3d`,
`comfy/image_encoders/dino3.py` and `comfy/background_removal` import: `torch`, `torchvision`, `numpy`, `scipy`, `PIL`,
`av`, `blake3`, `tqdm` (all in ComfyUI's `requirements.txt`), `typing_extensions` (installed with torch) and `numba`.
`numba` is not in the requirements and is optional: `mesh3d/uv_unwrap/pack.py` catches its absence and packs the UV atlas
with torch instead. No nvdiffrast, nvdiffrec, kaolin, pytorch3d, pymeshlab or RMBG.

## Checked without a GPU (27 Dec 2026)

ComfyUI `b53f77a` on CPU, no custom node packs, with empty placeholder model files: `POST /prompt` accepted the graph in
both detail settings (`node_errors: {}`); the run then stopped at the first empty file (`VAELoader (13): Error while
deserializing header: header too small`), as expected. Refused with 400: a wrong class name, a wrong file name in each of the
five loaders, a removed `vae` or `mesh` input, a removed `sign_mode.qef` and a wrong sampler name. A wrong `sign_mode` value
was NOT refused at submit.

Nodes 26 to 35 (remesh to `SaveGLB`) were also run for real on a made-up sphere with made-up colours, with smaller numbers
so it fits a CPU (remesh 192, 20,000 triangles, 512 px maps): they wrote a 1.1 MB `.glb` with three embedded PNG textures,
normals and tangents. **Nothing has been run with the real weights.**
