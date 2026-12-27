# 3D object graph (`mesh.api.json`)

One picture -> one `.glb` with its textures inside (base colour; ambient occlusion, roughness and metallic in one map; a
normal map), with TRELLIS.2. ComfyUI API format. `h3_engine.mesh_graph` fills in the picture, the seed and the detail
setting. Built with DINOv3.

## Where each part comes from

| Part | Source | Licence |
|---|---|---|
| Node chain and settings | ComfyUI's official template `3d_pixal3d_trellis2_image_to_model.json` (Comfy-Org/workflow_templates) as packaged in `comfyui-workflow-templates` 0.11.86, the version ComfyUI v0.41.2 requires: its TRELLIS.2 branch, rewritten by hand in API form. The copy on the repository's `main` is newer than v0.41.2 (its `RemeshMesh` values do not exist there) | MIT, Copyright (c) Comfy Org |
| Node classes and input names | ComfyUI v0.41.2 (`b53f77a`): `comfy_extras/nodes_trellis2.py`, `nodes_mesh_postprocess.py`, `nodes_save_3d.py`, `nodes_bg_removal.py`, `nodes_images.py`. Core nodes only; `mesh_job` starts ComfyUI with `--disable-all-custom-nodes --disable-metadata` | ComfyUI is GPL-3.0 (installed at build time, not stored here) |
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
| Triangles | 700,000 | standard 100,000, high 300,000 | Open World imports up to 1,000,000 triangles and 50 MB |
| Texture size | 4096 (base colour, metallic, roughness), 2048 (normal) | 2048 | to stay under 50 MB (not measured with real output) |
| Seeds | 56, 42, 42, 43 | the job's seed in all four samplers | one seed per job |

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
