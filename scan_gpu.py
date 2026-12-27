"""The 3D scan job's two graphics-card steps: MapAnything (camera positions and points) and gsplat (training). Only
h3_app.scan_job imports this, inside its own image; torch, mapanything and gsplat are imported inside the functions.

Weights: facebook/map-anything-apache ONLY, read from the models Volume with Hugging Face offline. The DINOv2 *code* the
model is built from is a pinned checkout in the image (no weights of its own are loaded: they are in the model file).

The training loop follows gsplat's own examples/simple_trainer.py with its "mcmc" settings (Apache-2.0, commit
937e29912570c372bed6747a5c9bf85fed877bae): MCMC has a hard upper number of splats. Colour has no view dependence
(SH degree 0), which keeps the files small. Its SSIM is written here, so no further compiled package is needed.
"""
import math
import time

import numpy as np

import scan_core as sc

DINOV2_DIR = "/opt/dinov2"
DINOV2_MEAN, DINOV2_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
INIT_OPACITY, INIT_SCALE = 0.5, 1.0           # INIT_SCALE: of the size scan_core.initial_points gives
MEANS_LR, SCALES_LR, QUATS_LR, OPACITIES_LR, COLOUR_LR = 1.6e-4, 5e-3, 1e-3, 5e-2, 2.5e-3
OPACITY_REG, SCALE_REG, SSIM_WEIGHT = 0.01, 0.01, 0.2
POSE_LR, POSE_REG = 1e-5, 1e-6


def size_for(aspect):
    """The model's own table of picture sizes (long side 518, multiples of 14)."""
    from mapanything.utils.image import find_closest_aspect_ratio
    return find_closest_aspect_ratio(aspect, 518)


def load_model(weights_dir, dinov2_dir=DINOV2_DIR, device="cuda"):
    import torch
    hub_load = torch.hub.load

    def pinned(repo, model, *args, **kwargs):
        if repo != "facebookresearch/dinov2":
            raise RuntimeError(f"unexpected code download: {repo}")
        kwargs.pop("force_reload", None)
        return hub_load(dinov2_dir, model, *args, source="local", **kwargs)

    torch.hub.load = pinned
    try:
        from mapanything.models import MapAnything
        return MapAnything.from_pretrained(str(weights_dir), strict=True).to(device).eval()
    finally:
        torch.hub.load = hub_load


def geometry(model, images):
    """[(h, w, 3) uint8], all one size -> scan_core.run_scan's views."""
    import torch
    mean = torch.tensor(DINOV2_MEAN)[:, None, None]
    std = torch.tensor(DINOV2_STD)[:, None, None]
    views = [{"img": ((torch.from_numpy(np.array(i)).permute(2, 0, 1).float() / 255 - mean) / std)[None],
              "data_norm_type": ["dinov2"]} for i in images]
    with torch.no_grad():
        outputs = model.infer(views, memory_efficient_inference=True, minibatch_size=1, use_amp=True, amp_dtype="bf16",
                              apply_mask=True, mask_edges=True)
    out = []
    for p in outputs:
        np32 = lambda key: p[key][0].float().cpu().numpy()
        pts, pts_cam = np32("pts3d"), np32("pts3d_cam")
        mask = p["mask"][0, ..., 0].cpu().numpy().astype(bool) if "mask" in p else np.ones(pts.shape[:2], bool)
        mask &= np.isfinite(pts).all(axis=-1) & (pts_cam[..., 2] > 0)
        out.append({"pose": np32("camera_poses").astype(np.float64), "K": np32("intrinsics"), "pts": pts,
                    "pts_cam": pts_cam, "mask": mask})
    return out


def ssim(a, b):
    """Mean structural similarity of two (1, 3, h, w) pictures in 0..1: 11 px Gaussian window, sigma 1.5."""
    import torch
    import torch.nn.functional as F
    x = torch.arange(11, dtype=a.dtype, device=a.device) - 5
    g = torch.exp(-x ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()
    window = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)
    blur = lambda t: F.conv2d(t, window, groups=3)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).mean()


def _moved(c2w, delta):
    """The camera moved by a small learnt step: delta = 3 of position + 6 of rotation (two axes, Gram-Schmidt)."""
    import torch
    import torch.nn.functional as F
    identity = torch.tensor([1.0, 0, 0, 0, 1, 0], device=delta.device)
    a, b = (delta[3:] + identity).split(3)
    x = F.normalize(a, dim=0)
    y = F.normalize(b - (x @ b) * x, dim=0)
    step = torch.eye(4, device=delta.device)
    step[:3, :3] = torch.stack([x, y, torch.linalg.cross(x, y)])
    step[:3, 3] = delta[:3]
    return c2w @ step


def train(cameras, init, quality, progress=lambda text: None, deadline=None, device="cuda", rasterization=None,
          strategy=None, steps=None, clock=time.time):
    """Returns (splats, steps done). `deadline` (a clock() time): training stops there and what exists is kept, so a paid run
    that is slower than expected still ends with a result before Modal's time limit."""
    import torch
    if rasterization is None:
        from gsplat import rasterization
    q = sc.QUALITY[quality]
    steps = steps or q["steps"]
    if strategy is None:
        from gsplat.strategy import MCMCStrategy
        strategy = MCMCStrategy(cap_max=q["cap"], refine_start_iter=min(500, steps // 10),
                                refine_stop_iter=int(steps * 0.8), refine_every=100)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    centres = np.stack([c["pose"][:3, 3] for c in cameras])
    spread = float(np.linalg.norm(centres - centres.mean(axis=0), axis=1).max())
    reach = float(np.median(np.linalg.norm(init["xyz"] - centres.mean(axis=0), axis=1)))
    scene_scale = max(spread * 1.1, reach * 0.1, 1e-3)       # a camera that only turned has no spread of its own

    n = len(init["xyz"])
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
    quats = torch.zeros((n, 4), device=device)
    quats[:, 0] = 1
    params = {"means": t(init["xyz"]), "scales": torch.log(t(init["size"]) * INIT_SCALE)[:, None].repeat(1, 3),
              "quats": quats, "opacities": torch.full((n,), math.log(INIT_OPACITY / (1 - INIT_OPACITY)), device=device),
              "sh0": ((t(init["rgb"]) - 0.5) / sc.SH_C0)[:, None, :]}
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in params.items()})
    rates = {"means": MEANS_LR * scene_scale, "scales": SCALES_LR, "quats": QUATS_LR, "opacities": OPACITIES_LR,
             "sh0": COLOUR_LR}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in rates.items()}
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()
    poses = torch.zeros((len(cameras), 9), device=device, requires_grad=True)
    pose_optimizer = torch.optim.Adam([poses], lr=POSE_LR, weight_decay=POSE_REG)
    decay = 0.01 ** (1.0 / steps)
    schedulers = [torch.optim.lr_scheduler.ExponentialLR(o, gamma=decay) for o in (optimizers["means"], pose_optimizer)]

    order, done = [], 0
    for step in range(steps):
        if deadline is not None and step and clock() >= deadline:
            break
        if not order:
            order = list(rng.permutation(len(cameras)))
        i = int(order.pop())
        cam = cameras[i]
        pixels = torch.from_numpy(np.array(cam["image"])).to(device).float()[None] / 255
        h, w = pixels.shape[1:3]
        c2w = _moved(t(cam["pose"]), poses[i])
        render, _, info = rasterization(
            means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]), colors=params["sh0"], viewmats=torch.linalg.inv(c2w)[None],
            Ks=t(cam["K"])[None], width=w, height=h, sh_degree=0, packed=False)
        render = render[..., :3]
        loss = (render - pixels).abs().mean() * (1 - SSIM_WEIGHT) \
            + (1 - ssim(render.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2))) * SSIM_WEIGHT \
            + OPACITY_REG * torch.sigmoid(params["opacities"]).mean() + SCALE_REG * torch.exp(params["scales"]).mean()
        loss.backward()
        lr = schedulers[0].get_last_lr()[0]
        for o in list(optimizers.values()) + [pose_optimizer]:
            o.step()
            o.zero_grad(set_to_none=True)
        for s in schedulers:
            s.step()
        strategy.step_post_backward(params=params, optimizers=optimizers, state=state, step=step, info=info, lr=lr)
        done = step + 1
        if done % 500 == 0:
            progress(f"Training the 3D place: step {done:,} of {steps:,}")

    with torch.no_grad():
        out = {"xyz": params["means"], "f_dc": params["sh0"][:, 0, :], "opacity": params["opacities"],
               "log_scale": params["scales"], "quat": torch.nn.functional.normalize(params["quats"], dim=-1)}
        return {k: v.detach().float().cpu().numpy() for k, v in out.items()}, done
