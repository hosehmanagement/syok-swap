"""The 3D scan job's pure logic (no torch, no Modal, no GPU): the upload rules, the camera maths, one picture's points turned
into splats, and the .spz / .ply files. numpy and Pillow only, so all of it is tested on a CPU (tests/test_h3_scan.py).

Conventions
    splats   dict of float32 arrays: xyz (N,3), f_dc (N,3: colour = 0.5 + SH_C0 * f_dc), opacity (N: before the sigmoid),
             log_scale (N,3), quat (N,4: w x y z)
    camera   OpenCV (x right, y down, z forward); a pose is camera-to-world, 4x4
    files    y up (x right, z towards the viewer), written like that in BOTH the .spz and the .ply
"""
import gzip
import io
import math
import stat
import struct
import zipfile

import numpy as np
from PIL import Image, ImageOps

from texture_service import JobError

MB = 1024 * 1024
MODES = ("photos", "picture")
QUALITIES = ("quick", "full")
DEFAULT_QUALITY = "quick"

# ---- upload limits. The Syok router passes at most 96 MB (form overhead included), so the zip stays under that.
MIN_PHOTOS, MAX_PHOTOS = 2, 120
MAX_ZIP_BYTES = 94 * MB
MAX_REQUEST_BYTES = 96 * MB
MAX_FILE_BYTES = 20 * MB                 # one photo in the zip, and the single picture
MAX_UNPACKED_BYTES = 400 * MB
MAX_PIXELS = 50_000_000
MIN_SIDE = 64
MAX_ASPECT = 4.0
STORED_LONG_SIDE = 1600                  # photos are kept at most this large; nothing below uses more
MAX_DIRECTORY_BYTES = 64 * 1024          # 120 short names need far less; more means a zip with too many entries
PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png")

# ---- quality. NOT MEASURED: no scan has run on a graphics card yet, so these are chosen from gsplat's own defaults
# (30,000 steps is its full run, 7,000 its first checkpoint) with the 45 minute cap in mind. "quick" costs the least and
# is the default, "full" trains about three times longer on larger pictures.
#   long_side   training pictures: 2x / 3x the 518 px the geometry model looks at
#   steps, cap  training steps and the most splats there may ever be
#   init        splats the training starts from
#   upsample    picture mode (no training): splats per geometry pixel along each side
QUALITY = {
    "quick": {"long_side": 1036, "steps": 7_000, "cap": 1_000_000, "init": 300_000, "upsample": 1},
    "full": {"long_side": 1554, "steps": 20_000, "cap": 2_500_000, "init": 600_000, "upsample": 2},
}

MAX_PLY_BYTES = 400 * 1000 * 1000
MAX_ABS_COORD = 2000.0                   # .spz stores 24-bit fixed point with 12 fraction bits: +-2048
MIN_ALPHA = 0.005
SH_C0 = 0.28209479177387814

PLACED_AGREE = 0.10                      # share of one photo's points another photo must also see (NOT MEASURED on real photos)
AGREE_DEPTH = 0.05                       # "also see" = the depths agree within 5%
PLACED_NEEDED = 0.60                     # fewer placed photos than this: nothing is made
EDGE_JUMP = 0.04                         # picture mode: a neighbouring pixel this much nearer/farther = a depth edge


class ScanError(ValueError):
    """A scan that cannot be made from these pictures. The message is shown to the person."""


# ---------------------------------------------------------------- uploads

def normalize_settings(mode, quality=None):
    if mode not in MODES:
        raise JobError("Mode must be photos or picture.")
    quality = quality or DEFAULT_QUALITY
    if quality not in QUALITIES:
        raise JobError("Quality must be quick or full.")
    return {"mode": mode, "quality": quality}


def read_image(data, what="picture"):
    """A JPEG or PNG -> the JPEG the job keeps: fully decoded (a cut-off file is refused), turned the way the camera held
    it, see-through parts on white, at most STORED_LONG_SIDE, without EXIF (so no location goes to the job folder)."""
    bad = f"The {what} is not a JPEG or PNG picture that can be read."
    if len(data) > MAX_FILE_BYTES:
        raise JobError(f"The {what} is larger than {MAX_FILE_BYTES // MB} MB.")
    try:
        img = Image.open(io.BytesIO(data), formats=("JPEG", "PNG"))
        w, h = img.size
    except Exception:
        raise JobError(bad) from None
    if w * h > MAX_PIXELS:
        raise JobError(f"The {what} has more than {MAX_PIXELS // 1_000_000} million pixels.")
    if min(w, h) < MIN_SIDE or max(w, h) / min(w, h) > MAX_ASPECT:
        raise JobError(f"The {what} must be at least {MIN_SIDE} px on each side and at most {MAX_ASPECT:.0f}:1.")
    try:
        if img.format in ("JPEG", "MPO"):
            r = STORED_LONG_SIDE / max(w, h)
            if r < 1:
                img.draft("RGB", (math.ceil(w * r), math.ceil(h * r)))
        img.load()
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
        if img.mode.startswith("I;16"):
            img = Image.fromarray((np.asarray(img) >> 8).astype(np.uint8))
        img = img.convert("RGB")
        img.thumbnail((STORED_LONG_SIDE, STORED_LONG_SIDE), Image.LANCZOS)
        out = io.BytesIO()
        img.save(out, "JPEG", quality=95)
    except Exception:
        raise JobError(bad) from None
    return out.getvalue()


def _check_directory(data):
    """Refuse a huge central directory BEFORE zipfile reads it into memory (and zip64, which a 94 MB upload never needs)."""
    at = data.rfind(b"PK\x05\x06", max(0, len(data) - 65_557))
    if at < 0 or len(data) - at < 22:
        raise JobError("The photos must be sent as one zip file.")
    if at >= 20 and data[at - 20:at - 16] == b"PK\x06\x07":
        raise JobError("That zip format (zip64) is not accepted.")
    if struct.unpack_from("<I", data, at + 12)[0] > MAX_DIRECTORY_BYTES:
        raise JobError(f"The zip holds too many files: send {MIN_PHOTOS} to {MAX_PHOTOS} photos.")


def read_photo_zip(data):
    """[JPEG bytes] of the photos in the zip, in name order. Flat names only, real files only, sizes checked twice (what the
    zip claims, then what actually comes out)."""
    if not data:
        raise JobError("Add the zip of photos.")
    if len(data) > MAX_ZIP_BYTES:
        raise JobError(f"The zip is larger than {MAX_ZIP_BYTES // MB} MB.")
    _check_directory(data)
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        infos = z.infolist()
    except Exception:
        raise JobError("The photos must be sent as one zip file.") from None
    if not MIN_PHOTOS <= len(infos) <= MAX_PHOTOS:
        raise JobError(f"Send {MIN_PHOTOS} to {MAX_PHOTOS} photos (this zip holds {len(infos)} files).")
    seen, total = set(), 0
    for i in infos:
        name = i.orig_filename
        if (not name or any(c in name for c in "/\\:\0") or name.startswith(".")
                or not name.lower().endswith(PHOTO_SUFFIXES) or name.lower() in seen):
            raise JobError("The zip may hold only .jpg and .png files with plain, different names and no folders.")
        seen.add(name.lower())
        kind = stat.S_IFMT(i.external_attr >> 16)
        if kind and kind != stat.S_IFREG:
            raise JobError("The zip holds a link or another special file.")
        if i.flag_bits & 0x1:
            raise JobError("The zip is password protected.")
        if i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise JobError("The zip uses a compression that is not accepted.")
        if i.file_size > MAX_FILE_BYTES:
            raise JobError(f"A photo is larger than {MAX_FILE_BYTES // MB} MB.")
        total += i.file_size
    if total > MAX_UNPACKED_BYTES:
        raise JobError(f"The photos unpack to more than {MAX_UNPACKED_BYTES // MB} MB.")
    out = []
    for i in sorted(infos, key=lambda x: x.orig_filename):
        try:
            with z.open(i) as f:
                raw = f.read(MAX_FILE_BYTES + 1)
        except Exception:
            raise JobError("The zip is damaged.") from None
        out.append(read_image(raw, f"photo {i.orig_filename[:60]!r}"))
    return out


# ---------------------------------------------------------------- sizes

def prepare_images(images, long_side, size_for):
    """One size for all photos (the geometry model wants that): `size_for(width/height)` -> (w, h) for the average shape;
    every photo is centre-cropped to it. Returns (net, train, factor): the model's pictures (h, w, 3 uint8), the training
    pictures (the same crop, `factor` times larger, never larger than the photos) and that factor."""
    aspect = sum(i.shape[1] / i.shape[0] for i in images) / len(images)
    tw, th = size_for(aspect)
    boxes = [crop_box(i.shape[1], i.shape[0], tw, th) for i in images]
    factor = max(1.0, min([long_side / max(tw, th)] + [(x1 - x0) / tw for x0, _, x1, _ in boxes]))
    big = (round(tw * factor), round(th * factor))

    def cut(img, box, size):
        return np.asarray(Image.fromarray(img).resize(size, Image.LANCZOS, box=box))

    return ([cut(i, b, (tw, th)) for i, b in zip(images, boxes)],
            [cut(i, b, big) for i, b in zip(images, boxes)], (big[0] / tw, big[1] / th))


def crop_box(w, h, tw, th):
    """The largest centred box of shape tw:th inside a w x h picture (floats, for Image.resize(box=...))."""
    scale = min(w / tw, h / th)
    cw, ch = min(float(w), tw * scale), min(float(h), th * scale)    # a rounding error must not step outside the picture
    return ((w - cw) / 2, (h - ch) / 2, (w + cw) / 2, (h + ch) / 2)


def scale_intrinsics(K, factor):
    """The model's intrinsics count pixel CENTRES from 0; the splat rasteriser counts from the picture's corner (+0.5).
    Then the picture is `factor` (x, y) times larger."""
    fx, fy = factor
    return np.array([[K[0][0] * fx, 0.0, (K[0][2] + 0.5) * fx],
                     [0.0, K[1][1] * fy, (K[1][2] + 0.5) * fy],
                     [0.0, 0.0, 1.0]], np.float32)


# ---------------------------------------------------------------- camera maths

def orientation(poses):
    """(T, known): T (4x4) takes the model's world to the file's world: y up, the first camera at the origin looking towards
    -z. Up is the average of the cameras' own up (hand-held photos are roughly level); `known` is False when the cameras
    disagree too much, and then the first camera's up is used."""
    poses = [np.asarray(p, np.float64) for p in poses]
    mean = -np.mean([p[:3, 1] for p in poses], axis=0)
    known = bool(np.linalg.norm(mean) >= 0.5)
    up = mean if known else -poses[0][:3, 1]
    up = up / np.linalg.norm(up)
    forward = poses[0][:3, 2]
    flat = forward - up * float(forward @ up)
    if np.linalg.norm(flat) < 1e-6:                       # the first camera looks straight up or down
        flat = poses[0][:3, 0] - up * float(poses[0][:3, 0] @ up)
        flat = np.cross(up, flat)
    back = -flat / np.linalg.norm(flat)                   # +z of the file's world
    right = np.cross(up, back)
    R = np.stack([right, up, back])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ poses[0][:3, 3]
    return T, known


def apply(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def agreement(views, i, j, samples=2000):
    """Share of view i's valid points that view j sees too, at about the same depth."""
    a, b = views[i], views[j]
    idx = np.flatnonzero(a["mask"].ravel())
    if not len(idx):
        return 0.0
    idx = idx[:: max(1, len(idx) // samples)]
    pts = a["pts"].reshape(-1, 3)[idx]
    w2c = np.linalg.inv(b["pose"])
    cam = apply(w2c, pts)
    z = cam[:, 2]
    ok = z > 1e-6
    safe = np.where(ok, z, 1.0)
    K = b["K"]
    u = np.rint(np.clip(K[0][0] * cam[:, 0] / safe + K[0][2], -1e6, 1e6)).astype(np.int64)
    v = np.rint(np.clip(K[1][1] * cam[:, 1] / safe + K[1][2], -1e6, 1e6)).astype(np.int64)
    h, w = b["mask"].shape
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z = u[ok], v[ok], z[ok]
    depth = b["pts_cam"][v, u, 2]
    good = b["mask"][v, u] & (np.abs(z - depth) <= AGREE_DEPTH * np.maximum(depth, 1e-6))
    return float(good.sum()) / len(idx)


def placed_photos(views):
    """Indices of the largest group of photos that hang together: two photos are linked when either one sees at least
    PLACED_AGREE of the other's points where the model says they are. The model gives EVERY photo a pose, placed or not."""
    n = len(views)
    group = list(range(n))

    def root(x):
        while group[x] != x:
            group[x] = group[group[x]]
            x = group[x]
        return x

    for i in range(n):
        for j in range(n):
            if i != j and root(i) != root(j) and agreement(views, i, j) >= PLACED_AGREE:
                group[root(i)] = root(j)
    members = {}
    for i in range(n):
        members.setdefault(root(i), []).append(i)
    best = max(members.values(), key=len)
    return best if len(best) > 1 else []


def initial_points(views, images, budget):
    """Where the training starts: an even grid of every photo's valid points, `budget` in all; each as wide as the grid
    step looks from its camera."""
    total = sum(int(v["mask"].sum()) for v in views)
    step = max(1, math.ceil(math.sqrt(total / max(1, budget))))
    xyz, rgb, size = [], [], []
    for v, img in zip(views, images):
        m = v["mask"][::step, ::step]
        xyz.append(v["pts"][::step, ::step][m])
        rgb.append(img[::step, ::step][m] / 255.0)
        size.append(v["pts_cam"][::step, ::step, 2][m] / v["K"][0][0] * step * 0.5)
    xyz, rgb, size = (np.concatenate(a).astype(np.float32) for a in (xyz, rgb, size))
    if len(xyz) > budget:
        keep = np.linspace(0, len(xyz) - 1, budget).astype(np.int64)
        xyz, rgb, size = xyz[keep], rgb[keep], size[keep]
    return {"xyz": xyz, "rgb": rgb, "size": np.maximum(size, 1e-4)}


# ---------------------------------------------------------------- one picture -> splats (no training)

def depth_edges(z, valid, jump=EDGE_JUMP):
    """True where a valid neighbour (left/right/up/down) is more than `jump` nearer or farther: the smeared pixels."""
    edge = np.zeros(z.shape, bool)
    for axis in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        far = (valid[a] & valid[b]) & (np.abs(z[a] - z[b]) > jump * np.maximum(np.minimum(z[a], z[b]), 1e-6))
        edge[a] |= far
        edge[b] |= far
    return edge


def picture_splats(pts_cam, mask, fx, colours, factor=1):
    """One splat per pixel of one picture. pts_cam (h, w, 3, OpenCV), mask (h, w), fx in model pixels, colours
    (h*factor, w*factor, 3 uint8). factor 2 puts four splats on every model pixel, their places interpolated - only where
    all the pixels they are interpolated from are good, so nothing bridges a depth edge. The unseen side stays empty."""
    h, w = mask.shape
    good = mask & (pts_cam[..., 2] > 0)
    good &= ~depth_edges(pts_cam[..., 2], good)
    if factor == 1:
        pts, keep = pts_cam, good
    else:
        ys = np.clip((np.arange(h * factor) + 0.5) / factor - 0.5, 0, h - 1)
        xs = np.clip((np.arange(w * factor) + 0.5) / factor - 0.5, 0, w - 1)
        y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
        y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
        wy, wx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
        top = pts_cam[y0][:, x0] * (1 - wx) + pts_cam[y0][:, x1] * wx
        bottom = pts_cam[y1][:, x0] * (1 - wx) + pts_cam[y1][:, x1] * wx
        pts = top * (1 - wy) + bottom * wy
        keep = good[y0][:, x0] & good[y0][:, x1] & good[y1][:, x0] & good[y1][:, x1]
    p = pts[keep]
    n = len(p)
    size = p[:, 2] / (fx * factor) * 0.7
    flip = np.array([1.0, -1.0, -1.0])                     # OpenCV camera -> y up, looking towards -z
    quat = np.zeros((n, 4), np.float32)
    quat[:, 0] = 1
    return {"xyz": (p * flip).astype(np.float32),
            "f_dc": ((colours[keep] / 255.0 - 0.5) / SH_C0).astype(np.float32),
            "opacity": np.full(n, math.log(0.99 / 0.01), np.float32),
            "log_scale": np.repeat(np.log(np.maximum(size, 1e-5))[:, None], 3, axis=1).astype(np.float32),
            "quat": quat}


# ---------------------------------------------------------------- the whole run (the two heavy steps are passed in)

def run_scan(images, settings, size_for, geometry, train, progress=lambda text: None):
    """images: [(h, w, 3) uint8]; geometry(net_images) -> [{"pose" 4x4, "K" 3x3, "pts" (h,w,3) world, "pts_cam" (h,w,3),
    "mask" (h,w) bool}]; train(cameras, init, quality, progress) -> (splats, steps done). Returns (splats, summary)."""
    q = QUALITY[settings["quality"]]
    used = len(images)
    if settings["mode"] == "picture":
        progress("Reading the picture's shape")
        net, _, _ = prepare_images(images, max(images[0].shape[:2]), size_for)
        view = geometry(net)[0]
        h, w = view["mask"].shape
        big, factor = net[0], q["upsample"]
        if factor > 1:
            box = crop_box(images[0].shape[1], images[0].shape[0], w, h)
            big = np.asarray(Image.fromarray(images[0]).resize((w * factor, h * factor), Image.LANCZOS, box=box))
        progress("Making one splat per pixel")
        splats = picture_splats(view["pts_cam"], view["mask"], float(view["K"][0][0]), big, factor)
        if not len(splats["xyz"]):
            raise ScanError("No shape could be read from this picture. Try another picture.")
        return splats, {"mode": "picture", "quality": settings["quality"], "photos_used": 1, "photos_placed": 1,
                        "steps": 0, "up": "assumed from the picture"}

    net, big, factor = prepare_images(images, q["long_side"], size_for)
    progress("Finding camera positions")
    views = geometry(net)
    placed = placed_photos(views)
    if len(placed) < PLACED_NEEDED * used:
        raise ScanError(f"Only {len(placed)} of {used} photos could be placed, so no 3D place was made. Take more photos, "
                        "with each one overlapping the next by about two thirds, of things that do not move.")
    views = [views[i] for i in placed]
    T, up_known = orientation([v["pose"] for v in views])
    for v in views:
        v["pose"] = T @ v["pose"]
        v["pts"] = apply(T, v["pts"])
    init = initial_points(views, [net[i] for i in placed], q["init"])
    if len(init["xyz"]) < 100:
        raise ScanError("Too little shape could be read from these photos. Try sharper photos of a textured place.")
    cameras = [{"pose": v["pose"].astype(np.float32), "K": scale_intrinsics(v["K"], factor), "image": big[i]}
               for v, i in zip(views, placed)]
    splats, steps = train(cameras, init, settings["quality"], progress)
    return splats, {"mode": "photos", "quality": settings["quality"], "photos_used": used, "photos_placed": len(placed),
                    "steps": steps, "up": "from the cameras" if up_known else "from the first photo"}


# ---------------------------------------------------------------- files

_PLY_FIELDS = ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
               "rot_0", "rot_1", "rot_2", "rot_3")


def clean(splats, cap=None):
    """Drop what no viewer can use (not-a-number, too far for .spz, invisible), then keep at most `cap` splats and never more
    than a .ply of MAX_PLY_BYTES holds: the most visible ones."""
    s = {k: np.asarray(v, np.float32) for k, v in splats.items()}
    n = len(s["xyz"])
    ok = np.ones(n, bool)
    for v in s.values():
        ok &= np.isfinite(v.reshape(n, -1 if n else 1)).all(axis=1)
    alpha = 1 / (1 + np.exp(-np.clip(s["opacity"], -30, 30)))
    ok &= (alpha >= MIN_ALPHA) & (np.abs(np.nan_to_num(s["xyz"])) <= MAX_ABS_COORD).all(axis=1)
    idx = np.flatnonzero(ok)
    most = (MAX_PLY_BYTES - 1000) // (4 * len(_PLY_FIELDS))
    most = min(most, cap) if cap else most
    if len(idx) > most:
        weight = alpha[idx] * np.exp(np.clip(s["log_scale"][idx], -20, 5).sum(axis=1) * 2 / 3)
        idx = np.sort(idx[np.argsort(-weight, kind="stable")[:most]])
    if not len(idx):
        raise ScanError("The run made no visible splats.")
    return {k: v[idx] for k, v in s.items()}


def ply_bytes(splats):
    """The usual 3D Gaussian splat .ply (binary, colour without view dependence)."""
    n = len(splats["xyz"])
    table = np.concatenate([splats["xyz"], splats["f_dc"], splats["opacity"][:, None], splats["log_scale"], splats["quat"]],
                           axis=1).astype("<f4")
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
    head += "".join(f"property float {name}\n" for name in _PLY_FIELDS) + "end_header\n"
    return head.encode() + table.tobytes()


def read_ply(data):
    """The splats of a .ply made by ply_bytes."""
    end = data.index(b"end_header\n") + len(b"end_header\n")
    lines = data[:end].decode("ascii").split("\n")
    n = int(next(x for x in lines if x.startswith("element vertex")).split()[2])
    if [x.split()[2] for x in lines if x.startswith("property float")] != list(_PLY_FIELDS) or len(data) != end + n * 56:
        raise ValueError("not a .ply made here")
    t = np.frombuffer(data, "<f4", offset=end).reshape(n, len(_PLY_FIELDS))
    return {"xyz": t[:, 0:3], "f_dc": t[:, 3:6], "opacity": t[:, 6], "log_scale": t[:, 7:10], "quat": t[:, 10:14]}


# .spz version 2 (Niantic, MIT; https://github.com/nianticlabs/spz, src/cc/load-spz.cc): gzip of a 16-byte header, then all
# positions (3 x 24-bit fixed point), all alphas, colours, scales and rotations (x y z of the unit quaternion with w >= 0).
# Version 2 is what both Niantic's library and the older browser readers accept. Written here, so no extra package.
SPZ_MAGIC, SPZ_VERSION, SPZ_FRACTION_BITS, SPZ_COLOUR_SCALE = 0x5053474E, 2, 12, 0.15


def _u8(a):
    return np.clip(np.floor(a + 0.5), 0, 255).astype(np.uint8)


def spz_bytes(splats):
    n = len(splats["xyz"])
    head = struct.pack("<IIIBBBB", SPZ_MAGIC, SPZ_VERSION, n, 0, SPZ_FRACTION_BITS, 0, 0)
    fixed = np.round(splats["xyz"].astype(np.float64) * (1 << SPZ_FRACTION_BITS)).astype("<i4")
    positions = fixed.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3]
    alphas = _u8(255 / (1 + np.exp(-np.clip(splats["opacity"], -30, 30))))
    colours = _u8(splats["f_dc"] * (SPZ_COLOUR_SCALE * 255) + 127.5)
    scales = _u8((splats["log_scale"] + 10) * 16)
    q = splats["quat"].astype(np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q = np.where(q[:, :1] < 0, -q, q)
    rotations = _u8(q[:, 1:4] * 127.5 + 127.5)
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=6, mtime=0) as f:
        for part in (head, positions.tobytes(), alphas.tobytes(), colours.tobytes(), scales.tobytes(), rotations.tobytes()):
            f.write(part)
    return out.getvalue()


def read_spz(data):
    """The splats of a version 2 .spz without view-dependent colour (what spz_bytes writes)."""
    raw = gzip.decompress(data)
    magic, version, n, sh, bits, _, _ = struct.unpack_from("<IIIBBBB", raw)
    if magic != SPZ_MAGIC or version != SPZ_VERSION or sh != 0 or len(raw) != 16 + 19 * n:
        raise ValueError("not a .spz made here")
    a = np.frombuffer(raw, np.uint8, offset=16)
    pos, a = a[:9 * n].reshape(-1, 3).astype(np.int32), a[9 * n:]
    fixed = pos[:, 0] | (pos[:, 1] << 8) | (pos[:, 2] << 16)
    fixed = np.where(fixed & 0x800000, fixed - 0x1000000, fixed)
    alpha = np.clip(a[:n] / 255.0, 1e-6, 1 - 1e-6)
    xyz = a[n:4 * n].reshape(n, 3)
    scale = a[4 * n:7 * n].reshape(n, 3)
    rot = a[7 * n:].reshape(n, 3) / 127.5 - 1
    w = np.sqrt(np.clip(1 - (rot ** 2).sum(axis=1), 0, 1))
    return {"xyz": (fixed.reshape(n, 3) / (1 << bits)).astype(np.float32),
            "f_dc": ((xyz / 255.0 - 0.5) / SPZ_COLOUR_SCALE).astype(np.float32),
            "opacity": np.log(alpha / (1 - alpha)).astype(np.float32),
            "log_scale": (scale / 16.0 - 10).astype(np.float32),
            "quat": np.concatenate([w[:, None], rot], axis=1).astype(np.float32)}
