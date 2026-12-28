"""3D scan job (a zip of photos or one picture -> a Gaussian splat): the weights rules, the upload rules, the camera maths,
one picture's points as splats, the .spz / .ply files, POST /scan and the routes that read the job, and the SAFETY RULE.
No Modal, no graphics card, no network. The scene is made up: cameras looking at a flat wall."""
import gzip
import io
import json
import math
import re
import stat
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_engine as h3
import scan_core as sc
import texture_service as svc
from texture_service import JobError

SIZE = (56, 42)                                   # the stand-in geometry model's picture size (w, h)
FOCAL = 50.0
NO_COUNTRY = {}
BAD_COUNTRIES = ["US", "DE", "GB", "KR", "XX", "T1", "", "usa"]


def jpg(w=120, h=90, colour=(200, 40, 40), fmt="JPEG", mode="RGB", **kw):
    out = io.BytesIO()
    Image.new(mode, (w, h), colour).save(out, fmt, **kw)
    return out.getvalue()


def zipped(entries, compression=zipfile.ZIP_DEFLATED):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression) as z:
        for name, data in entries:
            z.writestr(name, data)
    return out.getvalue()


def photos_zip(n=4):
    return zipped([(f"{i:03d}.jpg", jpg()) for i in range(n)])


# ---------------------------------------------------------------- a made-up scene

def camera(x=0.0, yaw=0.0):
    """Camera-to-world (OpenCV: y down, z forward), at (x, 0, 0), turned `yaw` radians about the vertical."""
    c, s = math.cos(yaw), math.sin(yaw)
    pose = np.eye(4)
    pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    pose[0, 3] = x
    return pose


def wall_view(pose, size=SIZE, depth=4.0):
    """What a camera sees of the wall z = depth (world), as scan_gpu.geometry reports a view."""
    w, h = size
    K = np.array([[FOCAL, 0, (w - 1) / 2], [0, FOCAL, (h - 1) / 2], [0, 0, 1]], np.float32)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - K[0, 2]) / FOCAL, (v - K[1, 2]) / FOCAL, np.ones_like(u, float)], axis=-1)
    world = rays @ pose[:3, :3].T
    t = (depth - pose[2, 3]) / np.where(np.abs(world[..., 2]) < 1e-6, 1e-6, world[..., 2])
    mask = t > 0
    pts_cam = rays * np.where(mask, t, 0)[..., None]
    pts = pts_cam @ pose[:3, :3].T + pose[:3, 3]
    return {"pose": pose, "K": K, "pts": pts.astype(np.float32), "pts_cam": pts_cam.astype(np.float32), "mask": mask}


def size_for(aspect):
    return SIZE


def fake_geometry(net):
    assert all(i.shape == (SIZE[1], SIZE[0], 3) for i in net)
    return [wall_view(camera(x=0.3 * i)) for i in range(len(net))]


def fake_train(cameras, init, quality, progress):
    progress("training")
    n = len(init["xyz"])
    quat = np.zeros((n, 4), np.float32)
    quat[:, 0] = 1
    return ({"xyz": init["xyz"], "f_dc": (init["rgb"] - 0.5) / sc.SH_C0, "opacity": np.full(n, 3.0, np.float32),
             "log_scale": np.repeat(np.log(init["size"])[:, None], 3, axis=1), "quat": quat}, sc.QUALITY[quality]["steps"])


def splats(n=500, seed=0):
    r = np.random.default_rng(seed)
    q = r.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q *= np.where(q[:, :1] < 0, -1, 1)
    f = lambda a: a.astype(np.float32)
    return {"xyz": f(r.uniform(-30, 30, (n, 3))), "f_dc": f(r.uniform(-1.7, 1.7, (n, 3))), "opacity": f(r.uniform(-4, 4, n)),
            "log_scale": f(r.uniform(-7, 1, (n, 3))), "quat": f(q)}


# ---------------------------------------------------------------- weights

def test_only_the_apache_weights_repo_is_allowed():
    assert h3.check_scan_repo("facebook/map-anything-apache") == "facebook/map-anything-apache"
    for repo in ("facebook/map-anything", "facebook/map-anything-v1", "Facebook/map-anything-apache", "", None):
        with pytest.raises(ValueError, match="not allowed"):
            h3.check_scan_repo(repo)


def test_a_source_that_points_at_the_non_commercial_repo_stops_the_download(monkeypatch):
    bad = {**h3.SCAN_MODEL_SOURCES["model.safetensors"], "repo_id": "facebook/map-anything"}
    monkeypatch.setitem(h3.SCAN_MODEL_SOURCES, "model.safetensors", bad)
    with pytest.raises(ValueError, match="not allowed"):
        h3.scan_downloads()


def test_the_scan_files_are_pinned_with_size_and_sha256():
    got = h3.scan_downloads()
    assert {m["file"]: s["size"] for m, s in got} == {"config.json": 5776, "model.safetensors": 4914062480}
    assert h3.SCAN_TOTAL_BYTES == 4914068256
    for m, s in got:
        assert m["folder"] == "map-anything-apache" and s["repo_id"] == "facebook/map-anything-apache"
        assert re.fullmatch(r"[0-9a-f]{40}", s["revision"]) and re.fullmatch(r"[0-9a-f]{64}", s["sha256"])


def test_no_other_weights_or_engine_is_named_in_the_scan_code():
    text = "".join((ROOT / f).read_text() for f in ("scan_core.py", "scan_gpu.py"))
    assert not re.search(r"facebook/map-anything(?!-apache)", text)
    for word in ("colmap", "siftgpu", "moge", "dust3r", "mast3r", "vggt", "ml-sharp", "graphdeco", "diff-gaussian"):
        assert word not in text.lower(), word


def test_scan_weights_state_follows_its_own_fetch_flag(tmp_path):
    assert h3.scan_weights_state(tmp_path) == "missing"
    (tmp_path / h3.MESH_FETCH_FLAG).write_text("1000")
    assert h3.scan_weights_state(tmp_path, now=1001) == "missing"
    (tmp_path / h3.SCAN_FETCH_FLAG).write_text("1000")
    assert h3.scan_weights_state(tmp_path, now=1001) == "downloading"
    for m in h3.SCAN_MODEL_FILES:
        (tmp_path / m["folder"]).mkdir(exist_ok=True)
        (tmp_path / m["folder"] / m["file"]).write_bytes(b"x")
    assert h3.scan_weights_state(tmp_path) == "ready" and h3.mesh_weights_state(tmp_path) == "missing"


def test_the_pip_list_is_fully_pinned_and_holds_nothing_unwanted():
    lines = [x for x in (ROOT / "requirements-scan.txt").read_text().splitlines() if x and not x.startswith("#")]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9.+]+", x) for x in lines), lines
    names = {x.split("==")[0].lower() for x in lines}
    assert {"torch", "torchvision", "numpy", "opencv-python-headless", "pillow", "uniception", "timm", "einops",
            "hydra-core", "jaxtyping", "huggingface-hub", "safetensors", "rich", "ninja"} <= names
    assert not names & {"plyfile", "pillow-heif", "rerun-sdk", "pycolmap", "open3d", "lightglue", "moge", "nvdiffrast",
                        "xformers", "torchaudio", "minio", "matplotlib", "scikit-learn", "torchmetrics"}


# ---------------------------------------------------------------- uploads

def test_settings():
    assert sc.normalize_settings("photos") == {"mode": "photos", "quality": "quick"}
    assert sc.normalize_settings("picture", "full") == {"mode": "picture", "quality": "full"}
    for mode, quality in (("video", None), (None, None), ("photos", "best"), ("Photos", None)):
        with pytest.raises(JobError):
            sc.normalize_settings(mode, quality)


def test_a_zip_of_jpegs_and_pngs_is_read_in_name_order():
    data = zipped([("b.PNG", jpg(fmt="PNG", colour=(0, 0, 255))), ("a.jpeg", jpg(colour=(255, 0, 0)))])
    out = sc.read_photo_zip(data)
    first, second = (np.asarray(Image.open(io.BytesIO(x))) for x in out)
    assert first[5, 5, 0] > 200 and second[5, 5, 2] > 200 and all(x[:3] == b"\xff\xd8\xff" for x in out)


def info(name, mode=None, flags=0):
    i = zipfile.ZipInfo(name)
    if mode is not None:
        i.external_attr = mode << 16
    i.flag_bits = flags
    return i


@pytest.mark.parametrize("name", ["dir/a.jpg", "../a.jpg", "/a.jpg", "a\\b.jpg", "C:a.jpg", ".hidden.jpg", "a.gif",
                                  "a.jpg.sh", "a", "__MACOSX/._a.jpg", "photos/"])
def test_a_zip_with_a_path_or_another_file_type_is_refused(name):
    with pytest.raises(JobError, match="plain, different names"):
        sc.read_photo_zip(zipped([("ok.jpg", jpg()), (name, jpg())]))


def test_the_same_name_twice_is_refused():
    with pytest.warns(UserWarning):
        data = zipped([("a.jpg", jpg()), ("a.jpg", jpg())])
    with pytest.raises(JobError, match="different names"):
        sc.read_photo_zip(data)
    with pytest.raises(JobError, match="different names"):
        sc.read_photo_zip(zipped([("a.jpg", jpg()), ("A.JPG", jpg())]))


@pytest.mark.parametrize("kind", [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFCHR, stat.S_IFDIR])
def test_a_link_or_special_file_is_refused(kind):
    with pytest.raises(JobError, match="link or another special file"):
        sc.read_photo_zip(zipped([("a.jpg", jpg()), (info("b.jpg", kind | 0o644), b"/etc/passwd")]))


def test_a_password_protected_or_oddly_compressed_zip_is_refused():
    data = bytearray(photos_zip(2))
    at = data.find(b"PK\x01\x02")
    data[at + 8] |= 1                                       # the "encrypted" flag in the central directory
    with pytest.raises(JobError, match="password"):
        sc.read_photo_zip(bytes(data))
    with pytest.raises(JobError, match="compression"):
        sc.read_photo_zip(zipped([("a.jpg", jpg()), ("b.jpg", jpg())], zipfile.ZIP_BZIP2))


def test_photo_count_limits():
    for n in (1, sc.MAX_PHOTOS + 1):
        with pytest.raises(JobError, match=f"{sc.MIN_PHOTOS} to {sc.MAX_PHOTOS} photos"):
            sc.read_photo_zip(photos_zip(n))
    assert len(sc.read_photo_zip(photos_zip(2))) == 2


def test_a_huge_directory_and_zip64_are_refused_before_the_zip_is_opened(monkeypatch):
    many = zipped([(f"{i:06d}.jpg", b"") for i in range(2000)])
    data = photos_zip(2)
    monkeypatch.setattr(zipfile, "ZipFile", lambda *a, **k: pytest.fail("opened"))
    with pytest.raises(JobError, match="too many files"):
        sc.read_photo_zip(many)
    at = data.rfind(b"PK\x05\x06")
    with pytest.raises(JobError, match="zip64"):
        sc.read_photo_zip(data[:at] + b"PK\x06\x07" + b"\0" * 16 + data[at:])


def test_size_limits_for_the_zip_each_photo_and_everything_unpacked(monkeypatch):
    with pytest.raises(JobError, match="zip is larger than 94 MB"):
        sc.read_photo_zip(b"\0" * (sc.MAX_ZIP_BYTES + 1))
    bomb = zipped([("a.jpg", jpg()), ("b.jpg", b"\0" * (sc.MAX_FILE_BYTES + 1))])
    assert len(bomb) < 100_000
    with pytest.raises(JobError, match="A photo is larger than 20 MB"):
        sc.read_photo_zip(bomb)
    monkeypatch.setattr(sc, "MAX_UNPACKED_BYTES", 1000)
    with pytest.raises(JobError, match="unpack to more than"):
        sc.read_photo_zip(photos_zip(3))


def test_a_zip_that_lies_about_a_size_is_refused():
    data = bytearray(zipped([("a.jpg", jpg()), ("b.jpg", jpg(400, 400))]))
    at = data.rfind(b"PK\x01\x02")
    struct.pack_into("<I", data, at + 24, 100)              # b.jpg claims 100 bytes in the central directory
    with pytest.raises(JobError, match="damaged|not a JPEG"):
        sc.read_photo_zip(bytes(data))


@pytest.mark.parametrize("data", [b"", b"PK\x03\x04nonsense", b"not a zip at all" * 10])
def test_something_that_is_not_a_zip_is_refused(data):
    with pytest.raises(JobError):
        sc.read_photo_zip(data)


@pytest.mark.parametrize("bad", [b"hello", jpg()[:200], jpg(fmt="GIF"), jpg(fmt="WEBP"), jpg(fmt="BMP")],
                         ids=["text", "cut off", "gif", "webp", "bmp"])
def test_only_whole_jpeg_and_png_pictures_are_real_pictures(bad):
    with pytest.raises(JobError, match="not a JPEG or PNG"):
        sc.read_image(bad)


def test_picture_limits(monkeypatch):
    with pytest.raises(JobError, match="at least 64"):
        sc.read_image(jpg(63, 90))
    with pytest.raises(JobError, match="4:1"):
        sc.read_image(jpg(500, 100))
    monkeypatch.setattr(sc, "MAX_PIXELS", 10_000)
    with pytest.raises(JobError, match="pixels"):
        sc.read_image(jpg(120, 90))


def test_a_picture_is_turned_flattened_shrunk_and_stripped_of_exif():
    exif = Image.Exif()
    exif[274] = 6                                           # "turn 90 degrees"
    exif[0x010F] = "SecretPhone"
    out = sc.read_image(jpg(3200, 2000, exif=exif.tobytes()))
    img = Image.open(io.BytesIO(out))
    assert img.size == (1000, 1600) and not img.getexif() and b"SecretPhone" not in out
    clear = Image.open(io.BytesIO(sc.read_image(jpg(fmt="PNG", mode="RGBA", colour=(0, 0, 0, 0)))))
    assert min(clear.getpixel((10, 10))) > 250


# ---------------------------------------------------------------- sizes and camera maths

def test_photos_are_cropped_to_one_shape_and_training_pictures_are_larger():
    wide, tall = np.zeros((900, 1600, 3), np.uint8), np.zeros((1600, 900, 3), np.uint8)
    net, big, factor = sc.prepare_images([wide, wide, tall], 1036, lambda aspect: (518, 392))
    assert {i.shape for i in net} == {(392, 518, 3)} and len({i.shape for i in big}) == 1
    assert factor[0] == pytest.approx(big[0].shape[1] / 518) and 1 < factor[0] <= 900 / 518 + 0.01   # never upscales
    assert sc.crop_box(1600, 900, 4, 3) == (200.0, 0.0, 1400.0, 900.0)
    assert sc.crop_box(900, 1600, 1, 1) == (0.0, 350.0, 900.0, 1250.0)
    net, big, factor = sc.prepare_images([np.zeros((60, 80, 3), np.uint8)], 1036, size_for)
    assert factor == pytest.approx((80 / 56, 60 / 42)) and big[0].shape == (60, 80, 3)   # the source's own pixels, no more
    for w in range(64, 2000, 7):                             # a rounding error once put the box just outside the picture
        box = sc.crop_box(w, 900, 518, 392)
        assert box[0] >= 0 and box[1] >= 0 and box[2] <= w and box[3] <= 900, (w, box)


def test_intrinsics_move_to_corner_pixels_and_scale():
    K = sc.scale_intrinsics(np.array([[100, 0, 10], [0, 110, 20], [0, 0, 1]]), (2.0, 3.0))
    assert K.tolist() == [[200.0, 0.0, 21.0], [0.0, 330.0, 61.5], [0.0, 0.0, 1.0]]


def test_the_world_is_turned_y_up_with_the_first_camera_at_the_origin_looking_forward():
    tilt = np.eye(4)                                        # the model's world is rolled and pitched
    a, b = 0.4, -0.7
    tilt[:3, :3] = (np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
                    @ np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]]))
    tilt[:3, 3] = [3, -2, 5]
    poses = [tilt @ camera(x, yaw) for x, yaw in ((0, 0), (0.5, 0.2), (1.0, -0.2))]
    T, known = sc.orientation(poses)
    first = T @ poses[0]
    assert known and np.allclose(first[:3, 3], 0) and np.allclose(first[:3, 2], [0, 0, -1])
    assert np.allclose(first[:3, 1], [0, -1, 0]) and np.allclose(np.linalg.det(T[:3, :3]), 1)


def test_cameras_that_disagree_about_up_use_the_first_one():
    flipped = camera()
    flipped[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    T, known = sc.orientation([camera(), flipped])
    assert not known and np.allclose((T @ camera())[:3, 1], [0, -1, 0])


def test_a_photo_that_shares_nothing_is_not_placed():
    views = [wall_view(camera(0.0)), wall_view(camera(0.3)), wall_view(camera(0.6)), wall_view(camera(0.0, math.pi / 2)),
             wall_view(camera(40.0))]
    assert sc.agreement(views, 0, 1) > 0.8 and sc.agreement(views, 0, 4) == 0
    assert sc.placed_photos(views) == [0, 1, 2]


def test_points_that_do_not_agree_in_depth_do_not_count():
    a, b = wall_view(camera(0.0)), wall_view(camera(0.1), depth=6.0)
    assert sc.agreement([a, b], 0, 1) == 0 and sc.placed_photos([a, b]) == []


def test_the_start_points_fit_the_budget():
    views = [wall_view(camera(0.0)), wall_view(camera(0.3))]
    images = [np.full((42, 56, 3), 255, np.uint8)] * 2
    got = sc.initial_points(views, images, 300)
    assert 100 < len(got["xyz"]) <= 300 and len(got["size"]) == len(got["rgb"]) == len(got["xyz"])
    assert np.allclose(got["xyz"][:, 2], 4) and np.allclose(got["rgb"], 1) and (got["size"] > 0).all()


# ---------------------------------------------------------------- one picture

def step_scene():
    """Left half 2 m away, right half 4 m away: one depth edge down the middle."""
    v = wall_view(camera())
    z = np.where(np.arange(SIZE[0])[None, :] < SIZE[0] // 2, 2.0, 4.0)
    pts = v["pts_cam"] / v["pts_cam"][..., 2:] * z[..., None]
    return pts.astype(np.float32), np.ones(pts.shape[:2], bool)


def test_depth_edges_are_found_on_both_sides():
    pts, mask = step_scene()
    edge = sc.depth_edges(pts[..., 2], mask)
    assert edge[:, 27].all() and edge[:, 28].all() and edge.sum() == 2 * SIZE[1]
    assert not sc.depth_edges(wall_view(camera(0, 0.5))["pts_cam"][..., 2], mask).any()      # a slanted wall is no edge


K = wall_view(camera())["K"]


def two_colours(factor=1, split=SIZE[0] // 2):
    """Red on the left, blue from column `split` on (counted in model pixels)."""
    out = np.zeros((SIZE[1] * factor, SIZE[0] * factor, 3), np.uint8)
    out[:, :split * factor] = (200, 0, 0)
    out[:, split * factor:] = (0, 0, 200)
    return out


@pytest.mark.parametrize("factor", [1, 2])
def test_every_pixel_gets_a_splat_and_none_hangs_between_two_surfaces(factor):
    pts, mask = step_scene()
    mask[0, 0] = False
    s = sc.picture_splats(pts[..., 2], mask, K, two_colours(), two_colours(factor), factor)
    front = SIZE[0] * SIZE[1] * factor ** 2                  # the picture's own splats come first, then the layer behind
    assert len(s["xyz"]) > front
    depth = -s["xyz"][:, 2]                                  # y up, looking towards -z
    assert set(np.round(depth, 3)) == {2.0, 4.0}
    red = s["f_dc"][:front, 0] > s["f_dc"][:front, 2]
    assert (depth[:front][red] == 2).all() and (depth[:front][~red] == 4).all()       # each side kept its own edge pixels
    assert np.allclose(np.exp(s["log_scale"][:front, 0]), depth[:front] / (FOCAL * factor) * 0.7)
    assert (s["quat"][:, 0] == 1).all()
    back = s["xyz"][:front] * [1, -1, -1]                    # seen from the camera, every splat is on its own pixel
    u = (back[:, 0] / back[:, 2] * FOCAL + K[0, 2] + 0.5) * factor - 0.5
    v = (back[:, 1] / back[:, 2] * FOCAL + K[1, 2] + 0.5) * factor - 0.5
    assert np.allclose(u.reshape(SIZE[1] * factor, -1), np.arange(SIZE[0] * factor)[None], atol=1e-3)
    assert np.allclose(v.reshape(SIZE[1] * factor, -1), np.arange(SIZE[1] * factor)[:, None], atol=1e-3)


def test_the_farther_surface_goes_on_behind_the_nearer_one_and_never_in_front():
    pts, mask = step_scene()
    depth, colour, hidden = sc.behind(pts[..., 2], two_colours())
    assert hidden[:, SIZE[0] // 2 - 1].all() and not hidden[:, SIZE[0] // 2:].any()
    assert hidden.sum(axis=1).max() <= sc.BEHIND
    assert (depth[hidden] == 4).all() and (colour[hidden] == (0, 0, 200)).all()
    wall = np.full(pts.shape[:2], 3.0, np.float32)
    assert not sc.behind(wall, two_colours())[2].any()       # one flat wall hides nothing


def test_sky_goes_on_a_backdrop_and_an_edge_pixel_joins_the_colour_it_has():
    z = np.full((SIZE[1], SIZE[0]), 5.0, np.float32)
    good = np.zeros(z.shape, bool)
    good[:, :20] = True                                      # a red house up to column 20 with depth, then nothing known
    out = sc.fill_depth(z, good, two_colours(split=24))      # ... but the picture shows it is red up to column 24
    assert (out[:, :24] == 5).all() and np.allclose(out[:, 24:], 5 * sc.BACKDROP)


@pytest.mark.parametrize("share", [0, 0.01])
def test_a_picture_without_a_shape_is_a_plain_failure(share):
    pts, mask = step_scene()
    mask[:] = False
    mask[:1, :int(share * mask.size)] = True
    with pytest.raises(sc.ScanError, match="No shape could be read"):
        sc.picture_splats(np.where(mask, pts[..., 2], np.nan), mask, K, two_colours(), two_colours())


# ---------------------------------------------------------------- the run

def test_a_photo_run_trains_on_the_placed_photos_and_reports():
    said = []
    images = [np.zeros((90, 120, 3), np.uint8)] * 4
    out, summary = sc.run_scan(images, {"mode": "photos", "quality": "quick"}, size_for, fake_geometry, fake_train,
                               said.append)
    assert summary == {"mode": "photos", "quality": "quick", "photos_used": 4, "photos_placed": 4, "steps": 7000,
                       "up": "from the cameras"}
    assert said == ["Finding camera positions", "training"]
    assert np.allclose(out["xyz"][:, 2], -4)                 # the wall is in front of the first camera


@pytest.mark.parametrize("good,total,made", [(3, 5, True), (2, 5, False), (2, 2, True), (1, 2, False), (6, 10, True)])
def test_under_60_percent_placed_is_a_plain_failure_and_nothing_is_trained(good, total, made):
    def geometry(net):
        return [wall_view(camera(0.1 * i) if i < good else camera(50.0 * i)) for i in range(len(net))]

    def train(*a):
        assert made
        return fake_train(*a)

    images = [np.zeros((90, 120, 3), np.uint8)] * total
    run = lambda: sc.run_scan(images, {"mode": "photos", "quality": "quick"}, size_for, geometry, train)
    if made:
        assert run()[1]["photos_placed"] == good
    else:
        with pytest.raises(sc.ScanError, match=rf"Only (0|{good}) of {total} photos could be placed"):
            run()


@pytest.mark.parametrize("quality,factor", [("quick", 1), ("full", 2)])
def test_a_picture_run_does_no_training(quality, factor):
    images = [np.full((90, 120, 3), 128, np.uint8)]
    out, summary = sc.run_scan(images, {"mode": "picture", "quality": quality}, size_for,
                               lambda net: [wall_view(camera())], lambda *a: pytest.fail("trained"))
    assert len(out["xyz"]) == SIZE[0] * SIZE[1] * factor ** 2 and summary["steps"] == 0 and summary["photos_placed"] == 1


# ---------------------------------------------------------------- files

def test_ply_round_trip_and_header():
    s = splats()
    data = sc.ply_bytes(s)
    head = data[:data.index(b"end_header\n")].decode()
    assert head.startswith("ply\nformat binary_little_endian 1.0\nelement vertex 500\nproperty float x\n")
    back = sc.read_ply(data)
    assert all(np.array_equal(back[k], s[k]) for k in s)


def test_spz_is_version_2_as_niantic_lays_it_out():
    s = {"xyz": np.array([[1.0, -2.0, 0.5]], np.float32), "f_dc": np.zeros((1, 3), np.float32),
         "opacity": np.zeros(1, np.float32), "log_scale": np.full((1, 3), -5.0, np.float32),
         "quat": np.array([[-1.0, 0, 0, 0]], np.float32)}
    raw = gzip.decompress(sc.spz_bytes(s))
    assert raw[:16] == b"NGSP" + struct.pack("<IIBBBB", 2, 1, 0, 12, 0, 0)
    assert raw[16:25] == bytes([0, 0x10, 0, 0, 0xE0, 0xFF, 0, 0x08, 0])           # 1, -2, 0.5 in 12-bit fixed point
    assert raw[25:] == bytes([128, 128, 128, 128, 80, 80, 80, 128, 128, 128]) and len(raw) == 16 + 19
    assert sc.spz_bytes(s) == sc.spz_bytes(s)


def test_spz_round_trip_within_what_the_format_keeps():
    s = splats()
    b = sc.read_spz(sc.spz_bytes(s))
    assert np.abs(b["xyz"] - s["xyz"]).max() <= 1 / 4096
    assert np.abs(b["log_scale"] - s["log_scale"]).max() <= 1 / 32 + 1e-6
    alpha = lambda o: 1 / (1 + np.exp(-o))
    assert np.abs(alpha(b["opacity"]) - alpha(s["opacity"])).max() <= 1 / 255
    assert np.abs(b["f_dc"] - s["f_dc"]).max() <= 1 / (0.15 * 255)
    assert np.abs((b["quat"] * s["quat"]).sum(axis=1)).min() > 0.99


def test_clean_drops_what_cannot_be_shown_and_caps_by_visibility():
    s = splats(10)
    s["xyz"][0, 1] = np.nan
    s["xyz"][1, 0] = 5000
    s["opacity"][2] = -20
    s["log_scale"][3, 0] = np.inf
    assert len(sc.clean(s)["xyz"]) == 6
    s = splats(10)
    s["opacity"][:] = 3
    s["log_scale"][:] = -5
    s["log_scale"][7] = -1
    assert np.array_equal(sc.clean(s, cap=1)["xyz"], s["xyz"][7:8])
    s["opacity"][:] = -20
    with pytest.raises(sc.ScanError, match="no visible"):
        sc.clean(s)


def test_the_largest_possible_results_stay_under_the_limits():
    top = max(q["cap"] for q in sc.QUALITY.values())
    assert top * 56 + 1000 <= sc.MAX_PLY_BYTES                  # .ply: at most 400 MB
    assert 16 + top * 19 < 90 * 1024 * 1024                     # .spz, even uncompressed: the router can save it
    assert all(q["init"] <= q["cap"] for q in sc.QUALITY.values())


# ---------------------------------------------------------------- the graphics-card steps, with stand-ins (torch on CPU)

def test_geometry_hands_the_model_normalised_pictures_and_reads_its_answer():
    torch = pytest.importorskip("torch")
    import scan_gpu

    class Model:
        def infer(self, views, **kw):
            assert kw["apply_mask"] and kw["mask_edges"] and kw["minibatch_size"] == 1
            assert views[0]["img"].shape == (1, 3, 42, 56) and views[0]["data_norm_type"] == ["dinov2"]
            assert views[0]["img"][0, 0, 0, 0].item() == pytest.approx((1 - 0.485) / 0.229)
            z = torch.ones(1, 42, 56, 3)
            mask = torch.ones(1, 42, 56, 1, dtype=torch.bool)
            mask[0, 0, 0] = False
            return [{"pts3d": z, "pts3d_cam": z, "camera_poses": torch.eye(4)[None], "intrinsics": torch.eye(3)[None],
                     "mask": mask}]

    (v,) = scan_gpu.geometry(Model(), [np.full((42, 56, 3), 255, np.uint8)])
    assert v["mask"].sum() == 42 * 56 - 1 and v["pts"].shape == (42, 56, 3) and v["pose"].shape == (4, 4)


def test_the_training_loop_updates_every_parameter_and_stops_at_its_deadline():
    torch = pytest.importorskip("torch")
    import scan_gpu

    class Strategy:
        calls = 0

        def check_sanity(self, params, optimizers):
            assert set(params) == set(optimizers) == {"means", "scales", "quats", "opacities", "sh0"}

        def initialize_state(self):
            return {}

        def step_post_backward(self, params, **kw):
            assert all(p.grad is None for p in params.values()) and kw["lr"] > 0
            Strategy.calls += 1

    def raster(means, quats, scales, opacities, colors, viewmats, Ks, width, height, sh_degree, packed):
        assert colors.shape == (len(means), 1, 3) and viewmats.shape == (1, 4, 4) and sh_degree == 0
        base = colors[:, 0].mean(0) * opacities.mean() + (means.mean() + quats.mean() + scales.mean() + viewmats.sum()) * 1e-3
        return base.expand(1, height, width, 3), None, {}

    cams = [{"pose": camera(0.2 * i).astype(np.float32), "K": np.eye(3, dtype=np.float32),
             "image": np.full((24, 32, 3), 40 * i, np.uint8)} for i in range(3)]
    views = [wall_view(camera(0.0))]
    init = sc.initial_points(views, [np.full((42, 56, 3), 255, np.uint8)], 200)
    said = []
    out, done = scan_gpu.train(cams, init, "quick", said.append, device="cpu", rasterization=raster, strategy=Strategy(),
                               steps=500)
    assert done == 500 == Strategy.calls and said == ["Training the 3D place: step 500 of 500"]
    assert not np.allclose(out["xyz"], init["xyz"]) and not np.allclose(out["f_dc"], (init["rgb"] - 0.5) / sc.SH_C0)
    assert np.allclose(np.linalg.norm(out["quat"], axis=1), 1, atol=1e-5) and len(sc.clean(out)["xyz"]) == len(init["xyz"])

    ticks = iter(range(1000))
    _, done = scan_gpu.train(cams, init, "quick", device="cpu", rasterization=raster, strategy=Strategy(), steps=500,
                             deadline=5, clock=lambda: next(ticks))
    assert done == 6


def test_ssim_is_one_for_the_same_picture():
    torch = pytest.importorskip("torch")
    import scan_gpu
    a = torch.rand(1, 3, 32, 32)
    assert scan_gpu.ssim(a, a).item() == pytest.approx(1) and scan_gpu.ssim(a, 1 - a).item() < 0.5


# ---------------------------------------------------------------- the HTTP API

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient

import h3_api
from test_h3_mesh import READS, h3_jobs


class Rig:
    """Every engine wired with fakes; the fake scan run is the real run_scan and job-folder steps with stand-in geometry and
    training. The client sends NO header of its own, like the router's scan routes."""

    def __init__(self, tmp_path, weights="ready", runs=True, spawn_fails=False, wired=True):
        self.root = tmp_path / "jobs"
        self.root.mkdir()
        self.weights, self.runs, self.spawn_fails = weights, runs, spawn_fails
        self.calls = {k: 0 for k in ("scan", "scan_weights", "swap", "faces", "film", "check", "weights", "mesh")}
        kw = dict(spawn_scan=self.scan, scan_weights_state=lambda: self.weights,
                  spawn_scan_weights=self.counter("scan_weights")) if wired else {}
        app = h3_api.build_h3_app(self.root, self.counter("check"), self.counter("swap"), self.counter("weights"),
                                  lambda: "ready", probe=lambda p: {"duration": 8.0, "has_audio": True},
                                  spawn_faces=self.counter("faces"), faces_weights_state=lambda: "ready",
                                  spawn_film=self.counter("film"), film_weights_state=lambda: "ready",
                                  spawn_film_weights=self.counter("weights"), spawn_mesh=self.counter("mesh"),
                                  mesh_weights_state=lambda: "ready", spawn_mesh_weights=self.counter("weights"), **kw)
        self.c = TestClient(app)

    def counter(self, name):
        def spawn(*a):
            self.calls[name] += 1
        return spawn

    def scan(self, job):
        self.calls["scan"] += 1
        if self.spawn_fails:
            raise RuntimeError("modal down")
        if not self.runs:
            return
        h3.begin(self.root, job, "swap")
        settings, paths = h3.scan_job_inputs(self.root, job)
        images = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
        geometry = fake_geometry if settings["mode"] == "photos" else lambda net: [wall_view(camera())]
        out, summary = sc.run_scan(images, settings, size_for, geometry, fake_train,
                                   lambda text: h3.scan_step(self.root, job, text))
        out = sc.clean(out)
        summary.update(splats=len(out["xyz"]), format="spz", seconds=1)
        h3.finish_scan(self.root, job, sc.ply_bytes(out), sc.spz_bytes(out), summary)

    def photos(self, data=None, headers=NO_COUNTRY, **fields):
        files = {"photos": ("p.zip", photos_zip() if data is None else data, "application/zip")}
        return self.c.post("/scan", files=files, data={"mode": "photos", **fields}, headers=headers)

    def picture(self, data=None, headers=NO_COUNTRY, **fields):
        files = {"picture": ("p.jpg", jpg() if data is None else data, "image/jpeg")}
        return self.c.post("/scan", files=files, data={"mode": "picture", **fields}, headers=headers)

    def jobs(self):
        return sorted(p.name for p in self.root.iterdir())


@pytest.mark.parametrize("headers", [NO_COUNTRY, {"X-Syok-Country": "MY"}] + [{"X-Syok-Country": c} for c in BAD_COUNTRIES])
def test_a_scan_is_started_read_fetched_and_deleted_from_any_country_or_none(tmp_path, headers):
    r = Rig(tmp_path)
    up = r.photos(headers=headers)                                                     # no territory field
    assert up.status_code == 200, up.text
    body = up.json()
    assert set(body) == {"job", "state", "estimate"} and body["state"] == "queued"
    est = body["estimate"]
    assert (est["mode"], est["quality"], est["photos"], est["steps"], est["limit_minutes"]) == ("photos", "quick", 4, 7000, 45)
    assert est["swap_minutes"] is None and "Photos have not been timed" in est["basis"] and "29 seconds" in est["basis"]
    assert r.calls["scan"] == 1 and sum(r.calls.values()) == 1
    job = body["job"]
    st = r.c.get(f"/status/{job}", headers=headers).json()
    assert st["kind"] == "scan" and st["swap"]["state"] == "done" and st["check"]["state"] == "idle"
    assert (st["engine"], st["model"], st["model_label"]) == ("mapanything", "map-anything-apache", "MapAnything")
    assert st["scan"]["photos_used"] == 4 and st["scan"]["photos_placed"] == 4 and st["scan"]["splats"] > 100
    assert st["estimate"] == est and st["request"] == {"mode": "photos", "quality": "quick", "photos": 4}
    res = r.c.get(f"/result/{job}", headers=headers)
    assert res.status_code == 200 and res.headers["content-type"] == "application/octet-stream"
    assert res.headers["x-scan-format"] == "spz" and f"syok-scan-{job}.spz" in res.headers["content-disposition"]
    assert len(sc.read_spz(res.content)["xyz"]) == st["scan"]["splats"]
    assert int(res.headers["content-length"]) == len(res.content) and "x-syok-h3-model" not in res.headers
    ply = r.c.get(f"/result/{job}?format=ply", headers=headers)
    assert ply.headers["x-scan-format"] == "ply" and f"syok-scan-{job}.ply" in ply.headers["content-disposition"]
    assert len(sc.read_ply(ply.content)["xyz"]) == st["scan"]["splats"]
    assert r.c.get(f"/result/{job}?format=glb", headers=headers).status_code == 400
    d = r.root / job
    assert json.loads((d / "scan.json").read_text()) == st["scan"] and not (d / "photos").exists()
    meta = svc.read_meta(d)
    assert "country" not in meta and "h3_territory" not in meta
    assert r.c.delete(f"/job/{job}", headers=headers).json() == {"deleted": True} and r.jobs() == []


def test_one_picture(tmp_path):
    r = Rig(tmp_path)
    body = r.picture(quality="full").json()
    assert body["estimate"]["steps"] == 0 and body["estimate"]["splat_limit"] is None and body["estimate"]["photos"] == 1
    st = r.c.get(f"/status/{body['job']}").json()
    assert st["scan"]["mode"] == "picture" and st["scan"]["splats"] == SIZE[0] * SIZE[1] * 4


def test_without_an_spz_the_result_is_the_ply(tmp_path):
    job = h3.new_scan_job(tmp_path, "picture", "quick", [jpg()])
    h3.start_scan(tmp_path, job)
    h3.begin(tmp_path, job, "swap")
    h3.finish_scan(tmp_path, job, b"ply\n", None, {"format": "ply"})
    path, fmt = h3.scan_result(tmp_path, job)
    assert fmt == "ply" and path.name == "splat.ply"
    with pytest.raises(JobError):
        h3.scan_result(tmp_path, job, "spz")


def test_a_queued_run_shows_a_plain_step_and_the_result_is_409(tmp_path):
    r = Rig(tmp_path, runs=False)
    job = r.photos().json()["job"]
    st = r.c.get(f"/status/{job}").json()
    assert st["swap"]["state"] == "queued" and st["swap"]["step"] == "Waiting for a graphics card" and st["scan"] is None
    h3.scan_step(r.root, job, "Finding camera positions")
    assert r.c.get(f"/status/{job}").json()["swap"]["step"] == "Finding camera positions"
    for path in ("result", "mask", "faces"):
        assert r.c.get(f"/{path}/{job}").status_code == 409, path
    for path in ("generate", "fixfaces"):
        s = r.c.post(f"/{path}/{job}", headers={"X-Syok-Country": "MY"})
        assert s.status_code == 409 and "3D scan job" in s.json()["error"], path
    assert r.calls["swap"] == 0 and r.calls["faces"] == 0


def test_a_run_that_died_reads_as_failed_after_45_minutes_and_cannot_be_started_again(tmp_path):
    job = h3.new_scan_job(tmp_path, "picture", "quick", [jpg()])
    h3.start_scan(tmp_path, job)
    with pytest.raises(JobError, match="already started"):
        h3.start_scan(tmp_path, job)
    at = svc.read_meta(tmp_path / job)["swap"]["at"]
    assert h3.status(tmp_path, job, now=at + 2000)["swap"]["state"] == "queued"
    st = h3.status(tmp_path, job, now=at + 45 * 60 + 301)["swap"]
    assert st["state"] == "error" and st["message"] == h3.SCAN_STUCK_MESSAGE


@pytest.mark.parametrize("files,data", [
    ({"photos": ("p.zip", photos_zip())}, {}), ({"photos": ("p.zip", photos_zip())}, {"mode": "video"}),
    ({"photos": ("p.zip", photos_zip())}, {"mode": "photos", "quality": "best"}),
    ({"photos": ("p.zip", photos_zip())}, {"mode": "picture"}), ({"picture": ("p.jpg", jpg())}, {"mode": "photos"}),
    ({"picture": ("p.jpg", jpg()), "photos": ("p.zip", photos_zip())}, {"mode": "picture"}),
    ([("picture", ("a.jpg", jpg())), ("picture", ("b.jpg", jpg()))], {"mode": "picture"}),
    ([("a", ("a.jpg", jpg())), ("b", ("b.jpg", jpg())), ("picture", ("c.jpg", jpg()))], {"mode": "picture"}),
    ({"picture": ("p.jpg", b"")}, {"mode": "picture"}), ({"picture": ("p.jpg", b"junk")}, {"mode": "picture"}),
    ({"photos": ("p.zip", photos_zip(1))}, {"mode": "photos"}), ({"photos": ("p.zip", b"junk")}, {"mode": "photos"}),
    ({"x": ("x", b"x")}, {"mode": "photos"})])
def test_a_bad_field_is_400_and_nothing_is_stored_downloaded_or_started(tmp_path, files, data):
    r = Rig(tmp_path, weights="missing")
    s = r.c.post("/scan", files=files, data=data)
    assert s.status_code == 400 and s.json()["message"] and s.json()["error"] == s.json()["message"], s.text
    assert r.jobs() == [] and sum(r.calls.values()) == 0


def test_a_request_over_96_mb_is_413(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "MAX_REQUEST_BYTES", 1000)
    r = Rig(tmp_path)
    s = r.photos()
    assert s.status_code == 413 and "96 MB" in s.json()["message"] and r.jobs() == []


def test_missing_weights_are_409_and_the_download_starts_once(tmp_path):
    r = Rig(tmp_path, weights="missing")
    s = r.photos()
    assert s.status_code == 409 and s.json()["weights"] == "downloading" and s.json()["message"]
    r.weights = "downloading"
    assert r.picture().status_code == 409
    assert r.calls["scan_weights"] == 1 and r.calls["scan"] == 0 and r.jobs() == []


def test_a_run_that_cannot_start_is_marked_failed(tmp_path):
    r = Rig(tmp_path, spawn_fails=True)
    s = r.photos()
    assert s.status_code == 500 and "modal down" not in s.text
    (job,) = r.jobs()
    assert h3.status(r.root, job)["swap"]["state"] == "error"


def test_health_says_whether_scan_is_ready(tmp_path):
    r = Rig(tmp_path, weights="missing")
    want = {"ready": False, "modes": ["photos", "picture"], "qualities": ["quick", "full"]}
    assert r.c.get("/health").json()["scan"] == want
    r.weights = "ready"
    assert r.c.get("/health").json()["scan"]["ready"] is True


def test_without_the_scan_wiring_it_is_501_and_health_has_no_scan(tmp_path):
    r = Rig(tmp_path, wired=False)
    assert r.photos().status_code == 501 and "scan" not in r.c.get("/health").json()


# ---------------------------------------------------------------- the SAFETY RULE: scan opens nothing else

@pytest.mark.parametrize("headers", [NO_COUNTRY] + [{"X-Syok-Country": c} for c in BAD_COUNTRIES])
def test_h3_swap_and_film_jobs_stay_closed_with_scan_wired(tmp_path, headers):
    r = Rig(tmp_path)
    for job in h3_jobs(r, tmp_path):
        for method, path in READS:
            for url in (path.format(job), path.format(job) + "?kind=scan&format=spz&mode=photos"):
                s = getattr(r.c, method)(url, headers=headers)
                assert s.status_code == (404 if not headers else 451), (method, url)
    assert len(r.jobs()) == 2


def test_post_scan_cannot_make_any_other_kind_of_job(tmp_path):
    r = Rig(tmp_path)
    job = r.picture(task="film", kind="swap", prompt="A boat leaves.", territory="yes").json()["job"]
    assert r.c.get(f"/status/{job}").json()["kind"] == "scan" and r.calls["film"] == 0 and r.calls["swap"] == 0


def test_only_the_jobs_own_record_makes_it_a_scan_job(tmp_path):
    r = Rig(tmp_path)
    job = r.picture().json()["job"]
    assert h3.is_scan_job(r.root, job) and not h3.is_mesh_job(r.root, job)
    (r.root / job / "meta.json").write_text("{")
    assert h3.is_scan_job(r.root, job) is False
    assert r.c.delete(f"/job/{job}").status_code == 404 and r.jobs() == [job]


# ---------------------------------------------------------------- the Modal wiring

def test_the_modal_app_wires_the_scan_job_with_its_own_image():
    app = (ROOT / "h3_app.py").read_text()
    web = app[app.index("def web("):].split("\n# ----", 1)[0]
    assert "spawn_scan=scan_job.spawn" in web and "spawn_scan_weights=fetch_scan_models.spawn" in web
    assert "eng.scan_weights_state(MODELS)" in web
    head = app[:app.index("def scan_job(")].rsplit("@app.function", 1)[1]
    assert "image=scan_image" in head and "gpu=GPU_SCAN" in head and "scaledown_window=GPU_IDLE_SECONDS" in head
    assert "timeout=SCAN_MINUTES * 60" in head and "max_containers=1" in head and "retries" not in head
    assert "\nSCAN_MINUTES = 45 " in app and h3.SCAN_CAP_MINUTES == 45 and h3.SCAN_TRAIN_STOP_MINUTES < 45
    job = app[app.index("def scan_job("):app.index("def fetch_models(")]
    assert 'os.environ["HF_HUB_OFFLINE"] = "1"' in job and "eng.SCAN_TRAIN_STOP_MINUTES * 60" in job
    fetch = app[app.index("def fetch_scan_models("):app.index("def model_sizes(")]
    assert "gpu" not in fetch and "eng.verify_download(p, s)" in fetch and "eng.scan_downloads()" in fetch
    image = app[app.index("\nscan_image = ("):app.index("\nlight = (")]
    assert "--no-deps" in image and "{GSPLAT_REF}" in image and "{MAPANYTHING_REF}" in image and "{DINOV2_REF}" in image
    for ref in ("MAPANYTHING_REF", "GSPLAT_REF", "DINOV2_REF"):
        assert re.search(rf'\n{ref} = "[0-9a-f]{{40}}"', app), ref
    block = app[app.index("\nimage = ("):app.index("\nscan_image = (")]
    comfy = "\n".join(x for x in block.splitlines() if not x.startswith("#"))     # the scan image's own comment sits above it
    assert "scan" not in comfy.lower() and "gsplat" not in comfy
    assert app.count("scan_core.py") >= 2 and "scan: bool = True" in app and "fetch_scan_models.remote()" in app
