import json, subprocess, sys
from pathlib import Path
import cv2, numpy as np

AB = Path("/tmp/h3w/ab"); OUT = Path("/tmp/h3w/about"); OUT.mkdir(exist_ok=True)
MODELS = [("ref2va", "Original (ref2va)"), ("b25", "Hybrid b25"), ("b20", "Hybrid b20")]
W, Hh = 864, 480

def frames(path, vf=None, t=None):
    cmd = ["ffmpeg", "-v", "error"] + (["-t", str(t)] if t else []) + ["-i", str(path)]
    if vf: cmd += ["-vf", vf]
    p = subprocess.run(cmd + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True)
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                           "-of", "csv=p=0"], input=None, capture_output=True, text=True)
    return p.stdout

def load(path, w, h, vf=None, t=None):
    raw = frames(path, vf, t)
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)

src = load(AB / "prep_ref2va/clip.mp4", W, Hh, vf=f"fps=24,scale={W}:{Hh}", t=6)
src512 = load(AB / "prep_ref2va/clip.mp4", 512, 288, vf="fps=24,scale=512:288", t=6)
chk = load(AB / "prep_ref2va/check.mp4", 1024, 288)[:, :, :512]
outs = {m: load(AB / f"swap_{m}/h3.mp4", W, Hh) for m, _ in MODELS}
n = min(len(v) for v in outs.values())
print("frames: src", len(src), "check", len(chk), "outs", {m: len(v) for m, v in outs.items()})

# edit mask from the mask check preview: where the preview's left panel differs from the plain source (tint + cyan band)
k = np.ones((5, 5), np.uint8)
masks = []
for i in range(len(chk)):
    d = np.abs(chk[i].astype(int) - src512[min(i, len(src512) - 1)].astype(int)).sum(2)
    m = (d > 40).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.resize(m, (W, Hh), interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((25, 25), np.uint8))        # +12 px safety margin at 864x480
    masks.append(m.astype(bool))
masks = np.array(masks)
print("mask coverage mean %.1f%%" % (100 * masks.mean()))

# frame alignment between output and source (VHS loads at 24 fps): pick the shift with the lowest background MAD
def bg_mad(a, b, m):
    keep = ~m
    return np.abs(a.astype(np.int16) - b.astype(np.int16))[keep].mean()
best = {}
for mname, _ in MODELS[:1]:
    for s in range(-3, 4):
        vals = [bg_mad(outs[mname][i], src[i + s], masks[min(i + s, len(masks) - 1)]) for i in range(5, n - 5, 10) if 0 <= i + s < len(src)]
        best[s] = float(np.mean(vals))
shift = min(best, key=best.get)
print("shift", shift, best)

res = {m: {} for m, _ in MODELS}
for mname, _ in MODELS:
    v = outs[mname]
    vals = [bg_mad(v[i], src[i + shift], masks[min(i + shift, len(masks) - 1)]) for i in range(n) if 0 <= i + shift < len(src)]
    res[mname]["bg_mad_vs_source"] = round(float(np.mean(vals)), 2)
    res[mname]["bg_mad_vs_source_p95_frame"] = round(float(np.percentile(vals, 95)), 2)

# faces: YuNet (MIT) detection, SFace (Apache-2.0) embeddings, OpenCV Zoo commit 48b10fa
det = cv2.FaceDetectorYN.create("/tmp/h3w/models/face_detection_yunet_2023mar.onnx", "", (W, Hh), 0.6)
rec = cv2.FaceRecognizerSF.create("/tmp/h3w/models/face_recognition_sface_2021dec.onnx", "")
def detect(img):
    det.setInputSize((img.shape[1], img.shape[0]))
    _, f = det.detect(img)
    if f is None or not len(f): return None
    return f[np.argmax(f[:, 2] * f[:, 3])]
def feat(img, f):
    return rec.feature(rec.alignCrop(img, f))
photo = cv2.imread(str(AB.parent / "syok-swap/fixtures/h3/fictional_man.jpg"))
pf = detect(photo); photo_feat = feat(photo, pf)
def cos(a, b): return float(rec.match(a, b, cv2.FaceRecognizerSF_FR_COSINE))

samples = [0, round((n - 1) * .25), round((n - 1) * .5), round((n - 1) * .75), n - 1]
for mname, _ in MODELS:
    v = outs[mname]; sims = []; lap = []; nodet = 0
    for i in range(n):
        f = detect(v[i])
        if f is None: nodet += 1; continue
        sims.append(cos(photo_feat, feat(v[i], f)))
    res[mname]["likeness_sface_mean"] = round(float(np.mean(sims)), 3)
    res[mname]["likeness_sface_min"] = round(float(np.min(sims)), 3)
    res[mname]["frames_face_found"] = f"{n - nodet}/{n}"
# baseline: the original actor vs the photo
bs = []
for i in range(0, len(src), 6):
    f = detect(src[i])
    if f is not None: bs.append(cos(photo_feat, feat(src[i], f)))
baseline = round(float(np.mean(bs)), 3)

# sharpness: same face box (from ref2va's detection, padded 20%) on every model, variance of Laplacian, all frames
def box(f, img):
    x, y, w, h = f[:4]; p = .2
    x0, y0 = int(max(0, x - p * w)), int(max(0, y - p * h)); x1, y1 = int(min(img.shape[1], x + w * (1 + p))), int(min(img.shape[0], y + h * (1 + p)))
    return x0, y0, x1, y1
boxes = {}
for i in range(n):
    f = detect(outs["ref2va"][i])
    if f is not None: boxes[i] = box(f, outs["ref2va"][i])
for mname, _ in MODELS:
    vals = []
    for i, (x0, y0, x1, y1) in boxes.items():
        g = cv2.cvtColor(outs[mname][i][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        vals.append(cv2.Laplacian(g, cv2.CV_64F).var())
    res[mname]["face_sharpness_laplacian_var"] = round(float(np.mean(vals)), 1)
src_lap = []
for i in range(0, len(src), 6):
    f = detect(src[i])
    if f is not None:
        x0, y0, x1, y1 = box(f, src[i]); src_lap.append(cv2.Laplacian(cv2.cvtColor(src[i][y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())

# model vs model inside the mask (how different the redrawn person is)
def mad_in(a, b, m): return float(np.abs(a.astype(np.int16) - b.astype(np.int16))[m].mean())
pair = {}
for a, b in (("ref2va", "b25"), ("ref2va", "b20"), ("b25", "b20")):
    pair[f"{a}-{b}"] = {"inside_mask": round(np.mean([mad_in(outs[a][i], outs[b][i], masks[min(i + shift, len(masks) - 1)]) for i in range(n)]), 2),
                        "outside_mask": round(np.mean([bg_mad(outs[a][i], outs[b][i], masks[min(i + shift, len(masks) - 1)]) for i in range(n)]), 2)}

# audio
def audio(path, t=None):
    cmd = ["ffmpeg", "-v", "error"] + (["-t", str(t)] if t else []) + ["-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.int16).astype(np.float32) / 32768
def loud(path, t=None):
    cmd = ["ffmpeg", "-nostats", "-v", "info"] + (["-t", str(t)] if t else []) + ["-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"]
    e = subprocess.run(cmd, capture_output=True, text=True).stderr
    import re
    I = re.findall(r"I:\s+(-?[\d.]+) LUFS", e); P = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", e)
    return float(I[-1]) if I else None, float(P[-1]) if P else None
sa = None      # the stock clip has no audio stream; the engine muxed in a silent track (h3_engine.add_silent_audio)
sI, sP = None, None
for mname, _ in MODELS:
    a = audio(AB / f"swap_{mname}/h3.mp4")
    I, P = loud(AB / f"swap_{mname}/h3.mp4")
    rms = float(np.sqrt(np.mean(a ** 2)))
    res[mname].update(audio_lufs=I, audio_peak_dbfs=P, audio_rms_dbfs=round(20 * np.log10(rms + 1e-12), 1), audio_seconds=round(len(a) / 16000, 2))

summary = {"frames": n, "sample_frames": samples, "shift": shift, "mask_coverage_pct": round(100 * float(masks.mean()), 1),
           "likeness_baseline_original_actor": baseline, "source_face_sharpness": round(float(np.mean(src_lap)), 1),
           "source_audio_lufs": sI, "source_audio_peak_dbfs": sP, "models": res, "pairs": pair}
json.dump(summary, open(OUT / "measurements.json", "w"), indent=1)
print(json.dumps(summary, indent=1))

# contact sheets
font = cv2.FONT_HERSHEY_SIMPLEX
def label(img, t):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, t, (8, 22), font, .7, (255, 255, 255), 2, cv2.LINE_AA); return img
for j, i in enumerate(samples):
    pct = ["0%", "25%", "50%", "75%", "last"][j]
    tiles = [label(src[min(i + shift, len(src) - 1)], f"Source  frame {i} ({pct})")] + [label(outs[m][i], f"{lab}  frame {i}") for m, lab in MODELS]
    sheet = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.imwrite(str(OUT / f"sheet_{j}_{pct.replace('%','pct')}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
# face crops: photo + each model at the 5 sample frames (same box per frame), 256 px tiles
x0, y0, x1, y1 = box(pf, photo); pc = cv2.resize(photo[y0:y1, x0:x1], (256, 256))
rows = []
for j, i in enumerate(samples):
    if i not in boxes: continue
    bx0, by0, bx1, by1 = boxes[i]
    row = [label(pc, "Photo")] + [label(cv2.resize(outs[m][i][by0:by1, bx0:bx1], (256, 256), interpolation=cv2.INTER_CUBIC), f"{lab} f{i}") for m, lab in MODELS]
    rows.append(np.hstack(row))
cv2.imwrite(str(OUT / "faces.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
print("sheets written", sorted(p.name for p in OUT.iterdir()))
