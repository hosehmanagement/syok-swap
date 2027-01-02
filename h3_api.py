"""HTTP face of the Syok Swap H3 engine (MiniMax H3 through openjutsu, on the user's own Modal). Plain FastAPI, no Modal
import, so it is testable with TestClient. h3_app.web wires it to the real Modal
functions (check_job / swap_job / fetch_models) behind Modal's proxy token (requires_proxy_auth=True).

Territory (H3 Community License excludes the US, the EU, the UK and South Korea; see docs/H3_TERRITORY.md):
    The country comes ONLY from the X-Syok-Country request header, which the Syok router Worker sets from Cloudflare's
    request.cf.country (and strips from anything the browser sent). This endpoint answers only to the Modal proxy token,
    which only the router holds. A form field of the same or a similar name is never read. The value goes through
    h3_territory.check_country and FAILS CLOSED: a missing, empty, malformed, "XX" (unknown) or "T1" (Tor) value, or a
    blocked country, is refused with 451 {"error": "territory", ...}.
    Checked on: POST /swap (header AND the tick box territory=yes), POST /generate/{job} (the paid H3 run), POST
    /fixfaces/{job} (the optional paid H3 face run), POST /setup (downloads the H3 model files) and, for every job that is
    not a mesh job, GET /status, /mask, /result, /faces and DELETE /job (see SAFETY RULE below). Not checked on /health.

Routes:
    GET    /health          -> {"ok", "app": "syok-swap-h3", "version", "engine", "weights", "label", "territory",
                                "limits", "resolutions", "margins"}
    POST   /setup           starts the model download if files are missing -> {"weights": "downloading" | "ready"}
    POST   /swap?model=M    multipart: video, photo, consent=yes, territory=yes, margin, resolution, start, length
                            -> {"job", "estimate"}; the mask check starts at once (small GPU). M (query parameter, optional)
                            is the H3 model: ref2va (the original, the default), hybrid-b25 or hybrid-b20 (h3_engine
                            MODEL_CHOICES); anything else is a 400. It is a query parameter so the router can check it
                            without reading the multipart body it streams through; a form field "model" is never read.
                            A hybrid whose file is not on the Volume yet: 409, and its download (CPU only) starts once.
    GET    /status/{job}    -> h3_engine.status(...) (with "model" and its display name "model_label": Model A/B/C) plus "estimate"
    GET    /mask/{job}      -> check.mp4 (video/mp4) once the mask check is ready (409 before)
    POST   /generate/{job}  the PAID step (big GPU) -> {"state": "queued", "resume": bool}
    GET    /result/{job}    -> h3.mp4 (video/mp4), 409 until done; header X-Syok-H3-Model = the job's model
    POST   /fixfaces/{job}  json {"mode": "photo" | "mouth", "model"?} (default "photo"; no model = the swap's model): the
                            optional PAID Fix faces run on the finished swap (big GPU) -> {"state": "queued"}. Opt-in only.
    GET    /faces/{job}     -> faces.mp4 (video/mp4), 409 until done; header X-Syok-H3-Model = the model Fix faces used
    DELETE /job/{job}       -> {"deleted": true} (the swap and the Fix faces result go with the job)

Film clip (start picture, optional end picture, one sentence -> a clip; MiniMax H3 first-and-last-frame model):
    POST   /film            multipart: start (jpg/png/webp), end (optional), prompt (3 to 2000 characters), territory=yes,
                            recipe (optional: "" / "usual", or "compare" = the speed test; 480p, at most 5 s),
                            resolution (a preset, default 480p), length (2.5 to 15 s, default 5), seed (optional)
                            -> {"job", "state": "queued", "estimate"}; the PAID run starts at once. Territory header as on
                            /swap (451). No tick, or a bad field: 400 {"error", "message"}. Model files not there yet:
                            409 {"weights": "downloading", ...} and their download (CPU only) starts once. No consent box.
    With a GUIDE CLIP instead of a start picture (the same route, so the router needs no change): guide (.mp4/.mov/.webm, 2.5 to
                            15 s, up to 60 MB) and 1 to 9 `picture` fields (jpg/png/webp, in order), prompt with the tags
                            <Video 1> (required) and <Picture 1>..<Picture 9>, territory, resolution, seed. No start, end or
                            length: the clip takes the guide's shape and length. H3's reference model follows the guide's
                            movement and takes the looks from the pictures.
    The job is read with GET /status (the same shape, "kind": "film"; the paid run is the "swap" stage), GET /result and
    DELETE /job. /generate and /fixfaces refuse it (409). /health gains "film".

3D model (one picture -> one textured .glb; TRELLIS.2, MIT: NO country check and NO territory tick on this route):
    POST   /mesh            multipart: picture (jpg/png/webp, at most 10 MB), detail ("standard", the default, or "high"),
                            seed (optional) -> {"job", "state": "queued", "estimate"}; the PAID run starts at once. A bad or
                            missing field: 400 {"error", "message"}. Model files not there yet: 409
                            {"weights": "downloading", ...} and their download (CPU only) starts once.
    The job is read with GET /status ("kind": "mesh"; the paid run is the "swap" stage), GET /result (model/gltf-binary,
    syok-mesh-{job}.glb) and DELETE /job. /health gains "mesh".

3D scan (a zip of photos, or one picture -> a Gaussian splat; MapAnything + gsplat, both Apache-2.0: NO country check and NO
territory tick on this route):
    POST   /scan            multipart: mode ("photos" | "picture"), quality ("quick", the default, or "full"), and either
                            photos (one zip of 2 to 120 .jpg/.png, flat names, at most 94 MB) or picture (one .jpg/.png, at
                            most 20 MB) -> {"job", "state": "queued", "estimate"}; the PAID run starts at once. A bad or
                            missing field, or an unsafe zip: 400 {"error", "message"}; a request over 96 MB: 413. Model files
                            not there yet: 409 {"weights": "downloading", ...} and their download (CPU only) starts once.
    The job is read with GET /status ("kind": "scan"; the paid run is the "swap" stage, its "step" a plain line while it
    runs; "scan": {mode, quality, photos_used, photos_placed, splats, steps, up, format, seconds} once done), GET /result
    (application/octet-stream, syok-scan-{job}.spz, header X-Scan-Format: spz; ?format=ply gives the .ply) and DELETE /job.
    /health gains "scan".

Movement (sentences and, optionally, a walking path -> a person's movement; NVIDIA Kimodo, whose licence is worldwide: NO
country check):
    POST   /motion          json {"segments": [{"text", "seconds"}], "path"?, "heading"?, "seed"?} (rules in motion_core.py)
                            -> {"job", "state": "queued", "estimate"}; the PAID run starts at once. A bad field: 400; over
                            32 KB: 413. Model files not there yet: 409 {"weights": "downloading", ...} and their download
                            (CPU only) starts once.
    The job is read with GET /status ("kind": "motion"), GET /result (application/json, syok-motion-{job}.json) and DELETE
    /job. /health gains "motion".

NEW WORDS ON A VIDEO (TBDub, no country limit): POST /lips, multipart video (one person), audio (the new words) and
    consent=yes, optional seed -> {"job", "state": "queued", "estimate"}. The face is checked on a CPU first; the PAID run
    starts by itself only when the face is good. GET /status says "kind": "lips"; /result is an .mp4 that carries the "AI"
    mark, with the header X-Syok-Kind: lips. /health gains "lips".

SAFETY RULE (GET /status, /mask, /result, /faces and DELETE /job): a job whose own meta.json says it is a mesh, scan, lips or motion job is
served without the country header. A MiniMax H3 swap or film job is NOT: without the header it is 404 "Unknown job." (the
Syok router's mesh and scan routes send no header, and they must find no H3 job), and with a blocked or malformed one it is
451. POST /swap, /film, /generate, /fixfaces and /setup keep their territory gate, /mesh can only ever make a mesh job,
/scan only a scan job and /motion only a motion job.

Fix faces licence note (shown to the user by the web card too): it uses the InsightFace buffalo_l face model, licensed for
non-commercial research only, and Ultralytics YOLO weights (AGPL-3.0). That is why it is opt-in and never automatic.
"""
import json
from pathlib import Path

import h3_engine as h3
import h3_territory as terr
import lips_core
import motion_core
import scan_core
import texture_service as tsvc

APP_NAME = "syok-swap-h3"
VERSION = 1
COUNTRY_HEADER = "X-Syok-Country"
TERRITORY_FIELD = "territory"            # the tick box form field; only the exact value "yes" counts
TERRITORY_SUMMARY = "US, EU, UK and South Korea are excluded"
TERRITORY_ERROR = "MiniMax H3 is not available where you are (US, EU, UK, South Korea)."
CONSENT_ERROR = ("Only use photos and videos of people who agreed to it (or fictional characters). Tick the consent box "
                 "(consent=yes).")
TICK_ERROR = "Tick '" + terr.TERRITORY_CONSENT_TEXT + "' to use " + terr.ENGINE_LABEL + "."
FACES_DOWNLOADING = ("The Fix faces model files (about 0.5 GB) are downloading to your Modal account. Try again in a few "
                     "minutes.")
FACES_UNAVAILABLE = "Fix faces is not set up on this engine."
MODEL_HEADER = "X-Syok-H3-Model"


FILM_UNAVAILABLE = "Film clips are not set up on this engine."
FILM_DOWNLOADING = ("The film clip model files (about 23 GB, more on a new setup) are not on your Modal account yet. They "
                    "are downloading, or waiting for another download to finish (CPU only, no GPU). Try again in about half "
                    "an hour.")
GUIDE_DOWNLOADING = ("The model files for filming from a guide clip (about 21 GB, about 40 GB on a new setup) are not on your "
                     "Modal account yet. They are downloading, or waiting for another download to finish (CPU only, no GPU). "
                     "Try again in about half an hour.")
GUIDE_MIXED = "Send either a start picture, or a guide clip with pictures, not both."
FILM_ESTIMATE_BASIS = ("Not measured yet: no film clip run has been timed, so there is no time or cost figure. Modal bills "
                       "the exact amount to your own account.")


def film_estimate(request):
    """The swap estimate's shape, with no number that was not measured."""
    return {"approx": True, "clips": 1, "seconds": float(request["length"]), "resolution": request["resolution"],
            "width": request["width"], "height": request["height"], "frames": request["frames"],
            "clip_seconds": round(request["frames"] / h3.FPS, 2), "steps": request.get("steps", h3.FILM_STEPS),
            "check_minutes": None, "swap_minutes": None, "basis": FILM_ESTIMATE_BASIS}


MESH_UNAVAILABLE = "3D models are not set up on this engine."
MESH_DOWNLOADING = ("The 3D model files (about 9 GB) are not on your Modal account yet. They are downloading (CPU only, no "
                    "GPU). Try again in about half an hour.")
MESH_ESTIMATE_BASIS = ("One Standard run on 28 Dec 2026 took 90 seconds on the graphics card, about US$0.05, plus the card's "
                       "start and idle time (one run). High has not been timed. Modal bills the exact amount to your own "
                       "account.")


def mesh_estimate(request):
    """The swap estimate's shape where it fits, with no number that was not measured."""
    d = h3.MESH_DETAILS[request["detail"]]
    return {"approx": True, "clips": 1, "detail": request["detail"], "resolution": d["resolution"], "faces": d["faces"],
            "texture_size": h3.MESH_TEXTURE_SIZE, "check_minutes": None, "swap_minutes": None,
            "basis": MESH_ESTIMATE_BASIS}


SCAN_UNAVAILABLE = "3D scans are not set up on this engine."
SCAN_DOWNLOADING = ("The 3D scan model files (about 5 GB) are not on your Modal account yet. They are downloading (CPU only, "
                    "no GPU). Try again in about half an hour.")
SCAN_TOO_BIG = "That upload is over 96 MB. Use fewer or smaller photos."
SCAN_ESTIMATE_BASIS = ("One place from one picture took 29 seconds on the graphics card on 28 Dec 2026, about US$0.02, plus the "
                       "card's start and idle time (one run). Photos have not been timed: such a run is stopped after 45 "
                       "minutes. Modal bills the exact amount to your own account.")
SCAN_FORMAT_HEADER = "X-Scan-Format"


def scan_estimate(request):
    """The swap estimate's shape where it fits, with no number that was not measured."""
    q = scan_core.QUALITY[request["quality"]]
    training = request["mode"] == "photos"
    return {"approx": True, "clips": 1, "mode": request["mode"], "quality": request["quality"], "photos": request["photos"],
            "steps": q["steps"] if training else 0, "splat_limit": q["cap"] if training else None,
            "limit_minutes": h3.SCAN_CAP_MINUTES, "check_minutes": None, "swap_minutes": None,
            "basis": SCAN_ESTIMATE_BASIS}


MOTION_UNAVAILABLE = "Movements are not set up on this engine."
MOTION_DOWNLOADING = ("The movement model files (about 2.4 GB) are not on your Modal account yet. They are downloading (CPU "
                      "only, no GPU). Try again in a few minutes.")
MOTION_TOO_BIG = "That request is too big. Use shorter sentences or fewer path points."
MOTION_NOT_JSON = 'Send JSON like {"segments": [{"text": "a person waves", "seconds": 3}]}.'
MOTION_ESTIMATE_BASIS = ("Not measured yet: no movement run has been timed, so there is no time or cost figure. Modal bills "
                         "the exact amount to your own account.")


def motion_estimate(request):
    """The swap estimate's shape where it fits, with no number that was not measured."""
    return {"approx": True, "clips": 1, "seconds": sum(s["seconds"] for s in request["segments"]),
            "limit_minutes": h3.MOTION_CAP_MINUTES, "check_minutes": None, "swap_minutes": None,
            "basis": MOTION_ESTIMATE_BASIS}


LIPS_UNAVAILABLE = "New words on a video is not set up on this engine."
LIPS_DOWNLOADING = ("The files for new words on a video (about 15 GB) are not on your Modal account yet. They are downloading "
                    "(CPU only, no GPU). Try again in about half an hour.")
LIPS_TOO_BIG = "That upload is too big: 60 MB for the video, 20 MB for the voice."
LIPS_ESTIMATE_BASIS = ("Not measured on your Modal yet. Its authors made 15 seconds of video in about 63 seconds on a similar "
                       "card, without the time the card needs to start. Modal bills the exact amount to your own account.")
KIND_HEADER = "X-Syok-Kind"


def lips_estimate(request):
    return {"approx": True, "clips": 1, "seconds": request["seconds"], "limit_minutes": h3.LIPS_CAP_MINUTES,
            "check_minutes": None, "swap_minutes": None, "basis": LIPS_ESTIMATE_BASIS}


def job_estimate(st):
    if st["kind"] == "motion":
        return motion_estimate(st["request"])
    if st["kind"] == "lips":
        return lips_estimate(st["request"])
    if st["kind"] == "scan":
        return scan_estimate(st["request"])
    if st["kind"] == "mesh":
        return mesh_estimate(st["request"])
    return film_estimate(st["request"]) if st["kind"] == "film" else estimate(st["request"], st["clips"])


def model_downloading(model):
    return (f"{h3.model_label(model)} (about 21 GB) is not on your Modal account yet. Its download has started "
            "(CPU only, no GPU). Try again in about half an hour, or pick Model A.")


def model_unavailable(model):
    return f"{h3.model_label(model)} is not set up on this engine. Pick Model A."

# What one live run measured (contract / docs/H3.md): the mask check took about 17 minutes on a cold L4, and a 6 s clip at
# 480p swapped in about 3 minutes on an L40S. Only that one data point exists, so other resolutions get no swap time.
CHECK_MINUTES_COLD = 17
SWAP_MINUTES_PER_SECOND_480P = 3 / 6
ESTIMATE_BASIS = ("Measured once: the mask check took about 17 minutes on a cold start, and 6 seconds at 480p swapped in "
                  "about 3 minutes. Modal bills the exact amount to your own account.")


class TerritoryRefused(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def territory_gate(header_value):
    """Raise TerritoryRefused unless the router's country header is an allowed country. Returns the normalised code."""
    r = terr.check_country(header_value)
    if r["status"] != terr.ALLOWED:
        raise TerritoryRefused(r["reason"])
    return r["country"]


def estimate(request, clips):
    """Rough time for a job. Always says it is approximate; no money figure (none has been measured for H3)."""
    seconds = float(request.get("length") or 0)
    res = request.get("resolution")
    swap = int(max(1, round(SWAP_MINUTES_PER_SECOND_480P * seconds))) if res == "480p" else None
    return {"approx": True, "clips": clips, "seconds": seconds, "resolution": res,
            "check_minutes": CHECK_MINUTES_COLD, "swap_minutes": swap, "basis": ESTIMATE_BASIS}


def build_h3_app(root, spawn_check, spawn_swap, spawn_weights, weights_state, before_read=lambda: None,
                 after_write=lambda: None, probe=None, spawn_faces=None, faces_weights_state=None,
                 model_weights_state=None, spawn_model_weights=None, spawn_film=None, film_weights_state=None,
                 spawn_film_weights=None, guide_weights_state=None, spawn_guide_weights=None, spawn_mesh=None,
                 mesh_weights_state=None, spawn_mesh_weights=None, spawn_scan=None,
                 scan_weights_state=None, spawn_scan_weights=None, spawn_lips=None, lips_weights_state=None,
                 spawn_lips_weights=None, measure=lips_core.measure, spawn_motion=None, motion_weights_state=None,
                 spawn_motion_weights=None):
    """`spawn_check(job)` / `spawn_swap(job)` / `spawn_faces(job)` start the GPU steps, `spawn_weights()` starts the model
    download (it fetches every missing file, the Fix faces ones included, never the hybrids), `weights_state()` and
    `faces_weights_state()` -> "ready" | "downloading" | "missing" (swap + check files / Fix faces files).
    `model_weights_state(model)` / `spawn_model_weights(model)`: the same for one hybrid H3 model file; without them only
    the original model (ref2va) is offered. `probe(path)` reads the video (swapkit.probe by default). Without `spawn_faces`
    the Fix faces routes answer 501. `spawn_film(job)`, `film_weights_state()` and `spawn_film_weights()` do the same for
    film clips; without them POST /film answers 501 and /health has no "film". `guide_weights_state()` and
    `spawn_guide_weights()` add film clips from a guide clip (the same route and job). `spawn_mesh(job)`, `mesh_weights_state()` and
    `spawn_mesh_weights()` are the same for 3D models (POST /mesh, /health "mesh"), and `spawn_scan(job)`,
    `scan_weights_state()`, `spawn_scan_weights()` for 3D scans (POST /scan, /health "scan"), and `spawn_lips(job)`,
    `lips_weights_state()`, `spawn_lips_weights()` for new words on a video (POST /lips, /health "lips"), and
    `spawn_motion(job)`, `motion_weights_state()`, `spawn_motion_weights()` for movements (POST /motion, /health "motion")."""
    from fastapi import FastAPI, File, Form, Header, Request, UploadFile
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import FileResponse, JSONResponse

    if probe is None:
        import swapkit
        probe = swapkit.probe

    app = FastAPI(title="Syok Swap H3", docs_url=None, redoc_url=None, openapi_url=None)

    def need_model(model):
        """A hybrid must be on the Volume: else 409, and a missing one starts its own download (once; files already there
        are never downloaded twice). The original model is covered by weights_state / faces_weights_state."""
        if model == h3.DEFAULT_MODEL:
            return
        if model_weights_state is None or spawn_model_weights is None:
            raise tsvc.JobError(model_unavailable(model), 409)
        state = model_weights_state(model)
        if state == "ready":
            return
        if state == "missing":
            spawn_model_weights(model)
        raise tsvc.JobError(model_downloading(model), 409)

    film_on = None not in (spawn_film, film_weights_state, spawn_film_weights)

    guide_on = film_on and None not in (guide_weights_state, spawn_guide_weights)      # film clips from a guide clip

    mesh_on = None not in (spawn_mesh, mesh_weights_state, spawn_mesh_weights)

    scan_on = None not in (spawn_scan, scan_weights_state, spawn_scan_weights)

    lips_on = None not in (spawn_lips, lips_weights_state, spawn_lips_weights)

    motion_on = None not in (spawn_motion, motion_weights_state, spawn_motion_weights)

    def open_job(job, country_header):
        """The SAFETY RULE for the routes that read or delete a job, decided by the job's own recorded kind (see the module
        text). Call it after before_read(). An unknown id raises 404 here."""
        if h3.is_mesh_job(root, job) or h3.is_scan_job(root, job) or h3.is_lips_job(root, job) \
                or h3.is_motion_job(root, job) or h3.is_other_engine_job(root, job):
            return
        if country_header is None:
            raise tsvc.JobError("Unknown job.", 404)
        territory_gate(country_header)

    def model_query(request):
        values = request.query_params.getlist("model")
        if len(values) > 1:
            raise tsvc.JobError(h3.MODEL_ERROR)
        return h3.normalize_model(values[0] if values else None)

    @app.exception_handler(tsvc.JobError)
    async def _job_error(request, exc):
        return JSONResponse({"error": str(exc)}, status_code=exc.status)

    @app.exception_handler(TerritoryRefused)
    async def _territory(request, exc):
        return JSONResponse({"error": "territory", "message": TERRITORY_ERROR}, status_code=451)

    @app.get("/health")
    def health():
        before_read()
        film = {"film": {"ready": film_weights_state() == "ready", "resolutions": list(h3.PRESETS),
                         "seconds": {k: (int(v) if v == int(v) else v) for k, v in h3.FILM_SECONDS.items()}}} if film_on else {}
        if guide_on:
            film["film"]["guide"] = {"ready": guide_weights_state() == "ready", "pictures": h3.GUIDE_MAX_PICTURES,
                                     "resolutions": list(h3.GUIDE_RESOLUTIONS)}
        mesh = {"mesh": {"ready": mesh_weights_state() == "ready", "details": list(h3.MESH_DETAILS)}} if mesh_on else {}
        scan = {"scan": {"ready": scan_weights_state() == "ready", "modes": list(scan_core.MODES),
                         "qualities": list(scan_core.QUALITIES)}} if scan_on else {}
        lips = {"lips": {"ready": lips_weights_state() == "ready", "seconds": int(lips_core.MAX_SECONDS)}} if lips_on else {}
        motion = {"motion": {"ready": motion_weights_state() == "ready", "seconds": int(motion_core.MAX_SECONDS),
                             "segment_seconds": int(motion_core.SEGMENT_SECONDS[1])}} if motion_on else {}
        return {**film, **mesh, **scan, **lips, **motion, "ok": True, "app": APP_NAME, "version": VERSION, "engine": "minimax-h3", "weights": weights_state(),
                "label": terr.ENGINE_LABEL, "territory": TERRITORY_SUMMARY,
                "limits": {"video_mb": tsvc.MAX_VIDEO_BYTES // 2**20, "photo_mb": tsvc.MAX_PHOTO_BYTES // 2**20,
                           "seconds": int(h3.MAX_SECTION_SECONDS), "keep_days": tsvc.JOB_TTL_SECONDS // 86400},
                "resolutions": list(h3.PRESETS), "margins": list(h3.MARGINS)}

    @app.post("/setup")
    def setup(x_syok_country: str = Header(None)):
        territory_gate(x_syok_country)
        before_read()
        state = weights_state()
        if state == "missing":
            spawn_weights()
            state = "downloading"
        return {"weights": state}

    @app.post("/swap")
    async def swap(request: Request, video: UploadFile = File(...), photo: UploadFile = File(...), consent: str = Form(""),
                   territory: str = Form(""), margin: str = Form("normal"), resolution: str = Form(h3.DEFAULT_RESOLUTION),
                   start: str = Form("0"), length: str = Form("0"), x_syok_country: str = Header(None)):
        # The licence gate comes first: nothing is read, stored or started for a refused country.
        country = territory_gate(x_syok_country)
        if not terr.territory_consent_given(territory):
            raise TerritoryRefused("tick box not ticked")
        if consent != "yes":
            raise tsvc.JobError(CONSENT_ERROR, 422)
        model = model_query(request)                                  # allow-list (400) before anything is stored
        before_read()
        if weights_state() != "ready":
            raise tsvc.JobError("One-time setup is not finished: the model files are not on your Modal account yet.", 409)
        need_model(model)
        record = terr.make_territory_record(country, territory)       # raises PermissionError only if a check above was skipped
        job = h3.new_h3_job(root, await video.read(), await photo.read(), Path(photo.filename or "").suffix, consent, probe,
                            model=model, margin=margin, resolution=resolution, start=start, length=length)
        d = tsvc.job_dir(root, job)
        meta = tsvc.read_meta(d)
        meta.update(h3_territory="yes", country=country, territory_record=record)
        tsvc.write_meta(d, meta)
        h3.start_check(root, job)
        after_write()
        try:
            spawn_check(job)
        except Exception:
            h3.fail(root, job, "check", "The mask check could not start. Delete this job and try again.")
            after_write()
            raise tsvc.JobError("The mask check could not start on your Modal account. Try again.", 500) from None
        st = h3.status(root, job)
        return {"job": job, "estimate": estimate(st["request"], st["clips"])}

    def sent(upload):
        return upload is not None and bool(upload.filename or upload.size)

    def film_error(message, status, **extra):
        return JSONResponse({"error": message, "message": message, **extra}, status_code=status)

    @app.post("/film")
    async def film(start: UploadFile = File(None), end: UploadFile = File(None), prompt: str = Form(""),
                   territory: str = Form(""), resolution: str = Form(h3.DEFAULT_RESOLUTION), length: str = Form(""),
                   seed: str = Form(""), recipe: str = Form(""), guide: UploadFile = File(None),
                   picture: list[UploadFile] = File(None), x_syok_country: str = Header(None)):
        # The licence gate comes first: nothing is read, stored or started for a refused country.
        country = territory_gate(x_syok_country)
        if not terr.territory_consent_given(territory):
            return film_error(TICK_ERROR, 400)
        # a form's untouched file box (no name, no bytes) is no file; an untouched start box is left to the start picture's own check
        guide, picture = (guide if sent(guide) else None), [p for p in picture or [] if sent(p)]
        if guide is not None or picture:
            return await film_from_guide(country, territory, start, end, guide, picture, prompt, resolution, length, seed,
                                         recipe)
        if not film_on:
            return film_error(FILM_UNAVAILABLE, 501)
        try:
            # every field is checked before anything is downloaded, stored or started
            h3.normalize_film(prompt, resolution, length, seed, recipe)
            pictures = []
            for upload, name in ((start, "start"), (end, "end")):
                data = None if upload is None else await upload.read(tsvc.MAX_PHOTO_BYTES + 1)
                if name == "end" and not data and not (upload and upload.filename):
                    data = None                                    # a form's untouched file box: no end picture
                if data is not None or name == "start":
                    _, w, h = h3.read_picture(data, name)
                    if name == "start":
                        h3.film_size(w, h, resolution or h3.DEFAULT_RESOLUTION)
                pictures.append(data)
            before_read()
            state = film_weights_state()
            if state != "ready":
                if state == "missing":
                    spawn_film_weights()
                return film_error(FILM_DOWNLOADING, 409, weights="downloading")
            job = h3.new_film_job(root, pictures[0], pictures[1], prompt, resolution, length, seed, recipe)
        except tsvc.JobError as e:
            return film_error(str(e), e.status)
        return run_film(job, country, territory)

    async def film_from_guide(country, territory, start, end, guide, pictures, prompt, resolution, length, seed, recipe):
        """POST /film with a guide clip. The caller has already passed the licence gate."""
        if not guide_on:
            return film_error(FILM_UNAVAILABLE, 501)
        try:
            # the words and the parts sent are checked before a download starts; the files themselves before anything is stored
            if sent(start) or sent(end):
                raise tsvc.JobError(GUIDE_MIXED)
            if guide is None:
                raise tsvc.JobError("Add the guide clip.")
            if length.strip():
                raise tsvc.JobError("Leave the length out: the clip is as long as the guide clip.")
            if recipe not in ("", "usual"):
                raise tsvc.JobError("The speed test films from a start picture, not from a guide clip.")
            h3.check_guide_fields(prompt, len(pictures), resolution, seed)
            before_read()
            state = guide_weights_state()
            if state != "ready":
                if state == "missing":
                    spawn_guide_weights()
                return film_error(GUIDE_DOWNLOADING, 409, weights="downloading")
            clip = await guide.read(tsvc.MAX_VIDEO_BYTES + 1)
            shots = [await p.read(tsvc.MAX_PHOTO_BYTES + 1) for p in pictures]
            job = await run_in_threadpool(h3.new_guide_job, root, clip, shots, prompt, resolution, seed)
        except tsvc.JobError as e:
            return film_error(str(e), e.status)
        return run_film(job, country, territory)

    def run_film(job, country, territory):
        """Record the licence tick, queue the stored film job and start its paid run."""
        record = terr.make_territory_record(country, territory)       # raises PermissionError only if a check above was skipped
        d = tsvc.job_dir(root, job)
        meta = tsvc.read_meta(d)
        meta.update(h3_territory="yes", country=country, territory_record=record)
        tsvc.write_meta(d, meta)
        h3.start_film(root, job)
        after_write()
        try:
            spawn_film(job)
        except Exception:
            h3.fail(root, job, "swap", "The film clip could not start: nothing was generated. Press again.")
            after_write()
            return film_error("The film clip could not start on your Modal account. Try again.", 500)
        return {"job": job, "state": "queued", "estimate": film_estimate(meta["request"])}

    @app.post("/mesh")
    async def mesh(picture: UploadFile = File(None), detail: str = Form(""), seed: str = Form("")):
        # No country header and no tick: TRELLIS.2 has no country limit. Only a mesh job can come out of this route.
        if not mesh_on:
            return film_error(MESH_UNAVAILABLE, 501)
        try:
            # every field is checked before anything is downloaded, stored or started
            h3.normalize_mesh(detail, seed)
            data = None if picture is None else await picture.read(h3.MESH_MAX_PICTURE_BYTES + 1)
            h3.read_mesh_picture(data)
            before_read()
            state = mesh_weights_state()
            if state != "ready":
                if state == "missing":
                    spawn_mesh_weights()
                return film_error(MESH_DOWNLOADING, 409, weights="downloading")
            job = h3.new_mesh_job(root, data, detail, seed)
        except tsvc.JobError as e:
            return film_error(str(e), e.status)
        h3.start_mesh(root, job)
        after_write()
        try:
            spawn_mesh(job)
        except Exception:
            h3.fail(root, job, "swap", "The 3D model could not start: nothing was generated. Press again.")
            after_write()
            return film_error("The 3D model could not start on your Modal account. Try again.", 500)
        return {"job": job, "state": "queued",
                "estimate": mesh_estimate(tsvc.read_meta(tsvc.job_dir(root, job))["request"])}

    @app.post("/motion")
    async def motion(request: Request):
        # No country header and no tick: neither model has a country limit. Only a movement job can come out of this route.
        if not motion_on:
            return film_error(MOTION_UNAVAILABLE, 501)
        raw = bytearray()
        async for chunk in request.stream():                 # never holds more than the limit, whatever the length header says
            raw += chunk
            if len(raw) > motion_core.MAX_BODY_BYTES:
                return film_error(MOTION_TOO_BIG, 413)
        try:
            body = json.loads(bytes(raw))
        except (ValueError, RecursionError):
            return film_error(MOTION_NOT_JSON, 400)
        try:
            # every field is checked before anything is downloaded, stored or started
            settings = motion_core.normalize(body)
            before_read()
            state = motion_weights_state()
            if state != "ready":
                if state == "missing":
                    spawn_motion_weights()
                return film_error(MOTION_DOWNLOADING, 409, weights="downloading")
            job = h3.new_motion_job(root, settings)
        except tsvc.JobError as e:
            return film_error(str(e), e.status)
        h3.start_motion(root, job)
        after_write()
        try:
            spawn_motion(job)
        except Exception:
            h3.fail(root, job, "swap", "The movement could not start: nothing was made. Press again.")
            after_write()
            return film_error("The movement could not start on your Modal account. Try again.", 500)
        return {"job": job, "state": "queued",
                "estimate": motion_estimate(tsvc.read_meta(tsvc.job_dir(root, job))["request"])}

    async def scan_upload(form, mode):
        """[JPEG bytes] of what was uploaded, checked. Exactly the field the mode names, exactly once."""
        name, other = ("photos", "picture") if mode == "photos" else ("picture", "photos")
        files = [v for v in form.getlist(name) if hasattr(v, "read")]
        if len(files) != 1 or len(form.getlist(name)) != 1 or form.getlist(other):
            raise tsvc.JobError("Send one zip of photos in the field photos." if mode == "photos"
                                else "Send exactly one picture in the field picture.")
        limit = scan_core.MAX_ZIP_BYTES if mode == "photos" else scan_core.MAX_FILE_BYTES
        data = await files[0].read(limit + 1)
        if mode == "photos":
            return await run_in_threadpool(scan_core.read_photo_zip, data)
        if not data:
            raise tsvc.JobError("Add the picture.")
        return [await run_in_threadpool(scan_core.read_image, data)]

    @app.post("/scan")
    async def scan(request: Request):
        # No country header and no tick: neither model has a country limit. Only a scan job can come out of this route.
        if not scan_on:
            return film_error(SCAN_UNAVAILABLE, 501)
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > scan_core.MAX_REQUEST_BYTES:     # without one, each file is still capped
            return film_error(SCAN_TOO_BIG, 413)
        try:
            form = await request.form(max_files=2, max_fields=8)
        except Exception:
            return film_error("Send the photos as a form upload.", 400)
        try:
            # every field is checked before anything is downloaded, stored or started
            settings = scan_core.normalize_settings(form.get("mode"), form.get("quality"))
            pictures = await scan_upload(form, settings["mode"])
            before_read()
            state = scan_weights_state()
            if state != "ready":
                if state == "missing":
                    spawn_scan_weights()
                return film_error(SCAN_DOWNLOADING, 409, weights="downloading")
            job = h3.new_scan_job(root, settings["mode"], settings["quality"], pictures)
        except tsvc.JobError as e:
            return film_error(str(e), e.status)
        finally:
            await form.close()
        h3.start_scan(root, job)
        after_write()
        try:
            spawn_scan(job)
        except Exception:
            h3.fail(root, job, "swap", "The 3D scan could not start: nothing was generated. Send it again.")
            after_write()
            return film_error("The 3D scan could not start on your Modal account. Try again.", 500)
        return {"job": job, "state": "queued",
                "estimate": scan_estimate(tsvc.read_meta(tsvc.job_dir(root, job))["request"])}

    @app.post("/lips")
    async def lips(request: Request):
        # No country header and no territory tick: no MiniMax H3 file is used. Only a lips job can come out of this route.
        if not lips_on:
            return film_error(LIPS_UNAVAILABLE, 501)
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > lips_core.MAX_REQUEST_BYTES:     # without one, each file is still capped
            return film_error(LIPS_TOO_BIG, 413)
        try:
            form = await request.form(max_files=2, max_fields=6)
        except Exception:
            return film_error("Send the video and the voice as a form upload.", 400)
        try:
            files = {}
            for name, limit in (("video", lips_core.MAX_VIDEO_BYTES), ("audio", lips_core.MAX_AUDIO_BYTES)):
                got = form.getlist(name)
                if len(got) != 1 or not hasattr(got[0], "read"):
                    raise tsvc.JobError("Send exactly one video and one voice.")
                files[name] = (await got[0].read(limit + 1), got[0].filename)
            before_read()
            job = await run_in_threadpool(h3.new_lips_job, root, *files["video"], *files["audio"], form.get("consent"), measure,
                                          form.get("seed"))
            state = lips_weights_state()                   # after every check: a bad upload never starts a download
            if state != "ready":
                tsvc.delete_job(root, job)
                if state == "missing":
                    spawn_lips_weights()
                return film_error(LIPS_DOWNLOADING, 409, weights="downloading")
        except tsvc.JobError as e:
            return film_error(str(e), e.status)
        finally:
            await form.close()
        h3.start_lips(root, job)
        after_write()
        try:
            spawn_lips(job)
        except Exception:
            h3.lips_no_face(root, job, "The video could not start: nothing was made. Send it again.")
            after_write()
            return film_error("The video could not start on your Modal account. Try again.", 500)
        return {"job": job, "state": "queued", "estimate": lips_estimate(tsvc.read_meta(tsvc.job_dir(root, job))["request"])}

    @app.get("/status/{job}")
    def status(job: str, x_syok_country: str = Header(None)):
        before_read()
        open_job(job, x_syok_country)
        st = h3.status(root, job)
        return {**st, "estimate": job_estimate(st)}

    @app.get("/mask/{job}")
    def mask(job: str, x_syok_country: str = Header(None)):
        before_read()
        open_job(job, x_syok_country)
        return FileResponse(h3.result_path(root, job, "check"), media_type="video/mp4", headers={"Cache-Control": "no-store"})

    @app.post("/generate/{job}")
    def generate(job: str, x_syok_country: str = Header(None)):
        territory_gate(x_syok_country)
        before_read()
        resume = h3.start_swap(root, job)          # refuses a missing/failed check, a running swap and a finished one (409)
        after_write()
        try:
            spawn_swap(job)
        except Exception:
            h3.fail(root, job, "swap", "The swap could not start. Start it again: nothing was generated.")
            after_write()
            raise tsvc.JobError("The swap could not start on your Modal account. Try again.", 500) from None
        return {"state": "queued", "resume": resume}

    @app.get("/result/{job}")
    def result(job: str, request: Request, x_syok_country: str = Header(None)):
        before_read()
        open_job(job, x_syok_country)
        if h3.is_motion_job(root, job):
            return FileResponse(h3.motion_result(root, job), media_type="application/json", filename=f"syok-motion-{job}.json")
        if h3.is_scan_job(root, job):
            wanted = request.query_params.get("format")
            if wanted not in (None, "spz", "ply"):
                raise tsvc.JobError("Format must be spz or ply.")
            path, fmt = h3.scan_result(root, job, wanted)
            return FileResponse(path, media_type="application/octet-stream", filename=f"syok-scan-{job}.{fmt}",
                                headers={SCAN_FORMAT_HEADER: fmt})
        path = h3.result_path(root, job, "swap")
        kind = h3.status(root, job)["kind"]
        if kind == "mesh":
            return FileResponse(path, media_type="model/gltf-binary", filename=f"syok-mesh-{job}.glb")
        if kind == "lips":
            return FileResponse(path, media_type="video/mp4", filename=f"syok-avatar-{job}.mp4", headers={KIND_HEADER: "lips"})
        if kind == "film":         # no model header: the router names files after swap models only
            return FileResponse(path, media_type="video/mp4", filename=f"syok-h3-film-{job}.mp4")
        return FileResponse(path, media_type="video/mp4", filename=f"syok-h3-{job}.mp4",
                            headers={MODEL_HEADER: h3.stage_model(root, job, "swap")})

    @app.post("/fixfaces/{job}")
    async def fixfaces(job: str, request: Request, x_syok_country: str = Header(None)):
        # Licence gate first: the body is not even read for a refused country.
        territory_gate(x_syok_country)
        if spawn_faces is None or faces_weights_state is None:
            raise tsvc.JobError(FACES_UNAVAILABLE, 501)
        raw = await request.body()
        try:
            body = json.loads(raw) if raw.strip() else {}
        except ValueError:
            raise tsvc.JobError("Send JSON like {\"mode\": \"photo\"}.") from None
        if not isinstance(body, dict):
            raise tsvc.JobError("Send JSON like {\"mode\": \"photo\"}.")
        before_read()
        _, mode, _ = h3.check_faces_start(root, job, body.get("mode"))     # 404 / 409 / 400, nothing written yet
        model = h3.faces_model(root, job, body.get("model"))                # no model = the swap's; junk = 400
        state = faces_weights_state()
        if state != "ready":
            if state == "missing":
                spawn_weights()
            raise tsvc.JobError(FACES_DOWNLOADING, 409)
        need_model(model)
        h3.start_faces(root, job, mode, model)
        after_write()
        try:
            spawn_faces(job)
        except Exception:
            h3.fail(root, job, "faces", "Fix faces could not start. Try again: nothing was generated.")
            after_write()
            raise tsvc.JobError("Fix faces could not start on your Modal account. Try again.", 500) from None
        return {"state": "queued"}

    @app.get("/faces/{job}")
    def faces(job: str, x_syok_country: str = Header(None)):
        before_read()
        open_job(job, x_syok_country)
        path = h3.result_path(root, job, "faces")
        return FileResponse(path, media_type="video/mp4", filename=f"syok-h3-faces-{job}.mp4",
                            headers={MODEL_HEADER: h3.stage_model(root, job, "faces")})

    @app.delete("/job/{job}")
    def delete(job: str, x_syok_country: str = Header(None)):
        before_read()
        open_job(job, x_syok_country)
        tsvc.delete_job(root, job)
        after_write()
        return {"deleted": True}

    return app
