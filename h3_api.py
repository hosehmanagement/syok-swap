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
    /fixfaces/{job} (the optional paid H3 face run) and POST /setup (downloads the H3 model files). Not checked on /health,
    /status, /mask, /result, /faces and DELETE /job, so a user can always read and delete their own job (the router checks
    the country on every route anyway).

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
                            resolution (a preset, default 480p), length (2.5 to 15 s, default 5), seed (optional)
                            -> {"job", "state": "queued", "estimate"}; the PAID run starts at once. Territory header as on
                            /swap (451). No tick, or a bad field: 400 {"error", "message"}. Model files not there yet:
                            409 {"weights": "downloading", ...} and their download (CPU only) starts once. No consent box.
    The job is read with GET /status (the same shape, "kind": "film"; the paid run is the "swap" stage), GET /result and
    DELETE /job. /generate and /fixfaces refuse it (409). /health gains "film".

Fix faces licence note (shown to the user by the web card too): it uses the InsightFace buffalo_l face model, licensed for
non-commercial research only, and Ultralytics YOLO weights (AGPL-3.0). That is why it is opt-in and never automatic.
"""
import json
from pathlib import Path

import h3_engine as h3
import h3_territory as terr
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
FILM_ESTIMATE_BASIS = ("Not measured yet: no film clip run has been timed, so there is no time or cost figure. Modal bills "
                       "the exact amount to your own account.")


def film_estimate(request):
    """The swap estimate's shape, with no number that was not measured."""
    return {"approx": True, "clips": 1, "seconds": float(request["length"]), "resolution": request["resolution"],
            "width": request["width"], "height": request["height"], "frames": request["frames"],
            "clip_seconds": round(request["frames"] / h3.FPS, 2), "steps": h3.FILM_STEPS, "check_minutes": None,
            "swap_minutes": None, "basis": FILM_ESTIMATE_BASIS}


def job_estimate(st):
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
                 spawn_film_weights=None):
    """`spawn_check(job)` / `spawn_swap(job)` / `spawn_faces(job)` start the GPU steps, `spawn_weights()` starts the model
    download (it fetches every missing file, the Fix faces ones included, never the hybrids), `weights_state()` and
    `faces_weights_state()` -> "ready" | "downloading" | "missing" (swap + check files / Fix faces files).
    `model_weights_state(model)` / `spawn_model_weights(model)`: the same for one hybrid H3 model file; without them only
    the original model (ref2va) is offered. `probe(path)` reads the video (swapkit.probe by default). Without `spawn_faces`
    the Fix faces routes answer 501. `spawn_film(job)`, `film_weights_state()` and `spawn_film_weights()` do the same for
    film clips; without them POST /film answers 501 and /health has no "film"."""
    from fastapi import FastAPI, File, Form, Header, Request, UploadFile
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
        return {**film, "ok": True, "app": APP_NAME, "version": VERSION, "engine": "minimax-h3", "weights": weights_state(),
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

    def film_error(message, status, **extra):
        return JSONResponse({"error": message, "message": message, **extra}, status_code=status)

    @app.post("/film")
    async def film(start: UploadFile = File(None), end: UploadFile = File(None), prompt: str = Form(""),
                   territory: str = Form(""), resolution: str = Form(h3.DEFAULT_RESOLUTION), length: str = Form(""),
                   seed: str = Form(""), x_syok_country: str = Header(None)):
        # The licence gate comes first: nothing is read, stored or started for a refused country.
        country = territory_gate(x_syok_country)
        if not terr.territory_consent_given(territory):
            return film_error(TICK_ERROR, 400)
        if not film_on:
            return film_error(FILM_UNAVAILABLE, 501)
        try:
            # every field is checked before anything is downloaded, stored or started
            h3.normalize_film(prompt, resolution, length, seed)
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
            record = terr.make_territory_record(country, territory)
            job = h3.new_film_job(root, pictures[0], pictures[1], prompt, resolution, length, seed)
        except tsvc.JobError as e:
            return film_error(str(e), e.status)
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

    @app.get("/status/{job}")
    def status(job: str):
        before_read()
        st = h3.status(root, job)
        return {**st, "estimate": job_estimate(st)}

    @app.get("/mask/{job}")
    def mask(job: str):
        before_read()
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
    def result(job: str):
        before_read()
        path = h3.result_path(root, job, "swap")
        if h3.status(root, job)["kind"] == "film":         # no model header: the router names files after swap models only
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
    def faces(job: str):
        before_read()
        path = h3.result_path(root, job, "faces")
        return FileResponse(path, media_type="video/mp4", filename=f"syok-h3-faces-{job}.mp4",
                            headers={MODEL_HEADER: h3.stage_model(root, job, "faces")})

    @app.delete("/job/{job}")
    def delete(job: str):
        before_read()
        tsvc.delete_job(root, job)
        after_write()
        return {"deleted": True}

    return app
