"""New words on a video of one person: the parts that need no graphics card and no Modal (all unit-tested).

The model is TBDub (Taobao and Tmall Group, Alibaba; code and weights Apache-2.0), run as its own program at a pinned commit.
Here: what may be uploaded, how the video and voice are made ready, whether the face is good enough to spend money on, the
exact command, and the "AI" mark that every result carries. The mark is made here, in the engine, so no page can leave it out.
"""
import json
import statistics
import subprocess
from pathlib import Path

from texture_service import JobError

MAX_SECONDS = 15.0                  # the longest run TBDub's authors measured (376 frames); longer needs more graphics memory
MIN_SECONDS = 1.0
MAX_VIDEO_BYTES = 60 * 1024 * 1024
MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_REQUEST_BYTES = 84 * 1024 * 1024
FPS = 25                            # TBDub's own frame rate
LONG_EDGE = 1280                    # a larger video is made smaller first
MIN_EDGE = 240
MIN_FACE_PIXELS = 100               # face width after that; smaller faces have too few mouth pixels to redraw well
MAX_OTHER_FACE_SHARE = 0.10         # TBDub follows ONE face; a second one on more frames than this could swap places with it
VIDEO_EXTS = (".mp4", ".mov", ".webm", ".m4v")
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".webm", ".mp4", ".flac")
SOURCE, VOICE, CACHE, REPORT, RAW_DIR, RESULT = "lips_source.mp4", "lips_voice.wav", "lips_face.pkl", "lips_face.json", "lips_out", "h3.mp4"
AI_COMMENT = "AI-generated video: the words and the mouth were changed (Syok Remake, TBDub)"
CONSENT_ERROR = "Only use a video of yourself, or of a made-up person. Tick the box that says so (consent=yes)."

NO_FACE = "No face could be followed through the whole video. Record again facing the camera, with nothing in front of your face."
TWO_FACES = "More than one face is in the video. Record again with only you in the picture."
SMALL_FACE = "Your face is too small in the video. Come closer to the camera and record again."


def extension(name, allowed, what):
    ext = Path(str(name or "")).suffix.lower()
    if ext not in allowed:
        raise JobError(f"That {what} is not a kind this can read. Use one of: " + ", ".join(x[1:] for x in allowed) + ".")
    return ext


def _ffprobe(path, *args):
    r = subprocess.run(["ffprobe", "-v", "error", *args, "-of", "json", str(path)], capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise ValueError("ffprobe could not read the file")
    return json.loads(r.stdout)


def measure(path):
    """{duration, width, height, has_video, has_audio}. A browser's own recording (.webm) says no length in its header, so
    the length is then the time of its last packet."""
    j = _ffprobe(path, "-show_streams", "-show_format")
    video = next((s for s in j["streams"] if s["codec_type"] == "video"), None)
    audio = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    try:
        duration = float(j["format"]["duration"])
    except (KeyError, ValueError):
        times = [float(p["pts_time"]) for p in _ffprobe(path, "-show_entries", "packet=pts_time").get("packets", []) if "pts_time" in p]
        duration = max(times) if times else 0.0
    return {"duration": duration, "width": int(video["width"]) if video else 0, "height": int(video["height"]) if video else 0,
            "has_video": bool(video), "has_audio": bool(audio)}


def check_media(video, voice):
    """Both as `measure` gives them. Returns the length of the result: the voice's."""
    if not video["has_video"]:
        raise JobError("There is no picture in that video. Record it again.")
    if not voice["has_audio"]:
        raise JobError("There is no sound in that voice recording. Record it again.")
    audio = voice["duration"]
    if video["duration"] < MIN_SECONDS:
        raise JobError("The video is too short. Record at least one second.")
    if min(video["width"], video["height"]) < MIN_EDGE:
        raise JobError("The video is too small. Record it in at least 240 lines.")
    if audio < MIN_SECONDS:
        raise JobError("The voice is too short. It must be at least one second long.")
    if audio > MAX_SECONDS + 0.05:
        raise JobError(f"The new words take {audio:.0f} seconds. The most for one video is {MAX_SECONDS:.0f} seconds.")
    return round(float(audio), 2)


def video_command(src, out, seconds):
    """25 frames a second, at most 1280 on the long side, even sizes, upright, no more of it than the words need."""
    scale = (f"scale='if(gte(iw,ih),min({LONG_EDGE},iw),-2)':'if(gte(iw,ih),-2,min({LONG_EDGE},ih))',"
             "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1")
    return ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-t", f"{seconds:.2f}", "-an", "-vf", f"fps={FPS},{scale}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p", str(out)]


def voice_command(src, out):
    return ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "48000", "-t", f"{MAX_SECONDS:.2f}",
            "-c:a", "pcm_s16le", str(out)]


def face_verdict(report):
    """Read TBDub's own face report (its MediaPipe step, on the CPU) and say no BEFORE any graphics card is paid for."""
    if not report.get("success"):
        raise JobError(NO_FACE)
    rows = report.get("frame_diagnostics") or []
    widths = [r["detection_box"][2] for r in rows if r.get("detection_box")]
    if not rows or not widths:
        raise JobError(NO_FACE)
    several = sum(1 for r in rows if r.get("detected_faces", 0) > 1) / len(rows)
    if several > MAX_OTHER_FACE_SHARE:
        raise JobError(TWO_FACES)
    width = statistics.median(widths)
    if width < MIN_FACE_PIXELS:
        raise JobError(SMALL_FACE)
    return {"frames": len(rows), "face_pixels": int(width), "filled_frames": len(report.get("interpolated_frames") or [])}


def read_report(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {"success": False}


def program(job_dir, checkpoints, face_model, seed, face_only):
    """The exact TBDub command. The face step and the paid step share one cache file, so the face is worked out once."""
    d = Path(job_dir)
    cmd = ["python", "inference.py", "--video", str(d / SOURCE), "--output-dir", str(d / RAW_DIR), "--sample-name", "lips",
           "--checkpoint-dir", str(checkpoints), "--mediapipe-model", str(face_model), "--inference-mode", "student",
           "--preprocess-cache", str(d / CACHE)]
    if face_only:
        return cmd + ["--preprocess-report", str(d / REPORT), "--preprocess-only"]
    return cmd + ["--audio", str(d / VOICE), "--num-student-steps", "2", "--sigma-shift", "1.0", "--motion-from-latents",
                  "--seed", str(int(seed))]


def raw_result(job_dir):
    return Path(job_dir) / RAW_DIR / "lips_tbdub.mp4"


def mark_command(src, out, font, height):
    """The small "AI" mark in the corner of every frame, and the same said in the file's own notes. Plain numbers only: the
    ffmpeg in the image (Debian 12) does not take a sum for the box's border."""
    size, border, away = max(16, height // 26), max(5, height // 110), max(12, height // 32)
    text = (f"drawtext=fontfile={font}:text='AI':fontcolor=white@0.92:fontsize={size}:box=1:boxcolor=black@0.45:"
            f"boxborderw={border}:x=w-tw-{away}:y=h-th-{away}")
    return ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", text, "-map", "0:v:0", "-map", "0:a:0", "-c:v", "libx264",
            "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart",
            "-metadata", f"comment={AI_COMMENT}", str(out)]
