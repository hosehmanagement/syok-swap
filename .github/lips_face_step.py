"""Runs what h3_app.lips_check runs, with the real programs, inside the lips image: ffmpeg, TBDub's face step, our verdict, and the
"AI" mark on what comes out. The paid step is not run (no graphics card here)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import lips_core as lc

FACE_MODEL, FONT = "/opt/face/face_landmarker.task", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MAN = "/app/fixtures/h3/fictional_man.jpg"


def ff(*a):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, a)], check=True)


def run(name, picture_filter):
    d = Path(tempfile.mkdtemp())
    ff("-loop", "1", "-i", MAN, "-t", "3", "-vf", picture_filter + ",format=yuv420p", "-r", "30", d / "in_video.mp4")
    ff("-f", "lavfi", "-i", "sine=f=220:d=2.4", d / "in_voice.wav")
    length = lc.check_media(lc.measure(d / "in_video.mp4"), lc.measure(d / "in_voice.wav"))
    subprocess.run(lc.video_command(d / "in_video.mp4", d / lc.SOURCE, length), check=True)
    subprocess.run(lc.voice_command(d / "in_voice.wav", d / lc.VOICE), check=True)
    cmd = lc.program(d, d / "no-weights", FACE_MODEL, 1, face_only=True)
    code = subprocess.run(cmd, cwd="/opt/tbdub").returncode
    try:
        said = lc.face_verdict(lc.read_report(d / lc.REPORT))
    except lc.JobError as e:
        said = str(e)
    print(name, "| exit", code, "|", said, "| cache", (d / lc.CACHE).is_file(), flush=True)
    return d, code, said


move = "scale=900:-2,crop=720:900:'(iw-720)/2+20*sin(t*2)':0"
d, code, said = run("one face", move)
assert code == 0 and isinstance(said, dict) and said["frames"] == 60 and (d / lc.CACHE).is_file(), said
crop = d / lc.RAW_DIR / "lips_crop.mp4"
assert lc.measure(crop)["width"] == 512
ff("-i", d / lc.SOURCE, "-i", d / lc.VOICE, "-c:v", "copy", "-c:a", "aac", "-shortest", d / "made.mp4")
subprocess.run(lc.mark_command(d / "made.mp4", d / "marked.mp4", FONT, lc.measure(d / "made.mp4")["height"]), check=True)
assert abs(lc.measure(d / "marked.mp4")["duration"] - 2.4) < 0.15
assert run("two faces", "scale=640:-2,crop=640:640:0:0,split[a][b];[a][b]hstack")[2] == lc.TWO_FACES
assert run("no face", "scale=640:640,drawbox=t=fill:c=gray")[2] == lc.NO_FACE
assert run("a small face", "scale=150:-2,pad=1280:720:560:200:gray")[2] in (lc.SMALL_FACE, lc.NO_FACE)
print("ok")
