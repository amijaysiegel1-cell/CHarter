"""Export a song for Chorus Encore, the chart site that Bridge (and the in-game song downloaders) search.

Chorus Encore has no upload API. Charters put their charts (.sng files, folders or archives) in a public
Google Drive folder and apply in the Chorus Encore Discord with /apply; reviewers check the metadata and each
instrument's chart, and approved charts show up in Bridge. This module writes the .sng (song.ini fields as its
metadata, plus the chart, audio and art) and gathers what the Studio's publish checklist needs.
"""

import os
import re
import struct
import time

from qc import VERSION, chartfile, is_auto, sng

AUDIO_EXTS = (".ogg", ".opus", ".mp3", ".wav", ".flac")
IMAGES = ("album.png", "album.jpg", "album.jpeg")
SKIP_INI = {"song_length_ms"}


def read_ini(folder):
    out = {}
    p = os.path.join(folder, "song.ini")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="replace"):
            if "=" in line and not line.strip().startswith("["):
                k, v = line.split("=", 1)
                out[k.strip().lower()] = v.strip()
    return out


def image_size(path):
    """(width, height) of a PNG or JPEG, read from its header; None if unknown."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(32)
            if head[:8] == b"\x89PNG\r\n\x1a\n":
                return struct.unpack(">II", head[16:24])
            if head[:2] != b"\xff\xd8":
                return None
            fh.seek(2)
            while True:
                b = fh.read(1)
                while b and b != b"\xff":
                    b = fh.read(1)
                while b == b"\xff":
                    b = fh.read(1)
                if not b:
                    return None
                marker = b[0]
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                    continue
                seg = struct.unpack(">H", fh.read(2))[0]
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    h, w = struct.unpack(">xHH", fh.read(5))
                    return w, h
                fh.seek(seg - 2, 1)
    except (OSError, struct.error):
        return None


def song_files(folder, video=False):
    """The files that go in the package, in a fixed order: chart, audio, art, background, video."""
    names = sorted(os.listdir(folder))
    out = []
    for n in names:
        low = n.lower()
        if low in ("notes.chart", "notes.mid"):
            out.append(n)
    out += [n for n in names if os.path.splitext(n)[1].lower() in AUDIO_EXTS]
    out += [n for n in names if n.lower() in IMAGES][:1]
    out += [n for n in names if n.lower() in ("background.jpg", "background.png")][:1]
    if video:
        out += [n for n in names if n.lower() == "video.webm"]
    return out


def safe_name(s):
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", s).strip().rstrip(".")
    return re.sub(r"\s+", " ", s)[:120] or "song"


def package_name(ini):
    charter = re.sub(r"<[^>]*>|[()]", "", ini.get("charter", "")).strip()   # no tags, no nested brackets
    base = "%s - %s" % (ini.get("artist", "Unknown Artist"), ini.get("name", "Unknown Song"))
    return safe_name(base + (" (%s)" % charter if charter else "")) + ".sng"


def info(folder, dest):
    ini = read_ini(folder)
    art = next((n for n in os.listdir(folder) if n.lower() in IMAGES), None)
    files = []
    for n in song_files(folder, video=True):
        files.append({"name": n, "size": os.path.getsize(os.path.join(folder, n))})
    return {"ini": ini, "files": files, "dest": dest, "package": package_name(ini),
            "art": {"name": art, "size": image_size(os.path.join(folder, art))} if art else None,
            "has_video": any(f["name"].lower() == "video.webm" for f in files)}


def export(folder, dest, ini_over, video=False, chart=None):
    ini = read_ini(folder)
    for k, v in (ini_over or {}).items():
        v = str(v).replace("\n", " ").strip()
        if v:
            ini[k.lower()] = v
    if is_auto(ini.get("charter", "")) and "auto_chart" not in ini:   # label auto charts, as OCTAVE/STRUM do
        ini["auto_chart"] = "True"
        ini.setdefault("auto_chart_tool", "CHarter %s" % VERSION)
    meta = {k: v for k, v in ini.items() if k not in SKIP_INI}
    files = []
    for n in song_files(folder, video=video):
        if n.lower() == "notes.chart" and chart is not None:
            text = chartfile.dump(chart)            # the chart as it is in the editor, saved or not
            chartfile.parse(text)
            files.append((n, text.encode("utf-8")))
        else:
            with open(os.path.join(folder, n), "rb") as fh:
                files.append((n, fh.read()))
    if not any(n.lower() in ("notes.chart", "notes.mid") for n, _ in files):
        raise ValueError("this song has no chart file")
    if not any(os.path.splitext(n)[1].lower() in AUDIO_EXTS for n, _ in files):
        raise ValueError("this song has no audio file")
    os.makedirs(dest, exist_ok=True)
    path = os.path.join(dest, package_name(ini))
    sng.write(path, meta, files)
    # read it back: every file must come out exactly as it went in
    pkg = sng.Sng(path)
    for n, data in files:
        if pkg.read(n) != data:
            raise ValueError("the package did not read back correctly: " + n)
    return {"path": path, "name": os.path.basename(path), "size": os.path.getsize(path),
            "files": [{"name": n, "size": len(d)} for n, d in files], "meta": meta,
            "made": time.strftime("%H:%M:%S")}
