"""CHarter Studio: a local app for charting songs and editing charts.

Runs a small web server on this computer only (127.0.0.1) and opens it in an app window.
"""

import base64
import json
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(HERE)
sys.path.insert(0, APP_DIR)
if sys.stdout is None or sys.stderr is None:   # started with pythonw (no console): keep a log instead
    _log = open(os.path.join(APP_DIR, "studio.log"), "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = _log
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from qc import chartfile, is_auto, paths  # noqa: E402
from studio import upkeep  # noqa: E402

WEB = os.path.join(HERE, "web")
SONGS_DIR = paths.songs_dir()                  # Clone Hero's songs folder (tests: CHARTER_SONGS_DIR)
AUTO_DIR = os.path.join(SONGS_DIR, "Auto Charts")
CACHE_DIR = os.path.join(APP_DIR, "cache")
IMPORT_DIR = os.path.join(APP_DIR, "imports")
SETTINGS_PATH = os.path.join(APP_DIR, "settings.json")
AUDIO_EXTS = (".ogg", ".opus", ".mp3", ".wav", ".flac", ".m4a")
IMAGE_NAMES = ("album.png", "album.jpg", "album.jpeg")
PUBLISH_DIR = os.path.join(paths.ch_dir(), "Publish")
# song.ini fields the Studio's Song panel may change
INI_FIELDS = ("name", "artist", "album", "genre", "year", "charter", "delay", "preview_start_time", "loading_phrase",
              "diff_guitar", "icon", "playlist_track", "album_track")
DEFAULT_AI_MODEL = "claude-opus-5-5"

_last_ping = time.time()


# ---------------------------------------------------------------- helpers

def song_id(folder):
    rel = os.path.relpath(folder, SONGS_DIR)
    return base64.urlsafe_b64encode(rel.encode("utf-8")).decode("ascii").rstrip("=")


def inside(path, root):
    """True when path is root itself or somewhere below it."""
    path, root = os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(root))
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:                          # different drives
        return False


def song_folder(sid):
    try:
        rel = base64.urlsafe_b64decode(sid + "=" * (-len(sid) % 4)).decode("utf-8")
    except ValueError:                          # not an id this server made (bad base64 or not UTF-8)
        raise FileNotFoundError(sid) from None
    folder = os.path.normpath(os.path.join(SONGS_DIR, rel))
    if not inside(folder, SONGS_DIR) or not os.path.isdir(folder):
        raise FileNotFoundError(sid)
    return folder


def read_ini(folder):
    out = {}
    p = os.path.join(folder, "song.ini")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="replace"):
            if "=" in line and not line.strip().startswith("["):
                k, v = line.split("=", 1)
                out[k.strip().lower()] = v.strip()
    return out


def write_ini_fields(folder, fields):
    p = os.path.join(folder, "song.ini")
    lines = open(p, encoding="utf-8", errors="replace").read().splitlines() if os.path.exists(p) else ["[song]"]
    done = set()
    for i, line in enumerate(lines):
        if "=" in line:
            k = line.split("=", 1)[0].strip().lower()
            if k in fields:
                lines[i] = "%s = %s" % (k, fields[k])
                done.add(k)
    lines += ["%s = %s" % (k, v) for k, v in fields.items() if k not in done]
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def audio_files(folder):
    names = [n for n in os.listdir(folder) if os.path.splitext(n)[1].lower() in AUDIO_EXTS
             and os.path.splitext(n)[0].lower() not in ("preview", "crowd")]
    song = [n for n in names if os.path.splitext(n)[0].lower() == "song"]
    return song if song and len(names) == 1 else (song + [n for n in names if n not in song])


def list_songs(scope):
    roots = [AUTO_DIR] if scope == "auto" else [SONGS_DIR]
    out = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if "notes.chart" in filenames:
                ini = read_ini(dirpath)
                art = next((n for n in IMAGE_NAMES if n in filenames), None)
                try:
                    length = int(float(ini.get("song_length", 0) or 0)) // 1000
                except ValueError:
                    length = 0
                chart_path = os.path.join(dirpath, "notes.chart")
                out.append({"id": song_id(dirpath), "title": ini.get("name") or os.path.basename(dirpath),
                            "artist": ini.get("artist", ""), "charter": ini.get("charter", ""),
                            "album": ini.get("album", ""), "genre": ini.get("genre", ""), "year": ini.get("year", ""),
                            "auto": is_auto(ini.get("charter", "")), "art": art, "length": length,
                            "video": "video.webm" in filenames,
                            "modified": os.path.getmtime(chart_path),
                            # when the song arrived: the folder's creation time (Windows), else the chart's
                            "added": min(os.stat(dirpath).st_ctime, os.path.getmtime(chart_path)),
                            "folder": os.path.relpath(dirpath, SONGS_DIR)})
                dirnames[:] = []
    out.sort(key=lambda s: -s["modified"])
    return out


def auto_folders():
    """Every Auto Chart's folder."""
    if not os.path.isdir(AUTO_DIR):
        return []
    return [os.path.join(AUTO_DIR, n) for n in sorted(os.listdir(AUTO_DIR))
            if os.path.exists(os.path.join(AUTO_DIR, n, "notes.chart"))]


def songs_with_covers():
    """Auto Charts that have an album cover (for song highways and album-art designs)."""
    out = []
    for s in list_songs("auto"):
        if s.get("art"):
            folder = song_folder(s["id"])
            out.append({"id": s["id"], "title": s["title"], "artist": s["artist"], "art": s["art"],
                        "art_path": os.path.join(folder, s["art"]),
                        "has_highway": os.path.exists(os.path.join(folder, "highway.png"))})
    return out


def load_settings():
    if os.path.exists(SETTINGS_PATH):
        try:
            return json.load(open(SETTINGS_PATH, encoding="utf-8"))
        except ValueError:
            pass
    return {}


# Charting options (Settings): key -> (default, allowed values, or None for on/off)
CHART_OPTIONS = {"make_videos": (True, None), "make_highways": (True, None), "online_lookup": (True, None),
                 "density": ("normal", ("lighter", "normal", "busier")), "device": ("auto", ("auto", "cpu")),
                 "cache_gb": (5, (0, 2, 5, 10, 20))}
DENSITY = {"lighter": 0.60, "normal": None, "busier": 0.30}      # how sure the network must be of a note


def chart_options():
    s = load_settings()
    out = {}
    for k, (default, allowed) in CHART_OPTIONS.items():
        v = s.get(k, default)
        out[k] = bool(v) if allowed is None else (v if v in allowed else default)
    return out


def save_settings(s):
    with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
        json.dump(s, fh, indent=2)


# ---------------------------------------------------------------- charting jobs

class Cancelled(Exception):
    """The person cancelled this song."""


class Jobs:
    def __init__(self):
        self.jobs, self.q, self.lock = [], queue.Queue(), threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, paths, follow="auto", band=False):
        with self.lock:
            for p in paths:
                job = {"id": len(self.jobs) + 1, "file": os.path.basename(p), "path": p, "follow": follow, "band": bool(band),
                       "status": "waiting", "log": [], "song": None, "error": None, "started": None,
                       "live": {"rev": 0, "steps": [], "data": {}}}
                self.jobs.append(job)
                self.q.put(job)
        return [j["id"] for j in self.jobs[-len(paths):]]

    def add_band(self, song, folder):
        """Add drums, bass and keys (STRUM) to a chart that's already made."""
        ini = read_ini(folder)
        name = " - ".join(x for x in (ini.get("artist"), ini.get("name")) if x) or os.path.basename(folder)
        with self.lock:
            job = {"id": len(self.jobs) + 1, "kind": "band", "file": "Drums, bass & keys: " + name, "path": folder,
                   "song_id": song, "follow": None, "band": True, "status": "waiting", "log": [], "song": None,
                   "error": None, "started": None, "live": {"rev": 0, "steps": [], "data": {}}}
            self.jobs.append(job)
            self.q.put(job)
        return job["id"]

    def add_update(self, song, folder, mode, follow):
        """Bring a chart up to the newest models: re-chart its guitar part ("rechart") or only remake
        Hard, Medium and Easy from its Expert ("lower"). The old chart is kept in .qc_backups."""
        ini = read_ini(folder)
        name = " - ".join(x for x in (ini.get("artist"), ini.get("name")) if x) or os.path.basename(folder)
        with self.lock:
            job = {"id": len(self.jobs) + 1, "kind": "update", "mode": mode, "file": "Update: " + name, "path": folder,
                   "song_id": song, "follow": follow, "band": False, "status": "waiting", "log": [], "song": None,
                   "error": None, "started": None, "live": {"rev": 0, "steps": [], "data": {}}}
            self.jobs.append(job)
            self.q.put(job)
        return job["id"]

    def _update(self, job):
        from studio import prompt
        folder = job["path"]
        with open(os.path.join(folder, "notes.chart"), encoding="utf-8-sig") as fh:
            c = chartfile.parse(fh.read())
        whole = {"sections": [], "start_seconds": None, "end_seconds": None, "use_selection": False}
        if job["mode"] == "lower":
            op = dict(whole, action="rebuild_difficulties", difficulty="all")
        else:
            follow = job["follow"] or read_ini(folder).get("charter_follow") or "auto"
            op = dict(whole, action="rechart", difficulty="all", follow=follow)
        r = prompt.run_ops([op], c, folder, difficulty="Expert", cache_dir=CACHE_DIR,
                           log=lambda m: job["log"].append(str(m).strip()))
        if not r.get("changed"):
            raise RuntimeError(r.get("message") or "nothing changed")
        save_chart(folder, r["chart"])
        return r["message"]

    def public(self):
        with self.lock:
            return [{k: v for k, v in j.items() if k not in ("path", "live", "saving")} |
                    {"log": j["log"][-6:], "live_rev": j["live"]["rev"]} for j in self.jobs[-40:] if not j.get("hidden")]

    def live(self, job_id, since=-1):
        """What a job's charting has found so far, for the live view. Only the stages newer than since."""
        with self.lock:
            j = next((j for j in self.jobs if j["id"] == job_id), None)
            if j is None:
                return None
            L = j["live"]
            data = {k: v for k, v in L["data"].items() if v["rev"] > since}
            return {"id": j["id"], "file": j["file"], "status": j["status"], "error": j["error"], "song": j["song"],
                    "elapsed": round(time.time() - j["started"], 1) if j["started"] else 0, "rev": L["rev"],
                    "steps": L["steps"], "data": data}

    def cancel(self, job_id):
        """Take a waiting song out of the queue, or stop the one being charted at its next step (never while
        its files are being written)."""
        with self.lock:
            j = next((j for j in self.jobs if j["id"] == job_id), None)
            if j is None or j["status"] not in ("waiting", "working") or (j.get("kind") and j["status"] == "working"):
                return False
            j["cancel"] = True
            if j["status"] == "waiting":
                j["status"], j["finished"] = "cancelled", time.time()
        return True

    def retry(self, job_id):
        """Queue a failed song again, as a new job."""
        with self.lock:
            j = next((j for j in self.jobs if j["id"] == job_id), None)
            if j is None or j["status"] != "failed":
                return False
            j["hidden"] = True
            keep = {k: j[k] for k in ("kind", "mode", "file", "path", "song_id", "follow", "band") if k in j}
            job = dict(keep, id=len(self.jobs) + 1, status="waiting", log=[], song=None, error=None, started=None,
                       live={"rev": 0, "steps": [], "data": {}})
            self.jobs.append(job)
            self.q.put(job)
        return True

    def dismiss(self, job_id):
        with self.lock:
            j = next((j for j in self.jobs if j["id"] == job_id), None)
            if j is None or j["status"] in ("waiting", "working"):
                return False
            j["hidden"] = True
        return True

    def busy(self):
        with self.lock:
            return any(j["status"] in ("waiting", "working") for j in self.jobs)

    def _live_fn(self, job):
        def live(stage, **data):
            if job.get("cancel") and not job.get("saving"):
                raise Cancelled()
            if stage == "step" and data.get("key") == "save":
                job["saving"] = True
            with self.lock:
                L = job["live"]
                L["rev"] += 1
                data["rev"], data["t"] = L["rev"], round(time.time() - job["started"], 1)
                if stage == "step":
                    L["steps"].append(data)
                else:
                    L["data"][stage] = data
        return live

    def _run(self):
        while True:
            job = self.q.get()
            with self.lock:
                if job.get("cancel"):                # cancelled while it waited
                    continue
                job["status"], job["started"] = "working", time.time()
            try:
                import quick_charter
                if job.get("kind") == "update":
                    summary = self._update(job)
                    job["log"].append(summary)
                    job["summary"], job["song"], job["status"] = summary, job["song_id"], "done"
                    job["finished"] = time.time()
                    continue
                if job.get("kind") == "band":
                    c, extra, summary = quick_charter.add_band(job["path"], cache=CACHE_DIR,
                                                               log=lambda m: job["log"].append(m.strip()),
                                                               live=self._live_fn(job))
                    save_chart(job["path"], c)
                    if extra:
                        write_ini_fields(job["path"], extra)
                    job["log"].append(summary)
                    job["summary"], job["song"], job["status"] = summary, job["song_id"], "done"
                    job["finished"] = time.time()
                    self._live_fn(job)("step", key="done", name="Done")
                    continue
                from qc import doctor
                opts = chart_options()
                device = "cpu" if opts["device"] == "cpu" else doctor.pick_device()
                quick_charter.ONLINE_COVERS = opts["online_lookup"]
                quick_charter.MAKE_VIDEOS, quick_charter.MAKE_HIGHWAYS = opts["make_videos"], opts["make_highways"]
                thr = DENSITY[opts["density"]]
                folder, _ = quick_charter.chart_song(job["path"], AUTO_DIR, cache=CACHE_DIR, device=device,
                                                     follow=job["follow"], band=job.get("band", False),
                                                     cfg={"net_pick_thr": thr} if thr else None,
                                                     log=lambda m: job["log"].append(m.strip()),
                                                     live=self._live_fn(job))
                job["song"], job["status"], job["finished"] = song_id(folder), "done", time.time()
                self._live_fn(job)("step", key="done", name="Done")
                upkeep.trim_cache(CACHE_DIR, opts["cache_gb"] * 1e9)
            except Cancelled:
                job["status"], job["finished"] = "cancelled", time.time()
            except Exception as e:              # noqa: BLE001
                job["status"], job["error"], job["finished"] = "failed", str(e), time.time()
                job["log"].append(traceback.format_exc().splitlines()[-1])


JOBS = None


def pick_files_dialog():
    """Native Windows file picker, run in its own process so it can't freeze the server."""
    code = r'''
import json, os, tkinter as tk
from tkinter import filedialog
root = tk.Tk(); root.title("CHarter Studio - pick songs"); root.attributes("-alpha", 0.0); root.attributes("-topmost", True)
sw, sh = root.winfo_screenwidth(), root.winfo_screenheight(); root.geometry("1x1+%d+%d" % ((sw - 960) // 2, (sh - 540) // 2))
root.update(); root.lift(); root.focus_force()
music = os.path.join(os.path.expanduser("~"), "Music"); dl = os.path.join(os.path.expanduser("~"), "Downloads")
files = filedialog.askopenfilenames(parent=root, title="Pick songs to chart", initialdir=dl if os.path.isdir(dl) else music,
    filetypes=[("Audio files", "*.mp3 *.ogg *.opus *.flac *.wav *.m4a *.aac *.wma *.aiff"), ("All files", "*.*")])
print(json.dumps(list(files)))
'''
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=3600)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return []


# ---------------------------------------------------------------- the API (HTTP server and desktop bridge)

def api_call(method, path, body=None):
    """Every JSON route of the app: used by the HTTP server here and by studio/bridge.py (the desktop
    app). path is the URL path with its query string; body is the decoded JSON body (or None).
    Returns (status, data)."""
    url = urllib.parse.urlparse(path)
    parts = [urllib.parse.unquote(p) for p in url.path.strip("/").split("/") if p]
    qs = urllib.parse.parse_qs(url.query)
    body = body or {}
    try:
        if method == "GET":
            if parts[:2] == ["api", "info"]:
                from qc import strum
                ok, why = strum.available()
                return 200, {"app_dir": APP_DIR, "songs_dir": SONGS_DIR, "auto_dir": AUTO_DIR, "import_dir": IMPORT_DIR,
                             "band": {"ok": ok, "why": why, "models": strum.models_ready(),
                                      "lyrics": strum.lyrics_ready()}}
            if parts[:2] == ["api", "version"]:             # is this window running the newest CHarter?
                return 200, upkeep.version_info(online=chart_options()["online_lookup"])
            if parts[:2] == ["api", "doctor"]:
                from qc import doctor
                return 200, doctor.checks()
            if len(parts) == 4 and parts[:2] == ["api", "song"] and parts[3] == "backups":
                return 200, upkeep.list_backups(song_folder(parts[2]))
            if len(parts) == 4 and parts[:2] == ["api", "song"] and parts[3] == "backup":
                return 200, {"chart": upkeep.read_backup(song_folder(parts[2]), qs.get("name", [""])[0])}
            if parts[:2] == ["api", "songs"]:
                return 200, list_songs(qs.get("scope", ["auto"])[0])
            if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "live":
                out = JOBS.live(int(parts[2]), int(qs.get("since", ["-1"])[0]))
                return (200, out) if out else (404, {"error": "no such job"})
            if parts[:2] == ["api", "jobs"]:
                return 200, JOBS.public()
            if parts[:2] == ["api", "update_charts"]:   # the Auto Charts an update could bring up to date
                out = []
                for s in list_songs("auto"):
                    if not s["auto"]:
                        continue
                    folder = song_folder(s["id"])
                    bdir = os.path.join(folder, ".qc_backups")
                    ini = read_ini(folder)
                    out.append({"id": s["id"], "title": s["title"], "artist": s["artist"],
                                "edited": os.path.isdir(bdir) and bool(os.listdir(bdir)),
                                "follow": ini.get("charter_follow") or "",
                                "modified": os.path.getmtime(os.path.join(folder, "notes.chart"))})
                return 200, out
            if parts[:2] == ["api", "settings"]:
                s = load_settings()
                return 200, {"ai_enabled": bool(s.get("anthropic_api_key")),
                             "ai_model": s.get("ai_model") or DEFAULT_AI_MODEL,
                             "options": chart_options(), "cache_bytes": upkeep.cache_size(CACHE_DIR)}
            if parts[:2] == ["api", "custom"] and len(parts) == 2:          # Customize Clone Hero
                from qc import custom
                st = custom.status()
                st["song_highway_style"] = load_settings().get("song_highway_style") or "cover-lanes"
                st["styles"] = list(custom.STYLES)
                st["covers"] = songs_with_covers()
                return 200, st
            if parts[:3] == ["api", "custom", "profile"]:
                from qc import custom
                return 200, {"name": qs.get("name", [""])[0], "colors": custom.read_profile(qs.get("name", [""])[0])}
            if len(parts) >= 4 and parts[:2] == ["api", "song"] and parts[3] == "chart":
                folder = song_folder(parts[2])
                c = chartfile.parse(open(os.path.join(folder, "notes.chart"), encoding="utf-8-sig", errors="replace").read())
                audio = audio_files(folder)
                art = next((n for n in IMAGE_NAMES if os.path.exists(os.path.join(folder, n))), None)
                bdir = os.path.join(folder, ".qc_backups")
                return 200, {"chart": c, "ini": read_ini(folder), "audio": audio, "art": art,
                             "folder": os.path.relpath(folder, SONGS_DIR), "folder_path": folder,
                             "audio_paths": [os.path.join(folder, n) for n in audio],
                             "art_path": os.path.join(folder, art) if art else None,
                             "backups": len(os.listdir(bdir)) if os.path.isdir(bdir) else 0}
            return 404, {"error": "not found"}
        if method == "POST":
            if parts[:2] == ["api", "pick"]:
                return 200, {"paths": pick_files_dialog()}
            if parts[:2] == ["api", "update_charts"]:   # queue updates for the chosen Auto Charts
                mode = body.get("mode") if body.get("mode") in ("rechart", "lower") else "lower"
                follow = body.get("follow") or None
                if follow and follow not in ("auto", "guitar", "piano", "other", "beat", "bass", "vocals"):
                    return 400, {"error": "unknown part"}
                ids = [JOBS.add_update(sid, song_folder(sid), mode, follow) for sid in body.get("songs") or []]
                return 200, {"jobs": ids}
            if parts[:2] == ["api", "chart"]:
                paths = [p for p in body.get("paths", []) if os.path.isfile(p)]
                return 200, {"jobs": JOBS.add(paths, body.get("follow", "auto"), bool(body.get("band")))}
            if parts[:3] == ["api", "jobs", "cancel"]:
                return 200, {"ok": JOBS.cancel(int(body.get("id") or 0))}
            if parts[:3] == ["api", "jobs", "retry"]:
                return 200, {"ok": JOBS.retry(int(body.get("id") or 0))}
            if parts[:3] == ["api", "jobs", "dismiss"]:
                return 200, {"ok": JOBS.dismiss(int(body.get("id") or 0))}
            if parts[:3] == ["api", "cache", "clear"]:      # split instruments kept to re-chart a song faster
                if JOBS.busy():
                    return 409, {"error": "wait until the songs being charted are done"}
                return 200, {"freed": upkeep.trim_cache(CACHE_DIR, 0)}
            if parts[:2] == ["api", "restart"]:
                if JOBS.busy():
                    return 409, {"error": "wait until the songs being charted are done"}
                if RESTART is None:
                    return 400, {"error": "close and open the app instead"}
                threading.Timer(0.3, RESTART).start()
                return 200, {"ok": True}
            if parts[:2] == ["api", "settings"]:
                s = load_settings()
                for k, v in (body.get("options") or {}).items():
                    default, allowed = CHART_OPTIONS.get(k, (None, ()))
                    if allowed is None or v in allowed:
                        s[k] = bool(v) if allowed is None else v
                if "anthropic_api_key" in body:
                    key = body["anthropic_api_key"].strip()
                    if key:
                        s["anthropic_api_key"] = key
                    else:
                        s.pop("anthropic_api_key", None)
                if "ai_model" in body:
                    model = (body.get("ai_model") or "").strip()
                    if model and model != DEFAULT_AI_MODEL:
                        s["ai_model"] = model
                    else:
                        s.pop("ai_model", None)
                save_settings(s)
                return 200, {"ai_enabled": bool(s.get("anthropic_api_key"))}
            if len(parts) >= 4 and parts[:2] == ["api", "song"]:
                folder = song_folder(parts[2])
                what = parts[3]
                if what == "save":
                    return 200, save_chart(folder, body["chart"], body.get("ini"))
                if what in ("prompt", "prompt_context"):
                    from studio import prompt
                    args = dict(difficulty=body.get("difficulty", "Expert"), selection=body.get("selection"),
                                cursor=body.get("cursor"))
                    if what == "prompt_context":       # the request the desktop app sends to Claude itself
                        return 200, prompt.claude_prompt(body.get("text", ""), body["chart"], folder, **args)
                    return 200, prompt.run(body.get("text", ""), body["chart"], folder, settings=load_settings(),
                                           cache_dir=CACHE_DIR, claude=body.get("claude"), **args)
                if what == "ops":                        # the editor's buttons (Re-chart / Remap)
                    from studio import prompt
                    return 200, prompt.run_ops(body.get("ops") or [], body["chart"], folder,
                                               difficulty=body.get("difficulty", "Expert"),
                                               selection=body.get("selection"), cursor=body.get("cursor"),
                                               cache_dir=CACHE_DIR)
                if what == "trash":                      # to the Recycle Bin: only a single chart's own folder
                    if not os.path.exists(os.path.join(folder, "notes.chart")):
                        return 400, {"error": "that isn't a chart folder"}
                    if any(d for d in os.listdir(folder)
                           if os.path.isdir(os.path.join(folder, d)) and d != ".qc_backups"):
                        return 400, {"error": "this folder holds other folders too; delete it in Explorer"}
                    upkeep.recycle(folder)
                    return 200, {"ok": True}
                if what == "details":                    # album, year and genre, and names the right way round
                    from qc import cover
                    ini = dict(read_ini(folder), **(body.get("ini") or {}))
                    a, t = ini.get("artist", ""), ini.get("name", "")
                    swapped = cover.names_swapped(a, t)
                    if swapped:
                        a, t = t, a
                    return 200, {"found": cover.song_details(a, t), "swapped": swapped, "artist": a, "name": t}
                if what == "band":                       # add drums, bass and keys to this chart (STRUM)
                    return 200, {"job": JOBS.add_band(parts[2], folder)}
                if what == "reveal":
                    subprocess.Popen(["explorer", folder])
                    return 200, {"ok": True}
                if what == "publish_info":               # what an export for Chorus Encore would hold
                    from studio import publish
                    return 200, publish.info(folder, load_settings().get("publish_dir") or PUBLISH_DIR)
                if what == "publish":                    # export a .sng for Chorus Encore (Bridge downloads from it)
                    from studio import publish
                    s = load_settings()
                    dest = (body.get("dest") or s.get("publish_dir") or PUBLISH_DIR).strip()
                    if body.get("remember_dest") and dest:
                        s["publish_dir"] = dest
                        save_settings(s)
                    return 200, publish.export(folder, dest, body.get("ini") or {}, video=bool(body.get("video")),
                                               chart=body.get("chart"))
                if what == "reveal_publish":
                    path = body.get("path") or ""
                    if path and os.path.exists(path):
                        subprocess.Popen(["explorer", "/select,", path])
                    return 200, {"ok": True}
                if what == "cover":                     # find this song's album cover (file tags, else online)
                    from qc import cover
                    status, path = cover.cover_for_folder(folder, replace=bool(body.get("replace")))
                    return 200, {"status": status, "art": os.path.basename(path) if path else None,
                                 "art_path": path}
            if parts[:2] == ["api", "custom"] and len(parts) == 3:
                from qc import custom
                what = parts[2]
                if what == "profile":                    # a color profile: notes, buttons, held notes, flames
                    return 200, {"path": custom.write_profile(body.get("name"), body.get("colors") or {})}
                if what == "highway":                    # a still highway (PNG drawn in the page)
                    return 200, {"path": custom.save_highway(body.get("name"), body.get("png") or "")}
                if what == "video_highway":              # an animated highway: frames drawn in the page, encoded here
                    if body.get("frames"):
                        return 200, {"path": custom.encode_video_highway(body.get("name"), body["frames"],
                                                                         int(body.get("fps") or 30))}
                    return 200, {"path": custom.save_video_highway(body.get("name"), body.get("webm") or "")}
                if what == "background":
                    return 200, {"path": custom.save_background(body.get("name"), body.get("image") or "")}
                if what == "song_highway_preview":       # how a song's own highway would look
                    folder = song_folder(body["song"])
                    cov = next((os.path.join(folder, n) for n in custom.COVER_NAMES
                                if os.path.exists(os.path.join(folder, n))), None)
                    if not cov:
                        return 200, {"error": "This song has no album cover."}
                    return 200, {"png": custom.highway_preview(cov, body.get("style") or "cover-lanes")}
                if what == "song_highways":              # every Auto Chart (or one song) gets its own highway
                    style = body.get("style") or "cover-lanes"
                    if style not in custom.STYLES:
                        return 400, {"error": "unknown style"}
                    s = load_settings()
                    s["song_highway_style"] = style
                    save_settings(s)
                    folders = [song_folder(body["song"])] if body.get("song") else auto_folders()
                    done = {"made": 0, "had": 0, "no cover": 0}
                    for f in folders:
                        try:
                            st, _ = custom.song_highway(f, style, replace=bool(body.get("replace")))
                        except Exception:               # noqa: BLE001  (a broken cover image)
                            st = "no cover"
                        done[st] = done.get(st, 0) + 1
                    return 200, done
                if what == "remove_song_highways":       # take the generated highways out again
                    n = 0
                    for f in auto_folders():
                        p = os.path.join(f, "highway.png")
                        if os.path.exists(p):
                            os.remove(p)
                            n += 1
                    return 200, {"removed": n}
                if what == "reveal":                     # open Clone Hero's Custom folder in Explorer
                    os.makedirs(custom.CUSTOM_DIR, exist_ok=True)
                    subprocess.Popen(["explorer", custom.CUSTOM_DIR])
                    return 200, {"ok": True}
                if what == "icon":                       # CHarter's icon in Clone Hero's song list
                    path = custom.install_icon()
                    changed = 0
                    if body.get("apply"):
                        for f in auto_folders():
                            changed += bool(custom.set_song_icon(f))
                    return 200, {"path": path, "changed": changed}
                return 404, {"error": "not found"}
            if parts[:2] == ["api", "covers"]:          # every Auto Chart without a cover gets one if it can
                from qc import cover
                done = {"had": 0, "tags": 0, "online": 0, "none": 0}
                missing = []
                for name in sorted(os.listdir(AUTO_DIR)) if os.path.isdir(AUTO_DIR) else []:
                    folder = os.path.join(AUTO_DIR, name)
                    if not os.path.exists(os.path.join(folder, "notes.chart")):
                        continue
                    try:
                        status, _ = cover.cover_for_folder(folder)
                    except Exception:                   # noqa: BLE001  (offline, or the lookup failed)
                        status = "none"
                    done[status] += 1
                    if status == "none":
                        missing.append(name)
                return 200, {**done, "missing": missing}
            return 404, {"error": "not found"}
        return 405, {"error": "method not allowed"}
    except FileNotFoundError:
        return 404, {"error": "not found"}
    except Exception as e:                      # noqa: BLE001
        traceback.print_exc()
        return 500, {"error": str(e)}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):         # keep the console quiet
        pass

    def _send(self, code, body, ctype="application/json", headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _body(self):
        """Read the whole request body. Always done before answering a POST: on a kept-alive connection an
        unread body would be taken as the start of the next request (which then fails with HTTP 501)."""
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _file(self, path):
        size = os.path.getsize(path)
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if path.lower().endswith(".opus"):
            ctype = "audio/ogg"
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
        end = min(end, size - 1)
        length = max(0, end - start + 1)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if rng:
            self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as fh:
            fh.seek(start)
            left = length
            while left > 0:
                chunk = fh.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                    return
                left -= len(chunk)

    def _allowed(self):
        """Only this app's own page may talk to the server. Browsers let any website send requests to
        127.0.0.1, so requests from other pages (Origin) or under another host name (DNS rebinding) are refused."""
        port = self.server.server_address[1]
        own = {"127.0.0.1:%d" % port, "localhost:%d" % port}
        if (self.headers.get("Host") or "").lower() not in own:
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin.lower() not in {"http://" + h for h in own}:
            return False
        return (self.headers.get("Sec-Fetch-Site") or "same-origin") in ("same-origin", "none")

    def _refuse(self):
        self.close_connection = True                 # an unread body must not be taken as the next request
        self._send(403, {"error": "not allowed"}, headers={"Connection": "close"})

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        global _last_ping
        if not self._allowed():
            return self._refuse()
        url = urllib.parse.urlparse(self.path)
        parts = [urllib.parse.unquote(p) for p in url.path.strip("/").split("/") if p]
        try:
            if not parts or parts[0] in ("index.html",):
                return self._file(os.path.join(WEB, "index.html"))
            if parts[0] == "static":
                p = os.path.normpath(os.path.join(WEB, *parts[1:]))
                if inside(p, WEB) and os.path.isfile(p):
                    return self._file(p)
                return self._send(404, {"error": "not found"})
            if parts[:2] == ["api", "ping"]:
                _last_ping = time.time()
                return self._send(200, {"ok": True})
            if parts[:3] == ["api", "custom", "file"] and len(parts) >= 5:      # a saved highway, for thumbnails
                from qc import custom
                root = {"highway": custom.HIGHWAYS_DIR, "video": custom.VIDEO_HIGHWAYS_DIR,
                        "song": SONGS_DIR}.get(parts[3])
                if root:
                    p = os.path.normpath(os.path.join(root, *parts[4:]))
                    if inside(p, root) and os.path.isfile(p):
                        return self._file(p)
                return self._send(404, {"error": "not found"})
            if len(parts) >= 5 and parts[:2] == ["api", "song"] and parts[3] in ("audio", "art"):
                folder = song_folder(parts[2])
                p = os.path.normpath(os.path.join(folder, parts[4]))
                if inside(p, folder) and os.path.isfile(p):
                    return self._file(p)
                return self._send(404, {"error": "not found"})
        except FileNotFoundError:
            return self._send(404, {"error": "not found"})
        return self._send(*api_call("GET", self.path))

    def do_POST(self):
        if not self._allowed():
            return self._refuse()
        url = urllib.parse.urlparse(self.path)
        parts = [urllib.parse.unquote(p) for p in url.path.strip("/").split("/") if p]
        if parts[:2] == ["api", "upload"]:
            return self._upload(urllib.parse.parse_qs(url.query))
        raw = self._body()
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            return self._send(400, {"error": "bad JSON"})
        return self._send(*api_call("POST", self.path, body))

    def _upload(self, qs):
        name = os.path.basename(qs.get("name", ["song.mp3"])[0])
        n = int(self.headers.get("Content-Length") or 0)
        if os.path.splitext(name)[1].lower() not in AUDIO_EXTS + (".aac", ".wma", ".aiff"):
            self._body()
            return self._send(400, {"error": "not an audio file"})
        os.makedirs(IMPORT_DIR, exist_ok=True)
        dest = os.path.join(IMPORT_DIR, name)
        with open(dest, "wb") as fh:
            left = n
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                fh.write(chunk)
                left -= len(chunk)
        return self._send(200, {"path": dest})


def save_chart(folder, c, ini=None):
    path = os.path.join(folder, "notes.chart")
    bdir = os.path.join(folder, ".qc_backups")
    os.makedirs(bdir, exist_ok=True)
    if os.path.exists(path):
        shutil.copyfile(path, os.path.join(bdir, time.strftime("notes-%Y%m%d-%H%M%S.chart")))
        old = sorted(os.listdir(bdir))
        for name in old[:-30]:                 # keep the 30 most recent backups
            os.remove(os.path.join(bdir, name))
    text = chartfile.dump(c)
    chartfile.parse(text)                      # never write something we can't read back
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    if ini:
        write_ini_fields(folder, {k: str(v).replace("\n", " ").strip() for k, v in ini.items() if k in INI_FIELDS})
    return {"ok": True, "saved": time.strftime("%H:%M:%S")}


def find_port(start=8765):
    import socket
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return 0


def open_window(url):
    edge = None
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"):
        if os.path.exists(p):
            edge = p
            break
    if edge:
        profile = os.path.join(APP_DIR, ".studio_window")
        subprocess.Popen([edge, "--app=" + url, "--window-size=1500,940", "--user-data-dir=" + profile,
                          "--no-first-run", "--no-default-browser-check", "--autoplay-policy=no-user-gesture-required"])
    else:
        import webbrowser
        webbrowser.open(url)


RESTART = None                                  # set while running as a server: start again with the newest code


def main():
    global JOBS, RESTART
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--attach", action="store_true", help="the window is already open (after a restart)")
    args = ap.parse_args()
    JOBS = Jobs()
    port = args.port or find_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = "http://127.0.0.1:%d/" % port
    print("CHarter Studio is running at " + url)
    print("Close the app window to quit (this window closes by itself shortly after).")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    again = threading.Event()
    RESTART = again.set
    if not args.no_window and not args.attach:
        open_window(url)
    try:
        while not again.wait(5):
            busy = any(j["status"] in ("waiting", "working") for j in JOBS.jobs)
            if not args.no_window and not busy and time.time() - _last_ping > 45:
                print("App window closed; shutting down.")
                break
    except KeyboardInterrupt:
        pass
    server.shutdown()
    server.server_close()
    if again.is_set():
        cmd = [sys.executable, os.path.abspath(__file__), "--port", str(port), "--attach"]
        subprocess.Popen(cmd + (["--no-window"] if args.no_window else []), cwd=APP_DIR)


if __name__ == "__main__":
    main()
