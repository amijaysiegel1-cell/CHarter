"""The Studio's housekeeping: is this the newest CHarter, older versions of a chart, the Recycle Bin, and the
cache of split instruments."""

import json
import os
import re
import time
import urllib.request

from qc import GITHUB_REPO, VERSION, chartfile

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTED = time.time()
BACKUP = re.compile(r"^notes-(\d{8})-(\d{6})\.chart$")
_latest = {"at": 0.0, "data": None}


# ---------------------------------------------------------------- versions of CHarter

def code_time():
    """When CHarter's own code or models last changed on disk."""
    newest = 0.0
    for sub in ("", "qc", "studio"):
        folder = os.path.join(APP_DIR, sub)
        for n in os.listdir(folder):
            if n.endswith(".py") or n in ("picker_model.pkl", "fret_model.pt", "reduce_model.pkl"):
                newest = max(newest, os.path.getmtime(os.path.join(folder, n)))
    return newest


def version_key(v):
    return tuple(int(x) for x in re.findall(r"\d+", v or "")[:3])


def latest_release(timeout=6):
    """The newest release on GitHub ({"version", "url"}), or None. Asked at most every 6 hours."""
    if not GITHUB_REPO:
        return None
    if time.time() - _latest["at"] > 6 * 3600:
        _latest["at"] = time.time()
        try:
            req = urllib.request.Request("https://api.github.com/repos/%s/releases/latest" % GITHUB_REPO,
                                         headers={"User-Agent": "CHarter", "Accept": "application/vnd.github+json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            _latest["data"] = {"version": (d.get("tag_name") or "").lstrip("v"),
                               "url": "https://github.com/%s/releases/latest" % GITHUB_REPO}
        except Exception:                                # noqa: BLE001  (offline, or no release yet)
            pass
    return _latest["data"]


def version_info(online=True):
    rel = latest_release() if online else None
    newer = bool(rel and version_key(rel["version"]) > version_key(VERSION))
    changed = code_time()
    return {"version": VERSION, "started": STARTED, "code_changed": changed, "restart": changed > STARTED,
            "newer": rel if newer else None, "repo": GITHUB_REPO}


# ---------------------------------------------------------------- older versions of a chart

def list_backups(folder):
    bdir = os.path.join(folder, ".qc_backups")
    out = []
    for n in sorted(os.listdir(bdir), reverse=True) if os.path.isdir(bdir) else []:
        m = BACKUP.match(n)
        if not m:
            continue
        try:
            with open(os.path.join(bdir, n), encoding="utf-8-sig", errors="replace") as fh:
                c = chartfile.parse(fh.read())
            counts = {d: len(c["tracks"].get(d + "Single", {}).get("notes", [])) for d in ("Expert", "Hard", "Medium", "Easy")}
        except Exception:                                # noqa: BLE001  (a damaged backup isn't offered)
            continue
        out.append({"name": n, "saved": time.mktime(time.strptime(m[1] + m[2], "%Y%m%d%H%M%S")), "notes": counts})
    return out


def read_backup(folder, name):
    if not BACKUP.match(name or ""):
        raise FileNotFoundError(name)
    with open(os.path.join(folder, ".qc_backups", name), encoding="utf-8-sig", errors="replace") as fh:
        return chartfile.parse(fh.read())


# ---------------------------------------------------------------- Recycle Bin

def recycle(folder):
    """Move a folder to the Windows Recycle Bin. Raises if Windows couldn't (it's never deleted for good)."""
    import ctypes
    from ctypes import wintypes

    class FileOp(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", ctypes.c_wchar_p),
                    ("pTo", ctypes.c_wchar_p), ("fFlags", ctypes.c_uint16), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", ctypes.c_wchar_p)]

    # FO_DELETE; ALLOWUNDO | NOCONFIRMATION | SILENT | NOERRORUI | WANTNUKEWARNING. With no window to ask in,
    # NUKEWARNING makes Windows refuse a folder the Recycle Bin can't hold, instead of deleting it for good.
    src = ctypes.create_unicode_buffer(os.path.abspath(folder) + "\0")
    op = FileOp(None, 3, ctypes.cast(src, ctypes.c_wchar_p), None, 0x40 | 0x10 | 0x4 | 0x400 | 0x4000, False, None, None)
    rc = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if rc or op.fAnyOperationsAborted or os.path.exists(folder):
        raise RuntimeError("Windows couldn't move it to the Recycle Bin (is one of its files open?)")


# ---------------------------------------------------------------- cache of split instruments

def cache_files(cache_dir):
    out = []
    for n in os.listdir(cache_dir) if os.path.isdir(cache_dir) else []:
        p = os.path.join(cache_dir, n)
        if os.path.isfile(p) and n.endswith((".stems.flac", ".stems.txt", ".npz", ".tmp.flac")):
            st = os.stat(p)
            out.append((max(st.st_atime, st.st_mtime), st.st_size, p))
    return out


def cache_size(cache_dir):
    return sum(s for _, s, _ in cache_files(cache_dir))


def trim_cache(cache_dir, max_bytes):
    """Delete the longest-unused split songs until the cache fits. They are only a speed-up: a song that's
    needed again is split again."""
    files, freed = sorted(cache_files(cache_dir)), 0
    total = sum(s for _, s, _ in files)
    for _, size, p in files:
        if total - freed <= max_bytes:
            break
        try:
            os.remove(p)
            freed += size
        except OSError:
            pass
    return freed
