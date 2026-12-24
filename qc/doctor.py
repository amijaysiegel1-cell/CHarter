"""Checks that CHarter can run on this PC, in plain words.

    .venv\\Scripts\\python.exe -m qc.doctor

The Studio shows the same list under Tools > Check my setup. Each check is
{"id", "name", "level": "ok" | "warn" | "bad", "text", "fix"}: "bad" stops charting, "warn" only limits it.
"""

import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = (("picker_model.pkl", "bad", "finding notes"), ("fret_model.pt", "warn", "human-like frets"),
          ("reduce_model.pkl", "warn", "human-like Hard, Medium and Easy"))


def gpu():
    """(usable, text) for the graphics card. A card this PyTorch has no code for counts as not usable."""
    try:
        import torch
    except Exception as e:                               # noqa: BLE001
        return False, "PyTorch didn't load: %s" % e
    if not torch.cuda.is_available():
        built = "+cu" in torch.__version__
        return False, ("No usable NVIDIA graphics card was found." if built else
                       "This install uses the processor-only version of PyTorch.")
    name = torch.cuda.get_device_name(0)
    try:                                                 # a newer card than this PyTorch knows fails right here
        x = torch.ones(8, 8, device="cuda")
        float((x @ x).sum())
    except Exception as e:                               # noqa: BLE001
        return False, "%s doesn't work with this PyTorch (%s)" % (name, str(e).splitlines()[0][:120])
    return True, "%s, %.0f GB" % (name, torch.cuda.get_device_properties(0).total_memory / 2 ** 30)


_device = None


def pick_device():
    """"cuda" when the graphics card really works, else "cpu"."""
    global _device
    if _device is None:
        _device = "cuda" if gpu()[0] else "cpu"
    return _device


def _writable(folder):
    """Can we make files in folder (or in its nearest parent that exists)?"""
    while folder and not os.path.isdir(folder):
        up = os.path.dirname(folder)
        if up == folder:
            return False
        folder = up
    import tempfile
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


def checks():
    from . import paths
    out = []

    def add(id_, name, level, text, fix=""):
        out.append({"id": id_, "name": name, "level": level, "text": text, "fix": fix})

    v = sys.version_info
    ok = (v.major, v.minor) == (3, 11)
    add("python", "Python", "ok" if ok else "warn", "%d.%d.%d" % v[:3], "" if ok else "CHarter is made for Python 3.11.")

    import importlib.util
    missing = []
    for mod in ("numpy", "scipy", "librosa", "soundfile", "sklearn", "onnxruntime", "mutagen", "mido", "demucs", "basic_pitch"):
        try:
            if mod in ("demucs", "basic_pitch"):         # slow to load: only look that they're there
                if importlib.util.find_spec(mod) is None:
                    raise ImportError(mod)
            else:
                __import__(mod)
        except Exception as e:                           # noqa: BLE001
            missing.append("%s (%s)" % (mod, type(e).__name__))
    add("packages", "Python packages", "bad" if missing else "ok",
        "Missing or broken: " + ", ".join(missing) if missing else "All installed.",
        "Run setup.bat again." if missing else "")

    usable, text = gpu()
    add("gpu", "Graphics card", "ok" if usable else "warn", text,
        "" if usable else "CHarter will use the processor instead: the same charts, but several minutes a song.")

    try:
        from .audio import find_ffmpeg
        add("ffmpeg", "ffmpeg", "ok", find_ffmpeg())
    except Exception as e:                               # noqa: BLE001
        add("ffmpeg", "ffmpeg", "bad", str(e), "Run setup.bat again: it installs ffmpeg.")

    gone = [(n, lv, what) for n, lv, what in MODELS if not os.path.exists(os.path.join(ROOT, "qc", n))]
    if gone:
        add("models", "CHarter's models", "bad" if any(lv == "bad" for _, lv, _ in gone) else "warn",
            "Missing: " + ", ".join("%s (%s)" % (n, what) for n, _, what in gone), "Download CHarter again.")
    else:
        add("models", "CHarter's models", "ok", "All here.")

    ch, songs = paths.ch_dir(), paths.songs_dir()
    if not os.path.isdir(ch):
        add("clonehero", "Clone Hero", "warn", "No Clone Hero folder at %s." % ch,
            "Install Clone Hero from clonehero.net and start it once. Charts are still made without it.")
    else:
        add("clonehero", "Clone Hero", "ok", ch)
    can = _writable(songs)
    add("songs", "Songs folder", "ok" if can else "bad", songs,
        "" if can else "Windows doesn't let CHarter write here. Allow Python in Windows Security > Ransomware "
                       "protection, or pick another songs folder in Clone Hero.")
    drive = os.path.splitdrive(os.path.abspath(ROOT))[0] or "/"
    free = shutil.disk_usage(drive + os.sep).free / 1e9
    add("disk", "Free space", "ok" if free > 5 else "warn", "%.0f GB free on %s" % (free, drive),
        "" if free > 5 else "Each song needs up to about 100 MB with its video.")
    return out


def main():
    print("Checking CHarter's setup...\n")
    rows = checks()
    for r in rows:
        print("  %-8s %-18s %s" % ({"ok": "[ OK ]", "warn": "[NOTE]", "bad": "[FAIL]"}[r["level"]], r["name"], r["text"]))
        if r["fix"]:
            print("  %-27s -> %s" % ("", r["fix"]))
    bad = [r for r in rows if r["level"] == "bad"]
    print("\n" + ("CHarter can't chart songs until the FAIL lines above are fixed." if bad else "CHarter is ready."))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
