"""Developer tool: turn human-charted .sng packages into training/test songs (separated stems + chart).

    python tools\dataset.py <cache_dir> <.sng files or folders> [--limit N]

For each package: mixes its audio, separates it with the same AI model the charter uses, and saves
<key>.npz (stems), <key>.chart or <key>.mid (the human chart) and <key>.json (name, delay).
"""

import argparse
import glob
import json
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import audio  # noqa: E402
from qc.sng import Sng  # noqa: E402

SKIP_AUDIO = {"crowd", "preview"}


def build(sng_path, cache, device=None):
    key = audio.file_key(sng_path)
    if os.path.exists(os.path.join(cache, key + ".json")):
        return key, "cached"
    s = Sng(sng_path)
    chart_name = "notes.chart" if "notes.chart" in s.files else ("notes.mid" if "notes.mid" in s.files else None)
    if chart_name is None:
        return key, "no chart"
    auds = [n for n in s.files if os.path.splitext(n)[1].lower() in (".opus", ".ogg", ".mp3", ".wav", ".flac")
            and os.path.splitext(n)[0].lower() not in SKIP_AUDIO]
    if not auds:
        return key, "no audio"
    with tempfile.TemporaryDirectory() as td:
        parts = []
        for n in auds:
            p = os.path.join(td, n)
            with open(p, "wb") as fh:
                fh.write(s.read(n))
            parts.append(audio.load_audio(p))
    n = max(p.shape[1] for p in parts)
    mix = np.zeros((2, n), np.float32)
    for p in parts:
        mix[:, :p.shape[1]] += p
    mix /= max(1.0, float(np.abs(mix).max()))
    audio.separate(mix, device=device, cache_dir=cache, cache_key=key)
    with open(os.path.join(cache, key + os.path.splitext(chart_name)[1]), "wb") as fh:
        fh.write(s.read(chart_name))
    meta = {"name": os.path.splitext(os.path.basename(sng_path))[0], "delay": float(s.meta.get("delay", 0) or 0),
            "charter": s.meta.get("charter", ""), "genre": s.meta.get("genre", ""), "sng": sng_path}
    with open(os.path.join(cache, key + ".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    return key, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shuffle", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    files = []
    for p in args.paths:
        files += sorted(glob.glob(os.path.join(p, "*.sng"))) if os.path.isdir(p) else [p]
    if args.shuffle:
        import random
        random.Random(0).shuffle(files)
    if args.limit:
        files = files[:args.limit]
    os.makedirs(args.cache, exist_ok=True)
    for i, f in enumerate(files):
        t = time.time()
        try:
            key, status = build(f, args.cache)
        except Exception as e:                      # noqa: BLE001
            status = "failed: %s" % e
        print("[%d/%d] %-70s %s (%.0fs)" % (i + 1, len(files), os.path.basename(f)[:70], status, time.time() - t), flush=True)


if __name__ == "__main__":
    main()
