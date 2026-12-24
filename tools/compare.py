"""Developer tool: auto-chart songs that already have a human chart and score the result.

    python tools\\compare.py <out_dir> <cache_dir> "<chart folder>" ... [--set key=value ...]

Scores (Expert guitar): note timing precision/recall/F1 (+-60 ms), note density vs the human
chart, and contour agreement (does the next note move left/right/stay the same as in the human chart).
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import audio, chart  # noqa: E402
import quick_charter  # noqa: E402

STEM_SKIP = {"preview", "crowd"}


def song_audio(folder, tmpdir):
    files = [os.path.join(folder, f) for f in os.listdir(folder)
             if os.path.splitext(f)[1].lower() in (".ogg", ".opus", ".mp3", ".wav", ".flac")
             and os.path.splitext(f)[0].lower() not in STEM_SKIP]
    if len(files) == 1:
        return files[0]
    parts = [audio.load_audio(f) for f in files]
    n = max(p.shape[1] for p in parts)
    mix = np.zeros((2, n), np.float32)
    for p in parts:
        mix[:, :p.shape[1]] += p
    mix /= max(1.0, float(np.abs(mix).max()))
    out = os.path.join(tmpdir, "mix.wav")
    import soundfile as sf
    sf.write(out, mix.T, audio.SR_FULL)
    return out


def ini_delay(folder):
    p = os.path.join(folder, "song.ini")
    if not os.path.exists(p):
        return 0.0
    m = re.search(r"^\s*delay\s*=\s*(-?\d+)", open(p, encoding="utf-8", errors="replace").read(), re.M | re.I)
    return int(m.group(1)) / 1000.0 if m else 0.0


def expert_events(c):
    by_tick = {}
    for tick, lane, _ in c["tracks"]["Expert"]:
        by_tick.setdefault(tick, []).append(-1 if lane == 7 else lane)   # open note = below green
    ticks = sorted(by_tick)
    times = np.array([c["to_sec"](t) for t in ticks])
    roots = np.array([min(by_tick[t]) for t in ticks])
    chords = np.array([len(set(by_tick[t])) > 1 for t in ticks])
    return times, roots, chords


def match(a, b, tol=0.06):
    i = j = 0
    pairs = []
    while i < len(a) and j < len(b):
        d = b[j] - a[i]
        if abs(d) <= tol:
            pairs.append((i, j))
            i += 1
            j += 1
        elif d < 0:
            j += 1
        else:
            i += 1
    return pairs


def score(human_dir, auto_dir, pad_s):
    h = chart.read_chart(os.path.join(human_dir, "notes.chart"))
    a = chart.read_chart(os.path.join(auto_dir, "notes.chart"))
    ht, hr, hc = expert_events(h)
    at, ar, ac = expert_events(a)
    at = at - pad_s
    pairs = match(ht, at)
    tp = len(pairs)
    prec = tp / max(1, len(at))
    rec = tp / max(1, len(ht))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    agree = tot = 0
    for (i1, j1), (i2, j2) in zip(pairs, pairs[1:]):
        if i2 == i1 + 1 and j2 == j1 + 1:
            tot += 1
            agree += int(np.sign(hr[i2] - hr[i1]) == np.sign(ar[j2] - ar[j1]))
    offs = [at[j] - ht[i] for i, j in pairs]
    span = max(1.0, ht[-1] - ht[0]) if len(ht) else 1.0
    hb = np.median([b for _, b in h["tempos"]]) if h["tempos"] else 0
    return {"F1": f1, "prec": prec, "rec": rec, "contour": agree / max(1, tot),
            "density": len(at) / max(1, len(ht)), "h_nps": len(ht) / span,
            "chords_h": float(hc.mean()) if len(hc) else 0, "chords_a": float(ac.mean()) if len(ac) else 0,
            "offset_ms": 1000 * float(np.median(offs)) if offs else 0.0, "human_bpm": hb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("cache")
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    cfg = {k: float(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for folder in args.folders:
        name = os.path.basename(folder.rstrip("\\/"))
        with tempfile.TemporaryDirectory() as td:
            src = song_audio(folder, td)
            # cache by chart folder so the mixed temp file still hits the cache
            key = audio.file_key(os.path.join(folder, "notes.chart"))
            orig_key = audio.file_key
            audio.file_key = lambda p, k=key: k
            try:
                outdir, info = quick_charter.chart_song(src, args.out, cache=args.cache, device=device,
                                                        cfg=cfg, debug=True, folder_name=name)
            finally:
                audio.file_key = orig_key
        s = score(folder, outdir, info["pad_s"] - ini_delay(folder))
        s.update(bpm=info["bpm"], lead=info["lead"])
        rows.append((name, s))

    print("\n%-42s %5s %5s %5s %6s %6s %5s %6s %6s %7s" % ("song", "F1", "prec", "rec", "contr", "dens", "nps",
                                                         "chdH", "chdA", "off ms"))
    for name, s in rows:
        print("%-42s %5.2f %5.2f %5.2f %6.2f %6.2f %5.1f %6.2f %6.2f %7.1f   bpm %s vs %.0f (%s)" % (
            name[:42], s["F1"], s["prec"], s["rec"], s["contour"], s["density"], s["h_nps"], s["chords_h"],
            s["chords_a"], s["offset_ms"], s["bpm"], s["human_bpm"], s["lead"]))
    keys = ["F1", "prec", "rec", "contour", "density"]
    print("%-42s " % "AVERAGE" + " ".join("%5.2f" % np.mean([s[k] for _, s in rows]) for k in keys))


if __name__ == "__main__":
    main()
