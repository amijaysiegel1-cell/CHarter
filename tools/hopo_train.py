"""Train qc\\hopo_model.pkl: which notes a human charter makes hammer-ons/pull-offs (or taps).

    .venv\\Scripts\\python.exe tools\\hopo_train.py training\\cache_lib training\\cache training\\harvest          (cross-validate)
    .venv\\Scripts\\python.exe tools\\hopo_train.py training\\cache_lib training\\cache training\\harvest --save   (and install)

Needs only the charts (<key>.chart or <key>.mid). Every difficulty is used. Songs that are also among the
human-charted songs in the Clone Hero library (the end-to-end test songs) are left out.
"""

import argparse
import glob
import os
import pickle
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qc import chart, hopo  # noqa: E402

DIFFS = ("Expert", "Hard", "Medium", "Easy")


def human_track(path, h, diff):
    """(times, frets, held_until, played as hammer-on/tap) of one difficulty of a human chart."""
    by, length = {}, {}
    for tick, lane, ln in h["tracks"].get(diff, []):
        by.setdefault(tick, set()).add(-1 if lane == 7 else lane)
        length[tick] = max(length.get(tick, 0), ln)
    ticks = sorted(by)
    res = h["res"]
    frets = [frozenset(by[t]) for t in ticks]
    if path.endswith(".chart"):
        nat = hopo.natural(ticks, frets, res * 65 / 192)
        text = open(path, encoding="utf-8-sig", errors="replace").read()
        m = re.search(r"\[%sSingle\]\s*\{(.*?)\}" % diff, text, re.S)
        forced, tap = set(), set()
        for line in (m.group(1) if m else "").splitlines():
            mm = re.match(r"\s*(\d+)\s*=\s*N\s+([56])\s", line)
            if mm:
                (forced if mm.group(2) == "5" else tap).add(int(mm.group(1)))
        played = [(n != (t in forced)) or (t in tap) for t, n in zip(ticks, nat)]
    else:
        import mido
        nat = hopo.natural(ticks, frets, res * 170 / 480)
        base = chart.MIDI_DIFF_BASE[diff]
        spans = {base + 5: [], base + 6: [], 104: []}
        for tr in mido.MidiFile(path, clip=True).tracks:
            if tr.name.strip().upper() not in ("PART GUITAR", "T1 GEMS"):
                continue
            tick, on = 0, {}
            for msg in tr:
                tick += msg.time
                if msg.type == "note_on" and msg.velocity > 0 and msg.note in spans:
                    on[msg.note] = tick
                elif msg.type in ("note_off", "note_on") and msg.note in on:
                    spans[msg.note].append((on.pop(msg.note), tick))
            break
        starts = {k: np.array([a for a, _ in v]) for k, v in spans.items()}
        ends = {k: np.array([max(b, a + 1) for a, b in v]) for k, v in spans.items()}

        def inside(t, k):
            return bool(len(starts[k]) and np.any((starts[k] <= t) & (t < ends[k])))
        played = [True if inside(t, base + 5) or inside(t, 104) else (False if inside(t, base + 6) else bool(n))
                  for t, n in zip(ticks, nat)]
    times = [h["to_sec"](t) for t in ticks]
    held = [h["to_sec"](t + length[t]) if length[t] >= res / 2 else None for t in ticks]
    return times, frets, held, np.array(played, dtype=bool), np.asarray(nat, dtype=bool), [t / res for t in ticks]


def test_names():
    from tools import fetch_charts as fc
    from tools import score_library as sl
    out = set()
    for f in sl.human_folders(sl.LIBRARY, []):
        a, _, t = os.path.basename(f).partition(" - ")
        out.add((fc.norm(a), fc.norm(t)))
    return out


def load(caches, per_track=400, seed=0, beats=False):
    import json
    from tools import fetch_charts as fc
    skip = test_names()
    rng = np.random.default_rng(seed)
    X, y, nat, grp, diff_of, src = [], [], [], [], [], []
    n_charts = 0
    for ci, c in enumerate(caches):
        for p in sorted(glob.glob(os.path.join(c, "*.chart")) + glob.glob(os.path.join(c, "*.mid"))):
            k = os.path.splitext(os.path.basename(p))[0]
            try:
                meta = json.load(open(os.path.join(c, k + ".json"), encoding="utf-8"))
                a, _, t = meta.get("name", "").partition(" - ")
                if (fc.norm(a), fc.norm(t)) in skip:
                    continue
                h = chart.read_chart(p) if p.endswith(".chart") else chart.read_midi(p)
            except Exception:                           # noqa: BLE001
                continue
            n_charts += 1
            for d in DIFFS:
                try:
                    times, frets, held, played, natural, pos = human_track(p, h, d)
                except Exception:                       # noqa: BLE001
                    continue
                if len(times) < 30:
                    continue
                F = hopo.features(times, frets, held, d, pos if beats else None)
                idx = np.arange(len(times))
                if len(idx) > per_track:
                    idx = np.sort(rng.choice(idx, per_track, replace=False))
                X.append(F[idx])
                y.append(played[idx])
                nat.append(natural[idx])
                grp.append(np.full(len(idx), n_charts))
                diff_of.append(np.full(len(idx), hopo.DIFF_INDEX[d]))
                src.append(np.full(len(idx), ci))
    return (np.concatenate(X), np.concatenate(y), np.concatenate(nat), np.concatenate(grp),
            np.concatenate(diff_of), np.concatenate(src), n_charts)


def make(seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=50,
                                          l2_regularization=1.0, random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", nargs="+")
    ap.add_argument("--per-track", type=int, default=400, help="notes sampled per chart difficulty")
    ap.add_argument("--beats", action="store_true", help="also where notes sit in the chart's beat grid")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--save-path", default="", help="save here instead of qc\\hopo_model.pkl")
    args = ap.parse_args()
    t0 = time.time()
    X, y, nat, grp, dif, src, n_charts = load(args.caches, args.per_track, beats=args.beats)
    print("%d charts, %d notes sampled (%.0f s): hammer-ons/taps %.1f%%, Clone Hero's own rule %.1f%%"
          % (n_charts, len(y), time.time() - t0, 100 * y.mean(), 100 * nat.mean()), flush=True)
    fold = grp % 3
    pred = np.zeros(len(y))
    for k in range(3):
        m = make().fit(X[fold != k], y[fold != k])
        pred[fold == k] = m.predict_proba(X[fold == k])[:, 1]
    print("3-fold CV by chart (agreement with the human's hammer-ons; share of notes that are hammer-ons):")
    for name, sel in [("all", np.ones(len(y), bool))] + [(d, dif == i) for i, d in enumerate(DIFFS)] + \
            [(os.path.basename(c), src == i) for i, c in enumerate(args.caches)]:
        if not sel.any():
            continue
        print("  %-10s %8d notes: model %.3f (share %.3f) | Clone Hero's rule %.3f (%.3f) | human share %.3f" % (
            name, sel.sum(), np.mean((pred[sel] >= 0.5) == y[sel]), np.mean(pred[sel] >= 0.5),
            np.mean(nat[sel] == y[sel]), nat[sel].mean(), y[sel].mean()))
    if args.save:
        m = make().fit(X, y)
        path = args.save_path or hopo.MODEL_PATH
        with open(path, "wb") as fh:
            pickle.dump({"model": m, "threshold": 0.5, "beats": bool(args.beats),
                         "features": hopo.FEATURE_NAMES + (hopo.BEAT_FEATURES if args.beats else []),
                         "info": {"charts": n_charts, "notes": int(len(y)),
                                  "trained": time.strftime("%Y-%m-%d %H:%M")}}, fh)
        print("saved", path)


if __name__ == "__main__":
    main()
