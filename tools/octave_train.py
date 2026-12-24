"""Train qc\\octave_model.json: halve, keep or double the tracked tempo, as a human charter would.

    .venv\\Scripts\\python.exe tools\\octave_train.py training\\cache_lib training\\cache          (cross-validate)
    .venv\\Scripts\\python.exe tools\\octave_train.py training\\cache_lib training\\cache --save   (and install)

Each song needs, in its cache folder: our tempo map (<key>_tm.pkl), the human chart (<key>.chart or .mid),
<key>.json, the instruments' log-mel (<key>_mel.npy or _melT.npy) and held-out network scores
(<key>_cnn_v4m.npz, from tools\\cnn.py feats). The target is how our beat length compares with the human
chart's: about 1/2 (we doubled the tempo), 1 or 2. Songs at other ratios (3:4, 2:3 ...) are left out:
those are a different mistake (the wrong beat), not the wrong octave.
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qc import chart, octave  # noqa: E402
from tools import cnn  # noqa: E402
from tools.compare import expert_events  # noqa: E402


def human_beats(h, delay):
    """The human chart's beat times over its charted span."""
    ht = expert_events(h)[0] - delay
    if len(ht) < 100:
        return None, None
    lo, hi = ht.min(), ht.max()
    hb, k = [], 0
    while True:
        t = h["to_sec"](k * h["res"]) - delay
        if t > hi:
            break
        if t >= lo:
            hb.append(t)
        k += 1
    return np.array(hb), (lo, hi)


def load(caches):
    X, y, keys, genres = [], [], [], []
    for c in caches:
        for name in sorted(os.listdir(c)):
            if not name.endswith("_tm.pkl"):
                continue
            k = name[:-7]
            cp = os.path.join(c, k + ".chart")
            mp = os.path.join(c, k + ".mid")
            jp = os.path.join(c, k + ".json")
            pp = os.path.join(c, k + "_cnn_v4m.npz")
            melp, tmajor = cnn.mel_file(c, k)
            if not (os.path.exists(jp) and os.path.exists(pp) and melp and (os.path.exists(cp) or os.path.exists(mp))):
                continue
            try:
                h = chart.read_chart(cp) if os.path.exists(cp) else chart.read_midi(mp)
                meta = json.load(open(jp, encoding="utf-8"))
                with open(os.path.join(c, name), "rb") as fh:
                    tm = pickle.load(fh)
            except Exception:                           # noqa: BLE001
                continue
            hb, span = human_beats(h, meta.get("delay", 0.0) / 1000.0)
            if hb is None or len(hb) < 16:
                continue
            ob = tm.pos_to_time(np.arange(np.ceil(tm.time_to_pos(span[0])), np.floor(tm.time_to_pos(span[1])) + 1))
            if len(ob) < 8:
                continue
            r = np.median(np.diff(ob)) / np.median(np.diff(hb))
            if 0.45 < r < 0.55:
                cls = 0
            elif 0.9 < r < 1.1:
                cls = 1
            elif 1.8 < r < 2.2:
                cls = 2
            else:
                continue
            q = np.load(melp, mmap_mode="r")
            q = np.moveaxis(np.asarray(q), 0, -1) if tmajor else np.asarray(q)      # -> (channels, mels, frames)
            prob = np.load(pp)["prob"].astype(np.float32)
            F = octave.features(q, prob, tm, getattr(tm, "steady", False))
            if F is None:
                continue
            X.append(F)
            y.append(cls)
            keys.append(k)
            genres.append(str(meta.get("genre", "")))
    return np.array(X), np.array(y), keys, genres


def fit(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", nargs="+")
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--save", action="store_true", help="write qc\\octave_model.json")
    args = ap.parse_args()
    X, y, keys, genres = load(args.caches)
    print("%d songs; we doubled the tempo on %d, matched it on %d, halved it on %d"
          % (len(y), (y == 0).sum(), (y == 1).sum(), (y == 2).sum()), flush=True)
    hip = np.array([any(w in g.lower() for w in ("hip", "rap", "trap")) for g in genres])
    accs = []
    for seed in range(5):
        fold = np.random.RandomState(seed).permutation(len(y)) % 5
        pred = np.zeros(len(y), int)
        for k in range(5):
            pred[fold == k] = fit(X[fold != k], y[fold != k], args.C).predict(X[fold == k])
        accs.append((pred == y).mean())
        if seed == 0:
            print("5-fold CV: right octave on %.1f%% of songs (tracker alone %.1f%%); hip-hop %.1f%% (%.1f%%); "
                  "changed %d songs: %d fixed, %d made wrong"
                  % (100 * (pred == y).mean(), 100 * (y == 1).mean(), 100 * (pred == y)[hip].mean(),
                     100 * (y == 1)[hip].mean(), (pred != 1).sum(), ((pred != 1) & (pred == y)).sum(),
                     ((pred != 1) & (y == 1)).sum()))
    print("over 5 shuffles: %.1f%% +- %.1f" % (100 * np.mean(accs), 100 * np.std(accs)))
    if args.save:
        m = fit(X, y, args.C)
        sc, lr = m.steps[0][1], m.steps[1][1]
        out = {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": lr.coef_.tolist(),
               "intercept": lr.intercept_.tolist(), "classes": [0.5, 1.0, 2.0], "min_prob": 0.0,
               "songs": int(len(y)), "cv_accuracy": round(float(np.mean(accs)), 4),
               "tracker_accuracy": round(float((y == 1).mean()), 4)}
        assert list(lr.classes_) == [0, 1, 2]
        with open(octave.MODEL_PATH, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        print("saved", octave.MODEL_PATH)


if __name__ == "__main__":
    main()
