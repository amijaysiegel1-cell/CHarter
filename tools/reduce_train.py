"""Developer tool: learn Hard/Medium/Easy from human charts (qc\\reduce.py) and compare with the old rules.

    python tools\\reduce_train.py <cache dir> ... [--save]

Reads every human chart in the given training caches (charts only: no audio needed, so the compact-harvest
folder counts too). Songs are split in two by a hash of their key; models train on one half and are scored on
the other, against the human's own Hard/Medium/Easy made from the human's own Expert. --save then trains on
every song and writes qc\\reduce_model.pkl. Never give it the library test cache.
"""

import argparse
import glob
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import chart, reduce  # noqa: E402

DIFFS = ("Hard", "Medium", "Easy")
RULE_GAP = {"Hard": 0.16, "Medium": 0.25, "Easy": 0.34}


def fold_of(key):
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 2


def group(rows, res):
    """[(tick, lane, len)] -> {tick: (frets tuple with -1 = open, held beats)}"""
    by = {}
    for tick, lane, ln in rows:
        if not (0 <= lane <= 4 or lane == 7):
            continue
        f, h = by.get(tick, ((), 0.0))
        by[tick] = (tuple(sorted(set(f + (-1 if lane == 7 else lane,)))), max(h, ln / res))
    return by


def load(caches):
    from tools import fetch_charts as fc
    songs, names = [], set()
    for c in caches:
        for j in sorted(glob.glob(os.path.join(c, "*.json"))):
            k = os.path.splitext(os.path.basename(j))[0]
            try:                                                 # one copy of each song, so the two halves
                a, _, t = json.load(open(j, encoding="utf-8")).get("name", "").partition(" - ")
            except Exception:                                    # noqa: BLE001
                continue
            nk = (fc.norm(a), fc.norm(t))
            if nk in names and any(nk):                          # never share a song
                continue
            names.add(nk)
            p = os.path.join(c, k + ".chart")
            try:
                if os.path.exists(p):
                    h = chart.read_chart(p)
                elif os.path.exists(os.path.join(c, k + ".mid")):
                    h = chart.read_midi(os.path.join(c, k + ".mid"))
                else:
                    continue
            except Exception:                                    # noqa: BLE001
                continue
            res = h["res"]
            ex = group(h["tracks"].get("Expert", []), res)
            if len(ex) < 150:
                continue
            ticks = sorted(ex)
            q = np.array(ticks, np.float64) / res
            t = np.array([h["to_sec"](x) for x in ticks])
            frets = [ex[x][0] for x in ticks]
            sus = np.array([ex[x][1] if ex[x][1] >= 0.5 else 0.0 for x in ticks])
            lower = {}
            for d in DIFFS:
                g = group(h["tracks"].get(d, []), res)
                if not (0.1 * len(ex) <= len(g) <= 0.98 * len(ex)):      # missing, or a copy of Expert
                    continue
                if sum(1 for x in g if x not in ex) > 0.1 * len(g):      # notes moved off Expert's ticks
                    continue
                lower[d] = g
            if lower:
                songs.append({"key": k, "ticks": ticks, "q": q, "t": t, "frets": frets, "sus": sus, "lower": lower,
                              "res": res})
    return songs


def song_xy(s):
    Xk = reduce.keep_features(s["q"], s["t"], s["frets"], s["sus"])
    Xf = reduce.fret_features(s["q"], s["frets"], s["sus"])
    out = {}
    for d, g in s["lower"].items():
        y = np.array([x in g for x in s["ticks"]], np.int8)
        shp = np.array([reduce.target_shape(g[x][0], reduce.LANES[d], f) if x in g else (0, 0, 0)
                        for x, f in zip(s["ticks"], s["frets"])])
        out[d] = (y, shp)
    return Xk, Xf, out


def rule_reduce(s, d):
    """The old rules (notes.reduce_difficulty + fold), on the human Expert, with no strength ranking."""
    q, t, frets = s["q"], s["t"], s["frets"]
    on_b = ((q % 1 + 1e-3) % 1) < 2e-3
    on_8 = ((q * 2 % 1 + 1e-3) % 1) < 2e-3
    prio = 0.5 + 0.6 * on_b + 0.3 * on_8 + 0.2 * np.array([len(f) > 1 for f in frets])
    gap = RULE_GAP[d]
    kept_t, kept = [], []
    import bisect
    for k in sorted(range(len(q)), key=lambda k: -prio[k]):
        i = bisect.bisect_left(kept_t, t[k])
        if (i > 0 and t[k] - kept_t[i - 1] < gap) or (i < len(kept_t) and kept_t[i] - t[k] < gap):
            continue
        kept_t.insert(i, t[k])
        kept.insert(i, k)
    return {s["ticks"][k]: reduce.rule_frets(frets[k], d) for k in kept}


def model_reduce(s, d, model, rule_frets=False, calib=None):
    model = dict(model, calibrate=calib)
    if rule_frets:
        model = dict(model, fret_rules={d: True})
    exp = [[q, f, (q + h) if h else None] for q, f, h in zip(s["q"], s["frets"], s["sus"])]
    notes = reduce.reduce(exp, s["t"], d, model) or []
    res = s["res"]
    return {int(round(n[0] * res)): n[1] for n in notes}


def score(pred, human):
    """keep F1, count ratio, exact frets, same lowest lane, same up/down movement (on notes both kept)."""
    tp = [x for x in pred if x in human]
    p, r = len(tp) / max(1, len(pred)), len(tp) / max(1, len(human))
    f1 = 2 * p * r / max(1e-9, p + r)
    exact = np.mean([tuple(pred[x]) == tuple(sorted(human[x][0])) for x in tp]) if tp else 0.0
    root = np.mean([min(pred[x]) == min(human[x][0]) for x in tp]) if tp else 0.0
    mv = []
    tp = sorted(tp)
    for a, b in zip(tp, tp[1:]):
        mv.append(np.sign(min(pred[b]) - min(pred[a])) == np.sign(min(human[b][0]) - min(human[a][0])))
    return f1, len(pred) / max(1, len(human)), exact, root, float(np.mean(mv)) if mv else 0.0


GUARD = (0.7, 1.4)       # keep between 0.7x and 1.4x the share humans keep in songs this dense


def fit(songs):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    data = [song_xy(s) for s in songs]
    model = {"keep": {}, "frets": {}, "info": {"songs": len(songs), "trained": time.strftime("%Y-%m-%d %H:%M")}}
    for d in DIFFS:
        Xk = [x for x, _, o in data if d in o]
        if not Xk:
            continue
        Xk = np.vstack(Xk)
        yk = np.concatenate([o[d][0] for _, _, o in data if d in o])
        Xf = reduce.diff_features(np.vstack([xf[o[d][0] == 1] for _, xf, o in data if d in o]), reduce.LANES[d])
        shp = np.vstack([o[d][1][o[d][0] == 1] for _, _, o in data if d in o])
        rng = np.random.RandomState(0)
        val = rng.rand(len(yk)) < 0.1
        clf = HGB(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0, random_state=0)
        clf.fit(Xk[~val], yk[~val])
        pv = clf.predict_proba(Xk[val])[:, 1]
        best = max(((2 * ((pv >= th) & (yk[val] == 1)).sum() /
                     max(1, (pv >= th).sum() + (yk[val] == 1).sum())), th) for th in np.arange(0.2, 0.81, 0.02))
        clf.fit(Xk, yk)
        model["keep"][d] = {"clf": clf, "threshold": float(best[1])}
        fr = {}
        for name, col in (("root", 0), ("size", 1), ("top", 2)):
            c = HGB(max_iter=250, learning_rate=0.1, max_leaf_nodes=31, random_state=0)
            c.fit(Xf, shp[:, col])
            fr[name] = c
        model["frets"][d] = fr
        # how much of Expert humans keep, by how dense the song is (for the song-level guard)
        ns, sh = [], []
        for s, (_, _, o) in zip(songs, data):
            if d in o and len(s["t"]) > 1:
                ns.append(np.log(len(s["t"]) / max(1.0, s["t"][-1] - s["t"][0])))
                sh.append(o[d][0].mean())
        b, a = np.polyfit(ns, sh, 1)
        model.setdefault("share", {})[d] = {"a": float(a), "b": float(b)}
        print("  %s: %d notes, kept share %.2f, threshold %.2f" % (d, len(yk), yk.mean(), best[1]), flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", nargs="+")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--save-path", default="", help="save here instead of over qc\\reduce_model.pkl (a candidate)")
    args = ap.parse_args()
    if any("testcache" in c.replace("\\", "/") for c in args.caches):
        sys.exit("never train on the library test songs")
    t0 = time.time()
    songs = load(args.caches)
    print("%d songs with human lower difficulties (%.0fs)" % (len(songs), time.time() - t0), flush=True)
    train = [s for s in songs if fold_of(s["key"]) != 0]
    test = [s for s in songs if fold_of(s["key"]) == 0]
    print("training on %d, scoring on %d never-seen songs" % (len(train), len(test)), flush=True)
    model = fit(train)
    print("%-7s %-6s %6s %6s %7s %6s %6s" % ("diff", "method", "F1", "count", "frets=", "lane=", "moves"))
    fret_rules, guard = {}, {}
    for d in DIFFS:
        rows = {"rules": [], "model": [], "hybrid": [], "guard": []}
        for s in test:
            if d not in s["lower"]:
                continue
            rows["rules"].append(score(rule_reduce(s, d), s["lower"][d]))
            rows["model"].append(score(model_reduce(s, d, model), s["lower"][d]))
            rows["hybrid"].append(score(model_reduce(s, d, model, rule_frets=True), s["lower"][d]))
            rows["guard"].append(score(model_reduce(s, d, model, calib=GUARD), s["lower"][d]))
        if rows["model"]:                       # frets: keep whichever of model / rules matches humans better
            fm, fh = np.array(rows["model"])[:, 2:].mean(), np.array(rows["hybrid"])[:, 2:].mean()
            fret_rules[d] = bool(fh > fm)
            mm, gg = np.array(rows["model"]), np.array(rows["guard"])
            off_m = np.mean((mm[:, 1] < 0.67) | (mm[:, 1] > 1.5))
            off_g = np.mean((gg[:, 1] < 0.67) | (gg[:, 1] > 1.5))
            if gg[:, 0].mean() >= mm[:, 0].mean() - 0.001 and off_g <= off_m:   # as good, and fewer songs way off
                guard[d] = GUARD
        for k, v in rows.items():
            if v:
                m = np.array(v)
                off = np.mean((m[:, 1] < 0.67) | (m[:, 1] > 1.5))
                print("%-7s %-6s %6.3f %6.2f %7.3f %6.3f %6.3f  count off by 1.5x+ on %4.1f%%  (%d songs)" % (
                    d, k, m[:, 0].mean(), np.median(m[:, 1]), m[:, 2].mean(), m[:, 3].mean(), m[:, 4].mean(),
                    100 * off, len(v)), flush=True)
    if args.save:
        print("training on all %d songs..." % len(songs), flush=True)
        final = fit(songs)
        final["info"]["held_out_songs"] = len(test)
        final["fret_rules"] = fret_rules
        final["calibrate"] = guard
        print("density guard on:", sorted(guard) or "none", flush=True)
        print("frets from the rules on:", [d for d, v in fret_rules.items() if v] or "none", flush=True)
        path = args.save_path or reduce.MODEL_PATH
        with open(path, "wb") as fh:
            pickle.dump(final, fh)
        print("saved", path, flush=True)


if __name__ == "__main__":
    sys.exit(main())
