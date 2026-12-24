"""Developer tool: train the note picker on human-charted songs and measure it honestly.

    python tools\\learn.py extract <cache_dir> [<cache_dir> ...] [--workers 4]
    python tools\\learn.py train   <cache_dir> [<cache_dir> ...] [--save]

extract: for every song (<key>.json + <key>.npz + <key>.chart/.mid) computes note candidates, their
         features and whether a human charted a note there; saved as <key>_cand_v1.npz.
train:   5-fold cross-validation grouped by song (a song is never in both training and testing),
         reports per-song F1 against the human charts, then (--save) trains on everything and saves
         qc/picker_model.pkl.
"""

import argparse
import glob
import hashlib
import json
import os
import pickle
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import audio, chart, notes, onsetnet, picker, tempo  # noqa: E402
from qc import lead as leadmod  # noqa: E402

VERSION = "v4"          # bump when picker.features changes (v1 = the first 31 features, v2 = 43, v3 = 45,
                        # v4 = 61: + per-instrument and solo columns)


def variant_name(mix=0, grid=0, cnn=0.0):
    """Training sets are saved per candidate variant: v4 (the usual candidates), v4m (+ full-mix onsets),
    v4g4 (+ every 1/4-beat grid spot), v4mc10 (+ full-mix onsets + onset-network peaks >= 0.10)."""
    return VERSION + ("m" if mix else "") + ("g%d" % grid if grid else "") + ("c%02d" % round(cnn * 100) if cnn else "")


def variant_cand(name):
    """The notes.SETTINGS candidate settings of a variant name (see variant_name)."""
    import re
    rest = re.sub(r"^v\d+", "", name)
    mix = rest.startswith("m")
    g = re.search(r"g(\d+)", rest)
    c = re.search(r"c(\d+)", rest)
    return {"cand_mix": 1.0 if mix else 0.0, "cand_grid": float(g.group(1)) if g else 0.0,
            "cand_cnn": int(c.group(1)) / 100.0 if c else 0.0}
MIN_HUMAN_NOTES = 60
CNN_SOURCE = "v4m"      # the variant whose tools\cnn.py feats files hold each song's held-out network scores


def human_times(cache, key, meta):
    p = os.path.join(cache, key + ".chart")
    if os.path.exists(p):
        h = chart.read_chart(p)
    else:
        with open(os.path.join(cache, key + ".mid"), "rb") as fh:
            h = chart.read_midi(fh.read())
    ticks = sorted({t for t, lane, _ in h["tracks"]["Expert"]})
    # song.ini "delay" plays the audio later than the chart by that many milliseconds
    return np.array([h["to_sec"](t) for t in ticks]) - meta.get("delay", 0.0) / 1000.0


def extract_one(cache, key, variant=None):
    variant = variant or VERSION
    out = os.path.join(cache, "%s_cand_%s.npz" % (key, variant))
    if os.path.exists(out):
        return "cached"
    with open(os.path.join(cache, key + ".json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    ht = human_times(cache, key, meta)
    if len(ht) < MIN_HUMAN_NOTES:
        np.savez(out, skip=1)
        return "skipped (%d human notes)" % len(ht)
    stems = audio.load_stems(cache, key)
    duration = len(stems["mix"]) / audio.SR
    ld = leadmod.build_lead(stems, "auto")
    tm_path = os.path.join(cache, key + "_tm.pkl")
    if os.path.exists(tm_path):
        with open(tm_path, "rb") as fh:
            tm = pickle.load(fh)
    else:
        tm, _ = tempo.build_tempo_map(stems, duration)
        with open(tm_path, "wb") as fh:
            pickle.dump(tm, fh)
    tag = hashlib.sha1(repr(ld.segments).encode()).hexdigest()[:8]
    p_path = os.path.join(cache, "%s_lead%s_pitch.npy" % (key, tag))
    if os.path.exists(p_path):
        bp = np.load(p_path)
    else:
        import soundfile as sf
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            wav = os.path.join(td, "lead.wav")
            sf.write(wav, ld.pitch_audio, audio.SR)
            bp = notes.detect_pitches(wav, min_freq=30 if ld.has_bass else 55)
        np.save(p_path, bp)
    cfg = notes.candidate_cfg(dict(notes.SETTINGS, **variant_cand(variant)))
    cnn_prob = None
    if cfg.get("cand_cnn", 0) > 0:
        # the onset network's held-out scores for this song (tools\cnn.py feats, from the network that
        # never trained on it), so the network's candidates are as good here as on a new song
        cp = os.path.join(cache, "%s_cnn_%s.npz" % (key, CNN_SOURCE))
        if not os.path.exists(cp):
            return "no network scores (%s)" % os.path.basename(cp)
        cnn_prob = np.load(cp)["prob"].astype(np.float32)
    events, bp_used, _ = notes.find_candidates(ld.audio, stems["mix"], None, cfg, bp, ld.source_at, ld.has_bass,
                                               ld.parts, tm=tm, cnn_prob=cnn_prob)
    ctx = picker.Context(ld.audio, stems["mix"], stems["drums"], tm, ld.source_at, bool(getattr(tm, "steady", False)),
                         stems=stems)
    X = picker.features(events, ctx, bp_used)
    ct = np.array([e.t for e in events])
    y = picker.match_labels(ct, ht)
    if cnn_prob is not None:                    # the network columns for these candidates, for train --cnn
        np.savez(os.path.join(cache, "%s_cnn_%s.npz" % (key, variant)),
                 Xc=onsetnet.candidate_features(ct, cnn_prob), prob=cnn_prob.astype(np.float16))
    np.savez(out, X=X, y=y, t=ct, human=ht, name=meta.get("name", key), lead=leadmod.describe(ld.segments),
             genre=meta.get("genre", ""))
    return "ok: %d candidates, %d human notes, candidate recall %.2f" % (len(ct), len(ht), y.sum() / len(ht))


def stems_one(cache, key, variant):
    """Add the per-instrument (v4) columns for the candidates already saved for this variant."""
    src = os.path.join(cache, "%s_cand_%s.npz" % (key, variant))
    out = os.path.join(cache, "%s_stem_%s.npz" % (key, variant))
    if os.path.exists(out):
        return "cached"
    if not os.path.exists(src):
        return "no candidates"
    d = np.load(src, allow_pickle=True)
    if "skip" in d.files or len(d["X"]) == 0:
        return "skipped"
    stems = audio.load_stems(cache, key)
    Xs = picker.stem_features(d["t"], picker.StemInfo(stems))
    np.savez(out, Xs=Xs)
    return "ok: %d candidates" % len(Xs)


def _stem_worker(args):
    c, key, variant = args
    t = time.time()
    try:
        status = stems_one(c, key, variant)
    except Exception as e:                          # noqa: BLE001
        status = "failed: %r" % e
    return key, status, time.time() - t


def cmd_stems(args):
    keys = [(c, k, args.version) for c, k in song_keys(args.caches)]
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        for i, (key, status, dt) in enumerate(pool.imap_unordered(_stem_worker, keys)):
            print("[%d/%d] %s %s (%.0fs)" % (i + 1, len(keys), key[:20], status, dt), flush=True)


def song_keys(caches):
    out = []
    for c in caches:
        for j in sorted(glob.glob(os.path.join(c, "*.json"))):
            key = os.path.splitext(os.path.basename(j))[0]
            if audio.has_stems(c, key):
                out.append((c, key))
    return out


def _worker(args):
    c, key, variant = args
    t = time.time()
    try:
        status = extract_one(c, key, variant)
    except Exception as e:                          # noqa: BLE001
        status = "failed: %r" % e
    return key, status, time.time() - t


def cmd_extract(args):
    variant = variant_name(args.mix, args.grid, args.cnn)
    keys = [(c, k, variant) for c, k in song_keys(args.caches)]
    print("candidates:", variant, variant_cand(variant), flush=True)
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for i, (key, status, dt) in enumerate(pool.imap_unordered(_worker, keys)):
                print("[%d/%d] %s %s (%.0fs)" % (i + 1, len(keys), key[:20], status, dt), flush=True)
    else:
        for i, k in enumerate(keys):
            key, status, dt = _worker(k)
            print("[%d/%d] %s %s (%.0fs)" % (i + 1, len(keys), key[:20], status, dt), flush=True)


def load_sets(caches, version=None, stems=False, cnn=False):
    songs = []
    for c, key in song_keys(caches):
        p = os.path.join(c, "%s_cand_%s.npz" % (key, version or VERSION))
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        if "skip" in d.files or len(d["X"]) == 0:
            continue
        tm_path = os.path.join(c, key + "_tm.pkl")
        if not os.path.exists(tm_path):
            continue
        with open(tm_path, "rb") as fh:
            pos = pickle.load(fh).time_to_pos(d["t"])
        X = d["X"]
        if stems:
            sp = os.path.join(c, "%s_stem_%s.npz" % (key, version or VERSION))
            if not os.path.exists(sp):
                continue
            X = np.hstack([X, np.load(sp)["Xs"]])
        Xc = None
        if cnn:                                     # the onset network's view of each candidate (tools\cnn.py)
            cp = os.path.join(c, "%s_cnn_%s.npz" % (key, version or VERSION))
            if not os.path.exists(cp):
                continue
            Xc = np.load(cp)["Xc"]
        songs.append({"key": key, "X": X, "y": d["y"], "t": d["t"], "pos": pos, "human": d["human"], "Xc": Xc,
                      "name": str(d["name"]), "lead": str(d["lead"]), "genre": str(d["genre"])})
    return songs


def merge_close(t, prob, gap=0.045):
    """Candidates closer than gap seconds land on the same grid slot in the real chart: keep the most
    confident one of each cluster."""
    order = np.argsort(t)
    out = []
    for i in order:
        if out and t[i] - t[out[-1]] < gap:
            if prob[i] > prob[out[-1]]:
                out[-1] = i
            continue
        out.append(i)
    return np.array(out, dtype=int)


def song_f1(t, keep, human, prob=None):
    if prob is not None:
        idx = np.where(keep)[0]
        chosen = np.sort(t[idx[merge_close(t[idx], prob[idx])]]) if len(idx) else np.zeros(0)
    else:
        chosen = np.sort(t[keep])
    tp = int(picker.match_labels(chosen, human).sum())
    p, r = tp / max(1, len(chosen)), tp / max(1, len(human))
    return 2 * p * r / max(1e-9, p + r), p, r, len(chosen) / max(1, len(human))


def make_clf():
    from sklearn.ensemble import HistGradientBoostingClassifier
    # QC_CLF="iterations,leaves,min_leaf" tries a different model size
    it, leaves, min_leaf = (int(x) for x in os.environ.get("QC_CLF", "400,31,40").split(","))
    return HistGradientBoostingClassifier(max_iter=it, learning_rate=0.05, max_leaf_nodes=leaves,
                                          min_samples_leaf=min_leaf, l2_regularization=1.0, random_state=0)


def parse_cols(text):
    """ "0-44,57-60" -> [0, 1, ..., 44, 57, 58, 59, 60]"""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def make_count_model(name):
    """Song-level regressor for log(human notes / sum of the picker's scores)."""
    if name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(alpha=30.0))
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=12,
                                         l2_regularization=1.0, random_state=0)


def fit(songs, idx, X_of=None):
    """Train on the songs in idx; X_of(i) gives song i's feature rows (default: its first-stage features)."""
    X = np.concatenate([X_of(i) if X_of else songs[i]["X"] for i in idx])
    y = np.concatenate([songs[i]["y"] for i in idx])
    return make_clf().fit(X, y)


def proba(model, X):
    return model.predict_proba(X)[:, 1]


def stage2_X(s, p1):
    return np.hstack([s["X"], picker.context_features(s["t"], s["pos"], p1)])


def oof_stage1(songs, idx, folds, seed):
    """Out-of-fold first-stage scores for the songs in idx (each song scored by a model that never saw it)."""
    f = np.random.RandomState(seed).permutation(len(idx)) % folds
    out = {}
    for j in range(folds):
        a = [i for i, g in zip(idx, f) if g != j]
        m = fit(songs, a)
        for i, g in zip(idx, f):
            if g == j:
                out[i] = proba(m, songs[i]["X"])
    return out


def cmd_train(args):
    songs = load_sets(args.caches, args.version, args.stems, cnn=args.cnn is not None)
    cols = parse_cols(args.cols) if args.cols else None
    if args.first:
        cols = list(range(args.first))
    if cols is not None:
        for s in songs:
            s["X"] = s["X"][:, cols]
    if args.cnn is not None:
        for s in songs:
            s["X"] = np.hstack([s["X"], s["Xc"]])
    print("%d songs, %d candidates, %d human-matched" % (len(songs), sum(len(s["y"]) for s in songs),
                                                         sum(int(s["y"].sum()) for s in songs)))
    rng = np.random.RandomState(0)
    fold = rng.permutation(len(songs)) % args.folds
    oof = [None] * len(songs)
    for k in range(args.folds):
        tr = [i for i in range(len(songs)) if fold[i] != k]
        te = [i for i in range(len(songs)) if fold[i] == k]
        m1 = fit(songs, tr)
        if not args.stack:
            for i in te:
                oof[i] = proba(m1, songs[i]["X"])
            continue
        p1 = oof_stage1(songs, tr, 4, k + 1)               # inner CV: stage-1 scores for the training songs
        for i in te:
            p1[i] = proba(m1, songs[i]["X"])
        m2 = fit(songs, tr, lambda i: stage2_X(songs[i], p1[i]))
        for i in te:
            oof[i] = proba(m2, stage2_X(songs[i], p1[i]))
        print("  fold %d done" % (k + 1), flush=True)
    # Two ways to turn scores into notes: one confidence threshold for every song, or per song keep the
    # top K candidates where K = alpha * (sum of the scores) = alpha * the number of notes the model expects
    # a human charted there. The second adapts to how busy each song is.
    best = None
    for thr in np.arange(0.1, 0.71, 0.025):
        f = np.mean([song_f1(s["t"], oof[i] >= thr, s["human"], oof[i])[0] for i, s in enumerate(songs)])
        if best is None or f > best[1]:
            best = (thr, f)
    thr = best[0]
    best_c = None
    for alpha in np.arange(0.6, 1.61, 0.05):
        f = np.mean([song_f1(s["t"], picker.keep_count(oof[i], alpha), s["human"], oof[i])[0] for i, s in enumerate(songs)])
        if best_c is None or f > best_c[1]:
            best_c = (alpha, f)
    print("selection: threshold %.3f -> mean F1 %.3f | expected-count alpha %.2f -> mean F1 %.3f"
          % (best[0], best[1], best_c[0], best_c[1]))
    # how much a perfect guess of each song's note count would be worth: keep the top N candidates,
    # N = the human chart's note count (not usable for real, only to see what density costs)
    def top_n(p, n):
        keep = np.zeros(len(p), bool)
        keep[np.argsort(-p)[:n]] = True
        return keep
    oracle = np.mean([song_f1(s["t"], top_n(oof[i], len(s["human"])), s["human"], oof[i])[0]
                      for i, s in enumerate(songs)])
    print("if each song's note count were known: mean F1 %.3f" % oracle)
    if args.dump:                                   # held-out scores, for looking at errors afterwards
        with open(args.dump, "wb") as fh:
            pickle.dump([{"key": s["key"], "name": s["name"], "t": s["t"], "human": s["human"], "p": oof[i]}
                         for i, s in enumerate(songs)], fh)
    # a second model that predicts each song's note count from the whole song (cross-validated the
    # same way: it never sees the song it predicts)
    summ = np.array([picker.song_summary(s["X"], oof[i], s["t"]) for i, s in enumerate(songs)])
    target = np.array([np.log(len(s["human"]) / max(1e-6, float(oof[i].sum()))) for i, s in enumerate(songs)])
    best_p = None
    for name in ("ridge", "gbm"):
        r_hat = np.zeros(len(songs))
        for k in range(args.folds):
            tr, te = fold != k, fold == k
            r_hat[te] = make_count_model(name).fit(summ[tr], target[tr]).predict(summ[te])
        k_hat = [int(round(np.exp(np.clip(r, -3, 3)) * oof[i].sum())) for i, r in enumerate(r_hat)]
        f = np.mean([song_f1(s["t"], picker.keep_top(oof[i], k_hat[i]), s["human"], oof[i])[0]
                     for i, s in enumerate(songs)])
        print("predicted note counts (%s): mean F1 %.3f" % (name, f))
        if best_p is None or f > best_p[1]:
            best_p = (name, f, k_hat)
    rule = {"rule": "count", "alpha": float(best_c[0])} if best_c[1] > best[1] else {"rule": "threshold"}
    if best_p[1] > max(best[1], best_c[1]):
        rule = {"rule": "predicted", "model": best_p[0]}
    rows = []
    for i, s in enumerate(songs):
        if rule["rule"] == "predicted":
            keep = picker.keep_top(oof[i], best_p[2][i])
        elif rule["rule"] == "count":
            keep = picker.keep_count(oof[i], best_c[0])
        else:
            keep = oof[i] >= thr
        f1, p, r, dens = song_f1(s["t"], keep, s["human"], oof[i])
        ceiling = s["y"].sum() / len(s["human"])
        base = song_f1(s["t"], np.ones(len(s["t"]), bool), s["human"])[0]
        rows.append((s["name"][:44], f1, p, r, dens, ceiling, base, s["lead"][:30]))
    rows.sort(key=lambda r: r[1])
    if args.verbose:
        for r in rows:
            print("  %-44s F1 %.2f prec %.2f rec %.2f dens %.2f | candidate recall %.2f | %s" % (r[0], r[1], r[2], r[3], r[4], r[5], r[7]))
    f1s = np.array([r[1] for r in rows])
    print("held-out songs (%s): mean F1 %.3f  median %.3f  (25%% of songs below %.2f)  mean precision %.3f  "
          "recall %.3f  density %.2fx  candidate-recall ceiling %.3f"
          % (rule["rule"], f1s.mean(), np.median(f1s), np.percentile(f1s, 25), np.mean([r[2] for r in rows]),
             np.mean([r[3] for r in rows]), np.median([r[4] for r in rows]), np.mean([r[5] for r in rows])))
    if args.save:
        idx = list(range(len(songs)))
        clf = fit(songs, idx)
        clf2 = None
        if args.stack:
            p1 = oof_stage1(songs, idx, args.folds, 99)
            clf2 = fit(songs, idx, lambda i: stage2_X(songs[i], p1[i]))
        version = args.version or VERSION
        count = make_count_model(best_p[0]).fit(summ, target) if rule["rule"] == "predicted" else None
        uses_stems = bool(args.stems) or args.cnn is not None or (not version.startswith(("v1", "v2", "v3")) and
                                          any(45 <= c < 57 for c in (cols if cols is not None else range(61))))
        cnn_states = None
        if args.cnn:                                # the networks travel inside the model file
            import torch
            cnn_states = [{k: (v if isinstance(v, str) else v.numpy()) for k, v in torch.load(p, map_location="cpu").items()}
                          for p in args.cnn]
        picker.save_model(clf, thr, {"songs": len(songs), "cv_f1": float(f1s.mean()), "stack": bool(args.stack),
                                     "version": version, "stems": uses_stems}, rule, clf2,
                          cand=variant_cand(version), count=count, cols=cols, cnn=cnn_states)
        print("saved", picker.MODEL_PATH)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("caches", nargs="+")
    e.add_argument("--workers", type=int, default=1)
    e.add_argument("--mix", action="store_true", help="also take every onset in the full mix as a candidate")
    e.add_argument("--grid", type=int, default=0, help="also take every 1/N-beat grid spot as a candidate")
    e.add_argument("--cnn", type=float, default=0.0,
                   help="also take every onset-network peak at least this high (needs tools\\cnn.py feats)")
    t = sub.add_parser("train")
    t.add_argument("caches", nargs="+")
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--save", action="store_true")
    t.add_argument("--verbose", action="store_true")
    t.add_argument("--version", default=None, help="feature set to train on (default: the current one)")
    t.add_argument("--stack", action="store_true", help="add the second stage that looks at neighbours' scores")
    t.add_argument("--first", type=int, default=0, help="train on only the first N features (31 = the v1 set)")
    t.add_argument("--stems", action="store_true", help="add the per-instrument columns (run `stems` first)")
    t.add_argument("--dump", default="", help="save every song's held-out scores to this file")
    t.add_argument("--cols", default="", help="train on these feature columns only, e.g. 0-44,57-60")
    t.add_argument("--cnn", nargs="*", default=None,
                   help="add the onset network's columns (run tools\cnn.py feats first); the given .pt "
                        "networks are saved with the model and used when charting")
    m = sub.add_parser("stems", help="add per-instrument columns to an extracted variant")
    m.add_argument("caches", nargs="+")
    m.add_argument("--version", default=VERSION)
    m.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    {"extract": cmd_extract, "train": cmd_train, "stems": cmd_stems}[args.cmd](args)


if __name__ == "__main__":
    main()
