"""Hammer-ons and pull-offs, as a human charter would place them.

Clone Hero makes a note a hammer-on by itself when it is a single note on a new fret within about 1/3 beat
of the previous note. Human charters go further: across 2,270 charts 32% of Expert notes are hammer-ons
or taps, against 25% from that rule alone (they force 11% on and 4% off). And the rule counts in beats,
so a chart at double the felt tempo gets almost none.

A model trained on human charts (tools\\hopo_train.py) decides from timing in seconds, fret movement and
held notes whether a human would make each note a hammer-on. Where Clone Hero's own rule disagrees, the
chart gets a forced flag (N 5), so the game plays exactly what the model chose.
"""

import os
import pickle

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hopo_model.pkl")
DIFF_INDEX = {"Expert": 0, "Hard": 1, "Medium": 2, "Easy": 3}
FEATURE_NAMES = ["gap_prev", "gap_next", "gap_prev2", "gap_rel", "n_frets", "prev_n", "same_fret", "in_prev",
                 "d_fret", "abs_d", "next_d", "same_dir", "held_prev", "held_len", "open", "prev_open",
                 "dens_1s", "run", "diff"]
BEAT_FEATURES = ["gap_b", "gap_b_next", "phase16", "phase8", "natural", "beat_s"]
_model = None


def natural(ticks, frets, threshold):
    """Clone Hero's own hammer-ons: a single note within `threshold` ticks after a note it isn't part of."""
    out = np.zeros(len(ticks), dtype=bool)
    for i in range(1, len(ticks)):
        fs = frets[i]
        out[i] = len(fs) == 1 and ticks[i] - ticks[i - 1] <= threshold and next(iter(fs)) not in frets[i - 1]
    return out


def features(times, frets, held_until, diff="Expert", beats=None):
    """Per note of one track: times (s), frets (sets; -1 = open), held_until (s or None) -> (notes, features).
    beats: the notes' positions in beats, to add where they sit in the beat grid (BEAT_FEATURES)."""
    n = len(times)
    t = np.asarray(times, dtype=float)
    X = np.zeros((n, len(FEATURE_NAMES)), np.float32)
    if n == 0:
        return X if beats is None else np.zeros((0, len(FEATURE_NAMES) + len(BEAT_FEATURES)), np.float32)
    gap_prev = np.r_[9.0, np.diff(t)]
    gap_next = np.r_[np.diff(t), 9.0]
    gap_prev2 = np.r_[9.0, 9.0, np.diff(t)[:-1]] if n > 1 else np.array([9.0])
    lo = np.array([min(f) for f in frets], dtype=float)
    nf = np.array([len(f) for f in frets], dtype=float)
    d = np.r_[0.0, np.diff(lo)]
    nd = np.r_[d[1:], 0.0]
    # local typical spacing (median gap within +-2 s), so "fast" is relative to the song too
    left = np.searchsorted(t, t - 2.0)
    right = np.searchsorted(t, t + 2.0)
    run = np.zeros(n)
    for i in range(1, n):
        run[i] = run[i - 1] + 1 if gap_prev[i] < 0.2 else 0
    for i in range(n):
        g = gap_prev[max(1, left[i]):max(1, right[i])]
        med = float(np.median(g)) if len(g) else 1.0
        held = held_until[i - 1] if i > 0 else None
        X[i] = [min(gap_prev[i], 9.0), min(gap_next[i], 9.0), min(gap_prev2[i], 9.0),
                min(gap_prev[i] / max(med, 1e-3), 20.0), nf[i], nf[i - 1] if i else 0,
                float(i > 0 and nf[i] == 1 and next(iter(frets[i])) in frets[i - 1]),
                float(i > 0 and frets[i] <= frets[i - 1]), d[i], abs(d[i]), nd[i],
                float(np.sign(d[i]) == np.sign(nd[i]) and d[i] != 0),
                (held - t[i]) if held is not None else -1.0,
                (held_until[i] - t[i]) if held_until[i] is not None else 0.0,
                float(-1 in frets[i]), float(i > 0 and -1 in frets[i - 1]),
                (right[i] - left[i]) / 4.0, min(run[i], 16), DIFF_INDEX.get(diff, 0)]
    if beats is None:
        return X
    b = np.asarray(beats, dtype=float)
    gb = np.r_[9.0, np.diff(b)]
    gbn = np.r_[np.diff(b), 9.0]
    fr = b % 1
    p16 = np.abs(b * 4 - np.round(b * 4))
    nat = natural(np.round(b * 192).astype(int), [frozenset(f) for f in frets], 65)
    beat_s = np.where(gb > 1e-6, gap_prev / np.maximum(gb, 1e-6), 0.5)
    B = np.stack([np.minimum(gb, 9.0), np.minimum(gbn, 9.0), p16, np.minimum(fr, 1 - fr),
                  nat.astype(float), np.clip(beat_s, 0, 3)], axis=1).astype(np.float32)
    return np.concatenate([X, B], axis=1)


def load_model():
    global _model
    if _model is None and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as fh:
            _model = pickle.load(fh)
    return _model


def wanted(rows, tm, diff="Expert", model=None, threshold=None):
    """For track rows (beat, frets, held-until beat or None): would a human make each a hammer-on? (bools)"""
    m = model or load_model()
    if m is None or not rows:
        return None
    times = [float(tm.pos_to_time(q)) for q, _, _ in rows]
    frets = [frozenset(f) for _, f, _ in rows]
    held = [float(tm.pos_to_time(e)) if e is not None else None for _, _, e in rows]
    beats = [q for q, _, _ in rows] if m.get("beats") else None
    p = m["model"].predict_proba(features(times, frets, held, diff, beats))[:, 1]
    return p >= (threshold if threshold is not None else m.get("threshold", 0.5))


def forced_flags(tracks, tm, res, model=None, threshold=None, diffs=("Expert", "Hard", "Medium", "Easy")):
    """{difficulty: set of row indices that need Clone Hero's forced flag (N 5)} so each note is a
    hammer-on exactly when the model says. Empty when there is no model."""
    out = {}
    for d in diffs:
        rows = tracks.get(d) or []
        want = wanted(rows, tm, d, model, threshold)
        if want is None:
            continue
        ticks = [int(round(q * res)) for q, _, _ in rows]
        nat = natural(ticks, [frozenset(f) for _, f, _ in rows], res * 65 / 192)
        out[d] = {i for i in range(len(rows)) if want[i] != nat[i]}
    return out


def played(rows, res, flags):
    """Which notes Clone Hero plays as hammer-ons: its own rule, flipped where flagged."""
    ticks = [int(round(q * res)) for q, _, _ in rows]
    nat = natural(ticks, [frozenset(f) for _, f, _ in rows], res * 65 / 192)
    return np.array([n != (i in flags) for i, n in enumerate(nat)], dtype=bool)
