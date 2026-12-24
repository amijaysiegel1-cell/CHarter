"""Hard, Medium and Easy from the Expert chart, the way human charters make them.

Trained on human Clone Hero charts (tools\\reduce_train.py): for every Expert note, one model says whether a
human keeps it on each lower difficulty, and two more pick its frets there (lowest lane and chord size/top).
It only needs the Expert notes and their times, so it works on CHarter's own Expert charts and on edited ones.
Without qc\\reduce_model.pkl, CHarter uses its older rules (notes.reduce_difficulty).

Notes are [q (beats), frets tuple (-1 = open), sustain end in beats or None].
"""

import os
import pickle

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reduce_model.pkl")
LANES = {"Hard": 5, "Medium": 4, "Easy": 3}
EPS = 1e-3

KEEP_NAMES = ["on_beat", "on_8th", "on_16th", "triplet", "measure_pos", "downbeat", "half_note",
              "dq_prev", "dq_next", "dq_prev2", "dq_next2", "dt_prev", "dt_next",
              "dens_2beats", "dens_1s", "song_nps", "passage_sub", "on_coarse",
              "chord", "root", "top", "open", "sus_beats", "fret_dir", "fret_jump", "same_prev", "same_next",
              "beat_sec", "in_measure", "run_pos", "run_len"]
FRET_NAMES = ["root", "top", "chord", "open", "prev_root", "prev_top", "next_root", "win_min", "win_max",
              "win_rel", "fret_dir", "dq_prev", "dq_next", "on_beat", "sus_beats", "song_span"]


def _shape(frets):
    fr = [f for f in frets if f >= 0]
    if not fr:
        return -1, -1, 1, 1
    return min(fr), max(fr), len(fr), 0


def keep_features(q, t, frets, sus):
    """q, t: (n,) beats and seconds; frets: list of tuples; sus: (n,) held length in beats (0 = none)."""
    n = len(q)
    X = np.zeros((n, len(KEEP_NAMES)), np.float32)
    if n == 0:
        return X
    q = np.asarray(q, np.float64)
    t = np.asarray(t, np.float64)
    fr1 = (q % 1 + EPS) % 1
    X[:, 0] = fr1 < 2 * EPS
    X[:, 1] = ((q * 2) % 1 + EPS) % 1 < 2 * EPS
    X[:, 2] = ((q * 4) % 1 + EPS) % 1 < 2 * EPS
    X[:, 3] = (((q * 3) % 1 + EPS) % 1 < 2 * EPS) & (X[:, 0] == 0)
    X[:, 4] = (q % 4) / 4
    X[:, 5] = ((q % 4 + EPS) % 4) < 2 * EPS
    X[:, 6] = ((q % 2 + EPS) % 2) < 2 * EPS
    big = 8.0
    dq = np.diff(q)
    dt = np.diff(t)
    X[:, 7] = np.r_[big, np.minimum(dq, big)]
    X[:, 8] = np.r_[np.minimum(dq, big), big]
    X[:, 9] = np.r_[big, big, np.minimum(q[2:] - q[:-2], big)] if n > 2 else big
    X[:, 10] = np.r_[np.minimum(q[2:] - q[:-2], big), big, big] if n > 2 else big
    X[:, 11] = np.r_[4.0, np.minimum(dt, 4.0)]
    X[:, 12] = np.r_[np.minimum(dt, 4.0), 4.0]
    X[:, 13] = np.searchsorted(q, q + 2, "left") - np.searchsorted(q, q - 2, "left")
    X[:, 14] = np.searchsorted(t, t + 1, "left") - np.searchsorted(t, t - 1, "left")
    gaps = dt[dt < 2.0] if n > 1 else np.array([1.0])
    X[:, 15] = n / max(1.0, float(gaps.sum()))
    # the passage's subdivision: the smallest step between notes within 2 beats either side
    lo = np.searchsorted(q, q - 2, "left")
    hi = np.searchsorted(q, q + 2, "right")
    sub = np.full(n, 1.0)
    for i in range(n):
        seg = q[lo[i]:hi[i]]
        if len(seg) > 1:
            d = np.diff(seg)
            d = d[d > EPS]
            if len(d):
                sub[i] = float(d.min())
    X[:, 16] = np.minimum(sub, 4.0)
    X[:, 17] = ((q / np.maximum(2 * sub, 1 / 12) + EPS) % 1) < 2 * EPS
    sh = np.array([_shape(f) for f in frets], np.float32)
    X[:, 18] = sh[:, 2]
    X[:, 19] = sh[:, 0]
    X[:, 20] = sh[:, 1]
    X[:, 21] = sh[:, 3]
    X[:, 22] = np.minimum(np.asarray(sus, np.float64), 16)
    root = sh[:, 0]
    d = np.r_[0, np.diff(root)]
    X[:, 23] = np.sign(d)
    X[:, 24] = np.abs(d)
    same = np.array([frets[i] == frets[i - 1] for i in range(1, n)], np.float32)
    X[:, 25] = np.r_[0, same]
    X[:, 26] = np.r_[same, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = np.where(dq > EPS, dt / np.maximum(dq, EPS), np.nan)
    bs = np.r_[bs, bs[-1:]] if n > 1 else np.array([0.5])
    good = np.isfinite(bs)
    if good.any():
        bs = np.where(good, bs, np.interp(np.arange(n), np.where(good)[0], bs[good]))
    else:
        bs = np.full(n, 0.5)
    X[:, 27] = np.clip(bs, 0.1, 2.0)
    m = np.floor(q / 4 + EPS)
    _, inv, cnt = np.unique(m, return_inverse=True, return_counts=True)
    X[:, 28] = cnt[inv]
    # runs of evenly spaced notes (same step): position in the run and its length
    run_pos = np.zeros(n)
    run_len = np.ones(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and j > i - 1 and (j == i or abs((q[j + 1] - q[j]) - (q[j] - q[j - 1])) < EPS) \
                and q[j + 1] - q[j] <= 1 + EPS:
            j += 1
        run_pos[i:j + 1] = np.arange(j + 1 - i)
        run_len[i:j + 1] = j + 1 - i
        i = j + 1
    X[:, 29] = run_pos
    X[:, 30] = run_len
    return X


def fret_features(q, frets, sus):
    n = len(q)
    X = np.zeros((n, len(FRET_NAMES)), np.float32)
    if n == 0:
        return X
    q = np.asarray(q, np.float64)
    sh = np.array([_shape(f) for f in frets], np.float32)
    root, top = sh[:, 0], sh[:, 1]
    X[:, 0], X[:, 1], X[:, 2], X[:, 3] = root, top, sh[:, 2], sh[:, 3]
    X[:, 4] = np.r_[-2, root[:-1]]
    X[:, 5] = np.r_[-2, top[:-1]]
    X[:, 6] = np.r_[root[1:], -2]
    r = np.where(root < 0, np.nan, root)
    tp = np.where(top < 0, np.nan, top)
    for i in range(n):
        a, b = max(0, i - 4), min(n, i + 5)
        lo_, hi_ = np.nanmin(r[a:b]) if np.isfinite(r[a:b]).any() else 0, \
            np.nanmax(tp[a:b]) if np.isfinite(tp[a:b]).any() else 0
        X[i, 7], X[i, 8] = lo_, hi_
        X[i, 9] = (root[i] - lo_) / max(1.0, hi_ - lo_) if root[i] >= 0 else -1
    X[:, 10] = np.sign(np.r_[0, np.diff(root)])
    dq = np.diff(q)
    X[:, 11] = np.r_[8, np.minimum(dq, 8)]
    X[:, 12] = np.r_[np.minimum(dq, 8), 8]
    X[:, 13] = ((q % 1 + EPS) % 1) < 2 * EPS
    X[:, 14] = np.minimum(np.asarray(sus, np.float64), 16)
    fin = top[top >= 0]
    X[:, 15] = (fin.max() - root[root >= 0].min()) if len(fin) else 0
    return X


def rule_lane(f, lanes):
    """The old rules' lane for an Expert fret on a difficulty with `lanes` lanes."""
    return f if f < 0 or lanes >= 5 else int(np.floor(f * (lanes - 1) / 4 + 0.5))


def diff_features(Xf, lanes):
    """Fret features plus the rules' own lanes for this difficulty (the model learns corrections to them)."""
    r0 = np.array([rule_lane(int(r), lanes) if r >= 0 else -1 for r in Xf[:, 0]], np.float32)
    t0 = np.array([rule_lane(int(t), lanes) if t >= 0 else -1 for t in Xf[:, 1]], np.float32)
    return np.hstack([Xf, r0[:, None], t0[:, None], np.full((len(Xf), 1), lanes, np.float32)])


def target_shape(frets, lanes, exp_frets=None):
    """Human frets on a lower difficulty -> (root class, size class 0/1/2 = 1/2/3+ notes, top class).
    Root and top are stored as the change from the rules' lane (+2, so classes 0..4); 5 = open note."""
    fr = sorted(f for f in frets if 0 <= f <= 4)
    if not fr:
        return 5, 0, 2
    er = [f for f in (exp_frets or ()) if f >= 0]
    r0 = rule_lane(min(er), lanes) if er else fr[0]
    t0 = rule_lane(max(er), lanes) if er else fr[-1]
    return int(np.clip(fr[0] - r0, -2, 2)) + 2, min(2, len(fr) - 1), int(np.clip(fr[-1] - t0, -2, 2)) + 2


def build_frets(root, size, top, lanes, exp_frets=()):
    if root == 5:
        return (-1,)
    er = [f for f in exp_frets if f >= 0]
    if not er:                                        # Expert open note kept as a fretted one: rare
        er = [0]
    r = int(np.clip(rule_lane(min(er), lanes) + root - 2, 0, lanes - 1))
    if size == 0:
        return (r,)
    t = int(np.clip(rule_lane(max(er), lanes) + top - 2, 0, lanes - 1))
    if t <= r:
        t = r + 1
        if t >= lanes:
            r, t = lanes - 2, lanes - 1
    if size >= 2 and t - r >= 2:
        return (r, (r + t) // 2, t)
    return (r, t)


def rule_frets(f, diff):
    """The old rules' frets: Hard keeps up to 2-note chords, Medium and Easy single notes, lanes squeezed."""
    lanes = LANES[diff]
    if diff in ("Medium", "Easy"):
        f = f if len(f) == 1 else (f[0],)
    elif len(f) > 2:
        f = (f[0], f[-1])
    return tuple(sorted({rule_lane(x, lanes) for x in f}))


_model = None


def expected_share(times, model, diff):
    """The share of Expert notes human charters keep on `diff` for a song this dense (None if unknown)."""
    sh = (model.get("share") or {}).get(diff)
    if not sh or len(times) < 2:
        return None
    nps = len(times) / max(1.0, float(times[-1] - times[0]))
    return float(np.clip(sh["a"] + sh["b"] * np.log(nps), 0.05, 1.0))


def calibrate(keep, p, times, model, diff):
    """Song-level guard: when the per-note model keeps far fewer (or more) notes than humans keep in songs
    this dense, as on styles it saw little of, keep its top-scored notes up to the expected share."""
    lim = model.get("calibrate")
    if isinstance(lim, dict):                       # per difficulty, as tools\reduce_train.py chose
        lim = lim.get(diff)
    share = expected_share(times, model, diff) if lim else None
    if share is None:
        return keep
    n = len(p)
    lo, hi = int(lim[0] * share * n), int(np.ceil(lim[1] * share * n))
    if len(keep) < lo:
        return np.sort(np.argsort(-p, kind="stable")[:lo])
    if len(keep) > hi:
        return np.sort(np.argsort(-p, kind="stable")[:hi])
    return keep


def load_model():
    global _model
    if _model is None and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as fh:
            _model = pickle.load(fh)
    return _model


def reduce(expert, times, diff, model=None):
    """expert: [[q, frets, sus_end], ...] sorted; times: seconds of each note. -> notes for `diff`."""
    model = model or load_model()
    if model is None or diff not in model["keep"] or not expert:
        return None
    q = np.array([n[0] for n in expert], np.float64)
    frets = [tuple(n[1]) for n in expert]
    sus = np.array([(n[2] - n[0]) if n[2] is not None else 0.0 for n in expert])
    Xk = keep_features(q, times, frets, sus)
    m = model["keep"][diff]
    p = m["clf"].predict_proba(Xk)[:, 1]
    keep = np.where(p >= m["threshold"])[0]
    keep = calibrate(keep, p, times, model, diff)
    if not len(keep):
        return []
    lanes = LANES[diff]
    out = []
    f = model["frets"].get(diff)
    if f is None or model.get("fret_rules", {}).get(diff):   # the rules' frets scored better here
        for k in keep:
            out.append([expert[k][0], rule_frets(frets[k], diff), expert[k][2]])
        return out
    Xf = diff_features(fret_features(q, frets, sus)[keep], lanes)
    root = f["root"].predict(Xf)
    size = f["size"].predict(Xf)
    top = f["top"].predict(Xf)
    for k, r, s_, tp in zip(keep, root, size, top):
        out.append([expert[k][0], build_frets(int(r), int(s_), int(tp), lanes, frets[k]), expert[k][2]])
    return out


__all__ = ["reduce", "load_model", "calibrate", "expected_share", "keep_features", "fret_features", "target_shape", "build_frets", "rule_frets", "diff_features", "LANES",
           "MODEL_PATH"]
