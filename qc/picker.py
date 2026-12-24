"""Learned note picker: which detected sounds should become notes?

The charter first collects generous note *candidates* (every onset at a low threshold, plus pitched
notes the onset detector missed). A model trained on human-made charts then scores each candidate
from how it sounds and where it sits in the beat, and the confident ones become the chart's notes.
"""

import math
import os
import pickle

import numpy as np
import librosa

from .audio import SR
from .tempo import FINE_HOP, HOP, attack_envelope

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picker_model.pkl")
PARTS = ("guitar", "piano", "other", "bass", "beat", "vocals")
FEATURE_NAMES = [
    "s", "s_rel_05", "s_rel_1", "s_rank_song", "env_mix", "env_lead", "env_drums", "env_mix_rel", "lead_db",
    "lead_vs_mix_db", "bp_amp", "bp_active", "pitch", "d_beat", "d_8th", "d_16th", "d_trip", "beat_len",
    "gap_prev", "gap_next", "dens_1s", "dens_song", "src_pitch", "src_drum", "steady",
] + ["part_" + p for p in PARTS] + [
    # v2: repetition (riffs repeat every 1, 2 or 4 bars and humans chart them the same way), place in the
    # bar, density counted in beats, and how this candidate compares with its neighbours
    "rep_1bar", "rep_2bar", "rep_4bar", "rep_env_1bar", "rep_env_2bar", "pos_in_bar", "pos_in_beat",
    "dens_beat", "dens_song_beat", "s_rank_local", "lead_env_rel", "pitch_jump",
    # v3: extra candidates the model may ask for (see notes.find_candidates): a full-mix onset, a grid spot
    "src_mix", "src_grid",
]

_model = None


def load_model():
    global _model
    if _model is None and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as fh:
            _model = pickle.load(fh)
    return _model


# v4: what each separated instrument is doing at the candidate: how sharp its attack is (against its own
# loudest attacks in the song) and how loud it is against the full mix. Human charters chart the guitar
# (or whichever part they follow), so knowing which instrument made the sound matters.
STEMS = ("guitar", "bass", "piano", "other", "vocals", "drums")
STEM_NAMES = ["att_" + s for s in STEMS] + ["db_" + s for s in STEMS]


class StemInfo:
    """Per-song attack and loudness curves of each separated stem (at HOP steps, ~12 ms: cheap enough to
    run on six stems)."""

    def __init__(self, stems):
        from scipy.ndimage import maximum_filter1d
        mix = stems["mix"]
        self.mix_db = 20 * np.log10(librosa.feature.rms(y=mix, frame_length=2048, hop_length=HOP)[0] + 1e-9)
        self.att, self.db = {}, {}
        for name in STEMS:
            y = stems.get(name)
            if y is None:
                y = np.zeros_like(mix)
            S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
            env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S, ref=np.max), sr=SR, hop_length=HOP,
                                               lag=1, max_size=1)
            ref = float(np.percentile(env, 99)) if len(env) else 0.0
            # strongest attack within about +-20 ms, on the stem's own scale
            self.att[name] = maximum_filter1d(env / (ref if ref > 0 else 1.0), size=5)
            self.db[name] = 20 * np.log10(librosa.feature.rms(S=S, frame_length=2048, hop_length=HOP)[0] + 1e-9)


def stem_features(t, info):
    """The v4 columns (STEM_NAMES) for candidate times t."""
    t = np.asarray(t, dtype=float)
    out = np.zeros((len(t), len(STEM_NAMES)), dtype=np.float32)
    if not len(t):
        return out
    fr = np.round(t * SR / HOP).astype(int)
    for j, name in enumerate(STEMS):
        att, db = info.att[name], info.db[name]
        out[:, j] = np.clip(att[np.clip(fr, 0, len(att) - 1)], 0, 3)
        n = min(len(db), len(info.mix_db))
        f = np.clip(fr + 2, 0, n - 1)
        out[:, len(STEMS) + j] = np.clip(db[f] - info.mix_db[f], -60, 20)
    return out


# v4 also: how busy the pitch tracker is around the candidate. Fast solo runs (hammer-ons, pull-offs)
# have soft attacks but many quick pitch changes.
SOLO_NAMES = ["bp_rate_05", "bp_rate_1", "bp_span_1", "bp_amp_1"]


def all_feature_names():
    return FEATURE_NAMES + STEM_NAMES + SOLO_NAMES


def solo_features(t, bp_notes):
    """The SOLO_NAMES columns for candidate times t (bp_notes: pitch-tracker notes sorted by start)."""
    t = np.asarray(t, dtype=float)
    out = np.zeros((len(t), len(SOLO_NAMES)), dtype=np.float32)
    if not len(t) or not len(bp_notes):
        return out
    starts = bp_notes[:, 0]
    lo05, hi05 = np.searchsorted(starts, t - 0.25), np.searchsorted(starts, t + 0.25, side="right")
    lo1, hi1 = np.searchsorted(starts, t - 0.5), np.searchsorted(starts, t + 0.5, side="right")
    out[:, 0] = (hi05 - lo05) / 0.5
    out[:, 1] = (hi1 - lo1) / 1.0
    for i in range(len(t)):
        if hi1[i] > lo1[i]:
            seg = bp_notes[lo1[i]:hi1[i]]
            out[i, 2] = float(seg[:, 2].max() - seg[:, 2].min())
            out[i, 3] = float(seg[:, 3].mean())
    return out


class Context:
    """Per-song arrays shared by all candidates. stems (the separated stems and "mix") adds the v4
    per-instrument features."""

    def __init__(self, lead_audio, mix, drums, tm, source_at, steady, stems=None):
        self.stem_info = StemInfo(stems) if stems is not None else None
        self.stems = stems
        self.env_mix = attack_envelope(mix)
        self.env_lead = attack_envelope(lead_audio)
        self.env_drums = attack_envelope(drums)
        S_lead = np.abs(librosa.stft(lead_audio, n_fft=2048, hop_length=HOP))
        S_mix = np.abs(librosa.stft(mix, n_fft=2048, hop_length=HOP))
        self.lead_db = 20 * np.log10(librosa.feature.rms(S=S_lead, frame_length=2048, hop_length=HOP)[0] + 1e-9)
        self.mix_db = 20 * np.log10(librosa.feature.rms(S=S_mix, frame_length=2048, hop_length=HOP)[0] + 1e-9)
        self.lead_db_ref = float(np.percentile(self.lead_db, 95))
        self.tm, self.source_at, self.steady = tm, source_at, steady


def _peak(env, t, win=0.02):
    step = FINE_HOP / SR
    lo, hi = max(0, int((t - win) / step)), min(len(env), int((t + win) / step) + 1)
    return float(env[lo:hi].max()) if hi > lo else 0.0


def features(events, ctx, bp_notes):
    """One feature row per candidate event (events sorted by time)."""
    if not events:
        return np.zeros((0, len(FEATURE_NAMES)))
    t = np.array([e.t for e in events])
    s = np.array([e.s for e in events])
    order = np.argsort(s)
    s_rank = np.empty(len(s))
    s_rank[order] = np.linspace(0, 1, len(s))
    pos = ctx.tm.time_to_pos(t)
    blen = np.array([ctx.tm.beat_len(x) for x in t])
    starts = bp_notes[:, 0] if len(bp_notes) else np.zeros(0)
    dur = max(1.0, t[-1] - t[0])
    extra = _extra_features(events, ctx, t, s_rank, pos)
    env_mix_at = np.array([_peak(ctx.env_mix, x) for x in t])
    rows = []
    for i, e in enumerate(events):
        lo05, hi05 = np.searchsorted(t, e.t - 0.25), np.searchsorted(t, e.t + 0.25, side="right")
        lo1, hi1 = np.searchsorted(t, e.t - 0.5), np.searchsorted(t, e.t + 0.5, side="right")
        f = int(librosa.time_to_frames(e.t + 0.02, sr=SR, hop_length=HOP))
        f = min(max(f, 0), len(ctx.lead_db) - 1)
        fm = min(f, len(ctx.mix_db) - 1)
        em = env_mix_at[i]
        local_mix = float(np.median(env_mix_at[lo1:hi1])) if hi1 > lo1 else em
        if len(starts):
            near = np.where(np.abs(starts - e.t) <= 0.05)[0]
            bp_amp = float(bp_notes[near, 3].max()) if len(near) else 0.0
            bp_act = float(np.any((starts < e.t) & (bp_notes[:, 1] > e.t)))
        else:
            bp_amp = bp_act = 0.0
        p = pos[i]

        def dist(div):
            return abs(p * div - round(p * div)) / div

        part = ctx.source_at(e.t) if ctx.source_at else "guitar"
        rows.append([
            e.s, e.s / max(1e-6, s[lo05:hi05].max()), e.s / max(1e-6, s[lo1:hi1].max()), s_rank[i],
            em, _peak(ctx.env_lead, e.t), _peak(ctx.env_drums, e.t), em / max(1e-6, local_mix),
            ctx.lead_db[f] - ctx.lead_db_ref, ctx.lead_db[f] - ctx.mix_db[fm], bp_amp, bp_act,
            (e.pitch if e.pitch is not None and e.src != "drum" else 0.0),
            dist(1), dist(2), dist(4), dist(3), blen[i],
            min(2.0, e.t - t[i - 1]) if i > 0 else 2.0, min(2.0, t[i + 1] - e.t) if i + 1 < len(t) else 2.0,
            (hi1 - lo1) / 1.0, len(t) / dur, float(e.src == "pitch"), float(e.src == "drum"), float(ctx.steady),
        ] + [float(part == q) for q in PARTS] + list(extra[i])
            + [float(getattr(e, "origin", None) == "mix"),
               float(getattr(e, "origin", None) in ("grid", "cnn"))])      # not from an onset detector
    X = np.array(rows, dtype=np.float32)
    # v4 columns: per-instrument (zeros when no stems were given) and solo
    stem_cols = stem_features(t, ctx.stem_info) if ctx.stem_info is not None else \
        np.zeros((len(t), len(STEM_NAMES)), dtype=np.float32)
    return np.hstack([X, stem_cols, solo_features(t, bp_notes)])


def _extra_features(events, ctx, t, s_rank, pos):
    """The v2 features (see FEATURE_NAMES) for every candidate at once."""
    n = len(t)
    out = np.zeros((n, 12), dtype=np.float64)
    env_lead_at = np.array([_peak(ctx.env_lead, x) for x in t])
    lead_ref = float(np.percentile(env_lead_at, 90)) if n else 1.0

    def cand_near(p_target, tol=0.13):
        """Strength rank of the candidate closest to musical position p_target (0 if none within tol beats)."""
        j = np.searchsorted(pos, p_target)
        best = np.zeros(len(p_target))
        for k in (j - 1, j):
            ok = (k >= 0) & (k < n)
            kk = np.clip(k, 0, n - 1)
            hit = ok & (np.abs(pos[kk] - p_target) <= tol)
            best = np.maximum(best, np.where(hit, s_rank[kk], 0.0))
        return best

    def env_at(p_target):
        times = ctx.tm.pos_to_time(p_target)
        return np.array([_peak(ctx.env_lead, x) for x in times])

    for col, bars in ((0, 1), (1, 2), (2, 4)):
        out[:, col] = np.maximum(cand_near(pos - 4 * bars), cand_near(pos + 4 * bars))
    for col, bars in ((3, 1), (4, 2)):
        e = (env_at(pos - 4 * bars) + env_at(pos + 4 * bars)) / 2
        out[:, col] = e / np.maximum(1e-6, env_lead_at)
    out[:, 5] = np.mod(pos, 4.0)
    out[:, 6] = np.mod(pos, 1.0)
    span = max(1.0, pos[-1] - pos[0]) if n else 1.0
    for i in range(n):
        lo, hi = np.searchsorted(pos, pos[i] - 1.0), np.searchsorted(pos, pos[i] + 1.0, side="right")
        out[i, 7] = (hi - lo) / 2.0
        window = s_rank[max(0, i - 4): i + 5]
        out[i, 9] = float(np.mean(window <= s_rank[i]))
        prev = events[i - 1].pitch if i > 0 else None
        cur = events[i].pitch
        out[i, 11] = min(24.0, abs(cur - prev)) if cur is not None and prev is not None else -1.0
    out[:, 8] = n / span
    out[:, 10] = env_lead_at / max(1e-6, lead_ref)
    return out


def pick_net(events, prob, bp_notes, source_at, thr, attach_pitch, Event, gap=0.045):
    """The onset network's peaks as the notes, at the network's own times (they sit closer to where human
    charters put notes than the onset detectors' times do). Each peak takes what is known about the nearest
    candidate within gap seconds (pitch, strength, which part); a peak with none gets the pitch tracker's note."""
    import copy
    from scipy.ndimage import maximum_filter1d
    from .onsetnet import FPS
    pk = np.where((prob >= maximum_filter1d(prob, 5)) & (prob >= thr))[0]
    cand = sorted(events, key=lambda e: e.t)
    ct = np.array([e.t for e in cand])
    out = []
    for f in pk:
        t, p = f / FPS, float(prob[f])
        j = int(np.searchsorted(ct, t)) if len(ct) else 0
        near = [k for k in (j - 1, j) if 0 <= k < len(ct) and abs(ct[k] - t) <= gap]
        if near:
            k = min(near, key=lambda k: abs(ct[k] - t))
            e = copy.copy(cand[k])
            if e.end is not None:
                e.end = e.end + (t - e.t)
            e.t = float(t)
        else:
            e = Event(float(t), 0.0, origin="cnn")
            attach_pitch(e, bp_notes, source_at)
        e.s = float(max(e.s, 1e-3) * (0.5 + p))         # confident notes win later tie-breaks
        out.append(e)
    return out


def pick(events, ctx, bp_notes, threshold=None):
    """Keep the candidates the model believes a human would chart. Without a model, keep all."""
    model = load_model()
    if model is None or not events:
        return events
    X = features(events, ctx, bp_notes)
    if model.get("cols") is not None:                              # trained on a chosen set of columns
        X = X[:, model["cols"]]
    n = getattr(model["clf"], "n_features_in_", X.shape[1])
    n_cnn = len(onset_cnn_names()) if model.get("cnn") else 0
    n_base = n - n_cnn
    if X.shape[1] < n_base:                                        # no stems given: those columns read 0
        X = np.hstack([X, np.zeros((len(X), n_base - X.shape[1]), dtype=X.dtype)])
    X = X[:, :n_base]                                              # older models use the first n features
    if n_cnn:                                                      # the onset network's view (qc\onsetnet.py)
        X = np.hstack([X, cnn_features(events, ctx, model["cnn"]).astype(X.dtype)])
    prob = model["clf"].predict_proba(X)[:, 1]
    if model.get("clf2") is not None:                              # second look, with the neighbours' scores
        t = np.array([e.t for e in events])
        X2 = np.hstack([X, context_features(t, ctx.tm.time_to_pos(t), prob)])
        prob = model["clf2"].predict_proba(X2)[:, 1]
    rule = model.get("rule") or {"rule": "threshold"}
    if threshold is not None:                                      # an explicit setting wins
        mask = prob >= threshold
    elif rule["rule"] == "predicted" and model.get("count") is not None:
        t = np.array([e.t for e in events])
        mask = keep_top(prob, predicted_count(model["count"], X, prob, t))
    elif rule["rule"] == "count":
        mask = keep_count(prob, rule["alpha"])
    else:
        mask = prob >= model["threshold"]
    keep = []
    for e, p, k in zip(events, prob, mask):
        if k:
            e.s = float(max(e.s, 1e-3) * (0.5 + p))     # confident notes win later tie-breaks
            keep.append(e)
    return keep


CONTEXT_NAMES = ["p", "p_prev", "p_next", "p_max_half_beat", "p_rank_beat", "p_sum_beat", "p_1bar", "p_2bar",
                 "p_4bar", "p_song_mean", "p_sum_bar", "p_cluster_max"]


def context_features(t, pos, prob):
    """Second-stage features: each candidate's first-stage score next to its neighbours' scores, and the
    scores at the same spot one, two and four bars away (repeated riffs should be charted alike)."""
    n = len(t)
    out = np.zeros((n, len(CONTEXT_NAMES)), dtype=np.float64)
    if not n:
        return out
    order = np.argsort(pos)
    if np.any(np.diff(order) < 0):          # callers pass candidates in time order; keep it that way
        t, pos, prob = t[order], pos[order], prob[order]
    out[:, 0] = prob
    out[1:, 1] = prob[:-1]
    out[:-1, 2] = prob[1:]

    def near(p_target, tol=0.13):
        j = np.searchsorted(pos, p_target)
        best = np.zeros(len(p_target))
        for k in (j - 1, j):
            ok = (k >= 0) & (k < n)
            kk = np.clip(k, 0, n - 1)
            best = np.maximum(best, np.where(ok & (np.abs(pos[kk] - p_target) <= tol), prob[kk], 0.0))
        return best

    for col, bars in ((6, 1), (7, 2), (8, 4)):
        out[:, col] = np.maximum(near(pos - 4 * bars), near(pos + 4 * bars))
    out[:, 9] = prob.mean()
    for i in range(n):
        lo, hi = np.searchsorted(pos, pos[i] - 0.5), np.searchsorted(pos, pos[i] + 0.5, side="right")
        others = np.r_[prob[lo:i], prob[i + 1:hi]]
        out[i, 3] = others.max() if len(others) else 0.0
        lo1, hi1 = np.searchsorted(pos, pos[i] - 1.0), np.searchsorted(pos, pos[i] + 1.0, side="right")
        win = prob[lo1:hi1]
        out[i, 4] = float(np.mean(win <= prob[i]))
        out[i, 5] = float(win.sum())
        lo4, hi4 = np.searchsorted(pos, pos[i] - 2.0), np.searchsorted(pos, pos[i] + 2.0, side="right")
        out[i, 10] = float(prob[lo4:hi4].sum())
        lc, hc = np.searchsorted(t, t[i] - 0.045), np.searchsorted(t, t[i] + 0.045, side="right")
        out[i, 11] = float(prob[lc:hc].max() - prob[i])
    if np.any(np.diff(order) < 0):
        back = np.empty_like(order)
        back[order] = np.arange(n)
        out = out[back]
    return out


def song_summary(X, prob, t):
    """One row per song for the note-count model: the average of every candidate feature, how the
    picker's scores are spread, and how many candidates and expected notes per second."""
    X, prob, t = np.asarray(X, dtype=np.float64), np.asarray(prob, dtype=np.float64), np.asarray(t)
    n = len(prob)
    if not n:
        return np.zeros(X.shape[1] + 10)
    dur = max(1.0, float(t.max() - t.min()))
    return np.concatenate([X.mean(0), np.percentile(prob, [10, 25, 50, 75, 90]),
                           [prob.sum() / dur, n / dur, prob.mean(), (prob > 0.3).mean(), (prob > 0.5).mean()]])


def keep_top(prob, k):
    mask = np.zeros(len(prob), dtype=bool)
    if k > 0:
        mask[np.argsort(-np.asarray(prob), kind="stable")[:k]] = True
    return mask


def predicted_count(count_model, X, prob, t):
    """How many notes a human would chart in this song, from the note-count model (which predicts
    log(human notes / sum of the picker's scores))."""
    r = float(count_model.predict(song_summary(X, prob, t)[None])[0])
    return int(round(math.exp(max(-3.0, min(3.0, r))) * float(np.sum(prob))))


def keep_count(prob, alpha):
    """Keep the round(alpha * sum(prob)) most confident candidates: the model's own estimate of how many
    notes a human charted in this song, scaled by alpha."""
    prob = np.asarray(prob)
    k = int(round(alpha * float(prob.sum())))
    mask = np.zeros(len(prob), dtype=bool)
    if k > 0:
        mask[np.argsort(-prob, kind="stable")[:k]] = True
    return mask


def match_labels(cand_t, human_t, tol=0.06):
    """1 for candidates that line up (one-to-one, nearest first) with a human note within tol seconds."""
    lab = np.zeros(len(cand_t), dtype=np.int8)
    if not len(cand_t) or not len(human_t):
        return lab
    pairs = []
    for i, ct in enumerate(cand_t):
        j = int(np.searchsorted(human_t, ct))
        for k in (j - 1, j):
            if 0 <= k < len(human_t) and abs(human_t[k] - ct) <= tol:
                pairs.append((abs(human_t[k] - ct), i, k))
    used_c, used_h = set(), set()
    for _, i, k in sorted(pairs):
        if i in used_c or k in used_h:
            continue
        used_c.add(i)
        used_h.add(k)
        lab[i] = 1
    return lab


def onset_cnn_names():
    from . import onsetnet
    return onsetnet.CNN_NAMES


_memo = {}


def cnn_mel_prob(stems, states):
    """(log-mel, the onset network's score for every frame) for the song (qc\onsetnet.py). The last song's
    are kept, so the tempo step and the note step share them."""
    from . import onsetnet
    hit = _memo.get("last")
    if hit is not None and hit[0] is stems and hit[1] is states:
        return hit[2], hit[3]
    q = onsetnet.mel_frames(stems)
    prob = onsetnet.predict_q(onsetnet.load_nets(states), q)
    _memo["last"] = (stems, states, q, prob)
    return q, prob


def cnn_prob(stems, states):
    """The onset network's score for every frame of the song (qc\onsetnet.py)."""
    return cnn_mel_prob(stems, states)[1]


def cnn_features(events, ctx, states):
    from . import onsetnet
    t = np.array([e.t for e in events])
    prob = getattr(ctx, "cnn_prob", None)
    if prob is None:
        if getattr(ctx, "stems", None) is None:
            return np.zeros((len(t), len(onsetnet.CNN_NAMES)), dtype=np.float32)
        prob = cnn_prob(ctx.stems, states)
    return onsetnet.candidate_features(t, prob)


def save_model(clf, threshold, info, rule=None, clf2=None, cand=None, count=None, cols=None, cnn=None):
    """cand: the candidate settings (notes.SETTINGS keys such as cand_mix, cand_grid) the model was trained
    with; charting finds candidates the same way."""
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump({"clf": clf, "clf2": clf2, "threshold": float(threshold), "rule": rule or {"rule": "threshold"},
                     "features": FEATURE_NAMES, "context": CONTEXT_NAMES, "info": info, "cand": cand or {},
                     "count": count, "cols": cols, "cnn": cnn}, fh)


__all__ = ["Context", "features", "pick", "keep_count", "match_labels", "load_model", "save_model",
           "FEATURE_NAMES", "math"]
