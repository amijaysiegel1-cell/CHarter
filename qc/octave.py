"""Half time or double time: the tempo a human charter would use.

The beat tracker often locks onto the hi-hats (twice the felt tempo) or the half-time feel. That matters
in Clone Hero: hammer-ons come from how close notes are in beats (about 1/3 beat), so a chart at double
tempo has far fewer of them, and the beat lines scroll twice as dense. On 655 human-charted songs the
tracked tempo was the human's in 71%, double in 18% and half in 2%.

A small logistic model (tools\\octave_train.py) looks at the beat grid, the drums (where the kick, snare
and hats hit relative to the beats) and the onset network's note peaks (how they sit in the beat), and
says whether to halve, keep or double the tracked tempo.

The notes are still charted on the tracked grid (every setting and model was tuned on it); only then are
they written onto the human tempo (remap_notes), at exactly the same times. What changes in the game is the
beat lines and which notes are hammer-ons.
"""

import json
import os

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "octave_model.json")
FACTORS = (0.5, 1.0, 2.0)          # model classes: halve the tempo, keep it, double it
_model = None


def _flux(m):
    """(mel bands, frames) log-mel -> onset strength per frame."""
    d = np.diff(m, axis=1, prepend=m[:, :1])
    return np.maximum(d, 0).mean(0)


def _at(env, times, fps, w=2):
    f = np.clip(np.round(times * fps).astype(int), 0, len(env) - 1)
    return np.array([env[max(0, i - w):i + w + 1].max() for i in f])


def _acf(x, lag):
    x = x - x.mean()
    d = (x * x).sum()
    return float((x[lag:] * x[:-lag]).sum() / d) if d > 0 and len(x) > lag else 0.0


def features(q, prob, tm, steady):
    """q: uint8 log-mel (channels, mels, frames) as qc\\onsetnet.mel_frames makes it; prob: the network's
    frame scores; tm: the tracked tempo map. None if the song is too short to tell."""
    from . import onsetnet
    from scipy.ndimage import maximum_filter1d
    fps = onsetnet.FPS
    x = q.astype(np.float32) / onsetnet.Q_SCALE - onsetnet.Q_OFFSET          # (channels, mels, frames)
    drums = x[onsetnet.CHANNELS.index("drums")]
    kick, snare, hat = _flux(drums[:8]), _flux(drums[12:30]), _flux(drums[40:])
    mixf = _flux(x[onsetnet.CHANNELS.index("mix")])
    dur = q.shape[-1] / fps
    p0, p1 = np.ceil(tm.time_to_pos(1.0)), np.floor(tm.time_to_pos(dur - 1.0))
    if p1 - p0 < 16:
        return None
    beats = tm.pos_to_time(np.arange(p0, p1 + 1))
    halfs = tm.pos_to_time(np.arange(p0, p1) + 0.5)
    bpm = 60 / np.median(np.diff(beats))
    F = [np.log2(bpm), float(steady)]
    pk = np.where((prob >= maximum_filter1d(prob, 5)) & (prob >= 0.45))[0] / fps
    pos = tm.time_to_pos(pk)
    fr = pos % 1
    F += [len(pk) / max(1, len(beats)),                                  # notes per beat
          np.mean(np.minimum(fr, 1 - fr) < 0.08), np.mean(np.abs(fr - 0.5) < 0.08),
          np.mean(np.minimum(np.abs(fr - 0.25), np.abs(fr - 0.75)) < 0.06),
          np.mean(np.abs(pos * 3 % 1 - 0.5) > 0.4) - np.mean(np.minimum(fr, 1 - fr) < 0.08)]
    for env in (kick, snare, hat, mixf):
        b = _at(env, beats, fps)
        h = _at(env, halfs, fps)
        F += [h.mean() / max(1e-6, b.mean())] + [_acf(b, L) for L in (1, 2, 4, 8)]
        F += [b[0::2].mean() / max(1e-6, b[1::2].mean())]               # alternating strong/weak beats
    return np.array(F, np.float32)


def load_model():
    global _model
    if _model is None and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, encoding="utf-8") as fh:
            m = json.load(fh)
        _model = {k: np.array(v, dtype=np.float64) if isinstance(v, list) else v for k, v in m.items()}
    return _model


def predict(F, model=None):
    """Class probabilities [halve, keep, double] for one song's features."""
    m = model or load_model()
    z = (np.asarray(F, np.float64) - m["mean"]) / m["scale"]
    s = m["coef"] @ z + m["intercept"]
    e = np.exp(s - s.max())
    return e / e.sum()


def half_phase(tm, q):
    """Halving keeps every other beat: 0 = the even ones, 1 = the odd ones, whichever the drums hit harder.
    (On 119 songs where we had doubled the tempo, the drums picked the human's beats 92% of the time;
    always keeping the even ones, 79%.)"""
    from . import onsetnet
    fps = onsetnet.FPS
    x = q.astype(np.float32) / onsetnet.Q_SCALE - onsetnet.Q_OFFSET
    drums = x[onsetnet.CHANNELS.index("drums")]
    env = _flux(drums[:8]) + _flux(drums[12:30]) + _flux(drums[40:])        # kick + snare + hats
    p0, p1 = np.ceil(tm.time_to_pos(1.0)), np.floor(tm.time_to_pos(q.shape[-1] / fps - 1.0))
    pos = np.arange(p0, p1 + 1)
    if len(pos) < 8:
        return 0
    v = _at(env, tm.pos_to_time(pos), fps)
    return 0 if v[pos % 2 == 0].mean() >= v[pos % 2 == 1].mean() else 1


def rescale(tm, factor, phase=0):
    """The same beats at factor x the tempo (0.5 = half time: every other beat stays a beat, starting at
    beat `phase`)."""
    from .tempo import TempoMap
    out = TempoMap((tm.pos - phase) * factor, tm.time)
    out.steady = getattr(tm, "steady", False)
    return out


def apply(tm, q, prob, steady=False, log=None):
    """The tempo map a human would chart, as (tempo map, factor, phase): new beat = (old beat - phase) x
    factor. (tm, 1.0, 0) when the tracked tempo stays."""
    m = load_model()
    if m is None or prob is None or not len(prob):
        return tm, 1.0, 0
    F = features(q, prob, tm, steady)
    if F is None:
        return tm, 1.0, 0
    p = predict(F, m)
    k = int(np.argmax(p))
    factor = FACTORS[k]
    if factor == 1.0 or p[k] < float(m.get("min_prob", 0.0)):
        return tm, 1.0, 0
    phase = half_phase(tm, q) if factor < 1 else 0
    if log:
        log("Tempo: %s time feels right (%.0f -> %.0f BPM, %.0f%% sure)" % (
            "half" if factor < 1 else "double", tm.median_bpm(), tm.median_bpm() * factor, 100 * p[k]))
    return rescale(tm, factor, phase), factor, phase


def remap_notes(rows, factor, phase):
    """Track rows (beat, frets, held-until beat or None) from the tracked grid onto apply()'s tempo map."""
    if factor == 1.0 and not phase:
        return rows
    return [[(q - phase) * factor, frets, None if e is None else (e - phase) * factor] for q, frets, e in rows]


def remap_spans(spans, factor, phase):
    if factor == 1.0 and not phase:
        return spans
    return [((a - phase) * factor, (b - phase) * factor) for a, b in spans]


def for_song(tm, stems, steady=False, log=None):
    """apply() with the installed onset network's scores for these instruments (shared with the note step)."""
    from . import picker
    model = picker.load_model()
    if model is None or not model.get("cnn") or stems is None or load_model() is None:
        return tm, 1.0, 0
    q, prob = picker.cnn_mel_prob(stems, model["cnn"])
    return apply(tm, q, prob, steady, log)
