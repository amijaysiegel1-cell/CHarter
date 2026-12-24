"""Learned frets and sustains: what a human charter would give each note.

A small recurrent network reads every note of the song in order. For each note it sees what the charted
part sounds like there (semitone spectra of the lead and of the whole mix, the drums, how loud and how
sharp each instrument is), how the note rings on over the next four beats, the pitch tracker's note, the
rhythm around it, and the frets the hand-written rules in notes.py chose. It predicts the note's fret
shape (one of the 31 fret combinations, or an open note), whether the hand moves up, down or stays from
the note before, and how long the note is held (a sustain). A Viterbi pass then picks the frets for the
whole song so that the shapes and the moves agree. Trained on human charts by tools\\frets.py; saved as
qc\\fret_model.pt. Without that file, notes.py keeps the rules' frets and sustains.
"""

import math
import os

import librosa
import numpy as np

from .audio import SR
from .tempo import HOP

MODEL_PATH = (os.environ.get("QC_FRET_MODEL")       # a candidate model, for scoring it before it's installed
              or os.path.join(os.path.dirname(os.path.abspath(__file__)), "fret_model.pt"))

# "rules": the hand-written chord model decides which notes are chords (it matches human charts more
# often), and the network picks the frets and shapes within that; "model": the network decides both.
CHORDS = os.environ.get("QC_FRET_CHORDS", "rules")

HOP2 = HOP * 2                     # ~23 ms frames
CQT_BINS = 84                      # C1 .. B7 in semitones
CQT_FMIN = 32.70319566257483       # C1
DRUM_BANDS = 16
WIN = (0.0, 0.12)                  # seconds after the note that describe its sound
SOURCES = ("guitar", "piano", "other", "bass", "vocals", "beat")
STEMS = ("guitar", "piano", "other", "bass", "vocals", "drums")
CHROMA_STEMS = ("bass", "vocals", "other")     # what else is playing: the bass line, the voice, the synths

N_SHAPES = 32                      # 0 = open note, 1..31 = bit mask of the frets (green = 1 .. orange = 16)
SHAPE_FRETS = [(-1,)] + [tuple(f for f in range(5) if s >> f & 1) for s in range(1, 32)]
SHAPE_ROOT = np.array([-1] + [min(fr) for fr in SHAPE_FRETS[1:]])
SHAPE_SIZE = np.array([1] + [len(fr) for fr in SHAPE_FRETS[1:]])
# direction of the move between two shapes (by their lowest fret, open below green): 0 down, 1 same, 2 up
MOVE = (np.sign(SHAPE_ROOT[None, :] - SHAPE_ROOT[:, None]) + 1).astype(np.int64)

# sustains: length classes in beats (class 0 = not held; a held note lasts at least half a beat)
SUS_EDGES = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0])
SUS_LEN = np.array([0.0, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0])     # the length each class stands for
N_SUS = len(SUS_LEN)
RING_STEPS = 16                    # how the note rings on: every quarter beat for four beats

N_LEAD = CQT_BINS + 1 + DRUM_BANDS + 8 + len(SOURCES) + 9           # the first columns (version f1)
N_STATIC = N_LEAD + CQT_BINS + 1 + 2 * len(STEMS) + 12 * len(CHROMA_STEMS) + 3 + 2 * RING_STEPS + 1
N_TIMING = 9
N_NEIGHBOUR = 10


def sus_class(beats):
    """Sustain length in beats -> class (0 = not held)."""
    return int(np.searchsorted(SUS_EDGES, beats, side="right"))


def shape_of(frets):
    """Fret tuple (as notes.py keeps them; -1 = open) -> shape number."""
    frets = [int(f) for f in frets]
    if not frets or min(frets) < 0:
        return 0
    return sum(1 << f for f in set(frets) if 0 <= f <= 4)


def _cqt_db(y):
    C = np.abs(librosa.cqt(np.asarray(y, dtype=np.float32), sr=SR, hop_length=HOP2, fmin=CQT_FMIN,
                           n_bins=CQT_BINS, bins_per_octave=12))
    return librosa.amplitude_to_db(C, ref=float(C.max()) + 1e-9, top_db=None).astype(np.float32)


class Sound:
    """What the model hears: semitone spectra of the charted part and of the whole mix, a coarse spectrum of
    the drums (each in dB below its loudest moment in the song), and per instrument stem how loud it is next
    to the mix, how sharply it attacks, and (bass, vocals, synths) which note names it plays."""

    def __init__(self, lead, drums, stems=None, tm=None):
        self.duration = len(lead) / SR
        self.tm = tm
        self.cqt = _cqt_db(lead)
        lead32 = np.asarray(lead, dtype=np.float32)
        self.lead_db = (20 * np.log10(librosa.feature.rms(y=lead32, frame_length=2048, hop_length=HOP2)[0] + 1e-6)
                        ).astype(np.float32)[None, :]
        self.lead_chroma = librosa.feature.chroma_stft(y=lead32, sr=SR, n_fft=4096, hop_length=HOP2).astype(np.float32)
        mel = librosa.feature.melspectrogram(y=np.asarray(drums, dtype=np.float32), sr=SR, n_fft=2048,
                                             hop_length=HOP2, n_mels=DRUM_BANDS, fmin=30, fmax=11000)
        self.drum = librosa.power_to_db(mel, ref=float(mel.max()) + 1e-12, top_db=None).astype(np.float32)
        self.has_stems = stems is not None and "mix" in stems
        if not self.has_stems:
            return
        n = self.cqt.shape[1]
        self.mix_cqt = _cqt_db(stems["mix"])
        mix_rms = librosa.feature.rms(y=stems["mix"], frame_length=2048, hop_length=HOP2)[0]
        self.rel = np.full((len(STEMS), n), -60.0, dtype=np.float32)
        self.attack = np.zeros((len(STEMS), n), dtype=np.float32)
        for i, name in enumerate(STEMS):
            y = stems.get(name)
            if y is None:
                continue
            r = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP2)[0]
            m = min(n, len(r), len(mix_rms))
            self.rel[i, :m] = 20 * np.log10((r[:m] + 1e-6) / (mix_rms[:m] + 1e-6))
            o = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP2)
            ref = float(np.percentile(o, 99.5)) or 1.0
            m = min(n, len(o))
            self.attack[i, :m] = np.clip(o[:m] / ref, 0, 2)
        self.chroma = []
        for name in CHROMA_STEMS:
            y = stems.get(name)
            c = np.zeros((12, n), dtype=np.float32)
            if y is not None:
                cc = librosa.feature.chroma_stft(y=y, sr=SR, n_fft=4096, hop_length=HOP2)
                m = min(n, cc.shape[1])
                c[:, :m] = cc[:, :m]
            self.chroma.append(c)

    def frames(self, M, t, w0, w1):
        n = M.shape[1]
        a = min(max(0, int((t + w0) * SR / HOP2)), n - 1)
        b = min(max(a + 1, int(round((t + w1) * SR / HOP2))), n)
        return M[:, a:b]

    def window(self, M, t):
        return self.frames(M, t, WIN[0], WIN[1]).mean(axis=1)


def static_features(events, probs, had_pitch, sound, source_at):
    """Per-note columns that don't depend on the neighbouring notes. Call after notes.assign_chords, so the
    rules' frets are on the events."""
    n = len(events)
    X = np.zeros((n, N_STATIC), dtype=np.float32)
    real = np.array([ev.pitch for ev, h in zip(events, had_pitch) if h and ev.pitch is not None], dtype=float)
    if not len(real):
        real = np.array([ev.pitch for ev in events if ev.pitch is not None and ev.src != "drum"] or [60.0])
    med = float(np.median(real))
    srt = np.sort(real)
    for k, ev in enumerate(events):
        spec = sound.window(sound.cqt, ev.t)
        peak = float(spec.max())
        X[k, :CQT_BINS] = np.clip((spec - peak + 60.0) / 60.0, 0, 1)        # the sound's shape across notes
        j = CQT_BINS
        X[k, j] = np.clip(peak / 60.0 + 1.0, 0, 1)                           # how loud the part is here
        j += 1
        X[k, j:j + DRUM_BANDS] = np.clip(sound.window(sound.drum, ev.t) / 80.0 + 1.0, 0, 1)
        j += DRUM_BANDS
        drum = ev.src == "drum"
        p = ev.pitch if (ev.pitch is not None and not drum) else med
        X[k, j] = float(bool(had_pitch[k]))
        X[k, j + 1] = np.clip((p - med) / 12.0, -3, 3)                       # pitch vs the song's middle
        X[k, j + 2] = np.searchsorted(srt, p) / len(srt)                     # ...and its rank in the song
        X[k, j + 3] = len(ev.pcs) / 4.0
        X[k, j + 4] = (ev.interval or 0) / 12.0
        X[k, j + 5] = float(drum and ev.pitch is not None and ev.pitch <= 20.0)      # kick
        X[k, j + 6] = float(drum and ev.pitch is not None and 20.0 < ev.pitch < 110.0)  # snare/clap
        X[k, j + 7] = float(drum and ev.pitch is not None and ev.pitch >= 110.0)     # hi-hat
        j += 8
        src = source_at(ev.t) if source_at is not None else "guitar"
        if src in SOURCES:
            X[k, j + SOURCES.index(src)] = 1.0
        j += len(SOURCES)
        shape = shape_of(ev.frets) if ev.frets else (0 if ev.open else 1 << max(0, min(4, ev.fret or 0)))
        for f in range(5):
            X[k, j + f] = float(shape >> f & 1)
        X[k, j + 5] = float(shape == 0)
        X[k, j + 6] = SHAPE_ROOT[shape] / 4.0
        X[k, j + 7] = float(probs[k]) if probs is not None and len(probs) > k else 0.0
        X[k, j + 8] = SHAPE_SIZE[shape] / 3.0
        j += 9
        if sound.has_stems:
            spec = sound.window(sound.mix_cqt, ev.t)
            peak = float(spec.max())
            X[k, j:j + CQT_BINS] = np.clip((spec - peak + 60.0) / 60.0, 0, 1)
            X[k, j + CQT_BINS] = np.clip(peak / 60.0 + 1.0, 0, 1)
            j += CQT_BINS + 1
            X[k, j:j + len(STEMS)] = np.clip((sound.window(sound.rel, ev.t) + 40.0) / 50.0, 0, 1)
            j += len(STEMS)
            X[k, j:j + len(STEMS)] = sound.frames(sound.attack, ev.t, -0.03, 0.05).max(axis=1) / 2.0
            j += len(STEMS)
            for c in sound.chroma:
                v = sound.window(c, ev.t)
                X[k, j:j + 12] = v / (v.max() + 1e-6)
                j += 12
        else:
            j += CQT_BINS + 1 + 2 * len(STEMS) + 12 * len(CHROMA_STEMS)
        X[k, j] = (ev.pitch / 127.0) if (ev.pitch is not None and not drum) else 0.0
        X[k, j + 1] = np.log2(np.clip((ev.end - ev.t) if ev.end is not None else 0.0, 0.03, 4.0)) / 4 + 0.5
        X[k, j + 2] = ev.t / max(1.0, sound.duration)
        j += 3
        if sound.tm is not None:
            # how the note rings on: the part's loudness (vs the attack) and whether the same notes are still
            # sounding (chroma vs the attack), every quarter beat for four beats; and the pitch tracker's
            # note length in beats
            onset = float(sound.frames(sound.lead_db, ev.t, 0.0, 0.10).max())
            c0 = sound.frames(sound.lead_chroma, ev.t, 0.02, 0.12).mean(axis=1)
            c0 = c0 / (np.linalg.norm(c0) + 1e-6)
            times = sound.tm.pos_to_time(ev.q + 0.25 * np.arange(1, RING_STEPS + 1))
            for i, tt in enumerate(np.atleast_1d(times)):
                db = float(sound.frames(sound.lead_db, float(tt), -0.03, 0.03).mean())
                X[k, j + i] = np.clip((db - onset) / 40.0 + 1.0, 0, 1.2)
                c = sound.frames(sound.lead_chroma, float(tt), -0.03, 0.03).mean(axis=1)
                X[k, j + RING_STEPS + i] = float(c0 @ c) / (np.linalg.norm(c) + 1e-6)
            if ev.end is not None:
                beats = float(sound.tm.time_to_pos(ev.end) - ev.q)
                X[k, j + 2 * RING_STEPS] = np.log2(np.clip(beats, 1 / 8, 16)) / 4 + 0.75
    return X


def neighbour_features(X):
    """How each note's sound differs from the notes just before and after it (recomputed when notes are
    dropped): spectrum similarity, and how far the spectrum's centre and loudest semitone move."""
    n = len(X)
    F = np.zeros((n, N_NEIGHBOUR), dtype=np.float32)
    if n < 2:
        return F
    lead = X[:, :CQT_BINS].astype(np.float32)
    mix = X[:, N_LEAD:N_LEAD + CQT_BINS].astype(np.float32)
    bins = np.arange(CQT_BINS, dtype=np.float32)

    def unit(M):
        return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-6)

    lu, mu = unit(lead), unit(mix)
    w = lead ** 4
    centre = (w * bins).sum(axis=1) / (w.sum(axis=1) + 1e-6)
    top = lead.argmax(axis=1).astype(np.float32)
    pitch = X[:, CQT_BINS + 1 + DRUM_BANDS + 1].astype(np.float32)       # pitch vs the song's middle
    for c, (a, b) in enumerate(((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None)))):
        # c = 0: this note vs the one before; c = 1: vs the one after
        F[a, 5 * c] = (lu[a] * lu[b]).sum(axis=1)
        F[a, 5 * c + 1] = (mu[a] * mu[b]).sum(axis=1)
        F[a, 5 * c + 2] = np.clip((centre[a] - centre[b]) / 12.0, -2, 2)
        F[a, 5 * c + 3] = np.clip((top[a] - top[b]) / 12.0, -2, 2)
        F[a, 5 * c + 4] = np.clip(pitch[a] - pitch[b], -2, 2)
    return F


def inputs(X, q, t):
    """The network's input rows: the static columns, the rhythm columns and the neighbour columns."""
    return np.hstack([X, timing_features(q, t), neighbour_features(X)])


def timing_features(q, t):
    """Per-note rhythm columns (from beat positions q and times t); recomputed when notes are dropped."""
    q = np.asarray(q, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n = len(q)
    F = np.zeros((n, N_TIMING), dtype=np.float32)
    if not n:
        return F
    gp = np.r_[8.0, np.diff(q)]
    gn = np.r_[np.diff(q), 8.0]
    dp = np.r_[4.0, np.diff(t)]
    dn = np.r_[np.diff(t), 4.0]
    F[:, 0] = np.log2(np.clip(gp, 1 / 16, 16)) / 4
    F[:, 1] = np.log2(np.clip(gn, 1 / 16, 16)) / 4
    F[:, 2] = np.log2(np.clip(dp, 0.03, 4)) / 4
    F[:, 3] = np.log2(np.clip(dn, 0.03, 4)) / 4
    on_beat = np.abs(q - np.round(q)) < 1e-3
    F[:, 4] = on_beat
    F[:, 5] = np.abs(q * 2 - np.round(q * 2)) < 1e-3
    F[:, 6] = np.abs(q * 4 - np.round(q * 4)) < 1e-3
    F[:, 7] = (np.abs(q * 3 - np.round(q * 3)) < 1e-3) & ~on_beat
    F[:, 8] = np.mod(q, 4.0) / 4.0
    return F


def decode(logp_shape, logp_move, w_move=1.0):
    """The most likely fret shapes for the whole sequence: each note's shape score plus w_move times the
    score of the move (down/same/up) it makes from the previous note."""
    n = len(logp_shape)
    if not n:
        return np.zeros(0, dtype=np.int64)
    score = logp_shape[0].astype(np.float64)
    back = np.zeros((n, N_SHAPES), dtype=np.int64)
    cols = np.arange(N_SHAPES)
    for k in range(1, n):
        tot = score[:, None] + w_move * logp_move[k][MOVE]
        back[k] = tot.argmax(axis=0)
        score = tot[back[k], cols] + logp_shape[k]
    path = np.zeros(n, dtype=np.int64)
    path[-1] = int(score.argmax())
    for k in range(n - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return path


# ---------------------------------------------------------------- the network

try:
    import torch
    from torch import nn

    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

    class FretNet(nn.Module):
        """Per-note layers, a two-way GRU along the song, and optionally (attn = number of heads) a
        self-attention layer, so a note can look at similar-sounding notes anywhere in the song."""

        def __init__(self, n_in, hidden=128, layers=2, dropout=0.25, attn=0):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, hidden), nn.GELU())
            self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                              dropout=dropout if layers > 1 else 0.0)
            self.attn = nn.MultiheadAttention(2 * hidden, attn, dropout=dropout, batch_first=True) if attn else None
            self.norm = nn.LayerNorm(2 * hidden) if attn else None
            self.drop = nn.Dropout(dropout)
            self.shape = nn.Linear(2 * hidden, N_SHAPES)
            self.move = nn.Linear(2 * hidden, 3)
            self.sus = nn.Linear(2 * hidden, N_SUS)

        def forward(self, x, lengths=None):
            h = self.inp(x)
            if lengths is not None:                  # padded batch: padding must not leak into the GRU
                packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
                h, _ = pad_packed_sequence(self.gru(packed)[0], batch_first=True, total_length=x.shape[1])
            else:
                h, _ = self.gru(h)
            if self.attn is not None:
                pad = None
                if lengths is not None:
                    pad = torch.arange(x.shape[1], device=x.device)[None, :] >= lengths.to(x.device)[:, None]
                a, _ = self.attn(h, h, h, key_padding_mask=pad, need_weights=False)
                h = self.norm(h + a)
            h = self.drop(h)
            return self.shape(h), self.move(h), self.sus(h)
except ImportError:                     # torch is only needed to train or use the model
    torch = None

_MODEL = {}


def load_model(path=None):
    path = path or MODEL_PATH
    if not path:
        return None
    if path in _MODEL:
        return _MODEL[path]
    model = None
    if torch is not None and os.path.exists(path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        nets = []
        for state in d.get("states") or [d["state"]]:          # several: an ensemble, averaged
            net = FretNet(d["n_in"], d["hidden"], d["layers"], 0.0, d.get("attn", 0))
            net.load_state_dict(state)
            net.eval()
            nets.append(net)
        model = dict(d, nets=nets)
    _MODEL[path] = model
    return model


def predict_logp(model, X, device=None):
    """(log P(shape), log P(move), log P(sustain class)) per note, for one song's input rows X (see inputs).
    With several networks, their probabilities are averaged."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(((X - model["mu"]) / model["sd"]).astype(np.float32))[None].to(dev)
    out = None
    nets = model.get("nets") or [model["net"]]
    with torch.no_grad():
        for net in nets:
            net.to(dev)
            p = [torch.softmax(o[0], -1) for o in net(x)]
            out = p if out is None else [a + b for a, b in zip(out, p)]
    return tuple(torch.log(o / len(nets) + 1e-9).cpu().numpy() for o in out)


def sustain_beats(logp_sus, q, bias=0.0):
    """Held length in beats per note (0 = not held), from the sustain head: the most likely class (bias
    added to the "not held" class's log-probability), trimmed to end a quarter beat before the next note."""
    lp = logp_sus.copy()
    lp[:, 0] += bias
    beats = SUS_LEN[lp.argmax(axis=1)].astype(float)
    q = np.asarray(q, dtype=float)
    room = np.r_[np.diff(q), np.inf] - 0.25
    beats = np.minimum(beats, room)
    beats[beats < 0.5] = 0.0
    return beats


def placer(lead, drums, source_at, stems=None, tm=None, path=None, sustains=True):
    """The hook notes.place_frets calls with (events, chord_probs, had_pitch), or None without a model.
    It sets each event's frets, and (sustains) ev.sus_beats, the held length notes.assign_sustains uses."""
    model = load_model(path)
    if model is None:
        return None

    def place(events, probs, had_pitch):
        sound = Sound(lead, drums, stems, tm)
        q = [ev.q for ev in events]
        X = inputs(static_features(events, probs, had_pitch, sound, source_at), q, [ev.t for ev in events])
        ls, lm, lsus = predict_logp(model, X)
        if CHORDS == "rules":
            chord = np.array([len(ev.frets) > 1 for ev in events])
            ls = np.where(chord[:, None] == (SHAPE_SIZE > 1)[None, :], ls, -1e9)
        for ev, s in zip(events, decode(ls, lm, model.get("w_move", 1.0))):
            ev.frets = SHAPE_FRETS[s]
            ev.open = s == 0
            ev.fret = max(0, int(SHAPE_ROOT[s]))
        if sustains and model.get("sustains", False) and tm is not None:
            for ev, b in zip(events, sustain_beats(lsus, q, model.get("sus_bias", 0.0))):
                ev.sus_beats = float(b)

    return place
