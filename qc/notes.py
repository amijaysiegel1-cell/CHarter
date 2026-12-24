"""Finding the notes and turning them into a 5-fret chart for each difficulty.

Rhythm comes from onsets in the lead stem; pitch comes from Basic Pitch. Pitches become frets by
their relative contour inside each short phrase (higher = further right), the way human charters
place notes, rather than by absolute pitch.
"""

import bisect
import math
import os

import numpy as np
import librosa

from .audio import SR
from .tempo import FINE_HOP, HOP, attack_envelope

# Tunable settings (found by comparing against human-made charts)
SETTINGS = {
    "onset_delta": 0.05,      # higher = fewer, stronger onsets
    "gate_db": 25.0,          # ignore onsets this far below the stem's loud parts
    "bleed_db": -22.0,        # ignore onsets where the stem is this much quieter than the full mix
    "onset_shift": -0.05,     # seconds added to every onset time (timing correction)
    "onset_shift_beat": -0.03,  # ...for 808s + drums, whose sharp hits are detected with less delay
    "snap_tol": 0.04,         # snap notes to the beat grid only when they're this close to it (seconds)
    "snap_tol_steady": 0.045, # ...and this close for programmed beats (808s + drums on a machine-steady tempo)
    "refine_win": 0.12,       # move each note onto the sharpest attack within this many seconds (0 = off)
    "refine_win_beat": 0.03,  # ...in beat (808s + drums) sections
    "refine_src": 1.0,        # ...found in: 1 the full mix, 2 the charted part, 3 both
    "refine_shift": -0.01,    # seconds added after moving (the attack curve peaks slightly after the hit)
    "kick_hz": 700.0,         # beat sections: drum hits darker than this count as kicks
    "hat_hz": 3500.0,         # ...brighter than this as hi-hats/cymbals, in between as snares
    "clap_strength": 0.8,     # beat sections: bright hits at least this strong are claps/snares, not hi-hats
    "drum_rel": 1.0,          # beat sections: hats/claps placed relative to the 808 line (0 = by sound only)
    "hat_grid": 1.0,        # beat sections: keep hi-hats only on every this-many beats (0 = keep all)
    "bp_extra_amp": 0.65,     # Basic Pitch notes this strong become notes even without an onset
    "salience_rel": 0.0,      # drop notes weaker than this fraction of the strongest nearby note
    "salience_win": 0.4,      # ...within this many seconds either side
    "expert_min_gap": 0.08,   # seconds between Expert notes
    "hard_gap": 0.16,
    "medium_gap": 0.25,
    "easy_gap": 0.34,
    "learned_reduce": 1.0,    # Hard/Medium/Easy from the model trained on human charts (qc\reduce.py), else rules
    "chord_threshold": 0.45,  # chord model probability needed to make a note a chord
    "reg_gamma": 2.0,         # >1 sits phrases lower on the neck (human charts favour green/red)
    "open_pct": 8.0,          # notes in the lowest this-% of the song's range become open notes (0 = none)
    "open_run": 0.0,          # 1 = a low note becomes open only next to another low note (a chug run)
    "picker": 1.0,            # 1 = choose notes with the model learned from human charts (if present)
    "pick_threshold": 0.0,    # model confidence needed to keep a note (0 = the trained default)
    # 2026-12-20: the onset network's own peaks beat the picker's choice among candidates on 638 held-out
    # training songs (0.784 vs 0.777; hip-hop 0.708 vs 0.697) and on the 25 library songs (0.775 vs 0.772)
    "net_pick": 1.0,          # 1 = the notes are the onset network's peaks (at its times); 0 = the picker chooses
    "net_pick_thr": 0.45,     # ...peaks at least this likely
    "learned_hopo": 0.0,      # 1 = hammer-ons where a human would put them (qc\hopo.py: forced flags)
    "learned_octave": 0.0,    # 1 = halve/double the tracked tempo when the model says a human would (qc\octave.py)
    "cand_delta": 0.02,       # candidate pass: onset threshold (low, so few real notes are missed)
    "cand_bp_amp": 0.3,       # candidate pass: pitch-tracker notes this strong count without an onset
    "cand_mix": 0.0,          # candidate pass: 1 = also every onset heard in the full mix (set by the model)
    "cand_cnn": 0.0,          # candidate pass: also every peak of the onset network at least this high (model)
    "cand_grid": 0.0,         # candidate pass: N = also every 1/N-beat grid spot (set by the model; 0 = off)
    "sustain_model": 1.0,     # 1 = sustains from that model too (0 = by the pitch tracker's note lengths)
    "groove_fill": 1.0,       # 1 = add 8th/half-note fills where a looping part is charted one note per beat
    "fret_model": 1.0,        # 1 = frets from the model learned from human charts (qc\fret_model.pt, if present)
    # 2026-12-20: off. With the onset network's notes and the fret model, forcing repeats to one pattern
    # cost accuracy: on the 25 library songs F1 0.775 -> 0.829 with it off (better on 21, worse on 1) and
    # contour 0.597 -> 0.627; keeping only the frets unified (repeat_rhythm 0) gave the F1 but contour 0.594
    "repeat_sim": 0.0,        # measures at least this alike share one fret pattern (0 = off; was 0.9)
    "repeat_rhythm": 0.0,     # ...and one rhythm: spots in at least this share of repeats (0 = frets only; was 0.6)
    "smooth_st": 3.0,         # one-note fret blips with a pitch change this small (semitones) are flattened
    "same_sim": 0.9,          # neighbouring notes whose sound is at least this similar keep one fret (0 = off)
    "triple_pct": 20.0,       # strongest % of on-beat chords become 3-note chords
    "sustain_min_beats": 0.75,
}


class Event:
    __slots__ = ("t", "s", "pitch", "end", "pcs", "interval", "q", "fret", "frets", "sus_end", "src", "open",
                 "origin", "sus_beats")

    def __init__(self, t, s, pitch=None, end=None, pcs=(), interval=None, src="onset", origin=None):
        self.t, self.s, self.pitch, self.end = t, s, pitch, end
        self.pcs, self.interval, self.src = tuple(pcs), interval, src
        self.origin = origin            # extra candidates: "mix" (a full-mix onset), "grid" (a beat-grid spot)
        #                                 or "cnn" (a peak of the onset network)
        self.q = None
        self.fret = None
        self.open = False
        self.frets = ()
        self.sus_end = None
        self.sus_beats = None           # held length chosen by the learned model (qc\fretnet.py), if any


# ---------------------------------------------------------------- detection

def detect_onsets(y, mix, cfg, fmin=60):
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=SR, n_mels=128, fmin=fmin, fmax=8000)
    oenv = librosa.onset.onset_strength(S=librosa.power_to_db(mel, ref=np.max), sr=SR,
                                        hop_length=HOP, lag=2, max_size=3)
    ref = np.percentile(oenv, 99.5)
    norm = np.clip(oenv / (ref if ref > 0 else 1.0), 0, 1.5)
    peaks = librosa.util.peak_pick(norm, pre_max=3, post_max=3, pre_avg=12, post_avg=12,
                                   delta=cfg["onset_delta"], wait=4)

    rms_db = 20 * np.log10(librosa.feature.rms(S=S, frame_length=2048, hop_length=HOP)[0] + 1e-9)
    Sm = np.abs(librosa.stft(mix, n_fft=2048, hop_length=HOP))
    mix_db = 20 * np.log10(librosa.feature.rms(S=Sm, frame_length=2048, hop_length=HOP)[0] + 1e-9)
    n = min(len(rms_db), len(mix_db))
    active = (rms_db[:n] > np.percentile(rms_db[:n], 95) - cfg["gate_db"]) & (rms_db[:n] - mix_db[:n] > cfg["bleed_db"])
    # widen the gate a little so attacks right at the start of a loud part count
    active = np.convolve(active.astype(float), np.ones(5), mode="same") > 0

    keep = [p for p in peaks if p < n and active[p]]
    times = librosa.frames_to_time(np.asarray(keep, dtype=int), sr=SR, hop_length=HOP) + cfg["onset_shift"]
    strengths = norm[keep] if keep else np.zeros(0)
    return times, strengths, active


def gate_at(active, t):
    f = int(librosa.time_to_frames(t, sr=SR, hop_length=HOP))
    return 0 <= f < len(active) and bool(active[f])


_bp_model = None


def _bp_model_path():
    """Basic Pitch's ONNX model (run by onnxruntime): the same notes as its TensorFlow model, without
    TensorFlow (1.2 GB, and about 9 s to import). Falls back to Basic Pitch's own choice."""
    import importlib.util
    spec = importlib.util.find_spec("basic_pitch")
    if spec and spec.origin and importlib.util.find_spec("onnxruntime"):
        p = os.path.join(os.path.dirname(spec.origin), "saved_models", "icassp_2022", "nmp.onnx")
        if os.path.exists(p):
            return p
    from basic_pitch import ICASSP_2022_MODEL_PATH
    return ICASSP_2022_MODEL_PATH


def detect_pitches(wav_path, min_freq=55):
    """Basic Pitch note events: array of (start, end, midi_pitch, amplitude)."""
    global _bp_model
    from basic_pitch.inference import Model, predict
    if _bp_model is None:
        _bp_model = Model(_bp_model_path())
    _, _, note_events = predict(wav_path, _bp_model, onset_threshold=0.5, frame_threshold=0.3,
                                minimum_note_length=58, minimum_frequency=min_freq, maximum_frequency=1500,
                                melodia_trick=True)
    if not note_events:
        return np.zeros((0, 4))
    arr = np.array([(float(n[0]), float(n[1]), float(n[2]), float(n[3])) for n in note_events])
    return arr[np.argsort(arr[:, 0])]


def _chord_info(pitches):
    root = float(min(pitches))
    pcs = sorted({int(round(p)) % 12 for p in pitches})
    ivs = sorted({int(round(p - root)) % 12 for p in pitches} - {0})
    return root, pcs, (ivs[0] if ivs else None)


def build_events(onset_t, onset_s, notes, active, cfg, source_at=None):
    events = []
    starts = notes[:, 0] if len(notes) else np.zeros(0)
    for t, s in zip(onset_t, onset_s):
        ev = Event(float(t), float(s))
        if len(notes):
            near = np.where(np.abs(starts - t) <= 0.07)[0]
            if len(near):
                amps = notes[near, 3]
                keep = near[amps >= 0.5 * amps.max()]
                ev.pitch, ev.pcs, ev.interval = _chord_info(notes[keep, 2])
                ev.end = float(notes[keep[np.argmin(notes[keep, 2])], 1])
            elif source_at is not None and source_at(t) == "beat":
                ev.src = "drum"          # a drum hit, not a new 808 note: its fret comes from the drum sound
            else:
                act = np.where((starts < t) & (notes[:, 1] > t + 0.03))[0]
                if len(act):
                    best = act[np.argmax(notes[act, 3])]
                    ev.pitch, ev.pcs = float(notes[best, 2]), (int(notes[best, 2]) % 12,)
                    ev.end = float(notes[best, 1])
        events.append(ev)

    # strong Basic Pitch notes with no matching onset (hammer-ons, legato runs)
    if len(notes):
        sorted_on = np.sort(onset_t) if len(onset_t) else np.zeros(0)
        cand = notes[notes[:, 3] >= cfg["bp_extra_amp"]]
        i = 0
        while i < len(cand):
            j = i
            while j + 1 < len(cand) and cand[j + 1, 0] - cand[i, 0] <= 0.04:
                j += 1
            grp = cand[i:j + 1]
            t = float(grp[:, 0].min())
            k = np.searchsorted(sorted_on, t)
            dist = min([abs(sorted_on[m] - t) for m in (k - 1, k) if 0 <= m < len(sorted_on)] or [1e9])
            if dist > 0.08 and gate_at(active, t):
                ev = Event(t, float(grp[:, 3].max()) * 0.6, src="pitch")
                ev.pitch, ev.pcs, ev.interval = _chord_info(grp[:, 2])
                ev.end = float(grp[np.argmin(grp[:, 2]), 1])
                events.append(ev)
            i = j + 1

    events.sort(key=lambda e: e.t)
    return events


def refine_times(events, env, win, shift, floor=0.15, win_at=None):
    """Move each note onto the sharpest attack within +-win seconds, preferring nearby attacks. Our
    first guess comes from a coarse, smeared onset curve; the attack in the full mix is where players
    hear (and human charters place) the note."""
    if win <= 0 or not len(env):
        return events
    step = FINE_HOP / SR
    for ev in events:
        if win_at is not None:
            win = win_at(ev.t)
            if win <= 0:
                continue
        lo = max(0, int((ev.t - win) / step))
        hi = min(len(env), int((ev.t + win) / step) + 1)
        if hi - lo < 3:
            continue
        seg = env[lo:hi]
        frames = np.arange(lo, hi)
        weight = 1.0 - 0.5 * np.abs(frames * step - ev.t) / win
        k = int(np.argmax(seg * weight))
        if seg[k] >= floor:
            ev.t = float((lo + k) * step + shift)
    events.sort(key=lambda e: e.t)
    return events


def salience_filter(events, rel, win):
    """Drop notes much weaker than the strongest note around them (ghost notes, ringing arpeggios)."""
    if rel <= 0 or not events:
        return events
    t = np.array([e.t for e in events])
    s = np.array([e.s for e in events])
    out = []
    for i, ev in enumerate(events):
        lo, hi = np.searchsorted(t, t[i] - win), np.searchsorted(t, t[i] + win, side="right")
        if s[i] >= rel * s[lo:hi].max():
            out.append(ev)
    return out


# ---------------------------------------------------------------- grid

def quantize(events, tm, snap_tol=0.02, tol_at=None):
    """Snap notes to 16ths/triplets. tol_at(t), if given, gives the snap tolerance at time t."""
    if not events:
        return events
    t = np.array([e.t for e in events])
    pos = tm.time_to_pos(t)
    blen = np.array([tm.beat_len(x) for x in t])
    q4, q3, q6 = np.round(pos * 4) / 4, np.round(pos * 3) / 3, np.round(pos * 6) / 6
    e4, e3, e6 = np.abs(pos - q4) * blen, np.abs(pos - q3) * blen, np.abs(pos - q6) * blen

    offbeat = np.abs(np.round(pos * 2) / 2 - pos) * blen > 0.03
    swing = offbeat.sum() >= 8 and float(np.mean((e3 < e4 - 0.01)[offbeat])) > 0.45
    margin = 0.004 if swing else 0.018

    exact = np.round(pos * 192) / 192
    for k, ev in enumerate(events):
        trip, et = (q3[k], e3[k]) if e3[k] <= e6[k] + 0.004 else (q6[k], e6[k])
        use_trip = et + margin < e4[k]
        ev.q = float(trip) if use_trip else float(q4[k])
        # the grid only tidies notes that are already close to it; otherwise keep the exact time
        if (et if use_trip else e4[k]) > (tol_at(ev.t) if tol_at else snap_tol):
            ev.q = float(exact[k])

    # merge events that landed on the same grid point
    merged = []
    for ev in events:
        if merged and abs(merged[-1].q - ev.q) < 1e-6:
            m = merged[-1]
            if ev.pitch is not None and (m.pitch is None or ev.s > m.s):
                m.pitch, m.interval, m.end = ev.pitch, ev.interval, ev.end
            m.pcs = tuple(sorted(set(m.pcs) | set(ev.pcs)))
            m.s = max(m.s, ev.s)
            continue
        merged.append(ev)
    return merged


def thin_by_time(events, tm, min_gap):
    """Drop the weaker of two notes closer than min_gap seconds."""
    out = []
    for ev in events:
        if out:
            prev = out[-1]
            gap = float(tm.pos_to_time(ev.q) - tm.pos_to_time(prev.q))
            if gap < min_gap:
                if ev.s > prev.s:
                    out[-1] = ev
                continue
        out.append(ev)
    return out


# ---------------------------------------------------------------- frets

def assign_frets(events, fallback_pitch, reg_gamma=1.0, open_pct=0.0, open_run=1.0, drum_rel=False):
    """Pitch contour -> fret numbers 0-4 (green..orange). Marks ev.open on the song's lowest notes
    (the open low string, or the deepest 808s), which become open notes if they aren't chords."""
    if not events:
        return
    # fill missing pitches from neighbours, or from the brightness of the sound
    last = None
    for ev in events:
        if ev.pitch is None and last is not None:
            ev.pitch = last
        last = ev.pitch if ev.pitch is not None else last
    nxt = None
    for ev in reversed(events):
        if ev.pitch is None and nxt is not None:
            ev.pitch = nxt
        nxt = ev.pitch if ev.pitch is not None else nxt
    for ev in events:
        if ev.pitch is None:
            ev.pitch = fallback_pitch(ev.t)

    allp = np.sort([ev.pitch for ev in events])

    def register(p):
        return (float(np.searchsorted(allp, p)) / max(1, len(allp) - 1)) ** reg_gamma

    # phrases: break on rests of a beat or more, and every 8 beats
    phrases, cur = [], [events[0]]
    for ev in events[1:]:
        if ev.q - cur[-1].q > 1.0 or ev.q - cur[0].q >= 8:
            phrases.append(cur)
            cur = [ev]
        else:
            cur.append(ev)
    phrases.append(cur)

    for ph in phrases:
        ints = [int(round(ev.pitch)) for ev in ph]
        # the same note name in a phrase gets one fret: octave slips in the pitch tracking
        # otherwise make repeated notes jump around (human charts repeat frets a lot)
        by_pc = {}
        for ev, p in zip(ph, ints):
            if ev.src != "drum":                 # drum hits carry stand-in pitches, not real notes
                by_pc.setdefault(p % 12, []).append(p)
        common = {pc: max(set(v), key=v.count) for pc, v in by_pc.items()}
        ints = [p if ev.src == "drum" else common[p % 12] for ev, p in zip(ph, ints)]
        u = sorted(set(ints))
        reg = register(float(np.mean(ints)))
        if len(u) == 1:
            mapping = {u[0]: int(round(reg * 3))}       # single repeated note: green..blue by register
        elif len(u) <= 5:
            pos = [0]
            for a, b in zip(u, u[1:]):
                pos.append(pos[-1] + (1 if b - a <= 4 else 2))
            if pos[-1] > 4:
                pos = [int(round(i * 4 / (len(u) - 1))) for i in range(len(u))]
            off = int(round(reg * (4 - pos[-1])))
            mapping = {p: q + off for p, q in zip(u, pos)}
        else:
            mapping = {p: int(round(i * 4 / (len(u) - 1))) for i, p in enumerate(u)}
        for ev, p in zip(ph, ints):
            ev.fret = max(0, min(4, mapping[p]))

    # keep fast passages playable: no jumps bigger than 2 frets between quick notes
    for a, b in zip(events, events[1:]):
        if b.q - a.q < 0.5 and abs(b.fret - a.fret) > 2:
            b.fret = a.fret + (2 if b.fret > a.fret else -2)

    if drum_rel:
        # beat sections: hi-hats and claps ride just above the 808 line instead of always sitting on
        # orange, so the hand moves with the bass the way human rap charts do
        base = None
        for ev in events:
            if ev.src == "drum" and ev.pitch >= 100.0:
                b = 1 if base is None else base
                if ev.pitch >= 110.0:                    # hi-hat: right next to the 808
                    ev.fret = b + 1 if b + 1 <= 4 else b - 1
                else:                                    # clap/snare: up top, the big accent
                    ev.fret = 4 if b >= 2 else 3
            else:
                base = ev.fret

    for ev in events:
        ev.open = False
    real = [ev.pitch for ev in events if ev.src != "drum"]
    if open_pct > 0 and len(real) >= 20:
        floor = float(np.percentile(real, open_pct))
        span = float(np.percentile(real, 90)) - floor
        if span >= 5:            # a song that barely moves has no "low string" to speak of
            low = [ev.fret == 0 and ev.src != "drum" and ev.pitch <= floor + 0.5 for ev in events]
            for k, ev in enumerate(events):
                if ev.src == "drum":
                    ev.open = ev.pitch <= 20.0          # kick drums in beat sections
                elif low[k]:
                    # open-string chugs come in runs; a lone low note is more likely a passing bass note
                    nb = [j for j in (k - 1, k + 1) if 0 <= j < len(events) and abs(events[j].q - ev.q) <= 1.0]
                    ev.open = open_run <= 0 or any(low[j] for j in nb)


def smooth_frets(events, max_st, passes=2):
    """Remove one-note blips: a note that hops off and straight back (A B A) with only a small pitch
    change is usually a pitch-tracking wobble, and makes the pattern zig-zag. Human charts don't."""
    if max_st <= 0:
        return
    for _ in range(passes):
        for i in range(1, len(events) - 1):
            a, b, c = events[i - 1], events[i], events[i + 1]
            if b.src == "drum" or c.q - a.q > 2.0 or a.fret != c.fret or b.fret == a.fret:
                continue
            if abs(b.pitch - a.pitch) <= max_st or abs(b.pitch - c.pitch) <= max_st:
                b.fret, b.open = a.fret, a.open
        # runs of tiny wiggles: a note within max_st/2 semitones of the previous one keeps its fret
        for i in range(1, len(events)):
            a, b = events[i - 1], events[i]
            if b.src != "drum" and a.src != "drum" and b.q - a.q <= 1.0 and abs(b.pitch - a.pitch) < max_st / 2:
                b.fret = a.fret


_CHROMA = {}


def _chroma(y, **kw):
    """librosa's chroma_cqt of y, remembered for the song being charted: the fret steps ask for the same
    one several times, and it's one of the slower steps."""
    key = (id(y), y.shape, float(np.asarray(y[::997], dtype=np.float64).sum()), tuple(sorted(kw.items())))
    if key not in _CHROMA:
        if len(_CHROMA) >= 4:
            _CHROMA.clear()
        _CHROMA[key] = librosa.feature.chroma_cqt(y=y, sr=SR, **kw)
    return _CHROMA[key]


def keep_same_frets(events, lead, tm, sim):
    """Repeated strums of the same chord/note keep one fret, even when the pitch tracker's idea of
    the lowest note wobbles (human charts repeat frets far more than raw pitch tracking would)."""
    if sim <= 0 or len(events) < 2:
        return
    chroma = _chroma(lead, hop_length=HOP, n_octaves=5, fmin=librosa.note_to_hz("C2"))
    n = chroma.shape[1]
    vecs = []
    for ev in events:
        t = float(tm.pos_to_time(ev.q))
        a = min(max(0, int((t + 0.02) * SR / HOP)), n - 1)
        b = min(max(a + 1, int((t + 0.12) * SR / HOP)), n)
        v = chroma[:, a:b].mean(axis=1)
        vecs.append(v / (np.linalg.norm(v) + 1e-9))
    for k in range(1, len(events)):
        a, b = events[k - 1], events[k]
        if b.src == "drum" or a.src == "drum" or b.q - a.q > 1.0:
            continue
        if float(np.dot(vecs[k - 1], vecs[k])) >= sim:
            b.fret, b.open = a.fret, a.open


# Chord-vs-single-note model: logistic regression on the guitar's sound at each note, trained on
# human charts (features: 2nd/3rd strongest note names, fifth strength, flatness, brightness,
# how many note names ring). Distorted, bright, fifth-heavy strums are usually charted as chords.
CHORD_MU = [0.738901, 0.581742, 0.630146, 0.003569, 1859.300049, 4.093249, 2.214906]
CHORD_SD = [0.185518, 0.190589, 0.218195, 0.004935, 582.513179, 2.721104, 1.430172]
CHORD_W = [-0.0766, 0.2651, 0.59, 0.9836, 0.1292, -0.1028, -0.1334]
CHORD_B = 0.1598


def chord_probs(events, lead, tm):
    if not events:
        return np.zeros(0)
    chroma = _chroma(lead, hop_length=HOP, n_octaves=5, fmin=librosa.note_to_hz("C2"))
    flat = librosa.feature.spectral_flatness(y=lead, hop_length=HOP)[0]
    cent = librosa.feature.spectral_centroid(y=lead, sr=SR, hop_length=HOP)[0]
    n = chroma.shape[1]
    probs = []
    for ev in events:
        t = float(tm.pos_to_time(ev.q))
        a = min(max(0, int((t + 0.02) * SR / HOP)), n - 1)
        b = min(max(a + 1, int((t + 0.10) * SR / HOP)), n)
        v = chroma[:, a:b].mean(axis=1)
        v = v / (v.max() + 1e-9)
        srt = np.sort(v)[::-1]
        root = int(np.argmax(v))
        x = [srt[1], srt[2], max(v[(root + 7) % 12], v[(root + 5) % 12]), float(np.mean(flat[a:b])),
             float(np.mean(cent[a:b])), float((v >= 0.5).sum()), float((v >= 0.7).sum())]
        z = (np.array(x) - CHORD_MU) / CHORD_SD
        probs.append(1.0 / (1.0 + math.exp(-(float(np.dot(CHORD_W, z)) + CHORD_B))))
    return np.array(probs)


def assign_chords(events, probs, cfg):
    if not events:
        return
    is_chord = []
    for k, ev in enumerate(events):
        gp = ev.q - events[k - 1].q if k > 0 else 9
        gn = events[k + 1].q - ev.q if k + 1 < len(events) else 9
        # no chords inside 16th-note runs
        is_chord.append(probs[k] >= cfg["chord_threshold"] and min(gp, gn) >= 0.25)
    chord_s = [ev.s for ev, c in zip(events, is_chord) if c]
    big = np.percentile(chord_s, 100 - cfg["triple_pct"]) if chord_s else 1e9
    for ev, c in zip(events, is_chord):
        f = ev.fret
        if not c:
            ev.frets = (-1,) if getattr(ev, "open", False) else (f,)
        elif ev.s >= big and abs(ev.q * 2 - round(ev.q * 2)) < 1e-6:      # big accented hit: 3-note chord
            lo = min(max(f - 1, 0), 2)
            ev.frets = (lo, lo + 1, lo + 2)
        elif ev.interval in (3, 4):                                       # thirds: adjacent frets
            ev.frets = (f, f + 1) if f + 1 <= 4 else (f - 1, f)
        else:                                                             # power chords: one-gap shape
            ev.frets = (f, f + 2) if f + 2 <= 4 else (f - 2, f)


def measure_fingerprints(y, tm, n_meas, steps=16):
    """One vector per 4-beat measure: the notes sounding (chroma) at each 16th. Measures that sound
    alike (a repeated riff, chorus, melody) have near-identical fingerprints."""
    hop = 512
    ch = _chroma(y, hop_length=hop)
    frame_t = librosa.frames_to_time(np.arange(ch.shape[1]), sr=SR, hop_length=hop)
    bounds = tm.pos_to_time(np.arange(n_meas * steps + 1) * (4.0 / steps))
    idx = np.searchsorted(frame_t, bounds)
    feats = np.zeros((n_meas, 12 * steps))
    for m in range(n_meas):
        cols = []
        for k in range(steps):
            a, b = idx[m * steps + k], max(idx[m * steps + k + 1], idx[m * steps + k] + 1)
            cols.append(ch[:, a:b].mean(axis=1) if b <= ch.shape[1] else np.zeros(12))
        v = np.concatenate(cols)
        feats[m] = v / (np.linalg.norm(v) + 1e-9)
    return feats


def repeat_groups(events, lead, tm, sim):
    """Measures that sound alike. Returns (slot, groups): slot[measure][spot] = the event at that spot (spots
    are 1/12 beats into the measure) and groups = lists of measures heard as repeats; or None if the song is
    too short to have any."""
    n_meas = int(math.floor(max(ev.q for ev in events) / 4)) + 1
    first = int(math.floor(min(ev.q for ev in events) / 4))
    if n_meas - first < 2:
        return None
    feats = measure_fingerprints(lead, tm, n_meas)
    slot = {}
    for ev in events:
        m = int(math.floor(ev.q / 4 + 1e-9))
        slot.setdefault(m, {})[int(round((ev.q - 4 * m) * 12))] = ev
    groups = []
    for m in range(first, n_meas):
        if len(slot.get(m, {})) < 2:
            continue
        best, best_sim = None, sim
        for g in groups:
            v = float(feats[g[0]] @ feats[m])
            if v >= best_sim:
                best, best_sim = g, v
        if best is None:
            groups.append([m])
        else:
            best.append(m)
    return slot, groups


def unify_repeats(events, lead, tm, sim, rhythm=0.0):
    """Repeated riffs get one fret pattern. Measures that sound alike are grouped; at each spot in
    the measure, all repeats take the most common frets among them (a vote that also cancels pitch
    tracking mistakes). rhythm > 0 also unifies the rhythm: spots played in at least that share of
    the repeats are added where missing, and spots in fewer than 1 - rhythm of them are dropped."""
    if sim <= 0 or len(events) < 8:
        return events
    found = repeat_groups(events, lead, tm, sim)
    if found is None:
        return events
    slot, groups = found
    drop, add = set(), []
    for g in groups:
        if len(g) < 2:
            continue
        keys = sorted({k for m in g for k in slot.get(m, {})})
        # the most typical repeat (agrees with the others most often) lends its whole pattern, so the
        # riff keeps one coherent shape instead of a patchwork of votes
        def agreement(m):
            return sum(1 for m2 in g if m2 != m for k, ev in slot.get(m, {}).items()
                       if k in slot.get(m2, {}) and slot[m2][k].frets == ev.frets)
        medoid = max(g, key=agreement)
        for k in keys:
            have = [slot[m][k] for m in g if k in slot.get(m, {})]
            share = len(have) / len(g)
            if rhythm > 0 and len(g) >= 3 and share < 1 - rhythm:
                drop.update(id(ev) for ev in have)
                continue
            if k in slot.get(medoid, {}):
                frets = slot[medoid][k].frets
            else:
                votes = {}
                for ev in have:
                    votes[ev.frets] = votes.get(ev.frets, 0.0) + 1.0 + 0.1 * ev.s
                frets = max(votes, key=votes.get)
            for ev in have:
                ev.frets = frets
                ev.fret = max(0, min(frets))
            if rhythm > 0 and share >= rhythm:
                model = max(have, key=lambda e: e.s)
                for m in g:
                    if k not in slot.get(m, {}):
                        q = 4 * m + k / 12.0
                        ev = Event(float(tm.pos_to_time(q)), model.s * 0.9, pitch=model.pitch, src=model.src)
                        ev.q, ev.frets, ev.fret, ev.open = q, frets, max(0, min(frets)), model.open
                        ev.sus_beats = model.sus_beats
                        add.append(ev)
    if drop or add:
        events = [ev for ev in events if id(ev) not in drop] + add
        events.sort(key=lambda e: e.q)
    return events


def assign_sustains(events, tm, cfg):
    for ev in events:
        ev.sus_end = None
        if ev.sus_beats is not None:                 # the learned model's choice
            if ev.sus_beats > 0:
                ev.sus_end = float(np.round((ev.q + ev.sus_beats) * 4) / 4)
            continue
        if ev.end is None:
            continue
        blen = tm.beat_len(ev.t)
        if ev.end - ev.t >= max(cfg["sustain_min_beats"] * blen, 0.3):
            ev.sus_end = float(np.round(tm.time_to_pos(ev.end) * 4) / 4)


# ---------------------------------------------------------------- difficulties

def _priority(ev, s_rank):
    on_beat = abs(ev.q - round(ev.q)) < 1e-6
    on_8th = abs(ev.q * 2 - round(ev.q * 2)) < 1e-6
    return s_rank + (0.6 if on_beat else 0) + (0.3 if on_8th else 0) + (0.2 if len(ev.frets) > 1 else 0)


def reduce_difficulty(events, tm, min_gap, lanes, chords):
    """Pick a subset of notes at least min_gap seconds apart; squeeze frets into `lanes` lanes.
    chords: 3 = keep all, 2 = at most 2-note chords, 1 = only the strongest chords, 0 = none."""
    if not events:
        return []
    order = np.argsort([ev.s for ev in events])
    ranks = np.empty(len(events))
    ranks[order] = np.linspace(0, 1, len(events))
    times = [float(tm.pos_to_time(ev.q)) for ev in events]
    prio = sorted(range(len(events)), key=lambda k: -_priority(events[k], ranks[k]))
    kept_times, kept = [], []
    for k in prio:
        t = times[k]
        i = bisect.bisect_left(kept_times, t)
        if (i > 0 and t - kept_times[i - 1] < min_gap) or (i < len(kept_times) and kept_times[i] - t < min_gap):
            continue
        kept_times.insert(i, t)
        kept.insert(i, k)

    out = []
    for k in kept:
        ev = events[k]
        frets = ev.frets
        if chords == 0 or (chords == 1 and ranks[k] < 0.7):
            frets = frets if len(frets) == 1 else (ev.fret,)
        elif chords < 3 and len(frets) > 2:
            frets = (frets[0], frets[-1])
        if lanes < 5:
            frets = tuple(sorted({f if f < 0 else int(math.floor(f * (lanes - 1) / 4 + 0.5)) for f in frets}))
        out.append([ev.q, frets, ev.sus_end])
    return out


LOWER = (("Hard", "hard_gap", 5, 2), ("Medium", "medium_gap", 4, 1), ("Easy", "easy_gap", 3, 0))


def lower_tracks(events, expert, tm, cfg=None):
    """Hard, Medium and Easy. With the learned reducer (qc\reduce_model.pkl, setting learned_reduce) they
    come from the final Expert notes, the way human charters thin a chart; otherwise, or for any difficulty
    the model can't make, from the rules (reduce_difficulty over the events, ranked by loudness)."""
    cfg = dict(SETTINGS, **(cfg or {}))
    out = {}
    learned = None
    if cfg.get("learned_reduce", 0) > 0 and expert:
        try:
            from . import reduce as learned
            if learned.load_model() is None:
                learned = None
        except Exception:                            # scikit-learn missing or an old pickle: use the rules
            learned = None
    times = [float(tm.pos_to_time(n[0])) for n in expert] if learned else None
    for name, gap, lanes, chords in LOWER:
        notes = None
        if learned:
            try:
                notes = learned.reduce([list(n) for n in expert], np.array(times), name)
            except Exception:
                notes = None
        if notes is None:
            notes = reduce_difficulty(events, tm, cfg[gap], lanes, chords) if events else []
        out[name] = finalize_sustains(notes)
    return out


def finalize_sustains(notes):
    """Trim sustains so they end a 16th before the next note; drop ones shorter than half a beat."""
    for i, n in enumerate(notes):
        end = n[2]
        if end is None:
            continue
        if i + 1 < len(notes):
            end = min(end, notes[i + 1][0] - 0.25)
        n[2] = end if end - n[0] >= 0.5 else None
    return notes


# ---------------------------------------------------------------- star power

def star_power(expert, measures_gap=12):
    if not expert:
        return []
    qs = [n[0] for n in expert]
    first_m = int(math.floor(qs[0] / 4)) + 2
    last_m = int(math.floor(qs[-1] / 4))
    phrases = []
    m = first_m
    while m < last_m:
        best = None
        for mm in range(m, min(m + 4, last_m)):
            lo, hi = bisect.bisect_left(qs, mm * 4), bisect.bisect_left(qs, (mm + 2) * 4)
            cnt = hi - lo
            if cnt >= 4 and (best is None or cnt > best[0]):
                best = (cnt, mm, qs[lo], qs[hi - 1])
        if best:
            phrases.append((best[2], best[3]))
            m = best[1] + 2 + measures_gap
        else:
            m += 4
    return phrases


def guitar_difficulty(expert, tm):
    """Rough 0-6 tier from Expert notes per second while playing."""
    if len(expert) < 2:
        return 0
    t = np.array([float(tm.pos_to_time(n[0])) for n in expert])
    gaps = np.diff(t)
    playing = gaps[gaps < 2.0].sum()
    nps = len(t) / max(playing, 1.0)
    for tier, limit in enumerate((1.5, 2.5, 3.5, 4.5, 5.5, 7.0)):
        if nps < limit:
            return tier
    return 6


# ---------------------------------------------------------------- everything together

def detect_onsets_by_part(parts, source_at, mix, cfg):
    """Detect onsets in each part on its own loudness scale (a loud drum section must not make the
    guitar look quiet), keeping each part's onsets only where that part is being charted."""
    all_t, all_s, active = [], [], None
    for name, audio_part in parts.items():
        low = name in ("bass", "beat")
        part_cfg = dict(cfg, onset_shift=cfg["onset_shift_beat"]) if name == "beat" else cfg
        t, s, act = detect_onsets(audio_part, mix, part_cfg, fmin=30 if low else 60)
        keep = np.array([source_at(x) == name for x in t], dtype=bool)
        all_t.append(t[keep])
        all_s.append(s[keep])
        if active is None:
            active = np.zeros(len(act), dtype=bool)
        n = min(len(active), len(act))
        frames_t = librosa.frames_to_time(np.arange(n), sr=SR, hop_length=HOP)
        mine = np.array([source_at(x) == name for x in frames_t[::32]], dtype=bool).repeat(32)[:n]
        active[:n] |= act[:n] & mine
    t = np.concatenate(all_t) if all_t else np.zeros(0)
    s = np.concatenate(all_s) if all_s else np.zeros(0)
    order = np.argsort(t)
    return t[order], s[order], active


def thin_hats(events, grid):
    """Trap hi-hats tick on every 8th or 16th, which would bury the kick/snare/808 pattern under a wall of
    identical notes. Keep a hat only on every `grid` beats, and only where no other hit is near it."""
    if grid <= 0:
        return events
    others = sorted(ev.q for ev in events if not (ev.src == "drum" and ev.pitch == 110.0))
    out = []
    for ev in events:
        if ev.src == "drum" and ev.pitch == 110.0:
            on_grid = abs(ev.q - grid * round(ev.q / grid)) < 0.1     # beats; unsnapped hats sit slightly off
            i = bisect.bisect_left(others, ev.q)
            near = min([abs(others[j] - ev.q) for j in (i - 1, i) if 0 <= j < len(others)] or [9.0])
            if not on_grid or near < 0.5 * grid:
                continue
        out.append(ev)
    return out


def _attach_pitch(ev, notes, source_at):
    """Give an extra candidate the pitch of the pitch-tracker note starting (or sounding) at its time."""
    if not len(notes):
        if source_at is not None and source_at(ev.t) == "beat":
            ev.src = "drum"
        return
    starts = notes[:, 0]
    near = np.where(np.abs(starts - ev.t) <= 0.07)[0]
    if len(near):
        amps = notes[near, 3]
        keep = near[amps >= 0.5 * amps.max()]
        ev.pitch, ev.pcs, ev.interval = _chord_info(notes[keep, 2])
        ev.end = float(notes[keep[np.argmin(notes[keep, 2])], 1])
    elif source_at is not None and source_at(ev.t) == "beat":
        ev.src = "drum"
    else:
        act = np.where((starts < ev.t) & (notes[:, 1] > ev.t + 0.03))[0]
        if len(act):
            best = act[np.argmax(notes[act, 3])]
            ev.pitch, ev.pcs = float(notes[best, 2]), (int(notes[best, 2]) % 12,)
            ev.end = float(notes[best, 1])


def _add_extra(events, times, strengths, origin, notes, source_at, gap=0.03):
    """Add candidates at `times` that aren't within `gap` seconds of one we already have."""
    have = np.sort(np.array([e.t for e in events])) if events else np.zeros(0)
    added = []
    for t, s in zip(times, strengths):
        k = np.searchsorted(have, t)
        if any(0 <= m < len(have) and abs(have[m] - t) < gap for m in (k - 1, k)):
            continue
        ev = Event(float(t), float(s), origin=origin)
        _attach_pitch(ev, notes, source_at)
        added.append(ev)
    return sorted(events + added, key=lambda e: e.t)


def find_candidates(lead, mix, wav_path, cfg, pitch_notes=None, source_at=None, has_bass=False, parts=None, tm=None,
                    cnn_prob=None):
    """Possible notes: onsets (per charted part) merged with pitch-tracker notes, each moved onto the
    sharpest nearby attack. Returns (events, pitch notes, number of onsets). The learned picker's model can
    ask for more: every onset in the full mix (cand_mix) and every 1/N-beat grid spot (cand_grid, needs
    tm), so that fewer of the notes a human would chart are missing from what it chooses from."""
    if parts and source_at is not None:
        onset_t, onset_s, active = detect_onsets_by_part(parts, source_at, mix, cfg)
    else:
        onset_t, onset_s, active = detect_onsets(lead, mix, cfg, fmin=30 if has_bass else 60)
    notes = detect_pitches(wav_path, min_freq=30 if has_bass else 55) if pitch_notes is None else pitch_notes
    if has_bass and source_at is not None and len(notes):
        # 808s go below 55 Hz; outside bass/beat sections, ignore anything that low (rumble, not guitar)
        notes = notes[[source_at(s) in ("bass", "beat") or p >= 33 for s, p in zip(notes[:, 0], notes[:, 2])]]
    events = build_events(onset_t, onset_s, notes, active, cfg, source_at)
    if cfg["refine_win"] > 0:
        src = int(cfg["refine_src"])
        if src == 1:
            env = attack_envelope(mix)
        elif src == 2:
            env = attack_envelope(lead)
        else:
            a, b = attack_envelope(mix), attack_envelope(lead)
            n = min(len(a), len(b))
            env = np.sqrt(np.clip(a[:n], 0, None) * np.clip(b[:n], 0, None))
        win_at = None
        if source_at is not None:
            # drum machines are already detected precisely; a wide search would hop onto a neighbouring hit
            win_at = lambda t: cfg["refine_win_beat"] if source_at(t) == "beat" else cfg["refine_win"]  # noqa: E731
        events = refine_times(events, env, cfg["refine_win"], cfg["refine_shift"], win_at=win_at)
    else:
        env = win_at = None
    if cfg.get("cand_mix", 0) > 0:
        # onsets anywhere in the full mix, with no loudness gate: the charted part may be quiet or mixed
        # into other stems there, but the attack is still audible to the player
        mt, ms, _ = detect_onsets(mix, mix, dict(cfg, gate_db=1e9, bleed_db=-1e9), fmin=30)
        extra = [Event(float(t), float(s)) for t, s in zip(mt, ms)]
        if env is not None:
            extra = refine_times(extra, env, cfg["refine_win"], cfg["refine_shift"], win_at=win_at)
        events = _add_extra(events, [e.t for e in extra], [e.s for e in extra], "mix", notes, source_at)
    if cfg.get("cand_grid", 0) > 0 and tm is not None and len(mix):
        div = float(cfg["cand_grid"])
        end = len(mix) / SR
        p0, p1 = tm.time_to_pos(np.array([0.0, end]))
        grid_t = tm.pos_to_time(np.arange(np.ceil(p0 * div), np.floor(p1 * div) + 1) / div)
        grid_t = grid_t[(grid_t >= 0) & (grid_t < end)]
        # not where the song is silent
        rms_db = 20 * np.log10(librosa.feature.rms(y=mix, frame_length=2048, hop_length=HOP)[0] + 1e-9)
        loud = rms_db > np.percentile(rms_db, 95) - 40.0
        f = np.clip(librosa.time_to_frames(grid_t, sr=SR, hop_length=HOP), 0, len(loud) - 1)
        grid_t = grid_t[loud[f]]
        events = _add_extra(events, grid_t, np.zeros(len(grid_t)), "grid", notes, source_at)
    if cfg.get("cand_cnn", 0) > 0 and cnn_prob is not None and len(cnn_prob):
        # where the onset network (qc\onsetnet.py) hears a likely note that no detector proposed
        from scipy.ndimage import maximum_filter1d
        from .onsetnet import FPS
        pk = np.where((cnn_prob >= maximum_filter1d(cnn_prob, 5)) & (cnn_prob >= cfg["cand_cnn"]))[0]
        events = _add_extra(events, pk / FPS, np.zeros(len(pk)), "cnn", notes, source_at, gap=0.045)
    return events, notes, len(onset_t)


def candidate_cfg(cfg):
    """Settings for the generous candidate pass that the learned picker chooses from."""
    return dict(cfg, onset_delta=cfg["cand_delta"], bp_extra_amp=cfg["cand_bp_amp"])


def centroid_fns(lead):
    """(centroid_at(t), fallback_pitch(t)): the lead's brightness at t, and a stand-in pitch from it."""
    cent = librosa.feature.spectral_centroid(y=lead, sr=SR, hop_length=HOP)[0]

    def centroid_at(t):
        f = int(librosa.time_to_frames(t + 0.01, sr=SR, hop_length=HOP))
        return float(cent[min(max(f, 0), len(cent) - 1)])

    def fallback_pitch(t):
        return 69 + 12 * math.log2(max(centroid_at(t), 40.0) / 440.0)

    return centroid_at, fallback_pitch


def drum_pitches(events, centroid_at, cfg):
    """Drum hits in "beat" sections: kicks below the 808s (green side), snares and hats above (blue/orange)."""
    for ev in events:
        if ev.src == "drum":
            c = centroid_at(ev.t)
            ev.pitch = 20.0 if c < cfg["kick_hz"] else (100.0 if c < cfg["hat_hz"] else 110.0)
            if ev.pitch == 110.0 and ev.s >= cfg["clap_strength"]:
                ev.pitch = 100.0        # bright but loud: a clap or trap snare, not a hi-hat


def place_frets(events, lead, tm, cfg, source_at, fallback_pitch, learned=None):
    """Give every note its frets: the hand-written rules (pitch contour, same sound -> same fret, no blips,
    chord model), then, if given, the learned fret model (qc\\fretnet.py), which reads the rules' choices
    and the sound and picks the frets a human charter would; then repeated riffs are made consistent.
    learned(events, chord_probs, had_pitch) sets ev.frets / ev.fret / ev.open."""
    had_pitch = [ev.pitch is not None and ev.src != "drum" for ev in events]
    assign_frets(events, fallback_pitch, cfg["reg_gamma"], cfg["open_pct"], cfg["open_run"], cfg["drum_rel"] > 0)
    keep_same_frets(events, lead, tm, cfg["same_sim"])
    smooth_frets(events, cfg["smooth_st"])
    probs = chord_probs(events, lead, tm)
    if source_at is not None:
        # the chord model learned guitar strums; beats, bass lines and vocals are charted as single notes
        for k, ev in enumerate(events):
            if source_at(ev.t) in ("bass", "beat", "vocals"):
                probs[k] = 0.0
    assign_chords(events, probs, cfg)
    if learned is not None and events:
        learned(events, probs, had_pitch)
    return unify_repeats(events, lead, tm, cfg["repeat_sim"], cfg["repeat_rhythm"])


def chart_lead(lead, mix, wav_path, tm, cfg=None, pitch_notes=None, debug=None, source_at=None, has_bass=False,
               steady=False, parts=None, drums=None, stems=None, live=None):
    """lead: the audio being charted. source_at(t) names the part charted at time t, and parts maps each
    part to its own full-length audio; has_bass: some sections chart the bass/808s; steady: the tempo
    is machine-steady, so notes can snap firmly to the beat grid. drums: the drum stem (for the
    learned note picker)."""
    from . import picker
    cfg = dict(SETTINGS, **(cfg or {}))
    emit = live or (lambda stage, **data: None)
    model = picker.load_model() if cfg["picker"] > 0 else None
    use_picker = model is not None
    if use_picker:
        # the model was trained on candidates found a certain way: find them the same way
        cand = candidate_cfg(dict(cfg, **(model.get("cand") or {})))
        # the onset network's frame scores, once: for its candidates and for the picker's network columns
        cnn_prob = picker.cnn_prob(stems, model["cnn"]) if model.get("cnn") and stems is not None else None
        events, notes, n_onsets = find_candidates(lead, mix, wav_path, cand, pitch_notes, source_at,
                                                  has_bass, parts, tm=tm, cnn_prob=cnn_prob)
        emit("heard", times=[round(float(e.t), 3) for e in events])
        ctx = picker.Context(lead, mix, drums if drums is not None else mix, tm, source_at, steady,
                             stems=stems if model.get("info", {}).get("stems") else None)
        ctx.cnn_prob = cnn_prob
        if cfg.get("net_pick", 0) > 0 and cnn_prob is not None and len(cnn_prob):
            events = picker.pick_net(events, cnn_prob, notes, source_at, cfg["net_pick_thr"], _attach_pitch, Event)
        else:
            events = picker.pick(events, ctx, notes, threshold=cfg["pick_threshold"] or None)
    else:
        events, notes, n_onsets = find_candidates(lead, mix, wav_path, cfg, pitch_notes, source_at, has_bass, parts)
        emit("heard", times=[round(float(e.t), 3) for e in events])
    events = salience_filter(events, cfg["salience_rel"], cfg["salience_win"])
    tol_at = None
    if steady and source_at is not None:
        # programmed beats (808s + drums on a machine-steady tempo) sit exactly on the grid, so snap
        # them firmly; live-played instruments keep their exact timing unless they're very close
        tol_at = lambda t: cfg["snap_tol_steady"] if source_at(t) == "beat" else cfg["snap_tol"]  # noqa: E731
    events = quantize(events, tm, cfg["snap_tol"], tol_at)
    events = thin_by_time(events, tm, cfg["expert_min_gap"])

    centroid_at, fallback_pitch = centroid_fns(lead)
    drum_pitches(events, centroid_at, cfg)
    events = thin_hats(events, cfg["hat_grid"])
    emit("kept", times=[round(float(tm.pos_to_time(e.q)) if getattr(e, "q", None) is not None else float(e.t), 3)
                        for e in events])
    emit("step", key="frets", name="Choosing frets and held notes")
    learned = None
    if cfg["fret_model"] > 0:
        from . import fretnet
        learned = fretnet.placer(lead, drums if drums is not None else mix, source_at, stems, tm,
                                 sustains=cfg["sustain_model"] > 0)
    events = place_frets(events, lead, tm, cfg, source_at, fallback_pitch, learned)
    assign_sustains(events, tm, cfg)
    fills = []
    if cfg.get("groove_fill", 0) > 0 and mix is not None:
        from . import groove                         # steadier, more fun loops (qc\groove.py)
        events, fills = groove.fill(events, tm, mix, min_gap=cfg["expert_min_gap"])
        if fills:
            emit("fills", runs=[[round(float(tm.pos_to_time(4 * a)), 3), round(float(tm.pos_to_time(4 * z)), 3),
                                 kind, n] for a, z, kind, n in fills])
    if debug is not None:
        debug["events"] = events

    expert = finalize_sustains(reduce_difficulty(events, tm, cfg["expert_min_gap"], 5, 3))
    tracks = {"Expert": expert, **lower_tracks(events, expert, tm, cfg)}
    stats = {"onsets": int(n_onsets), "pitch_notes": int(len(notes)), "expert_notes": len(expert),
             "chords": sum(1 for n in expert if len(n[1]) > 1), "fills": sum(n for *_, n in fills)}
    return tracks, star_power(expert), stats


def remap_lead(qs, lead, mix, wav_path, tm, cfg=None, source_at=None, has_bass=False, drums=None, stems=None):
    """Keep notes where they are (beat positions qs) and choose their frets and held lengths again, the same
    way chart_lead does for the notes it finds. Returns the notes as events (q, frets, sus_end, s), in order."""
    cfg = dict(SETTINGS, **(cfg or {}))
    pitch = detect_pitches(wav_path, min_freq=30 if has_bass else 55)
    if has_bass and len(pitch) and source_at is not None:      # as find_candidates does
        pitch = pitch[[source_at(a) in ("bass", "beat") or b >= 33 for a, b in zip(pitch[:, 0], pitch[:, 2])]]
    env = attack_envelope(lead)
    events = []
    for q in sorted(set(float(x) for x in qs)):
        t = float(tm.pos_to_time(q))
        a = max(0, int((t - 0.02) * SR / FINE_HOP))
        b = max(a + 1, int((t + 0.03) * SR / FINE_HOP))
        ev = Event(t, float(np.clip(env[a:b].max(), 0, 1.5)) if a < len(env) else 0.0)
        _attach_pitch(ev, pitch, source_at)
        ev.q = q
        events.append(ev)
    if not events:
        return []
    centroid_at, fallback_pitch = centroid_fns(lead)
    drum_pitches(events, centroid_at, cfg)
    learned = None
    if cfg["fret_model"] > 0:
        from . import fretnet
        learned = fretnet.placer(lead, drums if drums is not None else mix, source_at, stems, tm,
                                 sustains=cfg["sustain_model"] > 0)
    events = place_frets(events, lead, tm, cfg, source_at, fallback_pitch, learned)
    assign_sustains(events, tm, cfg)
    return events
