"""Choosing what to chart, section by section.

Rock songs: the guitar. Songs without guitar (hip-hop, pop, electronic): keys/synths, then the
bass or 808s, then vocals, whichever carries each part of the song, so the chart has no long
empty stretches just because the guitar is missing.
"""

import math

import numpy as np

from .audio import SR

CANDIDATES = ("guitar", "piano", "other", "bass", "vocals")
# How much we prefer charting each instrument (dB added to its loudness relative to the mix)
BONUS_DB = {"guitar": 14.0, "piano": 6.0, "other": 6.0, "bass": 0.0, "vocals": -4.0}
BASS_GUITAR_DB = -6.0   # a band's bass guitar (not 808s) is charted only when nothing melodic is playing
SUB_808 = 0.5           # 808s put most of their energy below 60 Hz; bass guitars put very little there
NAMES = {"guitar": "guitar", "piano": "piano/keys", "other": "synths/other", "bass": "bass", "vocals": "vocals",
         "beat": "the beat (808s + drums)", "drums": "drums"}
WIN = 2.0            # seconds per decision window
PRESENT_DB = -20.0   # an instrument this far below the mix counts as absent
MIN_DETOUR = 3       # windows: shorter switches away from the main instrument are undone


def _window_rms(x, hop, nw):
    out = np.zeros(nw)
    for i in range(nw):
        seg = x[i * hop:(i + 1) * hop]
        out[i] = math.sqrt(float(np.mean(np.square(seg, dtype=np.float64)))) if len(seg) else 0.0
    return out


def is_808(bass):
    """True when the bass part is 808s (hip-hop/trap sub-bass) rather than a bass guitar."""
    import librosa
    if math.sqrt(float(np.mean(np.square(bass[::4], dtype=np.float64)))) < 1e-4:
        return False
    S = np.abs(librosa.stft(bass, n_fft=4096, hop_length=2048)) ** 2
    fr = librosa.fft_frequencies(sr=SR, n_fft=4096)
    e = S.sum(axis=1)
    low = e[fr < 400].sum()
    return bool(low > 0 and e[fr < 60].sum() / low >= SUB_808)


def build_lead(stems, follow="auto"):
    """Returns (audio for rhythm, audio for pitch, function time -> part name, [(start_s, end_s, part)]).

    Parts are stem names, plus "beat": the bass/808s and drums together (used when a song has no
    guitar or keys; a human-charted rap song in the test set followed exactly that). For "beat",
    rhythm comes from 808s + drums but pitch only from the 808s."""
    n = len(stems["mix"])
    hop = int(WIN * SR)
    nw = max(1, int(math.ceil(n / hop)))
    mix = _window_rms(stems["mix"], hop, nw) + 1e-9
    rel = {s: 20 * np.log10(_window_rms(stems[s], hop, nw) / mix + 1e-9) for s in CANDIDATES}

    if "+" in follow:                       # e.g. "bass+vocals": chart several instruments together
        parts = follow.split("+")
        mixed = sum(stems[p] for p in parts).astype(np.float32)
        segs = [(0.0, n / SR, parts[0])]
        return Lead(mixed, mixed, (lambda t: parts[0]), segs, {parts[0]: mixed})
    eight08 = is_808(stems["bass"])
    bonus = dict(BONUS_DB, bass=BONUS_DB["bass"] if eight08 else BASS_GUITAR_DB)
    if follow != "auto":
        choice = [follow] * nw
    else:
        mix_all = math.sqrt(float(np.mean(np.square(stems["mix"], dtype=np.float64)))) + 1e-9
        overall = {s: 20 * math.log10(math.sqrt(float(np.mean(np.square(stems[s], dtype=np.float64)))) / mix_all + 1e-9)
                   + bonus[s] for s in CANDIDATES}
        main = max(overall, key=overall.get)
        choice = []
        for w in range(nw):
            if rel[main][w] >= PRESENT_DB:
                choice.append(main)
                continue
            best = max(CANDIDATES, key=lambda s: rel[s][w] + bonus[s])
            choice.append(best if rel[best][w] >= PRESENT_DB else main)
        # undo short detours: brief breaks in the main part are normal and should stay empty
        w = 0
        while w < nw:
            if choice[w] == main:
                w += 1
                continue
            end = w
            while end < nw and choice[end] != main:
                end += 1
            if end - w < MIN_DETOUR:
                for k in range(w, end):
                    choice[k] = main
            w = end
        # 808 parts are charted as the whole beat: 808s plus drums (a bass guitar stays a bass line)
        if eight08:
            choice = ["beat" if c == "bass" else c for c in choice]

    # mix the chosen instruments together with short crossfades
    fade = int(0.05 * SR)
    ramp = np.ones(fade, dtype=np.float32) / fade
    lead = np.zeros(n, dtype=np.float32)
    pitch = np.zeros(n, dtype=np.float32)
    for s in set(choice):
        mask = np.zeros(n, dtype=np.float32)
        for w, c in enumerate(choice):
            if c == s:
                mask[w * hop:(w + 1) * hop] = 1.0
        if fade > 1:
            mask = np.convolve(mask, ramp, mode="same").astype(np.float32)
        if s == "beat":
            lead += mask * (stems["bass"][:n] + stems["drums"][:n])
            pitch += mask * stems["bass"][:n]
        else:
            lead += mask * stems[s][:n]
            pitch += mask * stems[s][:n]

    segments = []
    for w, c in enumerate(choice):
        if segments and segments[-1][2] == c:
            segments[-1][1] = min((w + 1) * WIN, n / SR)
        else:
            segments.append([w * WIN, min((w + 1) * WIN, n / SR), c])

    def source_at(t):
        return choice[min(max(int(t / WIN), 0), nw - 1)]

    # each part's own full-length audio, so notes are detected on that part's own loudness scale
    parts = {s: ((stems["bass"] + stems["drums"]) if s == "beat" else stems[s]).astype(np.float32)
             for s in set(choice)}
    return Lead(lead, pitch, source_at, [tuple(s) for s in segments], parts)


class Lead:
    """What to chart: `audio` (rhythm), `pitch_audio` (for pitch detection), `source_at(t)` -> part
    name, `segments` [(start_s, end_s, part)], and `parts` {part: that part's full-length audio}."""

    def __init__(self, audio, pitch_audio, source_at, segments, parts):
        self.audio, self.pitch_audio, self.source_at = audio, pitch_audio, source_at
        self.segments, self.parts = segments, parts
        self.has_bass = any(s in ("bass", "beat") for _, _, s in segments)


def describe(segments):
    total = {}
    for a, b, s in segments:
        total[s] = total.get(s, 0.0) + (b - a)
    whole = sum(total.values()) or 1.0
    parts = sorted(total.items(), key=lambda kv: -kv[1])
    return ", ".join(f"{NAMES[s]} {100 * t / whole:.0f}%" for s, t in parts)
