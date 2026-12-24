"""Beat tracking and the chart's tempo map.

Positions are measured in beats from the song's first detected downbeat (beat 0); negative
positions are before it. Times are seconds in the original audio.
"""

import numpy as np
import librosa

from .audio import SR

HOP = 256
BEAT_SHIFT = -0.018   # librosa's beats land ~18 ms after the attacks (measured against human charts)
REFINE_WIN = 0.04     # seconds: move each tracked beat onto the nearest strong attack (0 = off)
REFINE_SHIFT = -0.01  # seconds added to refined beats (the attack curve peaks just after the hit)
FIT_TOL = 0.01        # seconds: how far beats may stray from one steady tempo before a new tempo starts


class TempoMap:
    def __init__(self, anchor_pos, anchor_time):
        self.pos = np.asarray(anchor_pos, dtype=float)
        self.time = np.asarray(anchor_time, dtype=float)
        self.p_first = (self.time[1] - self.time[0]) / (self.pos[1] - self.pos[0])
        self.p_last = (self.time[-1] - self.time[-2]) / (self.pos[-1] - self.pos[-2])

    def time_to_pos(self, t):
        t = np.asarray(t, dtype=float)
        out = np.interp(t, self.time, self.pos)
        out = np.where(t < self.time[0], self.pos[0] + (t - self.time[0]) / self.p_first, out)
        out = np.where(t > self.time[-1], self.pos[-1] + (t - self.time[-1]) / self.p_last, out)
        return out

    def pos_to_time(self, p):
        p = np.asarray(p, dtype=float)
        out = np.interp(p, self.pos, self.time)
        out = np.where(p < self.pos[0], self.time[0] + (p - self.pos[0]) * self.p_first, out)
        out = np.where(p > self.pos[-1], self.time[-1] + (p - self.pos[-1]) * self.p_last, out)
        return out

    def beat_len(self, t):
        """Seconds per beat at time t."""
        t = float(t)
        if t <= self.time[0]:
            return self.p_first
        if t >= self.time[-1]:
            return self.p_last
        i = int(np.searchsorted(self.time, t)) - 1
        return (self.time[i + 1] - self.time[i]) / (self.pos[i + 1] - self.pos[i])

    def tempo_changes(self):
        """[(pos, bpm)] starting with the lead-in tempo; only where the tempo changes."""
        out = [(None, 60.0 / self.p_first)]
        for i in range(len(self.pos) - 1):
            period = (self.time[i + 1] - self.time[i]) / (self.pos[i + 1] - self.pos[i])
            bpm = 60.0 / period
            if abs(bpm - out[-1][1]) >= 0.0005:
                out.append((float(self.pos[i]), bpm))
        return out

    def median_bpm(self):
        periods = np.diff(self.time) / np.diff(self.pos)
        return float(60.0 / np.median(periods))


FINE_HOP = 64     # ~3 ms steps, for placing beats and notes exactly on the attacks


def attack_envelope(y):
    """A sharp, fine-grained 'something just started' curve (spectral flux at ~3 ms steps)."""
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=FINE_HOP, n_fft=1024, lag=1, max_size=1)
    ref = np.percentile(env, 99.5)
    return env / (ref if ref > 0 else 1.0)


def snap_to_attacks(times, env, win, floor=0.15):
    """Move each time onto the sharpest attack within +-win seconds (nearer attacks preferred);
    times with no clear attack nearby stay put."""
    times = np.asarray(times, dtype=float).copy()
    if win <= 0 or not len(env):
        return times
    step = FINE_HOP / SR
    for i, t in enumerate(times):
        lo, hi = max(0, int((t - win) / step)), min(len(env), int((t + win) / step) + 1)
        if hi - lo < 3:
            continue
        seg = env[lo:hi]
        weight = 1.0 - 0.5 * np.abs(np.arange(lo, hi) * step - t) / win
        k = int(np.argmax(seg * weight))
        if seg[k] >= floor:
            times[i] = (lo + k) * step
    return times


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def _clean_beats(beats):
    beats = np.asarray(beats, dtype=float)
    med = float(np.median(np.diff(beats)))
    clean = [beats[0]]
    for b in beats[1:]:
        gap = b - clean[-1]
        if gap < 0.6 * med:
            continue
        if gap > 1.5 * med:
            k = int(round(gap / med))
            start = clean[-1]
            for j in range(1, k):
                clean.append(start + gap * j / k)
        clean.append(b)
    return np.asarray(clean)


def _fit_segments(beats, tol=None, min_len=4):
    """Piecewise-constant tempo: returns anchor beat indices and their (smoothed) times."""
    tol = FIT_TOL if tol is None else tol
    n = len(beats)
    idx = np.arange(n, dtype=float)
    bounds = [0]
    fits = []
    i = 0
    while i < n - 1:
        j = min(i + min_len, n - 1)
        a, b = np.polyfit(idx[i:j + 1], beats[i:j + 1], 1)
        while j < n - 1:
            jj = j + 1
            x, y = idx[i:jj + 1], beats[i:jj + 1]
            a2, b2 = np.polyfit(x, y, 1)
            if np.max(np.abs(y - (a2 * x + b2))) > tol:
                break
            j, a, b = jj, a2, b2
        bounds.append(j)
        fits.append((a, b))
        i = j
    times = [fits[0][0] * bounds[0] + fits[0][1]]
    for k, (a, b) in enumerate(fits):
        e = bounds[k + 1]
        t_end = a * e + b
        if t_end <= times[-1] + 0.05:          # keep time moving forward
            t_end = times[-1] + max(a, 0.2) * (e - bounds[k])
        times.append(t_end)
    return np.asarray(bounds), np.asarray(times)


def _downbeat_phase(beats, stems):
    """Which of the first 4 beats is a downbeat: kick/bass hits plus chord changes."""
    low_src = stems["drums"] + stems["bass"]
    S = np.abs(librosa.stft(low_src, n_fft=2048, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    low = librosa.amplitude_to_db(S[freqs < 150], ref=np.max)
    kick = librosa.onset.onset_strength(S=low, sr=SR, hop_length=HOP)
    frames = np.clip(librosa.time_to_frames(beats, sr=SR, hop_length=HOP), 0, len(kick) - 1)
    kick_at = np.array([kick[max(0, f - 2):f + 3].max() for f in frames])

    chroma = librosa.feature.chroma_cqt(y=stems["mix"], sr=SR, hop_length=512)
    bf = np.clip(librosa.time_to_frames(beats, sr=SR, hop_length=512), 0, chroma.shape[1] - 1)
    # sync columns: [before beat 0, beat 0->1, beat 1->2, ...]; change at beat i = col[i+1] - col[i]
    sync = librosa.util.sync(chroma, np.unique(bf), aggregate=np.median)
    change = np.zeros(len(beats))
    diff = np.linalg.norm(np.diff(sync, axis=1), axis=0)
    m = min(len(diff), len(beats))
    change[:m] = diff[:m]

    def z(v):
        s = v.std()
        return (v - v.mean()) / s if s > 0 else v * 0

    score = z(kick_at) + z(change)
    phases = [score[p::4].mean() if len(score[p::4]) else -1e9 for p in range(4)]
    return int(np.argmax(phases))


def _track(y):
    oenv = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, aggregate=np.median)
    _, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP, units="time", trim=False)
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 8:
        return None, 9.0
    beats = _clean_beats(beats)
    ibi = np.diff(beats)
    return beats, float(np.std(ibi) / np.median(ibi))


def _steady_grid(beats, tol=0.03, need=0.85):
    """If the beats fit one fixed tempo (programmed/clicked music), return that perfect grid."""
    period = float(np.median(np.diff(beats)))
    # number the beats one gap at a time, so a slightly-off first guess can't slip a whole beat
    steps = np.maximum(1, np.round(np.diff(beats) / period))
    k = np.concatenate([[0.0], np.cumsum(steps)])
    a, b = np.polyfit(k, beats, 1)
    res = beats - (a * k + b)
    if np.mean(np.abs(res) < tol) < need:
        return None
    inl = np.abs(res) < tol
    a, b = np.polyfit(k[inl], beats[inl], 1)
    return a * np.arange(k.min(), k.max() + 1) + b


def build_tempo_map(stems, duration):
    """Track beats and build a TempoMap. Falls back to a steady 120 BPM if tracking fails."""
    drums, mix = stems["drums"], stems["mix"]
    # Drums usually give the cleanest beat, but busy hi-hat rolls (trap) can fool the tracker;
    # then the full mix is steadier. Keep whichever is clearly steadier.
    beats_d, spread_d = _track(drums) if _rms(drums) > 0.15 * _rms(mix) else (None, 9.0)
    beats_m, spread_m = _track(mix)
    if beats_d is not None and spread_d <= 1.33 * spread_m:
        beats, source, spread = beats_d, "drums", spread_d
    else:
        beats, source, spread = beats_m, "mix", spread_m
    if beats is None:
        return TempoMap([0, 1], [0.0, 0.5]), {"fallback": True}

    if REFINE_WIN > 0:
        # the beat tracker's beats are smoothed guesses; pull each onto the actual drum/mix attack
        env = attack_envelope(drums if source == "drums" else mix)
        beats = np.sort(snap_to_attacks(beats, env, REFINE_WIN)) + REFINE_SHIFT
        shift = 0.0
    else:
        shift = BEAT_SHIFT
    grid = _steady_grid(beats)
    steady = grid is not None
    if steady:
        beats = grid
    beats = beats + shift
    d = _downbeat_phase(beats, stems)
    bounds, times = _fit_segments(beats)
    anchor_pos = bounds.astype(float) - d
    tm = TempoMap(anchor_pos, times)
    # Charts read best between 100 and 210 BPM; the tracker often locks onto half or double time
    octave = 1.0
    if tm.median_bpm() < 100:
        octave = 2.0
    elif tm.median_bpm() >= 210:
        octave = 0.5
    if octave != 1.0:
        tm = TempoMap(anchor_pos * octave, times)
    tm.steady = steady
    return tm, {"fallback": False, "source": source, "spread": round(spread, 3), "steady": steady,
                "downbeat_index": d, "beats": len(beats), "segments": len(bounds) - 1, "octave": octave}
