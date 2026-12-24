"""Steadier, more fun charts where a song repeats itself.

Beats that loop for a minute (a lot of rap, and many rock riffs) used to come out as one fret on every beat
(B B B B, bar after bar) or as a few scattered notes. Here the song's looping stretches are found from the
audio (each bar compared with the bars 1, 2 and 4 before it), and in those stretches:

  * a part that's just one note per beat gets 8th notes in between, on frets that move in a fixed pattern
    (B Y B O ...), so the loop plays like a groove instead of a metronome;
  * a part with only a few scattered notes gets a steady half-note pulse: a held note on beats 1 and 3
    wherever there's a gap.

Fills depend only on the bar's own notes, so bars that were charted the same get the same fill, and every
repeat of a loop plays the same way. Fill notes are marked weak, so Hard, Medium and Easy drop them first.
"""

import numpy as np

from .audio import SR

HOP = 512
MIN_BARS = 4           # a stretch must loop for at least this many bars
SIM = 0.75             # bar-to-bar onset-pattern similarity (0..1) that counts as the same loop
PERIODS = (1, 2, 4)    # loop lengths in bars
FILL_S = 0.04          # strength of a fill note (lowest, so easier difficulties drop fills first)
STEP_DIRS = (-1, 1, -1, 1)    # 8th fill per beat of the bar: below, above, below, above the beat's fret


def _onset_env(y):
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    return env / (np.percentile(env, 99) + 1e-9)


def bar_features(mix, tm, b0, b1):
    """Each bar's onset pattern (bars b0..b1-1, a bar = 4 beats from beat 0): the mix's onset strength on a
    16th grid, each spot the strongest within 46 ms (so a little timing drift doesn't matter), normalized."""
    from scipy.ndimage import maximum_filter1d
    env = maximum_filter1d(_onset_env(mix), size=5)
    feats = []
    for b in range(b0, b1):
        fr = (np.asarray(tm.pos_to_time(4 * b + np.arange(16) / 4.0)) * SR / HOP).astype(int)
        v = env[np.clip(fr, 0, len(env) - 1)]
        feats.append(v / (np.linalg.norm(v) + 1e-9))
    return np.array(feats)


def looping_bars(mix, tm, duration, b0, b1):
    """{bar: True} for bars whose onset pattern matches a bar 1, 2 or 4 bars before or after it."""
    lo = max(b0, int(np.ceil(float(tm.time_to_pos(0.0)) / 4)))
    hi = min(b1, int(np.floor(float(tm.time_to_pos(duration)) / 4)))
    if hi - lo < 2:
        return {}
    F = bar_features(mix, tm, lo, hi)
    out = {}
    for i in range(len(F)):
        out[lo + i] = any(0 <= i + d < len(F) and float(F[i] @ F[i + d]) >= SIM
                          for p in PERIODS for d in (-p, p))
    return out


def _bar_kind(evs, b):
    """'beats' (a note on every beat and little else), 'sparse' (a gap of at least 2 beats, few notes) or None."""
    qs = [ev.q - 4 * b for ev in evs]
    on = {int(round(q)) for q in qs if abs(q - round(q)) < 1 / 24}
    off = [q for q in qs if abs(q - round(q)) >= 1 / 24]
    if len(on & {0, 1, 2, 3}) >= 3 and len(off) <= 1:
        return "beats"
    edges = [0.0] + sorted(qs) + [4.0]
    if len(qs) <= 3 and max(b2 - a2 for a2, b2 in zip(edges, edges[1:])) >= 2:
        return "sparse"
    return None


def stretches(events, tm, mix):
    """[(first_bar, end_bar, kind)]: at least MIN_BARS bars in a row charted as one note per beat ('beats'),
    or with only a few notes over a looping beat ('sparse')."""
    if not events:
        return []
    by = {}
    for ev in events:
        by.setdefault(int(np.floor(ev.q / 4 + 1e-9)), []).append(ev)
    b0, b1 = min(by), max(by) + 1
    loop = looping_bars(mix, tm, len(mix) / SR, b0, b1)
    kinds = {b: _bar_kind(by.get(b, []), b) if by.get(b) else None for b in range(b0, b1)}
    out, b = [], b0
    while b < b1:
        k = kinds[b]
        if k is None:
            b += 1
            continue
        e = b
        while e < b1 and kinds[e] == k:
            e += 1
        if e - b >= MIN_BARS and (k == "beats" or np.mean([loop.get(x, False) for x in range(b, e)]) >= 0.6):
            out.append((b, e, k))
        b = e
    return out


def _main(ev):
    if ev.open or (ev.frets and min(ev.frets) < 0):
        return -1
    return int(ev.fret if ev.fret is not None else min(ev.frets))


def _between(p, n, beat_in_bar):
    """The fret of an 8th fill after a note on fret p, before a note on fret n."""
    if p < 0:
        p = 0
    if n < 0:
        n = p
    if p == n:
        f = p + STEP_DIRS[beat_in_bar % 4]
        return f if 0 <= f <= 4 else p - STEP_DIRS[beat_in_bar % 4]
    if abs(p - n) >= 2:
        return (p + n) // 2                # a passing note on the way
    f = p + (p - n)                        # step away, then back
    return f if 0 <= f <= 4 else n + (n - p)


def fill(events, tm, mix, cfg=None, min_gap=0.11):
    """Add fills in looping, monotone stretches. events: placed and sustained notes (q, frets, sus_end set),
    in order. Returns (events with fills, [(first_bar, end_bar, kind, notes added)])."""
    from .notes import Event
    runs = stretches(events, tm, mix)
    if not runs:
        return events, []
    qs = np.array([ev.q for ev in events])
    added, report = [], []
    for a, z, kind in runs:
        lo, hi = 4 * a, 4 * z
        idx = [k for k in range(len(events)) if lo - 1e-6 <= qs[k] < hi - 1e-6]
        on = {int(round(qs[k])): k for k in idx if abs(qs[k] - round(qs[k])) < 1 / 24}
        new = []
        if kind == "beats":
            for b in range(lo, hi):
                k, k2 = on.get(b), on.get(b + 1)
                if k is None or k2 is None or events[k].sus_end is not None:
                    continue
                t0, t1 = float(tm.pos_to_time(b)), float(tm.pos_to_time(b + 1))
                if (t1 - t0) / 2 < min_gap:          # too fast for 8ths here
                    continue
                if np.any(np.abs(qs - (b + 0.5)) < 0.2):
                    continue
                f = _between(_main(events[k]), _main(events[k2]), b - lo)
                new.append((b + 0.5, f, None))
        else:
            for h in range(lo, hi, 2):
                if np.any(np.abs(qs - h) < 0.75):
                    continue
                prev = np.nonzero(qs < h)[0]
                nxt = np.nonzero(qs > h)[0]
                f = _main(events[prev[-1]]) if len(prev) else (_main(events[nxt[0]]) if len(nxt) else 2)
                next_q = qs[nxt[0]] if len(nxt) else h + 2
                end = min(h + 2, next_q) - 0.25
                new.append((h, f, end if end - h >= 1 else None))
        if new:
            report.append((a, z, "8ths" if kind == "beats" else "half notes", len(new)))
            added += new
    if not added:
        return events, report
    for q, f, end in added:
        ev = Event(float(tm.pos_to_time(q)), FILL_S, src="fill", origin="fill")
        ev.q, ev.fret, ev.frets, ev.open, ev.sus_end = float(q), f, (f,), f < 0, end
        events.append(ev)
    events.sort(key=lambda e: e.q)
    return events, report
