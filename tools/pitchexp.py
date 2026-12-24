"""Developer experiment: which pitch signal best predicts the human chart's fret movement?"""

import glob
import os
import sys

import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc.audio import SR  # noqa: E402
from tools.compare import match  # noqa: E402
from tools.tune import SONGS, evaluate, load_song  # noqa: E402

HOP = 256


def cqt_pitch(y, fmin_note, n_oct, harmonics=(1, 2, 3, 4)):
    fmin = librosa.note_to_hz(fmin_note)
    n_bins = 12 * (n_oct + 3)
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=fmin, n_bins=n_bins, bins_per_octave=12))
    C = librosa.amplitude_to_db(C, ref=np.max) + 80
    C = np.maximum(C, 0)
    nb = 12 * n_oct
    H = np.zeros((nb, C.shape[1]))
    for h, w in zip(harmonics, (1.0, 0.6, 0.4, 0.3)):
        off = int(round(12 * np.log2(h)))
        H += w * C[off:off + nb]
    midi0 = librosa.note_to_midi(fmin_note)
    return midi0 + np.argmax(H, axis=0), H.max(axis=0)


def at_times(track, times, win=(0.02, 0.09)):
    out = []
    for t in times:
        a = max(0, int((t + win[0]) * SR / HOP))
        b = max(a + 1, int((t + win[1]) * SR / HOP))
        seg = track[a:b]
        out.append(float(np.median(seg)) if len(seg) else np.nan)
    return np.array(out)


def main():
    cache = sys.argv[1]
    signals = ["bp_root", "bp_pc_same", "chroma80", "chroma85", "chroma90", "chroma95", "always_same"]
    M = {s: np.zeros((3, 3), int) for s in signals}
    for f in sorted(glob.glob(os.path.join(SONGS, "*"))):
        if not os.path.exists(os.path.join(f, "notes.chart")):
            continue
        song = load_song(f, cache)
        if not song:
            continue
        dbg = {}
        _, (ht, hr, hc, at, ar, ac, exp) = evaluate(song, {}, dbg)
        tm = song["tm"]
        ev_by_t = {round(float(tm.pos_to_time(e.q)), 4): e for e in dbg["events"]}
        chroma = librosa.feature.chroma_cqt(y=song["lead_audio"], sr=SR, hop_length=HOP)

        def chroma_at(t):
            a = max(0, int((t + 0.02) * SR / HOP))
            b = max(a + 1, int((t + 0.10) * SR / HOP))
            v = chroma[:, a:b].mean(axis=1)
            return v / (np.linalg.norm(v) + 1e-9)
        chv = [chroma_at(t) for t in at]
        pairs = match(ht, at)
        for (i1, j1), (i2, j2) in zip(pairs, pairs[1:]):
            if not (i2 == i1 + 1 and j2 == j1 + 1):
                continue
            h = int(np.sign(hr[i2] - hr[i1])) + 1
            e1, e2 = ev_by_t.get(round(at[j1], 4)), ev_by_t.get(round(at[j2], 4))
            if not (e1 and e2):
                continue
            p1, p2 = round(e1.pitch), round(e2.pitch)
            sim = float(np.dot(chv[j1], chv[j2]))
            bp = 0 if p1 % 12 == p2 % 12 else np.sign(p2 - p1)
            vals = {"bp_root": np.sign(p2 - p1), "bp_pc_same": bp, "always_same": 0}
            for thr in (80, 85, 90, 95):
                vals[f"chroma{thr}"] = 0 if sim >= thr / 100 else (bp if bp != 0 else np.sign(p2 - p1) or 1)
            for s in signals:
                v = vals[s]
                if np.isnan(v):
                    v = 0
                M[s][h, int(v) + 1] += 1
        print("done", song["name"], flush=True)
    for s in signals:
        m = M[s]
        print("%-14s agreement %.3f   per-class acc down %.2f same %.2f up %.2f   auto dist %s" % (
            s, np.trace(m) / m.sum(), m[0, 0] / max(1, m[0].sum()), m[1, 1] / max(1, m[1].sum()),
            m[2, 2] / max(1, m[2].sum()), np.round(m.sum(0) / m.sum(), 2)))


if __name__ == "__main__":
    main()
