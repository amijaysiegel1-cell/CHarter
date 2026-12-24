"""Developer experiment: pick the tempo by how well drum hits fit each candidate's grid."""

import glob
import os
import sys

import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import audio, chart  # noqa: E402
from qc.audio import SR  # noqa: E402
from qc.tempo import HOP  # noqa: E402
from tools.tune import SONGS  # noqa: E402


def norm_ratio(r):
    while r >= 1.5:
        r /= 2
    while r < 0.75:
        r *= 2
    return r


def grid_score(beats, onset_times, onset_w):
    """Mean distance of onsets to the nearest 16th/triplet line, as a fraction of the 16th spacing."""
    if len(beats) < 8:
        return 9
    idx = np.interp(onset_times, beats, np.arange(len(beats)))
    ok = (onset_times > beats[0]) & (onset_times < beats[-1])
    idx, w = idx[ok], onset_w[ok]
    e4 = np.abs(idx * 4 - np.round(idx * 4))            # in 16ths
    e3 = np.abs(idx * 3 - np.round(idx * 3)) * 4 / 3    # triplet error expressed in 16ths
    e = np.minimum(e4, e3)
    return float(np.sum(e * w) / np.sum(w))


def main():
    cache = sys.argv[1]
    base_ok = new_ok = total = 0
    for f in sorted(glob.glob(os.path.join(SONGS, "*"))):
        if not os.path.exists(os.path.join(f, "notes.chart")):
            continue
        key = audio.file_key(os.path.join(f, "notes.chart"))
        d = audio.load_stems(cache, key)
        if d is None:
            continue
        drums, mix = d["drums"], d["mix"]
        h = chart.read_chart(os.path.join(f, "notes.chart"))
        hbpm = float(np.median([b for _, b in h["tempos"]]))
        src = drums if np.sqrt(np.mean(drums ** 2)) > 0.15 * np.sqrt(np.mean(mix ** 2)) else mix
        oenv = librosa.onset.onset_strength(y=src, sr=SR, hop_length=HOP, aggregate=np.median)
        on = librosa.onset.onset_detect(onset_envelope=oenv, sr=SR, hop_length=HOP, units="frames")
        on_t = librosa.frames_to_time(on, sr=SR, hop_length=HOP)
        on_w = oenv[on]
        _, b0 = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP, units="time", trim=False)
        base_bpm = 60 / np.median(np.diff(b0))
        tg = librosa.feature.tempo(onset_envelope=oenv, sr=SR, hop_length=HOP, aggregate=None)
        ac = librosa.autocorrelate(oenv, max_size=int(4 * SR / HOP))
        lags = np.arange(len(ac)) * HOP / SR
        valid = (lags > 60 / 220) & (lags < 60 / 50)
        peaks = librosa.util.peak_pick(ac, pre_max=3, post_max=3, pre_avg=3, post_avg=3, delta=0, wait=3)
        peaks = [p for p in peaks if valid[p]]
        peaks = sorted(peaks, key=lambda p: -ac[p])[:6]
        cands = sorted({round(60 / lags[p], 1) for p in peaks} | {round(base_bpm, 1)})
        scored = []
        for c in cands:
            _, bts = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP, units="time", trim=False,
                                             start_bpm=c, tightness=400)
            if len(bts) < 8:
                continue
            bpm = 60 / np.median(np.diff(bts))
            scored.append((grid_score(bts, on_t, on_w), bpm, c))
        best = min(scored)
        r_base = norm_ratio(base_bpm / hbpm)
        r_new = norm_ratio(best[1] / hbpm)
        total += 1
        base_ok += abs(r_base - 1) < 0.04
        new_ok += abs(r_new - 1) < 0.04
        print("%-40s human %5.1f  base %5.1f (%s)  new %5.1f (%s)   cands %s" % (
            os.path.basename(f)[:40], hbpm, base_bpm, "ok" if abs(r_base - 1) < 0.04 else "WRONG",
            best[1], "ok" if abs(r_new - 1) < 0.04 else "WRONG",
            " ".join("%.0f:%.3f" % (b, s) for s, b, _ in sorted(scored, key=lambda x: x[1]))), flush=True)
    print("base correct %d/%d, new correct %d/%d" % (base_ok, total, new_ok, total))


if __name__ == "__main__":
    main()
