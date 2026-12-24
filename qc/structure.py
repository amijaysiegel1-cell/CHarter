"""Song sections (for Clone Hero's practice mode) and the preview start."""

import math

import numpy as np
import librosa

from .audio import SR


def find_sections(stems, tm, duration):
    """Returns [(beat_pos, name)] starting on measure lines."""
    mix = stems["mix"]
    first = math.floor(float(tm.time_to_pos(0.0)) / 4) * 4
    last = float(tm.time_to_pos(duration))
    mpos = np.arange(first, last, 4.0)
    if len(mpos) < 6:
        return [(float(first), "Song")]
    mtimes = np.clip(tm.pos_to_time(mpos), 0, duration)

    hop = 512
    chroma = librosa.feature.chroma_cqt(y=mix, sr=SR, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=mix, sr=SR, n_mfcc=13, hop_length=hop)[1:]
    rms = librosa.feature.rms(y=mix, hop_length=hop)
    feats = np.vstack([chroma, mfcc, 20 * np.log10(rms + 1e-6)])
    frames = np.clip(librosa.time_to_frames(np.append(mtimes, duration), sr=SR, hop_length=hop), 0, feats.shape[1])
    cols = []
    for a, b in zip(frames[:-1], frames[1:]):
        b = max(b, a + 1)
        cols.append(feats[:, a:b].mean(axis=1) if a < feats.shape[1] else feats[:, -1])
    X = np.array(cols).T
    X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-6)

    k = int(np.clip(round(duration / 24.0), 3, 12))
    k = min(k, X.shape[1])
    bounds = sorted(set(int(b) for b in librosa.segment.agglomerative(X, k)) | {0})

    segs = list(zip(bounds, bounds[1:] + [X.shape[1]]))
    means = [X[:, a:b].mean(axis=1) for a, b in segs]
    labels, reps = [], []
    for m in means:
        sims = [float(np.dot(m, r) / (np.linalg.norm(m) * np.linalg.norm(r) + 1e-9)) for r in reps]
        if sims and max(sims) >= 0.6:
            labels.append(int(np.argmax(sims)))
        else:
            reps.append(m)
            labels.append(len(reps) - 1)

    names, seen, letter_of = [], {}, {}
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i, ((a, b), lab) in enumerate(zip(segs, labels)):
        unique = labels.count(lab) == 1
        seg_secs = float(mtimes[b] - mtimes[a]) if b < len(mtimes) else duration - float(mtimes[a])
        if i == 0 and unique and seg_secs < 40:
            name = "Intro"
        elif i == len(segs) - 1 and unique and i > 0:
            name = "Outro"
        else:
            if lab not in letter_of:
                letter_of[lab] = letters[len(letter_of) % 26]
            seen[lab] = seen.get(lab, 0) + 1
            name = "Part " + letter_of[lab] + ("" if seen[lab] == 1 else " " + str(seen[lab]))
        names.append((float(mpos[a]), name))
    return names


def preview_start(mix, duration, length=30.0):
    """Start (seconds) of the loudest `length`-second stretch."""
    if duration <= length + 5:
        return 0.0
    hop = SR // 2
    rms = librosa.feature.rms(y=mix, frame_length=hop * 2, hop_length=hop)[0]
    win = int(length * 2)
    if len(rms) <= win:
        return 0.0
    energy = np.convolve(rms ** 2, np.ones(win), mode="valid")
    return float(np.argmax(energy) * 0.5)
