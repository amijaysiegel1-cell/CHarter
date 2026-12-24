"""Developer experiment: predict chord vs single note from the guitar's chroma at each note."""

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


def main():
    cache = sys.argv[1]
    feats, labels, song_ids = [], [], []
    per_song = []
    for sid, f in enumerate(sorted(glob.glob(os.path.join(SONGS, "*")))):
        if not os.path.exists(os.path.join(f, "notes.chart")):
            continue
        song = load_song(f, cache)
        if not song:
            continue
        _, (ht, hr, hc, at, ar, ac, exp) = evaluate(song, {})
        y = song["lead_audio"]
        chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP, n_octaves=5, fmin=librosa.note_to_hz("C2"))
        flat = librosa.feature.spectral_flatness(y=y, hop_length=HOP)[0]
        cent = librosa.feature.spectral_centroid(y=y, sr=SR, hop_length=HOP)[0]
        for i, j in match(ht, at):
            a = max(0, int((at[j] + 0.02) * SR / HOP))
            b = max(a + 1, int((at[j] + 0.10) * SR / HOP))
            v = chroma[:, a:b].mean(axis=1)
            v = v / (v.max() + 1e-9)
            srt = np.sort(v)[::-1]
            root = int(np.argmax(v))
            fifth = max(v[(root + 7) % 12], v[(root + 5) % 12])
            feats.append([srt[1], srt[2], fifth, float(np.mean(flat[a:b])), float(np.mean(cent[a:b])),
                          (v >= 0.5).sum(), (v >= 0.7).sum()])
            labels.append(bool(hc[i]))
            song_ids.append(sid)
        per_song.append((song["name"], float(hc.mean())))
    X = np.array(feats)
    y = np.array(labels)
    sids = np.array(song_ids)
    names = ["2nd", "3rd", "fifth", "flatness", "centroid", "n>=0.5", "n>=0.7"]
    print("human chord rate overall %.2f" % y.mean())
    for k, n in enumerate(names):
        r = np.corrcoef(X[:, k], y)[0, 1]
        print("%-10s corr with chord: %+.3f   mean(chord) %.3f  mean(single) %.3f" % (n, r, X[y, k].mean(), X[~y, k].mean()))
    # per-song: does the song's average feature predict the song's chord rate?
    print("\nper song: feature means vs human chord rate")
    for sid in np.unique(sids):
        m = sids == sid
        print("  chord %.2f   fifth %.2f  2nd %.2f  flat %.4f  cent %5.0f" % (y[m].mean(), X[m, 2].mean(), X[m, 0].mean(),
                                                                              X[m, 3].mean(), X[m, 4].mean()))
    # simple logistic regression, leave-one-song-out
    from sklearn.linear_model import LogisticRegression
    accs = []
    for sid in np.unique(sids):
        tr, te = sids != sid, sids == sid
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit((X[tr] - mu) / sd, y[tr])
        p = clf.predict((X[te] - mu) / sd)
        accs.append(float((p == y[te]).mean()))
    print("\nleave-one-song-out accuracy: %.3f (always-majority would be %.3f)" % (np.mean(accs), max(y.mean(), 1 - y.mean())))
    mu, sd = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit((X - mu) / sd, y)
    print("FULL FIT")
    print("CHORD_MU =", [round(float(v), 6) for v in mu])
    print("CHORD_SD =", [round(float(v), 6) for v in sd])
    print("CHORD_W =", [round(float(v), 4) for v in clf.coef_[0]])
    print("CHORD_B =", round(float(clf.intercept_[0]), 4))


if __name__ == "__main__":
    main()
