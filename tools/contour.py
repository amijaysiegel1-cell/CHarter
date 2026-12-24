"""Developer tool: confusion matrix of fret movement (human vs auto) on matched note pairs."""

import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.compare import match  # noqa: E402
from tools.tune import SONGS, evaluate, load_song  # noqa: E402


def main():
    cache = sys.argv[1]
    cfg = {k: float(v) for k, v in (kv.split("=", 1) for kv in sys.argv[2:])}
    M = np.zeros((3, 3), int)
    pitch_vs_human = np.zeros((3, 3), int)
    for f in sorted(glob.glob(os.path.join(SONGS, "*"))):
        if not os.path.exists(os.path.join(f, "notes.chart")):
            continue
        song = load_song(f, cache)
        if not song:
            continue
        dbg = {}
        _, (ht, hr, hc, at, ar, ac, exp) = evaluate(song, cfg, dbg)
        tm = song["tm"]
        ev_by_t = {round(float(tm.pos_to_time(e.q)), 4): e for e in dbg["events"]}
        pairs = match(ht, at)
        for (i1, j1), (i2, j2) in zip(pairs, pairs[1:]):
            if i2 == i1 + 1 and j2 == j1 + 1:
                h = int(np.sign(hr[i2] - hr[i1])) + 1
                a = int(np.sign(ar[j2] - ar[j1])) + 1
                M[h, a] += 1
                e1, e2 = ev_by_t.get(round(at[j1], 4)), ev_by_t.get(round(at[j2], 4))
                if e1 and e2:
                    p = int(np.sign(round(e2.pitch) - round(e1.pitch))) + 1
                    pitch_vs_human[h, p] += 1
    lab = ["down", "same", "up"]
    for name, mat in (("frets (auto)", M), ("raw pitch", pitch_vs_human)):
        print(f"\nhuman \\ {name}   " + "  ".join("%6s" % l for l in lab) + "   acc")
        for i in range(3):
            print("%-20s" % lab[i] + "  ".join("%6d" % v for v in mat[i]) + "   %.2f" % (mat[i, i] / max(1, mat[i].sum())))
        print("overall agreement: %.3f" % (np.trace(mat) / max(1, mat.sum())))
        print("human move distribution:", np.round(mat.sum(1) / max(1, mat.sum()), 2), " auto:", np.round(mat.sum(0) / max(1, mat.sum()), 2))


if __name__ == "__main__":
    main()
