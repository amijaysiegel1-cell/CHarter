"""Developer tool: try many settings at once against the cached test songs.

    python tools\\sweep.py <cache_dir> "<python dict of lists>"
    e.g. python tools\\sweep.py cache "{'onset_delta': [0.07, 0.1], 'bp_extra_amp': [0.55, 0.7]}"
"""

import ast
import glob
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.tune import SONGS, evaluate, load_song  # noqa: E402


def main():
    cache = sys.argv[1]
    grid = ast.literal_eval(sys.argv[2]) if len(sys.argv) > 2 else {}
    songs = []
    for f in sorted(glob.glob(os.path.join(SONGS, "*"))):
        if os.path.exists(os.path.join(f, "notes.chart")):
            s = load_song(f, cache)
            if s:
                songs.append(s)
    print(f"{len(songs)} songs")
    keys = list(grid)
    combos = list(itertools.product(*[grid[k] for k in keys])) or [()]
    results = []
    for combo in combos:
        cfg = dict(zip(keys, combo))
        rows = [evaluate(s, cfg)[0] for s in songs]
        avg = {k: float(np.mean([r[k] for r in rows])) for k in ("F1", "prec", "rec", "contour", "density", "chordOK", "off")}
        results.append((cfg, avg))
        print("%-60s F1 %.3f  prec %.3f  rec %.3f  contour %.3f  dens %.2f  chordOK %.2f  off %5.1f" % (
            cfg, avg["F1"], avg["prec"], avg["rec"], avg["contour"], avg["density"], avg["chordOK"], avg["off"]), flush=True)
    best = max(results, key=lambda r: r[1]["F1"])
    print("BEST F1:", best)


if __name__ == "__main__":
    main()
