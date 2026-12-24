"""Free disk space: rewrite cached separated instruments (<key>.npz, 16-bit floats) as lossless FLAC
(<key>.stems.flac + <key>.stems.txt), about half the size. Every reader goes through qc.audio.load_stems,
which reads both formats, so nothing else changes.

    python tools\\compact_stems.py <cache dir> ... [--dry-run]

Each file is checked after writing (read back and compared with the original) before the .npz is deleted.
"""

import argparse
import glob
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import audio  # noqa: E402

STEM_NPZ = re.compile(r"^[0-9a-f]{16}\.npz$")


def convert(cache, key):
    src = os.path.join(cache, key + ".npz")
    with np.load(src) as d:                           # closed again before the .npz is deleted
        if "mix" not in d.files:
            return 0, "not stems"
        stems = {k: d[k].astype(np.float32) for k in d.files}
    audio.save_stems(cache, key, stems)
    back = audio.load_stems(cache, key)                # load_stems prefers the new FLAC file
    # each instrument must come back within 16-bit rounding of its own loudest sample
    bad = [k for k, v in stems.items()
           if float(np.abs(back[k][:len(v)] - v).max()) > 2.0 / 32768 * max(1e-6, float(np.abs(v).max())) + 1e-6]
    worst = len(bad)
    if set(back) != set(stems) or bad:
        for ext in (audio.STEM_FLAC, audio.STEM_INFO):
            p = os.path.join(cache, key + ext)
            if os.path.exists(p):
                os.remove(p)
        return 0, "check failed (%d instruments)" % worst
    before = os.path.getsize(src)
    after = os.path.getsize(os.path.join(cache, key + audio.STEM_FLAC))
    os.remove(src)
    return before - after, "ok %.0f -> %.0f MB" % (before / 1e6, after / 1e6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    saved, n = 0, 0
    for c in args.caches:
        files = sorted(f for f in os.listdir(c) if STEM_NPZ.match(f))
        print("%s: %d stem files" % (c, len(files)), flush=True)
        for i, f in enumerate(files):
            if args.limit and n >= args.limit:
                break
            key = f[:-4]
            if args.dry_run:
                continue
            t = time.time()
            try:
                s, msg = convert(c, key)
            except Exception as e:                              # noqa: BLE001
                s, msg = 0, "failed: %s" % e
            saved += s
            n += 1
            print("[%d/%d] %s %s (%.1fs) saved so far %.2f GB" % (i + 1, len(files), key, msg, time.time() - t,
                                                               saved / 1e9), flush=True)
    print("done: %d files, %.2f GB freed" % (n, saved / 1e9), flush=True)


if __name__ == "__main__":
    sys.exit(main())
