"""Developer tool: grow the listening network's training set cheaply ("compact harvest").

    python tools\\harvest.py <harvest_dir> [--max-gb 28] [--max-songs 3000] [--exclude-cache DIR ...]

The older route (fetch_charts.py + dataset.py) kept every song's separated instruments, about 75 MB a song,
so 30 GB held about 400 songs. The network only needs the spectrogram of those instruments: 7 x 64 bands
at 86 frames a second, one byte each, about 9 MB for a 4-minute song. So this tool streams:

    download one .sng (audio + human chart)  ->  split it into instruments on the graphics card
    ->  save <key>_mel.npy (the network's input) + <key>.chart/.mid + <key>.json  ->  delete the package

and the same 30 GB holds several thousand songs. A thread downloads the next packages while the
current one is being split, so the graphics card never waits for the network.

Same rules as fetch_charts.py: Expert guitar part, no reported chart issues, 1.5-8 minutes, never any
chart of the library test songs, never a song already in a training cache. Put an empty file named
PAUSE in harvest_dir to pause between songs (delete it to go on); STOP ends the run cleanly.
Resumable: songs already in harvest_dir's manifest are skipped.

--fret-features (2026-12-20) also keeps what the fret model learns from: the split instruments go to a
staging folder for a moment, CPU workers run tools\\frets.py's extraction on them (about 0.7 MB of rows per
song, plus the tempo map), and the instruments are deleted again. The fret model is the most data-hungry
of CHarter's models (each doubling of its songs is worth about 1.4 points of contour).
"""

import argparse
import csv
import glob
import json
import os
import queue
import random
import shutil
import sys
import tempfile
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import audio, onsetnet  # noqa: E402
from qc.sng import Sng  # noqa: E402
from tools import fetch_charts as fc  # noqa: E402

# (label, search filters, how many to take). Weighted toward what CHarter is asked to chart most and
# scores lowest on (hip-hop), with broad rock/metal/pop/electronic for variety.
MIX = [
    ("hip-hop", {"genre": "hip-hop"}, 420), ("hip hop", {"genre": "hip hop"}, 120), ("rap", {"genre": "rap"}, 260),
    ("trap", {"genre": "trap"}, 120), ("r&b", {"genre": "r&b"}, 80),
    ("pop", {"genre": "pop"}, 260), ("electronic", {"genre": "electronic"}, 160), ("edm", {"genre": "edm"}, 60),
    ("alternative", {"genre": "alternative"}, 220), ("nu metal", {"genre": "nu metal"}, 120),
    ("rock", {"genre": "rock"}, 320), ("metal", {"genre": "metal"}, 260), ("punk", {"genre": "punk"}, 120),
    ("indie", {"genre": "indie"}, 120), ("Harmonix", {"charter": "Harmonix"}, 120),
    ("Neversoft", {"charter": "Neversoft"}, 60),
    # 2026-12-20: more variety for the second round (the 28 GB cap still ends the run)
    ("hard rock", {"genre": "hard rock"}, 160), ("emo", {"genre": "emo"}, 100),
    ("post-hardcore", {"genre": "post-hardcore"}, 100), ("metalcore", {"genre": "metalcore"}, 100),
    ("grunge", {"genre": "grunge"}, 80), ("progressive", {"genre": "progressive"}, 80),
    ("pop punk", {"genre": "pop punk"}, 80), ("funk", {"genre": "funk"}, 60), ("soul", {"genre": "soul"}, 40),
    ("country", {"genre": "country"}, 60), ("blues", {"genre": "blues"}, 60), ("ska", {"genre": "ska"}, 40),
    ("j-rock", {"genre": "j-rock"}, 60), ("anime", {"genre": "anime"}, 60), ("video game", {"genre": "video game"}, 80),
    ("synthwave", {"genre": "synthwave"}, 40), ("dubstep", {"genre": "dubstep"}, 40), ("reggae", {"genre": "reggae"}, 30),
    ("rap rock", {"genre": "rap rock"}, 60), ("hip-hop/rap", {"genre": "hip-hop/rap"}, 120),
]
SKIP_AUDIO = {"crowd", "preview"}


def dir_bytes(d):
    return sum(os.path.getsize(p) for p in glob.glob(os.path.join(d, "*")) if os.path.isfile(p))


def candidates(rng, seen, done_md5, per_group):
    """Yield (label, chart info) in MIX order, from random result pages of each search."""
    for label, filters, want in MIX:
        took = per_group.get(label, 0)
        if took >= want:
            continue
        try:
            first = fc.search(1, per_page=1, **dict(filters))
        except Exception as e:                                  # noqa: BLE001
            print("  search failed for %s: %s" % (label, e), flush=True)
            continue
        pages = max(1, min(100, (first.get("found") or 0) // 100))
        order = list(range(1, pages + 1))
        rng.shuffle(order)
        for page in order:
            if took >= want:
                break
            try:
                data = fc.search(page, **dict(filters)).get("data") or []
            except Exception:                                   # noqa: BLE001
                continue
            rng.shuffle(data)
            for c in data:
                if took >= want:
                    break
                key = (fc.norm(c.get("artist")), fc.norm(c.get("name")))
                if c.get("md5") in done_md5 or key in seen or not fc.usable(c) or fc.is_test_song(*key):
                    continue
                seen.add(key)
                done_md5.add(c["md5"])
                took += 1
                yield label, c


def downloader(gen, tmp_dir, out_q, stop):
    for label, c in gen:
        if stop.is_set():
            break
        try:
            path = fc.download(c, tmp_dir)
        except Exception as e:                                  # noqa: BLE001
            print("  download failed %s - %s: %s" % (c.get("artist"), c.get("name"), e), flush=True)
            continue
        out_q.put((label, c, path))
        time.sleep(0.3)                                         # be polite to the server
    out_q.put(None)


def fret_init():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"                   # workers stay off the graphics card ("" is unset on Windows)


def fret_job(stage, dest, key):
    """CPU worker: the fret model's training rows for one staged song; then its instruments are deleted."""
    t = time.time()
    from tools import frets
    try:
        status = frets.extract_one(stage, key)
    except Exception as e:                                      # noqa: BLE001
        status = "failed: %s" % str(e)[:100]
    for suffix in ("_frets_%s.npz" % frets.VERSION, "_tm.pkl"):
        p = os.path.join(stage, key + suffix)
        if os.path.exists(p):
            os.replace(p, os.path.join(dest, key + suffix))
    for p in glob.glob(os.path.join(stage, key + "*")):
        try:
            os.remove(p)
        except OSError:
            pass
    return key, status, time.time() - t


def process(sng_path, out_dir, device, stage=None):
    """Package -> <key>_mel.npy + chart + json in out_dir. Returns (key, status, seconds of audio). With
    stage, the split instruments are also saved there (FLAC) for the fret extraction."""
    key = audio.file_key(sng_path)
    s = Sng(sng_path)
    chart_name = "notes.chart" if "notes.chart" in s.files else ("notes.mid" if "notes.mid" in s.files else None)
    if chart_name is None:
        return key, "no chart", 0
    auds = [n for n in s.files if os.path.splitext(n)[1].lower() in (".opus", ".ogg", ".mp3", ".wav", ".flac")
            and os.path.splitext(n)[0].lower() not in SKIP_AUDIO]
    if not auds:
        return key, "no audio", 0
    with tempfile.TemporaryDirectory() as td:
        parts = []
        for n in auds:
            p = os.path.join(td, n)
            with open(p, "wb") as fh:
                fh.write(s.read(n))
            parts.append(audio.load_audio(p))
    n = max(p.shape[1] for p in parts)
    mix = np.zeros((2, n), np.float32)
    for p in parts:
        mix[:, :p.shape[1]] += p
    mix /= max(1.0, float(np.abs(mix).max()))
    stems = audio.separate(mix, device=device, cache_dir=stage, cache_key=key if stage else None)
    q = onsetnet.mel_frames(stems, device=device)
    np.save(os.path.join(out_dir, key + "_mel.npy"), q)
    for d in ([out_dir, stage] if stage else [out_dir]):
        with open(os.path.join(d, key + os.path.splitext(chart_name)[1]), "wb") as fh:
            fh.write(s.read(chart_name))
    try:
        delay = float(s.meta.get("delay", 0) or 0)            # song.ini delay: audio plays this many ms later
    except (TypeError, ValueError):
        delay = 0.0
    return key, ("ok", delay), n / audio.SR_FULL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dest")
    ap.add_argument("--max-gb", type=float, default=28.0, help="stop when harvest_dir holds this many GB")
    ap.add_argument("--max-songs", type=int, default=3000)
    ap.add_argument("--exclude-cache", nargs="*", default=[], help="training caches whose songs to skip")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--prefetch", type=int, default=3)
    ap.add_argument("--fret-features", action="store_true", help="also extract the fret model's training rows")
    ap.add_argument("--fret-workers", type=int, default=4)
    ap.add_argument("--cpu", action="store_true", help="split on the processor (tests)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(args.dest, exist_ok=True)
    tmp_dir = os.path.join(args.dest, "_downloading")
    os.makedirs(tmp_dir, exist_ok=True)
    for p in glob.glob(os.path.join(tmp_dir, "*")):           # leftovers from an interrupted run
        os.remove(p)

    seen = fc.known_songs(args.exclude_cache + [args.dest])
    manifest = os.path.join(args.dest, "manifest.csv")
    done_md5, per_group = set(), {}
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                done_md5.add(row["md5"])
                per_group[row["group"]] = per_group.get(row["group"], 0) + 1
                seen.add((fc.norm(row["artist"]), fc.norm(row["name"])))
    count = len(done_md5)
    new_file = not os.path.exists(manifest)
    mf = open(manifest, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(mf, fieldnames=["group", "artist", "name", "charter", "genre", "md5", "key", "status",
                                       "seconds", "mb", "process_s"])
    if new_file:
        w.writeheader()

    import torch
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    stage, pool, pending = None, None, set()
    if args.fret_features:
        import concurrent.futures as cf
        stage = args.dest.rstrip("/\\") + "_stage"
        os.makedirs(stage, exist_ok=True)
        for p in glob.glob(os.path.join(stage, "*")):           # leftovers from an interrupted run
            os.remove(p)
        pool = cf.ProcessPoolExecutor(max_workers=args.fret_workers, initializer=fret_init)

    def collect(block):
        done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED if block else cf.ALL_COMPLETED, timeout=None if block else 0)
        for f in done:
            pending.discard(f)
            try:
                k, st, dt = f.result()
                print("  frets %s: %s (%.0fs)" % (k, st, dt), flush=True)
            except Exception as e:                              # noqa: BLE001
                print("  frets job failed: %s" % e, flush=True)
    rng = random.Random(args.seed)
    q = queue.Queue(maxsize=args.prefetch)
    stop = threading.Event()
    th = threading.Thread(target=downloader, args=(candidates(rng, seen, done_md5, per_group), tmp_dir, q, stop),
                          daemon=True)
    th.start()
    used = dir_bytes(args.dest)
    t_start, n_ok = time.time(), 0
    print("harvest: %d songs already, %.2f GB used, budget %.1f GB" % (count, used / 1e9, args.max_gb), flush=True)
    while True:
        if os.path.exists(os.path.join(args.dest, "STOP")):
            print("STOP file found: ending", flush=True)
            break
        while os.path.exists(os.path.join(args.dest, "PAUSE")):
            time.sleep(5)
        if count >= args.max_songs or used > args.max_gb * 1e9:
            print("budget reached: %d songs, %.2f GB" % (count, used / 1e9), flush=True)
            break
        item = q.get()
        if item is None:
            print("no more search results", flush=True)
            break
        label, c, path = item
        t = time.time()
        try:
            key, status, secs = process(path, args.dest, device, stage)
        except Exception as e:                                  # noqa: BLE001
            key, status, secs = audio.file_key(path), "failed: %s" % str(e)[:120], 0
            if device == "cuda":
                torch.cuda.empty_cache()
        mb = os.path.getsize(path) / 1e6
        try:
            os.remove(path)
        except OSError:
            pass
        delay = 0.0
        if isinstance(status, tuple):
            status, delay = status
        if status == "ok":
            meta = {"name": "%s - %s" % (c.get("artist"), c.get("name")), "delay": delay,
                    "charter": c.get("charter") or "", "genre": c.get("genre") or "", "group": label,
                    "md5": c["md5"], "source": "chorus"}
            for d in ([args.dest, stage] if stage else [args.dest]):
                with open(os.path.join(d, key + ".json"), "w", encoding="utf-8") as fh:
                    json.dump(meta, fh)
            n_ok += 1
            if pool is not None:
                pending.add(pool.submit(fret_job, stage, args.dest, key))
        elif stage:
            for p in glob.glob(os.path.join(stage, key + "*")):
                os.remove(p)
        if pool is not None:
            if pending:
                collect(False)
            while len(pending) >= 2 * args.fret_workers:        # don't let staged instruments pile up
                collect(True)
        count += 1
        used = dir_bytes(args.dest)
        w.writerow({"group": label, "artist": c.get("artist"), "name": c.get("name"), "charter": c.get("charter"),
                    "genre": c.get("genre"), "md5": c["md5"], "key": key, "status": status,
                    "seconds": round(secs, 1), "mb": round(mb, 1), "process_s": round(time.time() - t, 1)})
        mf.flush()
        rate = n_ok / max(1e-9, (time.time() - t_start) / 3600)
        print("[%d] %-11s %s - %s: %s (%.0fs, %.0f songs/h, %.2f GB)" % (
            count, label, c.get("artist"), c.get("name"), status, time.time() - t, rate, used / 1e9), flush=True)
    stop.set()
    if pool is not None:
        print("waiting for %d fret extractions..." % len(pending), flush=True)
        while pending:
            collect(True)
        pool.shutdown()
    mf.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("harvest done: %d new songs this run, %.2f GB" % (n_ok, used / 1e9), flush=True)


if __name__ == "__main__":
    sys.exit(main())
