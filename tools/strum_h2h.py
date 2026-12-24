"""Head-to-head: CHarter vs STRUM (OCTAVE's charter) on the human-charted songs in your Clone Hero library.

    .venv\\Scripts\\python.exe tools\\strum_h2h.py OUT_DIR              (prepare, run STRUM, score both)
    .venv\\Scripts\\python.exe tools\\strum_h2h.py OUT_DIR --score-only (score again from STRUM's saved output)

Both charters get the same audio of each song (the song's own audio files mixed together, as score_library.py
does) and their Expert charts are compared with the human chart, three ways:

  F1@60   CHarter's usual score: a note counts if it's within 60 ms of a human note
  F1@100  within 100 ms
  F1@100o within 100 ms after sliding the whole chart up to 200 ms to line up best (STRUM's published method)

Guitar is scored for both. Bass and drums are scored for STRUM only (CHarter doesn't chart them on its own),
on the songs whose human chart has them. STRUM was trained on ~3,300 community charts, which may include some
of these songs; CHarter's training excludes them.
"""

import argparse
import glob
import json
import os
import re
import sys
import tempfile
import threading

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qc import audio, chart, chartfile, strum  # noqa: E402
from tools import tune  # noqa: E402
from tools.compare import expert_events, match, song_audio  # noqa: E402
from tools.score_library import CACHE, LIBRARY, ensure_stems, human_folders  # noqa: E402


def onset_scores(ht, at):
    ht, at = np.sort(np.asarray(ht, float)), np.sort(np.asarray(at, float))

    def f1(tp):
        p, r = tp / max(1, len(at)), tp / max(1, len(ht))
        return 2 * p * r / max(1e-9, p + r), p, r

    f60, p60, r60 = f1(len(match(ht, at, 0.06)))
    f100, _, _ = f1(len(match(ht, at, 0.10)))
    best, best_off = 0, 0.0
    for off in np.arange(-0.2, 0.2001, 0.01):
        tp = len(match(ht, at + off, 0.10))
        if tp > best:
            best, best_off = tp, off
    f100o, p100o, r100o = f1(best)
    return {"F1@60": f60, "P@60": p60, "R@60": r60, "F1@100": f100, "F1@100o": f100o, "P@100o": p100o,
            "R@100o": r100o, "offset_ms": 1000 * best_off, "density": len(at) / max(1, len(ht)),
            "n_human": int(len(ht)), "n_auto": int(len(at))}


def shape_scores(ht, hr, hc, at, ar, ac):
    pairs = match(ht, at)
    agree = tot = 0
    for (i1, j1), (i2, j2) in zip(pairs, pairs[1:]):
        if i2 == i1 + 1 and j2 == j1 + 1:
            tot += 1
            agree += int(np.sign(hr[i2] - hr[i1]) == np.sign(ar[j2] - ar[j1]))
    chord = float(np.mean([hc[i] == ac[j] for i, j in pairs])) if pairs else 0.0
    return {"contour": agree / max(1, tot), "chordOK": chord}


def human_part(folder, inst):
    """Expert note times of a human chart's bass or drums part (None if it has none)."""
    cpath = tune.chart_file(folder)
    if cpath.endswith(".chart"):
        text = open(cpath, encoding="utf-8-sig", errors="replace").read()
        c = chartfile.parse(text)
        om = re.search(r"Offset\s*=\s*([-\d.]+)", text)
        off = float(om.group(1)) if om else 0.0                 # as chart.read_chart does for the guitar
        tr = c["tracks"].get("Expert" + {"bass": "DoubleBass", "drums": "Drums"}[inst])
        if not tr or not tr["notes"]:
            return None
        ok = (lambda ln: ln <= 5 or ln == 32) if inst == "drums" else (lambda ln: ln <= 4 or ln == 7)
        ticks = sorted({n["tick"] for n in tr["notes"] if ok(n["lane"])})
        return np.array([chartfile.tick_to_sec(c, t) + off for t in ticks]) if ticks else None
    h = chart.read_midi(cpath, track_names=({"bass": "PART BASS", "drums": "PART DRUMS"}[inst],))
    ticks = sorted({t for t, _, _ in h["tracks"]["Expert"]})
    return np.array([h["to_sec"](t) for t in ticks]) if ticks else None


def strum_events(notes):
    times = np.array([t for t, _, _ in notes])
    roots = np.array([min(l if isinstance(l, int) else l[1] for l in lanes) for _, lanes, _ in notes])
    chords = np.array([len(lanes) > 1 for _, lanes, _ in notes])
    return times, roots, chords


def prepare(folders, in_dir):
    """Each song's audio as a FLAC with no tags, named by number (so STRUM can't look anything up online)."""
    import soundfile as sf
    os.makedirs(in_dir, exist_ok=True)
    files = []
    for i, f in enumerate(folders):
        out = os.path.join(in_dir, "h2h_%02d.flac" % i)
        if not os.path.exists(out):
            with tempfile.TemporaryDirectory() as td:
                mix = audio.load_audio(song_audio(f, td))
            sf.write(out, mix.T, audio.SR_FULL, format="FLAC")
        files.append(out)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="working folder (STRUM's input copies, its charts and the results)")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--library", default=LIBRARY)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folders = human_folders(args.library, [])
    print("%d human-charted songs" % len(folders), flush=True)
    in_dir, strum_dir = os.path.join(args.out, "in"), os.path.join(args.out, "strum")

    charter = {}

    def run_charter():
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for i, f in enumerate(folders):
            try:
                ensure_stems(f, CACHE, device)
                song = tune.load_song(f, CACHE)
                s, det = tune.evaluate(song, {"picker": 1.0})
                ht, hr, hc, at, ar, ac, _ = det
                charter[i] = dict(onset_scores(ht, at), **shape_scores(ht, hr, hc, at, ar, ac))
                print("CHarter [%d/%d] %s F1@60 %.3f" % (i + 1, len(folders), os.path.basename(f)[:40],
                                                       charter[i]["F1@60"]), flush=True)
            except Exception as e:                       # noqa: BLE001
                print("CHarter [%d/%d] %s failed: %s" % (i + 1, len(folders), os.path.basename(f), e), flush=True)

    th = threading.Thread(target=run_charter)
    th.start()
    if not args.score_only:
        files = prepare(folders, in_dir)
        print("running STRUM on %d songs (first run downloads its models)" % len(files), flush=True)
        last = [""]

        def on_event(ev):
            msg = ev.get("message") or ""
            if ev.get("kind") != "progress" or msg == last[0]:
                return
            last[0] = msg
            if re.search(r"Processing \d+/|Finished processing|Download|checkpoint|error|fail", msg, re.I):
                print("STRUM:", msg[:160], flush=True)

        strum.run(strum_dir, files=files, tracks={"guitar": True, "bass": True, "drums": True, "keys": False,
                                                 "vocals": False}, on_event=on_event,
                  log=lambda m: print(m[:200], flush=True) if "error" in m.lower() or "Traceback" in m else None)
    th.join()

    rows = []
    for i, f in enumerate(folders):
        name = os.path.basename(f)
        outs = [d for d in glob.glob(os.path.join(strum_dir, "*")) if "h2h_%02d" % i in os.path.basename(d)
                and os.path.exists(os.path.join(d, "notes.mid"))]
        row = {"song": name, "charter": charter.get(i)}
        if outs:
            parts = strum.read_parts(os.path.join(outs[0], "notes.mid"))
            song = tune.load_song(f, CACHE)
            ht, hr, hc = expert_events(song["human"])
            if "guitar" in parts and parts["guitar"]["notes"].get("Expert"):
                at, ar, ac = strum_events(parts["guitar"]["notes"]["Expert"])
                row["strum_guitar"] = dict(onset_scores(ht, at), **shape_scores(ht, hr, hc, at, ar, ac))
            for inst in ("bass", "drums"):
                hp = human_part(f, inst)
                if hp is not None and inst in parts and parts[inst]["notes"].get("Expert"):
                    row["strum_" + inst] = onset_scores(hp, [t for t, _, _ in parts[inst]["notes"]["Expert"]])
        rows.append(row)
        sg = row.get("strum_guitar")
        print("%-44s CHarter %s | STRUM %s" % (name[:44], "%.3f" % row["charter"]["F1@60"] if row["charter"] else "  -  ",
                                              "%.3f" % sg["F1@60"] if sg else "  -  "), flush=True)

    def avg(key, metric):
        v = [r[key][metric] for r in rows if r.get(key)]
        return (float(np.mean(v)), len(v)) if v else (float("nan"), 0)

    both = [r for r in rows if r.get("charter") and r.get("strum_guitar")]
    print("\n== Guitar, Expert, on the %d songs both charted ==" % len(both))
    print("%-10s %8s %8s %8s %8s %8s %8s %8s" % ("", "F1@60", "F1@100", "F1@100o", "dens", "contour", "chordOK", "prec60"))
    for key, label in (("charter", "CHarter"), ("strum_guitar", "STRUM")):
        m = {k: float(np.mean([r[key][k] for r in both])) for k in
             ("F1@60", "F1@100", "F1@100o", "density", "contour", "chordOK", "P@60")}
        print("%-10s %8.3f %8.3f %8.3f %8.2f %8.3f %8.3f %8.3f" % (label, m["F1@60"], m["F1@100"], m["F1@100o"],
                                                                m["density"], m["contour"], m["chordOK"], m["P@60"]))
    wins = sum(r["charter"]["F1@60"] > r["strum_guitar"]["F1@60"] for r in both)
    print("CHarter scores higher (F1@60) on %d of %d songs" % (wins, len(both)))
    for inst in ("bass", "drums"):
        m, n = avg("strum_" + inst, "F1@60")
        m2, _ = avg("strum_" + inst, "F1@100o")
        print("STRUM %-6s on %2d songs with a human %s part: F1@60 %.3f  F1@100o %.3f" % (inst, n, inst, m, m2))
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
