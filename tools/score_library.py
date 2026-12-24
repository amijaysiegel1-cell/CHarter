"""Score Quick Charter against the human charts in your Clone Hero library.

    .venv\\Scripts\\python.exe tools\\score_library.py                 (installed note picker vs hand-tuned)
    .venv\\Scripts\\python.exe tools\\score_library.py --model some.pkl  (score another picker model)
    .venv\\Scripts\\python.exe tools\\score_library.py --fret-model some.pt  (score another fret model)
    .venv\\Scripts\\python.exe tools\\score_library.py Deftones Creed    (only songs whose folder matches)

For every song folder in the library that has a human chart (notes.chart or notes.mid), Quick Charter
charts the song's audio from scratch and the Expert guitar notes are compared with the human ones:

  F1        how many notes match a human note within 60 ms (1.00 = every note, nothing extra)
  dens      our note count / the human note count (1.00 = same density)
  <30ms     share of our notes within 30 ms of the nearest human note (timing tightness)
  contour   when the human chart moves up/down/stays, how often ours does the same
  chordOK   how often a note is a chord in ours exactly when it is one in the human chart
  susF1     how well our held notes (sustains of at least half a beat) match the human's held notes
  len25     of the notes both charts hold, the share held for about as long (within 25%)
  beat      how well our beat lines match the human chart's (within 70 ms; half/double tempo scores low)
  hopoOK    how often a note is a hammer-on/pull-off (or tap) in ours exactly when it is one in the human chart

With a learned fret model (qc\\fret_model.pt) the same notes are also scored with the hand-written fret
rules and sustains ("rules"), so the two are compared on identical notes.

The first run separates each song into instruments once (about 15 s per song on the graphics card)
and keeps them in training\\testcache, so later runs take about 30 s per song.
"""

import argparse
import glob
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qc import audio, fretnet, paths, picker  # noqa: E402
from tools import tune  # noqa: E402
from tools.compare import expert_events, match, song_audio  # noqa: E402

LIBRARY = paths.songs_dir()
CACHE = os.path.join(ROOT, "training", "testcache")
# the songs the hand-tuned settings were tuned on (scores for these are the ones quoted before 2026-12-08)
FIRST11 = ("Genesis", "My Sacrifice", "One Last Breath", "With Arms Wide Open", "7 Words", "Be Quiet and Drive",
           "Bored", "Change (In the House", "Hole in the Earth", "Rx Queen", "Warm Safe Place")


def human_folders(library, only):
    out = []
    for f in sorted(glob.glob(os.path.join(library, "*"))):
        if not os.path.isdir(f) or os.path.basename(f).lower() == "auto charts":
            continue
        if tune.chart_file(f) is None:
            continue
        ini = os.path.join(f, "song.ini")
        if os.path.exists(ini) and "quick charter" in open(ini, encoding="utf-8", errors="replace").read().lower():
            continue                                    # an auto chart, not a human one
        if only and not any(o.lower() in os.path.basename(f).lower() for o in only):
            continue
        out.append(f)
    return out


def ensure_stems(folder, cache, device):
    key = audio.file_key(tune.chart_file(folder))
    if audio.has_stems(cache, key):
        return
    with tempfile.TemporaryDirectory() as td:
        src = song_audio(folder, td)
        mix = audio.load_audio(src)
    audio.separate(mix, device=device, cache_dir=cache, cache_key=key)


def score(song, cfg, dbg=None):
    s, det = tune.evaluate(song, cfg, dbg)
    s["_expert"] = det[6]
    ht, at = det[0], det[3]
    idx = np.clip(np.searchsorted(ht, at), 1, len(ht) - 1)
    near = np.where(np.abs(ht[idx] - at) < np.abs(ht[idx - 1] - at), ht[idx], ht[idx - 1])
    s["tight30"] = float(np.mean(np.abs(at - near) < 0.03)) if len(at) else 0.0
    return s


def human_track(c, diff):
    """{tick: frozenset(frets)} of one human difficulty (-1 = open), or None if it's missing or a copy of Expert."""
    by = {}
    for tick, lane, _ in c["tracks"].get(diff, []):
        if 0 <= lane <= 4 or lane == 7:
            by.setdefault(tick, set()).add(-1 if lane == 7 else lane)
    return {t: frozenset(v) for t, v in by.items()}


def lower_scores(song, dbg, expert):
    """Hard/Medium/Easy made from CHarter's own Expert, by the rules and by the learned reducer, each compared
    with the human chart's difficulty: F1 (60 ms), count ratio, and exact frets on the matched notes."""
    from qc import notes as qn
    tm, human = song["tm"], song["human"]
    n_exp = len(human_track(human, "Expert"))
    out = {}
    for mode, lr in (("rules", 0.0), ("learned", 1.0)):
        lower = qn.lower_tracks(dbg.get("events") or [], expert, tm, {"learned_reduce": lr})
        for d in ("Hard", "Medium", "Easy"):
            h = human_track(human, d)
            if not (0.1 * n_exp <= len(h) <= 0.98 * n_exp):
                continue
            hk = sorted(h)
            ht = np.array([human["to_sec"](t) for t in hk])
            ours = lower[d]
            at = np.array([float(tm.pos_to_time(n[0])) for n in ours])
            pairs = match(ht, at)
            prec, rec = len(pairs) / max(1, len(at)), len(pairs) / max(1, len(ht))
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            fr = np.mean([frozenset(ours[j][1]) == h[hk[i]] for i, j in pairs]) if pairs else 0.0
            out[(mode, d)] = {"F1": f1, "count": len(at) / max(1, len(ht)), "frets": float(fr)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*", help="only songs whose folder name contains one of these")
    ap.add_argument("--model", default="", help="score this picker model instead of qc\\picker_model.pkl")
    ap.add_argument("--fret-model", default="", help="score this fret model instead of qc\\fret_model.pt")
    ap.add_argument("--reduce-model", default="", help="score this Hard/Medium/Easy model instead of qc\\reduce_model.pkl")
    ap.add_argument("--set", default="", help="KEY=V,KEY=V: settings for every run (qc\\notes.py SETTINGS)")
    ap.add_argument("--no-fret-compare", action="store_true", help="skip the rule-frets comparison")
    ap.add_argument("--no-lower", action="store_true", help="skip the Hard/Medium/Easy comparison (rules vs learned)")
    ap.add_argument("--lower-all", action="store_true", help="compare Hard/Medium/Easy for every run, not just the first")
    ap.add_argument("--library", default=LIBRARY)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--no-compare", action="store_true", help="skip the hand-tuned comparison")
    ap.add_argument("--groove", action="store_true",
                    help="keep the 8th / half-note fills in repetitive parts (off by default: humans don't chart them, "
                         "so they'd only blur the comparison)")
    ap.add_argument("--variant", action="append", default=[],
                    help="also score NAME:KEY=VALUE,KEY=VALUE (settings from qc\\notes.py SETTINGS), e.g. net:net_pick=1")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.model:
        picker.MODEL_PATH = os.path.abspath(args.model)
    if args.fret_model:
        fretnet.MODEL_PATH = os.path.abspath(args.fret_model)
    if args.reduce_model:
        from qc import reduce as qreduce
        qreduce.MODEL_PATH = os.path.abspath(args.reduce_model)
    os.makedirs(args.cache, exist_ok=True)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = [("installed", {"picker": 1.0})] if os.path.exists(picker.MODEL_PATH) else []
    if not runs:
        print("no note picker model at %s: scoring hand-tuned only" % picker.MODEL_PATH)
    elif os.path.exists(fretnet.MODEL_PATH) and not args.no_fret_compare:
        runs.append(("rules", {"picker": 1.0, "fret_model": 0.0}))
    for v in args.variant:
        name, _, sets = v.partition(":")
        runs.append((name, dict({"picker": 1.0}, **{k: float(x) for k, _, x in
                                                   (s.partition("=") for s in sets.split(",") if s)})))
    if not args.no_compare or not runs:
        runs.append(("hand-tuned", {"picker": 0.0, "fret_model": 0.0}))
    if not args.groove:
        for _, cfg in runs:
            cfg["groove_fill"] = 0.0
    if args.set:
        base = {k: float(x) for k, _, x in (s.partition("=") for s in args.set.split(",") if s)}
        for _, cfg in runs:
            for k, x in base.items():
                cfg.setdefault(k, x)
    folders = human_folders(args.library, args.only)
    print("%d human-charted songs in %s" % (len(folders), args.library), flush=True)
    results = {name: [] for name, _ in runs}
    lower_rows = {name: [] for name, _ in runs}
    for i, f in enumerate(folders):
        name = os.path.basename(f)
        try:
            ensure_stems(f, args.cache, device)
            song = tune.load_song(f, args.cache)
        except Exception as e:                          # noqa: BLE001
            print("[%d/%d] %s: could not load (%s)" % (i + 1, len(folders), name, e), flush=True)
            continue
        line = []
        for ri, (run, cfg) in enumerate(runs):
            dbg = {} if (ri == 0 or args.lower_all) and not args.no_lower else None
            s = score(song, cfg, dbg)
            if dbg is not None:
                lw = lower_scores(song, dbg, s["_expert"])
                if lw:
                    lower_rows[run].append((name, lw))
                    line.append("lower F1 rules %.2f learned %.2f" % (
                        np.mean([v["F1"] for (m, _), v in lw.items() if m == "rules"]),
                        np.mean([v["F1"] for (m, _), v in lw.items() if m == "learned"])))
            s.pop("_expert", None)
            results[run].append((name, s))
            line.append("%s F1 %.2f dens %.2f contour %.2f beat %.2f" % (run, s["F1"], s["density"], s["contour"],
                                                                         s["beat"]))
        print("[%d/%d] %-48s %s" % (i + 1, len(folders), name[:48], " | ".join(line)), flush=True)

    def avg(rows, k):
        return float(np.nanmean([s[k] for _, s in rows])) if rows else float("nan")

    print()
    for run, rows in results.items():
        first = [r for r in rows if any(t.lower() in r[0].lower() for t in FIRST11)]
        rest = [r for r in rows if r not in first]
        print("== %-11s all %2d songs: F1 %.3f  dens %.2f  <30ms %.2f  contour %.3f  chordOK %.3f  susOK %.3f  "
              "susF1 %.3f  len25 %.3f  held %.3f (human %.3f)   | first 11: F1 %.3f | other %d: F1 %.3f"
              % (run, len(rows), avg(rows, "F1"), avg(rows, "density"), avg(rows, "tight30"), avg(rows, "contour"),
                 avg(rows, "chordOK"), avg(rows, "susOK"), avg(rows, "susF1"), avg(rows, "len25"), avg(rows, "heldA"),
                 avg(rows, "heldH"), avg(first, "F1"), len(rest), avg(rest, "F1")))
        print("   %-11s beat lines %.3f  hopoOK %.3f  hammer-ons %.3f (human %.3f)  median BPM ours %.0f, human %.0f"
              % ("", avg(rows, "beat"), avg(rows, "hopoOK"), avg(rows, "hopoA"), avg(rows, "hopoH"),
                 float(np.median([s["bpm"] for _, s in rows])) if rows else 0,
                 float(np.median([s["hbpm"] for _, s in rows])) if rows else 0))
    for run, rows in lower_rows.items():
        if not rows:
            continue
        print()
        print("Hard/Medium/Easy from CHarter's own Expert vs the human difficulty (%s's notes):" % run)
        print("diff    method    songs     F1  count  frets=")
        for d in ("Hard", "Medium", "Easy"):
            for m in ("rules", "learned"):
                v = [lw[(m, d)] for _, lw in rows if (m, d) in lw]
                if v:
                    print("%-7s %-8s %6d  %.3f  %5.2f  %.3f" % (d, m, len(v), np.mean([x["F1"] for x in v]),
                                                              np.mean([x["count"] for x in v]),
                                                              np.mean([x["frets"] for x in v])))


if __name__ == "__main__":
    main()
