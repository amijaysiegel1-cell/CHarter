"""Developer tool: how well do two different human charters agree on the same song?

    python tools\\human_agreement.py <download_dir> [--songs 40]

Takes songs from training\\sng\\manifest.csv, looks each one up on Chorus Encore, and when someone else also
charted it (different charter, Expert guitar), downloads both charts and compares their Expert guitar
notes the same way Quick Charter is scored (F1, notes within 60 ms). The two charts may be synced to
different audio rips, so the best global offset within +-3 s is used first. Pairs where one charter's
name contains the other's, or that agree almost perfectly (F1 >= 0.98), are likely ports or copies of
one chart and are reported apart. This is the realistic ceiling for "match a human chart": a human
matching another human.
"""

import argparse
import csv
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import chart  # noqa: E402
from qc.sng import Sng  # noqa: E402
from tools import fetch_charts as fc  # noqa: E402
from tools.compare import match  # noqa: E402


def expert_times(sng_path):
    s = Sng(sng_path)
    delay = float(s.meta.get("delay", 0) or 0) / 1000.0
    if "notes.chart" in s.files:
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "notes.chart")
            with open(p, "wb") as fh:
                fh.write(s.read("notes.chart"))
            h = chart.read_chart(p)
    elif "notes.mid" in s.files:
        h = chart.read_midi(s.read("notes.mid"))
    else:
        return None
    ticks = sorted({t for t, _, _ in h["tracks"]["Expert"]})
    return np.array([h["to_sec"](t) for t in ticks]) - delay


def agreement(a, b):
    def f_at(off):
        return 2 * len(match(a, b + off)) / max(1, len(a) + len(b))
    coarse = max(np.arange(-3.0, 3.0001, 0.02), key=f_at)          # different audio rips: find the sync
    off = max(np.arange(coarse - 0.03, coarse + 0.0301, 0.002), key=f_at)
    return f_at(off), off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dest")
    ap.add_argument("--songs", type=int, default=40)
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                         "training", "sng", "manifest.csv"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(args.dest, exist_ok=True)
    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    # official charts first (Harmonix/Neversoft songs are the most re-charted), then the rest
    rows.sort(key=lambda r: r["group"] not in ("Harmonix", "Neversoft"))
    results = []
    for r in rows:
        if len(results) >= args.songs:
            break
        try:
            found = fc.search(1, per_page=25, name=r["name"], artist=r["artist"]).get("data") or []
        except Exception:                               # noqa: BLE001
            continue
        same = [c for c in found if fc.norm(c.get("name")) == fc.norm(r["name"]) and
                fc.norm(c.get("artist")) == fc.norm(r["artist"]) and fc.usable(c)]
        first = next((c for c in same if c.get("md5") == r["md5"]), None)
        other = next((c for c in same if c.get("md5") != r["md5"] and
                      (c.get("charter") or "").lower() != (r["charter"] or "").lower()), None)
        if first is None or other is None:
            continue
        ca, cb = (first.get("charter") or "").lower(), (other.get("charter") or "").lower()
        port = bool(ca and cb and (ca in cb or cb in ca))
        try:
            pa, pb = fc.download(first, args.dest), fc.download(other, args.dest)
            a, b = expert_times(pa), expert_times(pb)
        except Exception as e:                          # noqa: BLE001
            print("  skip %s: %s" % (r["name"], e), flush=True)
            continue
        if a is None or b is None or len(a) < 100 or len(b) < 100:
            continue
        f, off = agreement(np.sort(a), np.sort(b))
        copy = port or f >= 0.98
        results.append((r["artist"], r["name"], first.get("charter"), other.get("charter"), f, len(b) / len(a), off, copy))
        print("%-50s %-18s vs %-18s F1 %.3f  notes %.2fx  offset %+5.0f ms%s" % (
            ("%s - %s" % (r["artist"], r["name"]))[:50], (first.get("charter") or "")[:18],
            (other.get("charter") or "")[:18], f, len(b) / len(a), off * 1000,
            "  (likely a port/copy)" if copy else ""), flush=True)
    for label, rows_ in (("all pairs", results), ("independent charts only", [x for x in results if not x[7]])):
        if rows_:
            f1 = np.array([x[4] for x in rows_])
            print("%-24s %2d songs: mean F1 %.3f, median %.3f, 25%% of songs below %.2f"
                  % (label, len(f1), f1.mean(), np.median(f1), np.percentile(f1, 25)))


if __name__ == "__main__":
    main()
