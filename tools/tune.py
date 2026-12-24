"""Developer tool: fast scoring against human charts using cached stems/pitches.

    python tools\\tune.py <cache_dir> [--set key=value ...] [--show "song substring" START END]
"""

import argparse
import glob
import hashlib
import os
import pickle
import re
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import audio, chart, notes, paths, tempo  # noqa: E402
from qc import lead as leadmod  # noqa: E402
from tools.compare import expert_events, match  # noqa: E402

SONGS = paths.songs_dir()


def chart_file(folder):
    """The human chart in a song folder: notes.chart, else notes.mid (None if neither)."""
    for name in ("notes.chart", "notes.mid"):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            return p
    return None


def load_song(folder, cache):
    cpath = chart_file(folder)
    if cpath is None:
        return None
    key = audio.file_key(cpath)
    stems = audio.load_stems(cache, key)
    if stems is None:
        return None
    duration = len(stems["mix"]) / audio.SR
    ld = leadmod.build_lead(stems, os.environ.get("QC_FOLLOW", "auto"))
    lead_audio, pitch_audio, source_at, segments = ld.audio, ld.pitch_audio, ld.source_at, ld.segments
    kinds = sorted({s for _, _, s in segments})
    has_bass = ld.has_bass
    # one instrument for the whole song: reuse the older per-instrument pitch cache
    lead = kinds[0] if len(kinds) == 1 else "mixed" + hashlib.sha1(repr(segments).encode()).hexdigest()[:8]
    tm_path = os.path.join(cache, key + "_tm.pkl")      # delete these after changing tempo.py
    if os.path.exists(tm_path):
        with open(tm_path, "rb") as fh:
            tm = pickle.load(fh)
    else:
        tm, _ = tempo.build_tempo_map(stems, duration)
        with open(tm_path, "wb") as fh:
            pickle.dump(tm, fh)
    p_path = os.path.join(cache, key + "_" + lead + "_pitch.npy")
    if os.path.exists(p_path):
        pitches = np.load(p_path)
    else:
        import soundfile as sf
        with tempfile.TemporaryDirectory() as td:
            wav = os.path.join(td, "lead.wav")
            sf.write(wav, pitch_audio, audio.SR)
            pitches = notes.detect_pitches(wav, min_freq=30 if has_bass else 55)
        np.save(p_path, pitches)
    human = chart.read_chart(cpath) if cpath.endswith(".chart") else chart.read_midi(cpath)
    return {"name": os.path.basename(folder), "chart_path": cpath, "stems": stems, "lead": leadmod.describe(segments), "tm": tm,
            "pitches": pitches, "human": human, "lead_audio": lead_audio, "source_at": source_at, "has_bass": has_bass,
            "steady": bool(getattr(tm, "steady", False)), "parts": ld.parts}


def human_sustains(h):
    """Per human Expert note (in expert_events order): held (at least half a beat) and held length in s."""
    by = {}
    for tick, _, ln in h["tracks"]["Expert"]:
        by[tick] = max(by.get(tick, 0), int(ln))
    ticks = sorted(by)
    held = np.array([by[t] >= h["res"] / 2 for t in ticks], dtype=bool)
    secs = np.array([h["to_sec"](t + by[t]) - h["to_sec"](t) for t in ticks])
    return held, secs


def sustain_scores(pairs, h_held, h_secs, a_held, a_secs):
    """On matched notes: how often both hold or both don't (susOK), F1 over held notes (susF1), and for notes
    both hold, the share whose lengths are within 25% of each other (len25)."""
    if not pairs:
        return 0.0, 0.0, 0.0
    i = np.array([p[0] for p in pairs])
    j = np.array([p[1] for p in pairs])
    hh, ah = h_held[i], a_held[j]
    tp = float(np.sum(hh & ah))
    prec, rec = tp / max(1.0, ah.sum()), tp / max(1.0, hh.sum())
    both = hh & ah
    r = np.abs(np.log2(np.maximum(a_secs[j][both], 1e-3) / np.maximum(h_secs[i][both], 1e-3)))
    return (float(np.mean(hh == ah)), 2 * prec * rec / max(1e-9, prec + rec),
            float(np.mean(r <= np.log2(1.25))) if len(r) else 0.0)


def _hopo_natural(ticks, by, thr):
    """Clone Hero's own hammer-ons: a single note close after a note it isn't part of."""
    out, prev = [], None
    for t in ticks:
        fs = by[t]
        out.append(prev is not None and len(fs) == 1 and t - prev[0] <= thr and next(iter(fs)) not in prev[1])
        prev = (t, fs)
    return np.array(out, dtype=bool)


def human_hopos(path, h):
    """Per human Expert note (expert_events order): a hammer-on/pull-off or tap in Clone Hero, forced
    flags included (.chart: N 5 flips, N 6 tap; .mid: notes 101 force on, 102 force off, 104 tap)."""
    by = {}
    for tick, lane, _ in h["tracks"]["Expert"]:
        by.setdefault(tick, set()).add(-1 if lane == 7 else lane)
    ticks = sorted(by)
    res = h["res"]
    if path.endswith(".chart"):
        nat = _hopo_natural(ticks, by, res * 65 / 192)
        text = open(path, encoding="utf-8-sig", errors="replace").read()
        m = re.search(r"\[ExpertSingle\]\s*\{(.*?)\}", text, re.S)
        forced, tap = set(), set()
        for line in (m.group(1) if m else "").splitlines():
            mm = re.match(r"\s*(\d+)\s*=\s*N\s+([56])\s", line)
            if mm:
                (forced if mm.group(2) == "5" else tap).add(int(mm.group(1)))
        return np.array([(n != (t in forced)) or (t in tap) for t, n in zip(ticks, nat)], dtype=bool)
    import mido
    nat = _hopo_natural(ticks, by, res * 170 / 480)
    spans = {101: [], 102: [], 104: []}
    mid = mido.MidiFile(path, clip=True)
    for tr in mid.tracks:
        if tr.name.strip().upper() not in ("PART GUITAR", "T1 GEMS"):
            continue
        tick, on = 0, {}
        for msg in tr:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0 and msg.note in spans:
                on[msg.note] = tick
            elif msg.type in ("note_off", "note_on") and msg.note in on:
                spans[msg.note].append((on.pop(msg.note), tick))
        break
    def inside(t, k):
        return any(a <= t < max(b, a + 1) for a, b in spans[k])
    out = []
    for t, n in zip(ticks, nat):
        out.append(True if inside(t, 101) or inside(t, 104) else (False if inside(t, 102) else bool(n)))
    return np.array(out, dtype=bool)


def our_hopos(exp):
    """Per note of our Expert track: a hammer-on in Clone Hero (CHarter writes no forced flags)."""
    by, ticks = {}, []
    for q, frets, _ in exp:
        t = int(round(q * chart.RES))
        by[t] = set(frets)
        ticks.append(t)
    return _hopo_natural(ticks, by, chart.RES * 65 / 192)


def beat_f1(human, tm, span, tol=0.07):
    """Our beat lines vs the human chart's (each within 70 ms), over the charted span."""
    lo, hi = span
    hb, k = [], 0
    while True:
        t = human["to_sec"](k * human["res"])
        if t > hi + 0.5 or k > 100000:
            break
        if t >= lo - 0.5:
            hb.append(t)
        k += 1
    ob = tm.pos_to_time(np.arange(np.ceil(tm.time_to_pos(lo - 0.5)), np.floor(tm.time_to_pos(hi + 0.5)) + 1))
    m = len(match(np.array(hb), ob, tol))
    return 2 * m / max(1, len(hb) + len(ob))


def evaluate(song, cfg, dbg=None):
    tm = song["tm"]
    tracks, sp, stats = notes.chart_lead(song["lead_audio"], song["stems"]["mix"], None, tm, cfg,
                                         pitch_notes=song["pitches"], debug=dbg, source_at=song["source_at"],
                                         has_bass=song["has_bass"], steady=song["steady"], parts=song["parts"],
                                         drums=song["stems"]["drums"], stems=song["stems"])
    exp = tracks["Expert"]
    cexp = exp                         # the notes as the chart file has them (same times)
    if dict(notes.SETTINGS, **(cfg or {})).get("learned_octave", 0) > 0:
        from qc import octave
        tm, f, ph = octave.for_song(tm, song["stems"], song["steady"])
        cexp = octave.remap_notes(exp, f, ph)
    at = np.array([float(tm.pos_to_time(n[0])) for n in cexp])
    ar = np.array([min(n[1]) for n in exp])
    ac = np.array([len(n[1]) > 1 for n in exp])
    ht, hr, hc = expert_events(song["human"])
    pairs = match(ht, at)
    tp = len(pairs)
    prec, rec = tp / max(1, len(at)), tp / max(1, len(ht))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    agree = tot = 0
    exact = 0
    for (i1, j1), (i2, j2) in zip(pairs, pairs[1:]):
        if i2 == i1 + 1 and j2 == j1 + 1:
            tot += 1
            agree += int(np.sign(hr[i2] - hr[i1]) == np.sign(ar[j2] - ar[j1]))
    chord_agree = np.mean([hc[i] == ac[j] for i, j in pairs]) if pairs else 0
    h_held, h_secs = human_sustains(song["human"])
    a_held = np.array([n[2] is not None for n in exp], dtype=bool)
    a_secs = np.array([float(tm.pos_to_time(n[2]) - tm.pos_to_time(n[0])) if n[2] is not None else 0.0 for n in cexp])
    sus_ok, sus_f1, len25 = sustain_scores(pairs, h_held, h_secs, a_held, a_secs)
    offs = [at[j] - ht[i] for i, j in pairs]
    hopo_ok = hopo_h = hopo_a = float("nan")
    if song.get("chart_path") and len(exp):
        try:
            from qc import hopo
            flags = set()
            if dict(notes.SETTINGS, **(cfg or {})).get("learned_hopo", 0) > 0:
                flags = hopo.forced_flags({"Expert": cexp}, tm, chart.RES, diffs=("Expert",)).get("Expert", set())
            hh, ah = human_hopos(song["chart_path"], song["human"]), hopo.played(cexp, chart.RES, flags)
            if len(hh) == len(ht):
                hopo_h, hopo_a = float(hh.mean()), float(ah.mean())
                hopo_ok = float(np.mean([hh[i] == ah[j] for i, j in pairs])) if pairs else 0.0
        except Exception:                               # noqa: BLE001
            pass
    beat = beat_f1(song["human"], tm, (ht.min(), ht.max())) if len(ht) else 0.0
    tpw = len(match(ht, at, 0.1))
    pw, rw = tpw / max(1, len(at)), tpw / max(1, len(ht))
    return {"F1w": 2 * pw * rw / max(1e-9, pw + rw), "F1": f1, "prec": prec, "rec": rec, "contour": agree / max(1, tot), "density": len(at) / max(1, len(ht)),
            "chordH": float(hc.mean()), "chordA": float(ac.mean()) if len(ac) else 0, "chordOK": float(chord_agree),
            "susOK": sus_ok, "susF1": sus_f1, "len25": len25,
            "heldH": float(h_held.mean()) if len(h_held) else 0.0, "heldA": float(a_held.mean()) if len(a_held) else 0.0,
            "hopoOK": hopo_ok, "hopoH": hopo_h, "hopoA": hopo_a, "beat": beat,
            "off": 1000 * float(np.median(offs)) if offs else 0, "bpm": tm.median_bpm(),
            "hbpm": float(np.median([b for _, b in song["human"]["tempos"]]))}, (ht, hr, hc, at, ar, ac, exp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--show", nargs=3, default=None)
    args = ap.parse_args()
    cfg = {k: float(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    folders = [f for f in glob.glob(os.path.join(SONGS, "*")) if os.path.exists(os.path.join(f, "notes.chart"))]
    rows = []
    for f in sorted(folders):
        song = load_song(f, args.cache)
        if song is None:
            continue
        if args.show and args.show[0].lower() not in song["name"].lower():
            continue
        dbg = {}
        s, detail = evaluate(song, cfg, dbg)
        rows.append((song["name"], s, song["lead"]))
        if args.show:
            ht, hr, hc, at, ar, ac, exp = detail
            t0, t1 = float(args.show[1]), float(args.show[2])
            evs = {round(float(song["tm"].pos_to_time(e.q)), 3): e for e in dbg["events"]}
            print("HUMAN" + " " * 30 + "AUTO")
            hs = [(t, r, c) for t, r, c in zip(ht, hr, hc) if t0 <= t <= t1]
            as_ = [(t, n) for t, n in zip(at, exp) if t0 <= t <= t1]
            for k in range(max(len(hs), len(as_))):
                left = "%7.3f %s%s" % (hs[k][0], "GRYBO"[hs[k][1]] if 0 <= hs[k][1] < 5 else "open", "+" if hs[k][2] else " ") if k < len(hs) else ""
                right = ""
                if k < len(as_):
                    t, n = as_[k]
                    e = evs.get(round(t, 3))
                    right = "%7.3f %-4s p=%s pcs=%s s=%.2f %s" % (t, "".join("GRYBO"[f] for f in n[1]),
                                                                  "%.0f" % e.pitch if e else "?", e.pcs if e else "",
                                                                  e.s if e else 0, e.src if e else "")
                print("%-35s%s" % (left, right))

    print("\n%-40s %5s %5s %5s %5s %6s %5s %5s %5s %5s %6s %5s" % ("song", "F1", "F1w", "prec", "rec", "contr", "dens",
                                                                 "chdH", "chdA", "chdOK", "off", "bpm"))
    for name, s, lead in rows:
        print("%-40s %5.2f %5.2f %5.2f %5.2f %6.2f %5.2f %5.2f %5.2f %5.2f %6.1f %5.0f/%3.0f %s" % (
            name[:40], s["F1"], s["F1w"], s["prec"], s["rec"], s["contour"], s["density"], s["chordH"], s["chordA"],
            s["chordOK"], s["off"], s["bpm"], s["hbpm"], lead))
    if rows:
        print("%-40s %5.2f %5.2f %5.2f %6.2f %5.2f" % ("AVERAGE", *[np.mean([r[1][k] for r in rows])
                                                                for k in ("F1", "prec", "rec", "contour", "density")]))


if __name__ == "__main__":
    main()
