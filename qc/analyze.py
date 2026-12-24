"""Re-chart a song that already has a chart, onto that chart's own beat grid.

The editor uses this for prompt edits like "re-chart the bridge following the vocals" or "more notes
in the chorus": the charter runs on the chart folder's audio, using the existing tempo map, so new
notes land on the same grid and can be spliced into any part of the chart.
"""

import math
import os
import tempfile

import numpy as np

from . import audio, chartfile, notes
from . import lead as leadmod
from .tempo import TempoMap

_cache = {}


def song_audio(folder):
    """Path of the folder's main audio, or a mixed temp file when the song is split into stems."""
    names = [n for n in os.listdir(folder) if os.path.splitext(n)[1].lower() in (".ogg", ".opus", ".mp3", ".wav", ".flac", ".m4a")
             and os.path.splitext(n)[0].lower() not in ("preview", "crowd")]
    for pref in ("song",):
        for n in names:
            if os.path.splitext(n)[0].lower() == pref:
                return os.path.join(folder, n), None
    if len(names) == 1:
        return os.path.join(folder, names[0]), None
    if not names:
        raise FileNotFoundError("no audio in " + folder)
    parts = [audio.load_audio(os.path.join(folder, n)) for n in names]
    n = max(p.shape[1] for p in parts)
    mix = np.zeros((2, n), np.float32)
    for p in parts:
        mix[:, :p.shape[1]] += p
    return None, mix / max(1.0, float(np.abs(mix).max()))


def chart_tempo_map(c, duration):
    res = float(c["resolution"])
    tempos = sorted(c["tempos"], key=lambda t: t["tick"])
    pos = [t["tick"] / res for t in tempos]
    tim = [chartfile.tick_to_sec(c, t["tick"]) for t in tempos]
    end_t = max(duration + 5.0, tim[-1] + 5.0)
    pos.append(pos[-1] + (end_t - tim[-1]) * tempos[-1]["bpm"] / 60.0)
    tim.append(end_t)
    tm = TempoMap(pos, tim)
    tm.steady = len(tempos) == 1
    return tm


def stems_for(folder, cache_dir, log=print):
    path, mix = song_audio(folder)
    key = audio.file_key(path) if path else "mix_" + audio.file_key(os.path.join(folder, "notes.chart"))
    if key in _cache:
        return _cache[key]
    full = audio.load_audio(path) if path else mix
    log("Splitting the song into instruments...")
    stems = audio.separate(full, cache_dir=cache_dir, cache_key=key)
    _cache[key] = (key, stems, full.shape[1] / audio.SR_FULL)
    return _cache[key]


def rechart(folder, c, follow="auto", cfg=None, cache_dir=None, log=print):
    """Chart the folder's audio onto chart c's grid. Returns {"ExpertSingle": {"notes": [...], "sp": [...]}, ...}."""
    key, stems, duration = stems_for(folder, cache_dir, log)
    memo = (key, follow, tuple(sorted((cfg or {}).items())), tuple((t["tick"], t["bpm"]) for t in c["tempos"]))
    if memo in _cache:
        return _cache[memo]
    tm = chart_tempo_map(c, duration)
    ld = leadmod.build_lead(stems, follow)
    log("Finding notes (" + leadmod.describe(ld.segments) + ")...")
    import soundfile as sf
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "lead.wav")
        sf.write(wav, ld.pitch_audio, audio.SR)
        tracks, sp, _ = notes.chart_lead(ld.audio, stems["mix"], wav, tm, cfg, source_at=ld.source_at,
                                         has_bass=ld.has_bass, steady=tm.steady, parts=ld.parts, drums=stems["drums"],
                                         stems=stems)
    res = int(c["resolution"])
    out = {}
    for d in chartfile.DIFFS:
        rows = []
        for q, frets, sus_end in tracks[d]:
            tick = int(round(q * res))
            length = int(round((sus_end - q) * res)) if sus_end is not None else 0
            for f in frets:
                rows.append({"tick": tick, "lane": 7 if f < 0 else int(f), "len": max(0, length)})
        out[d + "Single"] = {"notes": rows,
                             "sp": [{"tick": int(round(a * res)), "len": max(1, int(round((b - a) * res)) + 1)}
                                    for a, b in sp] if d == "Expert" else []}
    _cache[memo] = out
    return out


# lanes and chords per difficulty, as notes.chart_lead makes them
DIFF_SHAPE = {"Expert": (5, 3), "Hard": (5, 2), "Medium": (4, 1), "Easy": (3, 0)}


def remap(folder, c, ticks, follow="auto", cache_dir=None, log=print):
    """New frets and held lengths for notes at the given ticks, keeping their timing. Returns
    {tick: (frets on 5 lanes (-1 = open), held length in ticks or 0, strength rank 0..1)}."""
    key, stems, duration = stems_for(folder, cache_dir, log)
    tm = chart_tempo_map(c, duration)
    ld = leadmod.build_lead(stems, follow)
    res = int(c["resolution"])
    log("Choosing frets again (" + leadmod.describe(ld.segments) + ")...")
    import soundfile as sf
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "lead.wav")
        sf.write(wav, ld.pitch_audio, audio.SR)
        events = notes.remap_lead([t / res for t in ticks], ld.audio, stems["mix"], wav, tm,
                                  source_at=ld.source_at, has_bass=ld.has_bass, drums=stems["drums"], stems=stems)
    order = np.argsort([ev.s for ev in events])
    ranks = np.empty(len(events))
    ranks[order] = np.linspace(0, 1, len(events)) if len(events) > 1 else [1.0]
    out = {}
    for ev, r in zip(events, ranks):
        tick = int(round(ev.q * res))
        held = int(round((ev.sus_end - ev.q) * res)) if ev.sus_end is not None else 0
        out[tick] = (tuple(ev.frets) if ev.frets else ((-1,) if ev.open else (int(ev.fret or 0),)), max(0, held),
                     float(r), ev.fret)
    return out


def fold_frets(frets, main, rank, diff):
    """Squeeze 5-lane frets into a difficulty's lanes and chord sizes, as notes.reduce_difficulty does."""
    lanes, chords = DIFF_SHAPE.get(diff, (5, 3))
    if chords == 0 or (chords == 1 and rank < 0.7):
        frets = frets if len(frets) == 1 else ((main if main is not None else frets[0]),)
    elif chords < 3 and len(frets) > 2:
        frets = (frets[0], frets[-1])
    if lanes < 5:
        frets = tuple(sorted({f if f < 0 else int(math.floor(f * (lanes - 1) / 4 + 0.5)) for f in frets}))
    return frets
