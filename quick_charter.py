"""CHarter: turn songs (mp3, flac, ogg, ...) into Clone Hero charts.

Double-click "CHarter.bat" to pick songs, or drag songs / folders onto it.
Charts are saved to Documents\\Clone Hero\\Songs\\Auto Charts.
"""

import argparse
import json
import math
import os
import sys
import tempfile
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

from qc import VERSION, audio, chart, lead as leadmod, notes, structure, tempo

FOLLOW_CHOICES = ("auto", "guitar", "piano", "other", "beat", "bass", "vocals")
ONLINE_COVERS = True        # look up album covers online for songs with none in the file (--no-cover-lookup)
MAKE_VIDEOS = True          # in-game background video from the album cover (--no-video)
MAKE_HIGHWAYS = True        # this song's own highway (highway.png) from the album cover (--no-highway)


def default_out():
    from qc import paths
    return paths.auto_dir()


def safe_name(s):
    bad = '<>:"/\\|?*'
    s = "".join("_" if c in bad or ord(c) < 32 else c for c in s)
    s = " ".join(s.split()).strip().rstrip(".")
    return s[:120] or "Untitled"


def collect(paths):
    files = []
    for p in paths:
        p = p.strip().strip('"')
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                for n in sorted(names):
                    if os.path.splitext(n)[1].lower() in audio.AUDIO_EXTS:
                        files.append(os.path.join(root, n))
        elif os.path.isfile(p):
            files.append(p)
        elif p:
            print(f"Can't find: {p}")
    return files


def pick_files():
    import tkinter as tk
    from tkinter import filedialog
    print("Pick your songs in the window that just opened...")
    print("(Don't see it? Look for 'CHarter - pick songs' on the taskbar, or press Alt+Tab.)")
    root = tk.Tk()
    root.title("CHarter - pick songs")
    root.attributes("-alpha", 0.0)
    root.attributes("-topmost", True)
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"1x1+{max(0, (sw - 960) // 2)}+{max(0, (sh - 540) // 2)}")
    root.update()
    root.lift()
    root.focus_force()
    music = os.path.join(os.path.expanduser("~"), "Music")
    files = filedialog.askopenfilenames(
        parent=root, title="Pick songs to turn into Clone Hero charts",
        initialdir=music if os.path.isdir(music) else os.path.expanduser("~"),
        filetypes=[("Audio files", "*.mp3 *.ogg *.opus *.flac *.wav *.m4a *.aac *.wma *.aiff"), ("All files", "*.*")])
    root.destroy()
    return list(files)


LIVE_BINS = 900       # columns of the live view's overview (one per ~0.2 s of a 3-minute song)


def _peaks(y, n=LIVE_BINS):
    """Loudest sample in each of n equal slices of y, scaled so the loudest slice is 1."""
    y = np.abs(np.asarray(y, dtype=np.float32))
    if y.ndim > 1:
        y = y.max(axis=0)
    edges = np.linspace(0, len(y), n + 1).astype(int)
    out = np.array([y[a:b].max() if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])])
    return [round(float(v), 3) for v in out / (out.max() + 1e-9)]


def _levels(stems, n=LIVE_BINS):
    """Each instrument's loudness over the song, 0..1 on a 45 dB scale shared by all of them."""
    out, top = {}, 1e-9
    for name, y in stems.items():
        if name == "mix":
            continue
        edges = np.linspace(0, len(y), n + 1).astype(int)
        out[name] = np.array([np.sqrt(np.mean(np.square(y[a:b], dtype=np.float64))) if b > a else 0.0
                              for a, b in zip(edges[:-1], edges[1:])])
        top = max(top, float(out[name].max()))
    return {k: [round(float(v), 2) for v in np.clip(1 + 20 * np.log10(r / top + 1e-9) / 45, 0, 1)]
            for k, r in out.items()}


BAND_NAMES = {"drums": "drums", "bass": "bass", "keys": "keys"}
BAND_TRACKS = {"drums": "Drums", "bass": "DoubleBass", "keys": "Keyboard"}      # their .chart track names


def _and(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def chart_band(stems, tm, step, emit, say, want=("drums", "bass", "keys"), lyrics=True, grid_tm=None):
    """Drums, bass and keys (plus lyrics when OCTAVE's whisper.cpp is set up) from STRUM, on this chart's beat
    grid. Returns (parts for chart.write_chart, lyrics, extra song.ini lines); empty if STRUM can't run.
    grid_tm: the beat grid STRUM charts on, if not tm (the tracked grid, when the chart is at half/double it)."""
    from qc import strum
    ok, why = strum.available()
    if not ok:
        say("  No drums/bass/keys: " + why)
        emit("band", error=why)
        return {}, None, {}
    step(f"Charting {_and(BAND_NAMES[w] for w in want)} with STRUM (OCTAVE's charter)" +
         ("" if strum.models_ready() else ": the first time downloads its models, about 1.8 GB"), "band")
    gtm = grid_tm or tm
    tempo_map = [(0.0 if pos is None else float(gtm.pos_to_time(pos)), bpm) for pos, bpm in gtm.tempo_changes()]
    tempo_map[0] = (0.0, tempo_map[0][1])
    try:
        with tempfile.TemporaryDirectory(prefix="charter-band-") as td:
            stem_dir = os.path.join(td, "stems")
            strum.write_stems(stems, stem_dir)
            folders = strum.run(os.path.join(td, "out"), stem_folders=[stem_dir],
                                tracks={"guitar": False, "bass": "bass" in want, "drums": "drums" in want,
                                        "keys": "keys" in want, "vocals": bool(lyrics)},
                                tempo_map=tempo_map, log=say,
                                on_event=lambda ev: emit("band_progress", message=str(ev.get("message", ""))[:120],
                                                         percent=ev.get("percent")) if ev.get("kind") == "progress"
                                else None)
            if not folders:
                raise RuntimeError("STRUM wrote no chart")
            parts = strum.read_parts(os.path.join(folders[0], "notes.mid"))
    except Exception as e:                           # noqa: BLE001  (the guitar chart is still good)
        say(f"  No drums/bass/keys: {e}")
        emit("band", error=str(e)[:200])
        return {}, None, {}
    band, words = strum.to_chart_parts(parts, tm, want)
    lyrics = words if lyrics else None
    extra = {}
    for inst, key in (("bass", "diff_bass"), ("drums", "diff_drums"), ("keys", "diff_keys")):
        if inst in band:
            extra[key] = notes.guitar_difficulty(band[inst]["tracks"].get("Expert") or [], tm)
    if "drums" in band:
        extra["pro_drums"] = "True"
    emit("band", parts={inst: [[round(float(tm.pos_to_time(q)), 3), lanes] for q, lanes, _ in
                               (band[inst]["tracks"].get("Expert") or [])] for inst in band},
         lyrics=len(lyrics["words"]) if lyrics else 0)
    say("  STRUM: " + ", ".join(f"{inst} {len(band[inst]['tracks'].get('Expert') or [])}" for inst in band) +
        (f", {len(lyrics['words'])} words of lyrics" if lyrics else ""))
    return band, lyrics, extra


def _ini_fields(folder):
    out = {}
    p = os.path.join(folder, "song.ini")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="replace"):
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip().lower()] = v.strip()
    return out


def add_band(folder, cache=None, log=None, live=None):
    """Give a chart that's already made drums, bass and keys from STRUM (plus lyrics, if OCTAVE's whisper.cpp is
    set up and the chart has none), on the chart's own beat grid. Instruments the chart already has are left
    alone, and so is everything else in it. Returns (chart dict to save, song.ini lines, summary)."""
    from qc import analyze, chartfile
    t_start = time.time()
    say = log or (lambda m: print(m, flush=True))
    emit = live or (lambda stage, **data: None)

    def step(msg, key=None):
        say(f"  [{time.time() - t_start:5.1f}s] {msg}")
        if key:
            emit("step", key=key, name=msg)

    path = os.path.join(folder, "notes.chart")

    def read():
        return chartfile.parse(open(path, encoding="utf-8-sig", errors="replace").read())

    def has(c, inst):
        return any((c["tracks"].get(d + BAND_TRACKS[inst]) or {}).get("notes") for d in chart.DIFFS)

    c = read()
    want = tuple(i for i in BAND_TRACKS if not has(c, i))
    if not want:
        raise RuntimeError("This chart already has drums, bass and keys.")
    has_lyrics = any("lyric " in str(raw) for _, raw in c.get("events", []))
    ini = _ini_fields(folder)
    emit("song", title=ini.get("name") or os.path.basename(folder), artist=ini.get("artist", ""), kind="band")
    step("Reading the audio", "read")
    _, stems, duration = analyze.stems_for(folder, cache, say)
    emit("audio", duration=round(duration, 3), wave=_peaks(stems["mix"]))
    emit("stems", levels=_levels(stems))
    tm = analyze.chart_tempo_map(c, duration)
    res = c["resolution"]
    by = {}
    for n in (c["tracks"].get("ExpertSingle") or {}).get("notes", []):
        if n["lane"] <= 4 or n["lane"] == 7:
            by.setdefault(n["tick"], []).append(-1 if n["lane"] == 7 else n["lane"])
    emit("notes", expert=[[round(float(tm.pos_to_time(tk / res)), 3), sorted(set(fr)), 0] for tk, fr in sorted(by.items())],
         counts={}, chords=0, star_power=[])
    band, lyrics, extra = chart_band(stems, tm, step, emit, say, want=want, lyrics=not has_lyrics)
    if not band:
        raise RuntimeError("STRUM didn't chart any %s for this song." % _and(BAND_NAMES[w] for w in want))
    step("Saving the chart", "save")
    c = read()                                  # fresh, in case the chart was saved while STRUM worked
    added = []
    for inst, part in band.items():
        if has(c, inst):
            continue
        sp = [{"tick": int(round(a * res)), "len": max(1, int(round((b - a) * res)))} for a, b in part.get("sp") or []]
        for d, rows in part["tracks"].items():
            ns = []
            for q, lanes, sus in rows:
                tk = int(round(q * res))
                ln = int(round((sus - q) * res)) if sus is not None and inst != "drums" else 0
                ns += [{"tick": tk, "lane": int(l), "len": 0 if l >= 64 else max(0, ln)} for l in lanes]
            if ns:
                c["tracks"][d + BAND_TRACKS[inst]] = {"notes": ns, "flags": [], "sp": [dict(x) for x in sp], "other": []}
        added.append(f"{BAND_NAMES[inst]} ({len(part['tracks'].get('Expert') or [])} notes)")
    if lyrics and not any("lyric " in str(raw) for _, raw in c.get("events", [])):
        ev = list(c.get("events", []))
        for a, b in lyrics.get("phrases", []):
            ev += [[int(round(a * res)), 'E "phrase_start"'], [int(round(b * res)), 'E "phrase_end"']]
        for q, word in lyrics.get("words", []):
            ev.append([int(round(q * res)), 'E "lyric %s"' % word.replace('"', "'")])
        c["events"] = sorted(ev, key=lambda e: e[0])
        added.append(f"lyrics ({len(lyrics['words'])} words)")
    extra = {k: v for k, v in extra.items() if k != "pro_drums" and str(ini.get(k, "-1")).strip() in ("", "-1")}
    if any(a.startswith("drums") for a in added) and "pro_drums" not in ini:
        extra["pro_drums"] = "True"
    return c, extra, "Added " + _and(added) if added else "Nothing to add"


def custom_style():
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json"), encoding="utf-8") as fh:
            return json.load(fh).get("song_highway_style") or "cover-lanes"
    except (OSError, ValueError):
        return "cover-lanes"


def chart_song(path, out_root, cache=None, device=None, cfg=None, debug=False, folder_name=None, follow="auto",
               log=None, live=None, band=False):
    """Chart one song into out_root. log(text) receives progress lines (default: print).
    live(stage, **data), if given, receives what each step found, for the Studio's live view.
    band: also chart drums, bass and keys (and lyrics, if set up) with STRUM, the charter inside OCTAVE."""
    t_start = time.time()
    meta = audio.read_tags(path)
    if meta.pop("guessed", False) and ONLINE_COVERS:
        from qc import cover
        if cover.names_swapped(meta["artist"], meta["title"]):      # the file is named "Title - Artist"
            meta["artist"], meta["title"] = meta["title"], meta["artist"]
    if ONLINE_COVERS and not (meta["album"] and meta["genre"] and meta["year"]):
        from qc import cover                         # fill in what the file's tags leave out
        found = cover.song_details(meta["artist"], meta["title"]) or {}
        for k in ("album", "genre", "year"):
            meta[k] = meta[k] or found.get(k, "")
    say = log or (lambda m: print(m, flush=True))
    say(f"\n=== {meta['artist']} - {meta['title']}")
    emit = live or (lambda stage, **data: None)
    emit("song", title=meta["title"], artist=meta["artist"], follow=follow)

    def step(msg, key=None):
        say(f"  [{time.time() - t_start:5.1f}s] {msg}")
        if key:
            emit("step", key=key, name=msg)

    step("Reading the audio", "read")
    full = audio.load_audio(path)
    duration = full.shape[1] / audio.SR_FULL
    if duration < 10:
        raise RuntimeError("the song is shorter than 10 seconds")
    emit("audio", duration=round(duration, 3), wave=_peaks(full))

    step("Splitting it into instruments (first run downloads the AI model)", "stems")
    stems = audio.separate(full, device=device, cache_dir=cache, cache_key=audio.file_key(path) if cache else None,
                           progress=(lambda f: emit("split", done=round(f, 3))) if live else None)
    emit("stems", levels=_levels(stems))
    lead = leadmod.build_lead(stems, follow)
    segments = lead.segments
    step(f"Charting: {leadmod.describe(segments)}", "lead")
    emit("lead", segments=[[round(a, 2), round(b, 2), s] for a, b, s in segments], text=leadmod.describe(segments))

    step("Finding the beat", "beat")
    tm, tinfo = tempo.build_tempo_map(stems, duration)
    # the tempo a human would chart (half/double the tracked one?): notes are found on the tracked grid,
    # then written onto this one at the same times (qc\octave.py)
    chart_tm, oct_f, oct_ph = tm, 1.0, 0
    if dict(notes.SETTINGS, **(cfg or {})).get("learned_octave", 0) > 0:
        from qc import octave
        chart_tm, oct_f, oct_ph = octave.for_song(tm, stems, bool(tinfo.get("steady")), log=step)
        tinfo["learned_octave"] = oct_f
    p0, p1 = int(np.ceil(float(chart_tm.time_to_pos(0.0)))), int(np.floor(float(chart_tm.time_to_pos(duration))))
    emit("beat", bpm=round(float(chart_tm.median_bpm()), 1), first=p0,
         beats=[round(float(t), 3) for t in chart_tm.pos_to_time(np.arange(p0, p1 + 1))])

    step("Finding the notes", "notes")
    import soundfile as sf
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, "lead.wav")
        sf.write(wav, lead.pitch_audio, audio.SR)
        tracks, sp, stats = notes.chart_lead(lead.audio, stems["mix"], wav, tm, cfg, source_at=lead.source_at,
                                             has_bass=lead.has_bass, steady=bool(tinfo.get("steady")),
                                             parts=lead.parts, drums=stems["drums"], stems=stems,
                                             live=live)
    if not tracks["Expert"]:
        raise RuntimeError("no notes were found")
    grid_tm = tm
    if chart_tm is not tm:
        tracks = {d: octave.remap_notes(rows, oct_f, oct_ph) for d, rows in tracks.items()}
        sp = octave.remap_spans(sp, oct_f, oct_ph)
        tm = chart_tm
    if live:
        def as_times(ns):
            return [[round(float(tm.pos_to_time(q)), 3), [int(f) for f in frets],
                     round(float(tm.pos_to_time(e)), 3) if e is not None else 0] for q, frets, e in ns]
        emit("notes", expert=as_times(tracks["Expert"]), counts={d: len(tracks[d]) for d in chart.DIFFS},
             chords=int(stats.get("chords", 0)), star_power=[[round(float(tm.pos_to_time(a)), 3),
                                                              round(float(tm.pos_to_time(b)), 3)] for a, b in sp])

    step("Finding the song's sections", "sections")
    sections = structure.find_sections(stems, tm, duration)
    emit("sections", sections=[[round(float(tm.pos_to_time(q)), 3), name] for q, name in sections])

    band_parts, lyrics, ini_extra = {}, None, {}
    if band:
        band_parts, lyrics, ini_extra = chart_band(stems, tm, step, emit, say, grid_tm=grid_tm)

    # Lead-in: whole measures of silence so the chart's grid starts on a downbeat at 0:00
    # and the first note comes at least 2 seconds in.
    first_t = float(tm.pos_to_time(tracks["Expert"][0][0]))
    lead_in = 4
    while True:
        pad_s = -float(tm.pos_to_time(-lead_in))
        if pad_s >= 0 and first_t + pad_s >= 2.0:
            break
        lead_in += 4
    pad = int(round(pad_s * audio.SR_FULL))

    folder = os.path.join(out_root, folder_name or safe_name(f"{meta['artist']} - {meta['title']}"))
    os.makedirs(folder, exist_ok=True)
    step("Saving the chart", "save")
    old = os.path.join(folder, "notes.chart")
    if os.path.exists(old):                          # charting a song again keeps the chart it replaces
        import shutil
        bdir = os.path.join(folder, ".qc_backups")
        os.makedirs(bdir, exist_ok=True)
        shutil.copyfile(old, os.path.join(bdir, time.strftime("notes-%Y%m%d-%H%M%S.chart")))
    audio.write_ogg(np.concatenate([np.zeros((2, pad), np.float32), full], axis=1), os.path.join(folder, "song.ogg"))
    hopo_flags = None
    if dict(notes.SETTINGS, **(cfg or {})).get("learned_hopo", 0) > 0:
        from qc import hopo                          # hammer-ons where a human would put them
        hopo_flags = hopo.forced_flags(tracks, tm, chart.RES)
    chart.write_chart(os.path.join(folder, "notes.chart"), meta, tm, lead_in, sections, tracks, sp,
                      parts=band_parts, lyrics=lyrics, hopo_flags=hopo_flags)
    preview = structure.preview_start(stems["mix"], duration) + pad_s
    diff = notes.guitar_difficulty(tracks["Expert"], tm)
    from qc import custom
    if custom.icon_installed():                      # CHarter's icon in Clone Hero's song list (Customize tab)
        ini_extra = dict(ini_extra or {}, icon=custom.ICON_NAME)
    if follow and follow != "auto":                  # the part asked for, so a later update follows it too
        ini_extra = dict(ini_extra or {}, charter_follow=follow)
    chart.write_ini(os.path.join(folder, "song.ini"), meta, (duration + pad_s) * 1000, preview * 1000, diff,
                    extra=ini_extra)
    art = audio.extract_art(path)
    if not art and ONLINE_COVERS:
        try:                                         # no cover in the file: look it up by artist and title
            from qc import cover
            art = cover.fetch_cover(meta["artist"], meta["title"])
        except Exception:                            # noqa: BLE001  (offline: the chart just has no cover)
            art = None
    if art:
        with open(os.path.join(folder, "album" + art[1]), "wb") as fh:
            fh.write(art[0])
        if MAKE_VIDEOS:
            step("Making the background video (the album cover, animated to the music)", "video")
            try:
                from qc import background
                background.make_video(folder, replace=True, device=device)
            except Exception as e:                   # noqa: BLE001  (the chart is fine without one)
                print(f"  No background video: {e}")
        if MAKE_HIGHWAYS:
            try:                                     # Clone Hero shows it with Settings > Gameplay > Song Highways
                custom.song_highway(folder, style=custom_style(), replace=True)
            except Exception as e:                   # noqa: BLE001
                print(f"  No song highway: {e}")

    info = {"lead": leadmod.describe(segments), "bpm": round(tm.median_bpm(), 1), "pad_s": pad_s, "lead_in_beats": lead_in,
            "tempo": tinfo, **stats, "sections": len(sections), "star_power": len(sp), "diff_guitar": diff,
            "seconds": round(time.time() - t_start, 1)}
    if debug:
        with open(os.path.join(folder, "qc_debug.json"), "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=2)
    counts = ", ".join(f"{d} {len(tracks[d])}" for d in chart.DIFFS)
    step(f"Done: about {info['bpm']} BPM, {stats['chords']} chords, notes: {counts}")
    return folder, info


def main():
    ap = argparse.ArgumentParser(description="Turn songs into Clone Hero charts.")
    ap.add_argument("paths", nargs="*", help="audio files or folders")
    ap.add_argument("--out", default=default_out(), help="where to save charts")
    ap.add_argument("--cache", default=None, help="folder to cache separated instruments in (for testing)")
    ap.add_argument("--cpu", action="store_true", help="don't use the graphics card")
    ap.add_argument("--debug", action="store_true", help="save qc_debug.json next to each chart")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a tuning setting")
    ap.add_argument("--no-cover-lookup", action="store_true",
                    help="don't look up album covers online for songs that have none in the file")
    ap.add_argument("--no-video", action="store_true",
                    help="don't make the in-game background video from the album cover")
    ap.add_argument("--no-highway", action="store_true",
                    help="don't make the song's own highway image from the album cover")
    ap.add_argument("--band", action="store_true",
                    help="also chart drums, bass and keys with STRUM, the charter inside OCTAVE (needs OCTAVE's "
                         "Auto-Chart set up)")
    ap.add_argument("--follow", choices=FOLLOW_CHOICES, default="auto",
                    help="what to chart: auto (guitar, else keys/synths, else the beat: 808s + drums), or one part")
    args = ap.parse_args()
    global ONLINE_COVERS, MAKE_VIDEOS, MAKE_HIGHWAYS
    ONLINE_COVERS = not args.no_cover_lookup
    MAKE_VIDEOS = not args.no_video
    MAKE_HIGHWAYS = not args.no_highway

    print(f"CHarter {VERSION}")
    files = collect(args.paths)
    if not args.paths:
        files = pick_files()
    if not files:
        print("No songs picked, so nothing to do.")
        return 1

    cfg = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = float(v)

    device = "cpu" if args.cpu else None
    if device is None:
        from qc import doctor
        device = doctor.pick_device()
    print(f"{len(files)} song(s). Using the {'graphics card' if device == 'cuda' else 'processor (slower)'}.")
    print(f"Charts go to: {args.out}")

    done, failed = [], []
    for f in files:
        try:
            folder, _ = chart_song(f, args.out, cache=args.cache, device=device, cfg=cfg, debug=args.debug,
                                   follow=args.follow, band=args.band)
            done.append(folder)
        except Exception as e:
            failed.append((f, str(e)))
            print(f"  Couldn't chart {os.path.basename(f)}: {e}")
            if args.debug:
                traceback.print_exc()

    print(f"\nFinished: {len(done)} charted, {len(failed)} failed.")
    for f, why in failed:
        print(f"  Failed: {os.path.basename(f)} ({why})")
    if done:
        print("Open Clone Hero and scan your songs so the new charts show up (they're under 'Auto Charts').")
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
