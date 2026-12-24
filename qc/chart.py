"""Writing (and, for testing, reading) Clone Hero .chart files and song.ini."""

import re

from . import CHARTER_NAME, VERSION

RES = 192
DIFFS = ("Expert", "Hard", "Medium", "Easy")


def _q(s):
    return str(s or "").replace('"', "'").replace("\n", " ").strip()


def _track_rows(notes, star_phrases, tick, drums=False, forced=()):
    """.chart lines of one difficulty: notes (q, frets, sus_end) plus star power phrases (S 2). forced: indices
    of notes that get the forced flag (N 5: hammer-on <-> strum, against Clone Hero's own rule)."""
    rows = []
    for i, (q, frets, sus_end) in enumerate(notes):
        t = tick(q)
        length = max(0, tick(sus_end) - t) if sus_end is not None and not drums else 0
        for f in frets:
            lane = f if drums else (7 if f < 0 else f)          # 7 = open note; drums: lanes as written
            rows.append((t, 0, f"  {t} = N {lane} {length}"))
        if i in forced and not drums:
            rows.append((t, 0, f"  {t} = N 5 0"))
    note_ticks = sorted({r[0] for r in rows})
    for a, b in star_phrases:
        ta, tb = tick(a), tick(b)
        inside = [x for x in note_ticks if ta <= x <= tb]
        if inside:
            rows.append((inside[0], 1, f"  {inside[0]} = S 2 {inside[-1] - inside[0] + 1}"))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    return [r[2] for r in rows]


# other instruments: name in .chart -> drums? (their notes are written as given)
PART_SECTIONS = {"bass": ("DoubleBass", False), "keys": ("Keyboard", False), "drums": ("Drums", True)}


def write_chart(path, meta, tm, lead_in, sections, tracks, star_phrases, music_stream="song.ogg", parts=None,
                lyrics=None, hopo_flags=None):
    """parts: {"bass"|"keys"|"drums": {"tracks": {diff: [(q, lanes, sus_end)]}, "sp": [(q_a, q_b)]}} (drum lanes
    are .chart drum notes: 0 kick, 1-4 red/yellow/blue/green, 66-68 cymbal markers). lyrics: {"words":
    [(q, text)], "phrases": [(q_a, q_b)]}, shown by Clone Hero above the highway. hopo_flags: {diff: indices of
    that track's notes to force (qc\\hopo.py)}."""
    def tick(pos):
        return int(round(RES * (lead_in + pos)))

    out = ["[Song]", "{",
           f'  Name = "{_q(meta["title"])}"',
           f'  Artist = "{_q(meta["artist"])}"',
           f'  Charter = "{CHARTER_NAME}"',
           f'  Album = "{_q(meta.get("album"))}"',
           f'  Year = ", {_q(meta["year"])}"' if meta.get("year") else '  Year = ""',
           "  Offset = 0", f"  Resolution = {RES}", "  Player2 = bass", "  Difficulty = 0",
           "  PreviewStart = 0", "  PreviewEnd = 0",
           f'  Genre = "{_q(meta.get("genre"))}"', '  MediaType = "cd"',
           f'  MusicStream = "{music_stream}"', "}"]

    out += ["[SyncTrack]", "{", "  0 = TS 4"]
    for pos, bpm in tm.tempo_changes():
        t = 0 if pos is None else tick(pos)
        out.append(f"  {t} = B {int(round(bpm * 1000))}")
    out.append("}")

    events = [(max(0, tick(pos)), 0, f'E "section {_q(name)}"') for pos, name in sections]
    if lyrics:
        for a, b in lyrics.get("phrases", []):
            events += [(max(0, tick(a)), 1, 'E "phrase_start"'), (max(0, tick(b)), 3, 'E "phrase_end"')]
        for q, word in lyrics.get("words", []):
            events.append((max(0, tick(q)), 2, f'E "lyric {_q(word)}"'))
    events.sort(key=lambda e: (e[0], e[1]))
    out += ["[Events]", "{"] + [f"  {t} = {raw}" for t, _, raw in events] + ["}"]

    for diff in DIFFS:
        out += [f"[{diff}Single]", "{"] + _track_rows(tracks.get(diff) or [], star_phrases, tick,
                                                     forced=(hopo_flags or {}).get(diff, ())) + ["}"]
    for name, part in (parts or {}).items():
        section, drums = PART_SECTIONS[name]
        for diff in DIFFS:
            rows = _track_rows(part["tracks"].get(diff) or [], part.get("sp", []), tick, drums=drums)
            if rows:
                out += [f"[{diff}{section}]", "{"] + rows + ["}"]

    with open(path, "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write("\n".join(out) + "\n")


def write_ini(path, meta, song_length_ms, preview_ms, diff_guitar, extra=None):
    """extra: more song.ini lines as {key: value} (other instruments' difficulty tiers, pro_drums...)."""
    lines = ["[song]",
             f"name = {meta['title']}",
             f"artist = {meta['artist']}",
             f"album = {meta.get('album', '')}",
             f"genre = {meta.get('genre', '')}",
             f"year = {meta.get('year', '')}",
             f"charter = {CHARTER_NAME}",
             f"song_length = {int(song_length_ms)}",
             f"preview_start_time = {int(preview_ms)}",
             f"diff_guitar = {int(diff_guitar)}",
             "delay = 0",
             "loading_phrase = Auto-charted by CHarter. Some notes may be off!",
             # the community label for auto-generated charts (OCTAVE / STRUM write the same keys), so nobody
             # mistakes one for hand-charted work
             "auto_chart = True",
             f"auto_chart_tool = CHarter {VERSION}"]
    lines += [f"{k} = {v}" for k, v in (extra or {}).items()]
    with open(path, "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- reading (for comparing with human charts)

def read_chart(path):
    text = open(path, encoding="utf-8-sig", errors="replace").read()
    sections = {}
    for m in re.finditer(r"\[([^\]]+)\]\s*\{(.*?)\}", text, re.S):
        sections[m.group(1).strip()] = m.group(2)
    res = int(re.search(r"Resolution\s*=\s*(\d+)", sections.get("Song", "Resolution = 192")).group(1))
    off_m = re.search(r"Offset\s*=\s*([-\d.]+)", sections.get("Song", ""))
    offset = float(off_m.group(1)) if off_m else 0.0
    tempos = []
    for line in sections.get("SyncTrack", "").splitlines():
        m = re.match(r"\s*(\d+)\s*=\s*B\s+(\d+)", line)
        if m:
            tempos.append((int(m.group(1)), int(m.group(2)) / 1000.0))
    tempos.sort()
    tracks = {}
    for diff in DIFFS:
        rows = []
        for line in sections.get(f"{diff}Single", "").splitlines():
            m = re.match(r"\s*(\d+)\s*=\s*N\s+(\d+)\s+(\d+)", line)
            if m and int(m.group(2)) <= 4 or (m and int(m.group(2)) == 7):
                rows.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
        tracks[diff] = rows

    def to_sec(tick):
        t, last_tick, last_bpm = 0.0, 0, tempos[0][1] if tempos else 120.0
        for tt, bpm in tempos:
            if tt >= tick:
                break
            t += (tt - last_tick) / res * 60.0 / last_bpm
            last_tick, last_bpm = tt, bpm
        return t + (tick - last_tick) / res * 60.0 / last_bpm + offset

    return {"res": res, "tempos": tempos, "tracks": tracks, "to_sec": to_sec}


MIDI_DIFF_BASE = {"Expert": 96, "Hard": 84, "Medium": 72, "Easy": 60}


def read_midi(data_or_path, track_names=("PART GUITAR", "T1 GEMS")):
    """Rock Band / Guitar Hero style notes.mid -> the same shape as read_chart (guitar track)."""
    import io
    import mido
    # clip: some charting tools write out-of-range data bytes; clamp them instead of refusing the file
    mid = mido.MidiFile(file=io.BytesIO(data_or_path), clip=True) if isinstance(data_or_path, (bytes, bytearray)) \
        else mido.MidiFile(data_or_path, clip=True)
    res = mid.ticks_per_beat
    tempos = []
    for tr in mid.tracks[:1]:
        tick = 0
        for msg in tr:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, 60_000_000.0 / msg.tempo))
    if not tempos or tempos[0][0] != 0:
        tempos.insert(0, (0, 120.0))
    guitar = None
    for tr in mid.tracks:
        if tr.name.strip().upper() in track_names:
            guitar = tr
            break
    tracks = {d: [] for d in MIDI_DIFF_BASE}
    if guitar is not None:
        tick, on = 0, {}
        for msg in guitar:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                on[msg.note] = tick
            elif msg.type in ("note_off", "note_on") and msg.note in on:
                start = on.pop(msg.note)
                for d, base in MIDI_DIFF_BASE.items():
                    if base <= msg.note <= base + 4:
                        tracks[d].append((start, msg.note - base, tick - start))
                    elif msg.note == base - 1:                 # open note (Clone Hero extension)
                        tracks[d].append((start, 7, tick - start))
        for d in tracks:
            tracks[d].sort()

    def to_sec(t):
        sec, last_tick, last_bpm = 0.0, 0, tempos[0][1]
        for tt, bpm in tempos:
            if tt >= t:
                break
            sec += (tt - last_tick) / res * 60.0 / last_bpm
            last_tick, last_bpm = tt, bpm
        return sec + (t - last_tick) / res * 60.0 / last_bpm

    return {"res": res, "tempos": tempos, "tracks": tracks, "to_sec": to_sec}
