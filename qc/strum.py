"""Drums, bass, keys and vocals from STRUM, the open-source charter inside OCTAVE (github opria123/strum, MIT).

CHarter charts the lead guitar part itself. For the other instruments it runs STRUM through the copy that
OCTAVE installs (its Python runtime, its worker script and its model cache), so both apps share one download
of STRUM's models. STRUM writes a notes.mid with every instrument; read_parts() turns that back into note
times in seconds, which CHarter places on its own beat grid next to its guitar chart.
"""

import json
import os
import subprocess
import tempfile
import time

LOCAL = os.environ.get("LOCALAPPDATA", "")
ROAMING = os.environ.get("APPDATA", "")
OCTAVE_APP = os.path.join(LOCAL, "Programs", "octave")
WORKER = os.path.join(OCTAVE_APP, "resources", "resources", "strum", "strum_worker.py")
PYTHON = os.path.join(ROAMING, "octave", "python-runtime", "python", "python.exe")
FFMPEG_DIR = os.path.join(OCTAVE_APP, "resources", "app.asar.unpacked", "node_modules", "ffmpeg-static")
CACHE = os.path.join(ROAMING, "octave", "cache", "strum")          # the same folder OCTAVE uses
WHISPER_DIR = os.path.join(ROAMING, "octave", "whisper-cpp")
WHISPER_BIN = os.path.join(WHISPER_DIR, "whisper-cli.exe")
WHISPER_MODEL = os.path.join(WHISPER_DIR, "ggml-large-v3-q5_0.bin")
EVENT_PREFIX = "__OCTAVE_EVENT__"
INSTRUMENTS = ("drums", "bass", "keys", "vocals")


def available():
    """(True, "") if OCTAVE's STRUM can run here, else (False, why not)."""
    if not os.path.exists(WORKER):
        return False, "OCTAVE isn't installed (its STRUM worker wasn't found)."
    if not os.path.exists(PYTHON):
        return False, "OCTAVE's Auto-Chart setup hasn't been installed yet."
    if not os.path.exists(os.path.join(ROAMING, "octave", "python-runtime", ".octave-bootstrap.json")):
        return False, "OCTAVE's Auto-Chart setup didn't finish."
    return True, ""


def models_ready():
    """Are STRUM's models already downloaded (else the first run downloads about 1.8 GB)?"""
    ck = os.path.join(CACHE, "strum-source", "checkpoints")
    return os.path.isdir(ck) and any(os.scandir(ck))


def lyrics_ready():
    """Can STRUM transcribe lyrics (OCTAVE's whisper.cpp and its model are installed)?"""
    return os.path.exists(WHISPER_BIN) and os.path.exists(WHISPER_MODEL)


def run(out_dir, files=(), stem_folders=(), tracks=None, tempo_map=None, star_power=True, on_event=None,
        log=None, timeout=None):
    """Chart audio files (or folders of pre-split stems) with STRUM. tracks: {"guitar", "bass", "drums",
    "keys", "vocals": bool}. tempo_map: [(seconds, bpm)] to put STRUM's notes on that grid. on_event(dict)
    hears STRUM's progress. Returns the song folders STRUM wrote (each with a notes.mid)."""
    ok, why = available()
    if not ok:
        raise RuntimeError(why)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    tracks = dict({"guitar": True, "bass": True, "drums": True, "keys": True, "vocals": True, "proKeys": False},
                  **(tracks or {}))
    if tracks.get("vocals") and not lyrics_ready():
        tracks["vocals"] = False                     # vocals need lyrics (whisper.cpp), which isn't set up
    run_id = "charter-%d" % int(time.time() * 1000)
    payload = {"runId": run_id, "cacheDir": CACHE, "outputDir": os.path.abspath(out_dir),
               "files": [os.path.abspath(f) for f in files], "stemFolders": [os.path.abspath(f) for f in stem_folders],
               "enabledTracks": tracks, "includeKeys": bool(tracks.get("keys")), "starPower": star_power,
               "keepStems": False, "disableOnlineLookup": True}
    if tempo_map:
        payload["tempoMap"] = [{"timeSec": float(t), "bpm": float(b)} for t, b in tempo_map]
    env = dict(os.environ, PYTHONUTF8="1", OCTAVE_PACKAGED="1", OCTAVE_STRUM_DISABLE_ONLINE_LOOKUP="1",
               OCTAVE_STRUM_FAST_METADATA_LOOKUP="0", OCTAVE_STRUM_SKIP_HARMONIES="1")
    env["PATH"] = FFMPEG_DIR + os.pathsep + env.get("PATH", "")
    for k in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):     # don't let CHarter's own Python leak in
        env.pop(k, None)
    if lyrics_ready():
        env["OCTAVE_WHISPER_CPP_BIN"], env["OCTAVE_WHISPER_CPP_MODEL"] = WHISPER_BIN, WHISPER_MODEL
    def say(m):
        if not log:
            return
        try:
            log(m)
        except UnicodeError:                         # a console that can't show STRUM's progress-bar characters
            log(m.encode("ascii", "replace").decode("ascii"))

    with tempfile.TemporaryDirectory(prefix="charter-strum-") as td:
        pfile = os.path.join(td, "payload.json")
        with open(pfile, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen([PYTHON, WORKER, "--payload-file", pfile], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, env=env, cwd=td, creationflags=flags,
                                encoding="utf-8", errors="replace")
        done, error, t0 = None, None, time.time()
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith(EVENT_PREFIX):
                try:
                    ev = json.loads(line[len(EVENT_PREFIX):])
                except ValueError:
                    continue
                if ev.get("kind") == "complete":
                    done = ev
                elif ev.get("kind") == "error":
                    error = ev.get("message") or "STRUM failed"
                if on_event:
                    on_event(ev)
                if ev.get("kind") == "progress" and ev.get("message"):
                    say("STRUM: " + ev["message"])
            elif line and not ("%|" in line and "it/s" in line or "s/it" in line):    # skip progress bars
                say("STRUM| " + line)
            if timeout and time.time() - t0 > timeout:
                proc.kill()
                raise RuntimeError("STRUM took too long")
        proc.wait()
    if error and not (done and done.get("songFolders")):
        raise RuntimeError(error)
    if not done:
        raise RuntimeError("STRUM stopped without finishing (exit code %s)" % proc.returncode)
    return list(done.get("songFolders") or [])


# ---------------------------------------------------------------- STRUM's notes on CHarter's grid

def _snap(tm, t, tol=0.035):
    """Beat position of time t, on the nearest 16th or 8th-note triplet if that's within tol seconds."""
    import numpy as np
    q = float(tm.time_to_pos(t))
    best = None
    for grid in (4, 3):
        g = round(q * grid) / grid
        d = abs(float(tm.pos_to_time(g)) - t)
        if d <= tol and (best is None or d < best[1]):
            best = (g, d)
    return best[0] if best else float(np.round(q * 48) / 48)


def to_chart_parts(parts, tm, want=("drums", "bass", "keys")):
    """STRUM's parts (read_parts) as chart.write_chart's `parts` (and lyrics for vocals): notes in beats on
    CHarter's tempo map, snapped to its grid."""
    out = {}
    for inst in want:
        p = parts.get(inst)
        if not p or not any(p["notes"].values()):
            continue
        tracks = {}
        for diff, notes in p["notes"].items():
            rows, seen = [], set()
            for t, lanes, end in notes:
                q = _snap(tm, t)
                if q in seen or q < 0:
                    continue
                seen.add(q)
                if inst == "drums":
                    frets = set()
                    for e in lanes:
                        if isinstance(e, int):
                            frets.add(e)
                        else:
                            kind, lane = e
                            frets.add(lane)
                            if kind == "cym":
                                frets.add(64 + lane)       # 66/67/68: yellow/blue/green cymbal (pro drums)
                    rows.append((q, sorted(frets), None))
                else:
                    sus = _snap(tm, end) if end else None
                    rows.append((q, sorted(set(lanes)), sus if sus is not None and sus - q >= 0.5 else None))
            rows.sort(key=lambda r: r[0])
            tracks[diff] = rows
        sp = [(_snap(tm, a), _snap(tm, b)) for a, b in p.get("sp", [])]
        out[inst] = {"tracks": tracks, "sp": sp}
    lyrics = None
    v = parts.get("vocals")
    if v and v.get("lyrics"):
        lyrics = {"words": [(_snap(tm, t), w) for t, w in v["lyrics"]],
                  "phrases": [(_snap(tm, a), _snap(tm, b)) for a, b in v.get("phrases", [])]}
    return out, lyrics


def write_stems(stems, folder):
    """CHarter's separated instruments as the stem folder STRUM reads (wav files plus song.wav)."""
    import soundfile as sf
    from .audio import SR
    os.makedirs(folder, exist_ok=True)
    for name, y in stems.items():
        sf.write(os.path.join(folder, ("song" if name == "mix" else name) + ".wav"), y, SR, subtype="PCM_16")


# ---------------------------------------------------------------- reading STRUM's notes.mid

DIFF_BASE = {"Expert": 96, "Hard": 84, "Medium": 72, "Easy": 60}
TRACKS = {"guitar": "PART GUITAR", "bass": "PART BASS", "drums": "PART DRUMS", "keys": "PART KEYS",
          "vocals": "PART VOCALS"}
TOM_MARKERS = {110: 2, 111: 3, 112: 4}      # pro drums: these make yellow/blue/green a tom instead of a cymbal
STAR_POWER = 116


def read_parts(mid_path):
    """{instrument: {"notes": {diff: [(sec, [lanes], end_sec or None)]}, "sp": [(sec, end_sec)]}} plus
    "lyrics": [(sec, word)] and "phrases": [(sec, end_sec)] for vocals. Guitar/bass/keys lanes: 0-4 (green to
    orange), -1 = open. Drum lanes: 0 kick, 1 red, 2 yellow, 3 blue, 4 green, with cymbal=True/False as
    ("cym", lane) entries for yellow/blue/green."""
    import mido
    mid = mido.MidiFile(mid_path, clip=True)
    res = mid.ticks_per_beat
    tempos = []
    tick = 0
    for msg in mid.tracks[0]:
        tick += msg.time
        if msg.type == "set_tempo":
            tempos.append((tick, msg.tempo))
    if not tempos or tempos[0][0] != 0:
        tempos.insert(0, (0, 500000))
    # seconds at each tempo change, for tick -> seconds
    anchors, sec = [], 0.0
    for i, (tk, tempo) in enumerate(tempos):
        if i:
            ptk, ptempo = tempos[i - 1]
            sec += (tk - ptk) * ptempo / 1e6 / res
        anchors.append((tk, sec, tempo))

    def to_sec(t):
        a = anchors[0]
        for x in anchors:
            if x[0] > t:
                break
            a = x
        return a[1] + (t - a[0]) * a[2] / 1e6 / res

    out = {}
    by_name = {tr.name.strip().upper(): tr for tr in mid.tracks}
    for inst, name in TRACKS.items():
        tr = by_name.get(name)
        if tr is None:
            continue
        spans = []                      # (start_tick, end_tick, note, velocity)
        on = {}
        lyrics = []
        tick = 0
        for msg in tr:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                on[msg.note] = (tick, msg.velocity)
            elif msg.type in ("note_off", "note_on") and msg.note in on:
                st, vel = on.pop(msg.note)
                spans.append((st, tick, msg.note, vel))
            elif msg.type in ("lyrics", "text") and inst == "vocals":
                txt = (msg.text or "").strip()
                if txt and not txt.startswith("["):
                    lyrics.append((to_sec(tick), txt))
        res_inst = {"notes": {}, "sp": []}
        for st, en, note, _ in spans:
            if note == STAR_POWER:
                res_inst["sp"].append((to_sec(st), to_sec(en)))
        if inst == "vocals":
            res_inst["lyrics"] = sorted(lyrics)
            res_inst["phrases"] = sorted((to_sec(st), to_sec(en)) for st, en, n, _ in spans if n in (105, 106))
            res_inst["pitches"] = sorted((to_sec(st), to_sec(en), n) for st, en, n, _ in spans if 36 <= n <= 84)
            out[inst] = res_inst
            continue
        toms = [(st, en, TOM_MARKERS[n]) for st, en, n, _ in spans if n in TOM_MARKERS]
        for diff, base in DIFF_BASE.items():
            by_tick = {}
            for st, en, note, _ in spans:
                if inst == "drums":
                    if note == base - 1 and diff == "Expert":
                        lane = 0                                  # 2x kick: a kick on Expert+
                    elif base <= note <= base + 4:
                        lane = note - base
                    else:
                        continue
                    entry = lane
                    if lane in (2, 3, 4):
                        is_tom = any(a <= st < b and l == lane for a, b, l in toms)
                        entry = ("tom" if is_tom else "cym", lane)
                    by_tick.setdefault(st, [set(), None])[0].add(entry)
                else:
                    if base <= note <= base + 4:
                        lane = note - base
                    elif note == base - 1:
                        lane = -1                                 # open note
                    else:
                        continue
                    slot = by_tick.setdefault(st, [set(), None])
                    slot[0].add(lane)
                    held = en - st
                    if held >= res // 2:                          # a sustain of at least half a beat
                        slot[1] = max(slot[1] or 0, en)
            res_inst["notes"][diff] = [(to_sec(t), sorted(v[0], key=lambda e: e if isinstance(e, int) else e[1]),
                                        to_sec(v[1]) if v[1] else None) for t, v in sorted(by_tick.items())]
        out[inst] = res_inst
    return out
