"""Lossless .chart reading and writing for the editor.

A chart becomes plain data (what the editor works on):
    {"resolution": 192, "song": [[key, value], ...],
     "tempos": [{"tick", "bpm"}], "timesigs": [{"tick", "num", "den"}], "anchors": [[tick, raw]],
     "sections": [{"tick", "name"}], "events": [[tick, raw]],          # other global events, kept as-is
     "tracks": {"ExpertSingle": {"notes": [{"tick", "lane", "len"}], "flags": [{"tick", "lane"}],
                                 "sp": [{"tick", "len"}], "other": [[tick, raw]]}, ...},
     "extra": [[section_name, [lines]]]}                               # sections we don't edit
Lanes: 0-4 = green..orange, 7 = open. Flags: lane 5 (forced HOPO/strum flip), 6 (tap).
"""

import re

DIFFS = ("Expert", "Hard", "Medium", "Easy")
GUITAR_TRACKS = tuple(d + "Single" for d in DIFFS)
_SECTION_RE = re.compile(r"\[([^\]]+)\]\s*\{(.*?)\n\}", re.S)
_LINE_RE = re.compile(r"^\s*(\d+)\s*=\s*(\w+)\s*(.*?)\s*$")


def parse(text):
    text = text.lstrip("﻿").replace("\r\n", "\n")
    out = {"resolution": 192, "song": [], "tempos": [], "timesigs": [], "anchors": [], "sections": [],
           "events": [], "tracks": {}, "extra": []}
    for m in _SECTION_RE.finditer(text + "\n"):
        name, body = m.group(1).strip(), m.group(2)
        lines = [ln for ln in body.split("\n") if ln.strip()]
        if name == "Song":
            for ln in lines:
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    out["song"].append([k.strip(), v.strip()])
                    if k.strip() == "Resolution":
                        out["resolution"] = int(float(v.strip().strip('"')))
        elif name == "SyncTrack":
            for ln in lines:
                lm = _LINE_RE.match(ln)
                if not lm:
                    continue
                tick, kind, rest = int(lm.group(1)), lm.group(2), lm.group(3).split()
                if kind == "B":
                    out["tempos"].append({"tick": tick, "bpm": int(rest[0]) / 1000.0})
                elif kind == "TS":
                    out["timesigs"].append({"tick": tick, "num": int(rest[0]),
                                            "den": 2 ** int(rest[1]) if len(rest) > 1 else 4})
                else:
                    out["anchors"].append([tick, ln.split("=", 1)[1].strip()])
        elif name == "Events":
            for ln in lines:
                lm = _LINE_RE.match(ln)
                if not lm:
                    continue
                tick, raw = int(lm.group(1)), ln.split("=", 1)[1].strip()
                sm = re.match(r'E\s+"section\s+(.*)"$', raw)
                if sm:
                    out["sections"].append({"tick": tick, "name": sm.group(1)})
                else:
                    out["events"].append([tick, raw])
        elif re.match(r"^(Expert|Hard|Medium|Easy)", name):
            tr = {"notes": [], "flags": [], "sp": [], "other": []}
            for ln in lines:
                lm = _LINE_RE.match(ln)
                if not lm:
                    continue
                tick, kind, rest = int(lm.group(1)), lm.group(2), lm.group(3).split()
                if kind == "N" and len(rest) >= 2:
                    lane, length = int(rest[0]), int(rest[1])
                    if lane in (5, 6) and "Drums" not in name:     # on drums, 5 is a real pad
                        tr["flags"].append({"tick": tick, "lane": lane})
                    else:
                        tr["notes"].append({"tick": tick, "lane": lane, "len": length})
                elif kind == "S" and len(rest) >= 2 and rest[0] == "2":
                    tr["sp"].append({"tick": tick, "len": int(rest[1])})
                else:
                    tr["other"].append([tick, ln.split("=", 1)[1].strip()])
            out["tracks"][name] = tr
        else:
            out["extra"].append([name, lines])
    if not out["tempos"]:
        out["tempos"] = [{"tick": 0, "bpm": 120.0}]
    if not out["timesigs"]:
        out["timesigs"] = [{"tick": 0, "num": 4, "den": 4}]
    return out


def dump(c):
    res = int(c.get("resolution", 192))
    parts = ["[Song]\n{"]
    keys = [k for k, _ in c.get("song", [])]
    song = list(c.get("song", []))
    if "Resolution" not in keys:
        song.insert(0, ["Resolution", str(res)])
    for k, v in song:
        parts.append("  %s = %s" % (k, str(res) if k == "Resolution" else v))
    parts.append("}")

    sync = []
    for ts in c.get("timesigs", []):
        den = int(ts.get("den", 4))
        exp = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5}.get(den, 2)
        sync.append((int(ts["tick"]), 0, "TS %d" % int(ts["num"]) + ("" if exp == 2 else " %d" % exp)))
    for tick, raw in c.get("anchors", []):
        sync.append((int(tick), 1, raw))
    for t in c.get("tempos", []):
        sync.append((int(t["tick"]), 2, "B %d" % int(round(float(t["bpm"]) * 1000))))
    parts.append("[SyncTrack]\n{")
    parts += ["  %d = %s" % (t, raw) for t, _, raw in sorted(sync)]
    parts.append("}")

    ev = [(int(s["tick"]), 0, 'E "section %s"' % s["name"]) for s in c.get("sections", [])]
    ev += [(int(t), 1, raw) for t, raw in c.get("events", [])]
    parts.append("[Events]\n{")
    parts += ["  %d = %s" % (t, raw) for t, _, raw in sorted(ev, key=lambda e: (e[0], e[1]))]
    parts.append("}")

    order = list(GUITAR_TRACKS) + sorted(k for k in c.get("tracks", {}) if k not in GUITAR_TRACKS)
    for name in order:
        tr = c.get("tracks", {}).get(name)
        if not tr:
            continue
        if not (tr.get("notes") or tr.get("sp") or tr.get("other") or tr.get("flags")):
            continue
        rows = []
        for n in tr.get("notes", []):
            rows.append((int(n["tick"]), 0, int(n["lane"]), "N %d %d" % (int(n["lane"]), max(0, int(n.get("len", 0))))))
        note_ticks = {int(n["tick"]) for n in tr.get("notes", [])}
        for f in tr.get("flags", []):
            if int(f["tick"]) in note_ticks:                   # a flag without its note would be junk
                rows.append((int(f["tick"]), 0, int(f["lane"]), "N %d 0" % int(f["lane"])))
        for sp in tr.get("sp", []):
            rows.append((int(sp["tick"]), 1, 0, "S 2 %d" % max(1, int(sp["len"]))))
        for t, raw in tr.get("other", []):
            rows.append((int(t), 2, 0, raw))
        parts.append("[%s]\n{" % name)
        parts += ["  %d = %s" % (t, raw) for t, _, _, raw in sorted(rows, key=lambda r: (r[0], r[1], r[2]))]
        parts.append("}")
    for name, lines in c.get("extra", []):
        parts.append("[%s]\n{" % name)
        parts += lines
        parts.append("}")
    return "\n".join(parts) + "\n"


def tick_to_sec(c, tick):
    res = float(c.get("resolution", 192))
    tempos = sorted(c["tempos"], key=lambda t: t["tick"])
    sec, last_tick, last_bpm = 0.0, 0, tempos[0]["bpm"]
    for t in tempos:
        if t["tick"] >= tick:
            break
        sec += (t["tick"] - last_tick) / res * 60.0 / last_bpm
        last_tick, last_bpm = t["tick"], t["bpm"]
    return sec + (tick - last_tick) / res * 60.0 / last_bpm


def sec_to_tick(c, sec):
    res = float(c.get("resolution", 192))
    tempos = sorted(c["tempos"], key=lambda t: t["tick"])
    acc, last_tick, last_bpm = 0.0, 0, tempos[0]["bpm"]
    for t in tempos[1:]:
        seg = (t["tick"] - last_tick) / res * 60.0 / last_bpm
        if acc + seg > sec:
            break
        acc += seg
        last_tick, last_bpm = t["tick"], t["bpm"]
    return last_tick + (sec - acc) * last_bpm / 60.0 * res
