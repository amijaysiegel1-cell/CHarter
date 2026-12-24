"""Prompt edits for CHarter Studio.

Type what you want, for example "make the chorus easier", "re-chart the bridge following the vocals",
"no open notes in the intro", "make all the choruses match" or "move everything 20 ms earlier", and the
edit is applied to the chart open in the editor.

Two readers, one engine. The built-in reader understands common wording and needs no setup. With an
Anthropic API key in Settings, Claude reads the request instead (any wording, several edits at once) and
answers with the same edit operations. Either way the operations are applied here, by code, so a prompt
edit is exact and can be undone in the editor like any other edit.
"""

import bisect
import copy
import json
import os
import re

from qc import chartfile

DIFFS = ("Expert", "Hard", "Medium", "Easy")
FOLLOW = ("auto", "guitar", "bass", "piano", "other", "vocals", "beat")

ACTIONS = {
    "easier": "fewer notes: drops the weakest off-beat notes first and slims big chords. amount = share of "
              "notes to remove, 0.1-0.7 (default 0.35)",
    "harder": "more notes: adds notes heard in the audio between the existing ones. amount = how much denser, "
              "0.1-1.0 (default 0.4)",
    "rechart": "throw the notes away and chart this part again from the audio, on every difficulty. follow = "
               "which instrument to chart: auto (guitar, else keys/synths, else the beat), guitar, bass, piano, "
               "other (synths), vocals, beat (808s + drums)",
    "remap": "keep the notes exactly where they are and choose their frets and held notes again from the audio "
             "(the newest fret model), on every difficulty. follow = which instrument the frets follow, as for rechart",
    "groove": "where the song loops and the chart is just one note per beat (or a few scattered notes), add 8th "
              "notes in between on a moving fret pattern (or a steady held half-note pulse), so repetitive parts "
              "play more fun and the same every time. Adds to Expert only; keeps every existing note",
    "clear": "delete the notes",
    "single_notes": "turn chords into single notes",
    "add_chords": "turn some strong single notes into chords. amount = share of single notes (default 0.3)",
    "no_open": "turn open notes into green notes",
    "mirror": "mirror the lanes (green <-> orange)",
    "shift_lanes": "move notes up (amount > 0) or down (amount < 0) by whole lanes",
    "smooth": "limit big jumps between lanes so the part flows. amount = biggest jump allowed, in lanes "
              "(default 2)",
    "match_repeats": "make every repeat of a section play the same notes as its first appearance (all "
                     "choruses like the first chorus); source_section picks a different model",
    "copy_section": "copy the notes of source_section onto the target sections",
    "snap": "snap notes to the beat grid. amount = grid: 4 quarters, 8 eighths, 12 eighth triplets, "
            "16 sixteenths (default 16)",
    "nudge": "move notes in time. amount = milliseconds, negative = earlier",
    "sustains_on": "hold notes that have room before the next note. amount = minimum room in beats (default 1)",
    "sustains_off": "remove sustains",
    "add_star_power": "add star power phrases",
    "remove_star_power": "remove star power phrases",
    "taps": "make the notes tap notes",
    "no_taps": "remove tap marks",
    "rebuild_difficulties": "rebuild Hard, Medium and Easy from Expert",
    "add_section": "add a section marker called `name` at the start of the target (or at the playhead)",
    "rename_section": "rename the target section to `name`",
    "remove_section": "remove the target sections' markers (the notes stay)",
}

# Edits that work on every difficulty unless the request names one.
GLOBAL_ACTIONS = {"rechart", "remap", "nudge", "snap", "match_repeats", "copy_section", "add_star_power",
                  "remove_star_power", "taps", "no_taps"}
# Edits on Expert after which Hard/Medium/Easy are rebuilt from Expert over the same stretch.
REBUILD_AFTER = {"easier", "harder", "clear", "single_notes", "add_chords", "no_open", "mirror", "shift_lanes",
                 "smooth", "sustains_on", "sustains_off"}
DENSE_CFG = {"onset_delta": 0.03, "pick_threshold": 0.15, "net_pick_thr": 0.25}

HELP = ('I couldn\'t tell what to change. Try things like "make the chorus easier", "more notes in the bridge", '
        '"re-chart the intro following the vocals", "no open notes", "make all the choruses match", '
        '"move everything 20 ms earlier" or "add star power to chorus 2". With an Anthropic API key in '
        'Settings, any wording works.')


class EditError(Exception):
    pass


class AIUnavailable(Exception):
    pass


# ------------------------------------------------------------------------------------------ helpers

def _in(tick, ranges):
    return any(a <= tick < b for a, b in ranges)


def _groups(notes):
    g = {}
    for n in notes:
        g.setdefault(int(n["tick"]), []).append(n)
    return g


def _sig(notes):
    return sorted((int(n["lane"]), int(n.get("len", 0))) for n in notes)


def _num(v, default):
    try:
        return default if v is None else float(v)
    except (TypeError, ValueError):
        return default


def _clamp(v, default, lo, hi):
    return min(hi, max(lo, _num(v, default)))


def _fmt(sec):
    sec = round(max(0.0, sec), 1)
    return "%d:%04.1f" % (int(sec // 60), sec - 60 * int(sec // 60))


def _key(name):
    """'Chorus #2' -> 'chorus 2' (how a typed name is compared with the chart's)."""
    return re.sub(r"\s+", " ", name.lower().replace("#", " ")).strip()


def _word_re(w, plural=True):
    return r"(?<![\w-])" + re.escape(w) + (r"(?:e?s)?" if plural else "") + r"(?![\w-])"


def _base(name):
    """'Chorus 2' -> 'chorus', 'Part A 2' -> 'part a', 'Verse 1b' -> 'verse'."""
    s = name.lower().strip()
    s = re.sub(r"[\s_#-]*\(?\d+[a-z]?\)?$", "", s)
    return s.strip() or name.lower().strip()


def _strength(tk, i, ticks, g, res):
    """How important a note is to keep: on the beat, after a rest, a chord or a held note."""
    prev_gap = tk - ticks[i - 1] if i else 8 * res
    on = 1.0 if tk % res == 0 else 0.55 if tk % max(1, res // 2) == 0 else 0.25 if tk % max(1, res // 4) == 0 else 0.1
    return (on + (0.3 if len(g[tk]) > 1 else 0.0) + 0.4 * min(prev_gap / res, 1.0)
            + (0.3 if max(int(n.get("len", 0)) for n in g[tk]) > 0 else 0.0))


class _Ev:
    __slots__ = ("q", "frets", "fret", "s", "sus_end")


class _ChartTime:
    def __init__(self, c):
        self.c, self.res = c, float(c["resolution"])

    def pos_to_time(self, q):
        return chartfile.tick_to_sec(self.c, q * self.res)


# ------------------------------------------------------------------------------------------ the chart

class Ctx:
    def __init__(self, c, folder, difficulty, selection, cursor, cache_dir, log):
        self.c = c
        self.folder = folder
        self.cache_dir = cache_dir
        self.log = log or print
        self.res = int(c.get("resolution", 192))
        self.cur = difficulty if difficulty in DIFFS else "Expert"
        self.selection = None
        if selection:
            a, b = (selection.get("start"), selection.get("end")) if isinstance(selection, dict) else selection[:2]
            if a is not None and b is not None and int(b) > int(a):
                self.selection = (int(a), int(b) + 1)
        self.cursor = int(cursor) if cursor is not None else None
        last = 0
        for tr in c.get("tracks", {}).values():
            for n in tr.get("notes", []):
                last = max(last, int(n["tick"]) + int(n.get("len", 0)))
        for s in c.get("sections", []):
            last = max(last, int(s["tick"]))
        length = self._ini_length()
        if length:
            last = max(last, int(chartfile.sec_to_tick(c, length)))
        self.end_tick = last + 4 * self.res
        self.measures = self._measure_starts()

    def _ini_length(self):
        if not self.folder:
            return None
        p = os.path.join(self.folder, "song.ini")
        if not os.path.exists(p):
            return None
        try:
            for line in open(p, encoding="utf-8", errors="replace"):
                k, _, v = line.partition("=")
                if k.strip().lower() == "song_length" and v.strip():
                    return float(v.strip()) / 1000.0
        except (OSError, ValueError):
            return None
        return None

    def _measure_starts(self):
        ts = sorted(self.c.get("timesigs") or [], key=lambda t: t["tick"])
        if not ts or ts[0]["tick"] > 0:
            ts = [{"tick": 0, "num": 4, "den": 4}] + ts
        out = []
        for k, t in enumerate(ts):
            nxt = ts[k + 1]["tick"] if k + 1 < len(ts) else self.end_tick + 1
            length = max(1, int(round(int(t["num"]) * self.res * 4 / int(t.get("den", 4)))))
            tick = int(t["tick"])
            while tick < nxt:
                out.append(tick)
                tick += length
        return out or [0]

    def measure_of(self, tick):
        return max(1, bisect.bisect_right(self.measures, tick))

    def measure_tick(self, m):
        m = max(1, int(m))
        if m - 1 < len(self.measures):
            return self.measures[m - 1]
        return self.end_tick

    def sec(self, tick):
        return chartfile.tick_to_sec(self.c, tick)

    def tick(self, sec):
        return int(round(chartfile.sec_to_tick(self.c, max(0.0, sec))))

    def track(self, d):
        return self.c.setdefault("tracks", {}).setdefault(d + "Single", {"notes": [], "flags": [], "sp": [], "other": []})

    def spans(self):
        """[(name, start_tick, end_tick)]. Sections that share a name get numbered: Chorus #1, Chorus #2..."""
        secs = sorted(self.c.get("sections", []), key=lambda s: s["tick"])
        names = [s["name"] for s in secs]
        seen, out = {}, []
        for i, s in enumerate(secs):
            name = s["name"]
            if names.count(name) > 1:
                seen[name] = seen.get(name, 0) + 1
                name = "%s #%d" % (name, seen[name])
            end = secs[i + 1]["tick"] if i + 1 < len(secs) else self.end_tick
            out.append((name, int(s["tick"]), int(end)))
        return out

    def find_sections(self, name):
        """Exact name first ('Chorus #2' or 'chorus 2'), then every section of that kind ('chorus' -> all
        choruses)."""
        key = _key(name)
        if not key:
            return []
        spans = self.spans()
        exact = [s for s in spans if _key(s[0]) == key]
        if exact:
            return exact
        words = {key, re.sub(r"(?:es|s)$", "", key)} - {""}
        return [s for s in spans if any(re.search(_word_re(w, False), _key(s[0])) for w in words)]

    def section_at(self, tick):
        for s in self.spans():
            if s[1] <= tick < s[2]:
                return s
        return None

    def rechart(self, follow, dense=False):
        if not self.folder:
            raise EditError("This chart isn't linked to a song folder, so there's no audio to listen to.")
        from qc import analyze
        try:
            return analyze.rechart(self.folder, self.c, follow=follow or "auto", cfg=DENSE_CFG if dense else None,
                                   cache_dir=self.cache_dir, log=self.log)
        except FileNotFoundError:
            raise EditError("Couldn't find this song's audio file.")

    def remap(self, ticks, follow):
        if not self.folder:
            raise EditError("This chart isn't linked to a song folder, so there's no audio to listen to.")
        from qc import analyze
        try:
            return analyze.remap(self.folder, self.c, ticks, follow=follow or "auto", cache_dir=self.cache_dir,
                                 log=self.log)
        except FileNotFoundError:
            raise EditError("Couldn't find this song's audio file.")

    def describe(self):
        meta = {k: v.strip().strip('"') for k, v in self.c.get("song", [])}
        tempos = sorted(self.c.get("tempos", []), key=lambda t: t["tick"])
        bpms = sorted({round(t["bpm"]) for t in tempos})
        lines = ["Song: %s - %s, %s long, %d ticks per beat, tempo %s BPM." % (
            meta.get("Artist", "?"), meta.get("Name", "?"), _fmt(self.sec(self.end_tick - 4 * self.res)), self.res,
            "/".join(str(b) for b in bpms[:6]) or "120")]
        lines.append("Difficulty on screen: %s." % self.cur)
        if self.selection:
            a, b = self.selection
            lines.append("Selected: %s to %s (measures %d-%d)." % (_fmt(self.sec(a)), _fmt(self.sec(b)),
                                                                   self.measure_of(a), self.measure_of(b - 1)))
        else:
            lines.append("Nothing is selected.")
        if self.cursor is not None:
            s = self.section_at(self.cursor)
            lines.append("Playhead: %s (measure %d%s)." % (_fmt(self.sec(self.cursor)), self.measure_of(self.cursor),
                                                         ", in " + s[0] if s else ""))
        spans = self.spans()
        expert = _groups(self.track("Expert")["notes"])
        if spans:
            lines.append("Sections (name | start | end | measures | Expert notes | chords | open notes):")
            for name, a, b in spans:
                ticks = [t for t in expert if a <= t < b]
                chords = sum(1 for t in ticks if len([n for n in expert[t] if n["lane"] != 7]) > 1)
                opens = sum(1 for t in ticks if any(n["lane"] == 7 for n in expert[t]))
                lines.append("  %s | %s | %s | %d-%d | %d | %d | %d" % (
                    name, _fmt(self.sec(a)), _fmt(self.sec(b)), self.measure_of(a), self.measure_of(max(a, b - 1)),
                    len(ticks), chords, opens))
        else:
            lines.append("This chart has no section markers.")
        counts = ", ".join("%s %d" % (d, len(_groups(self.track(d)["notes"]))) for d in DIFFS)
        lines.append("Notes per difficulty: %s. Star power phrases on Expert: %d." % (
            counts, len(self.track("Expert")["sp"])))
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------ targets

def resolve(ctx, op):
    """The tick ranges an operation works on, and how to name them."""
    if op.get("use_selection"):
        if ctx.selection:
            return [ctx.selection], "the selection"
        if ctx.cursor is not None:
            s = ctx.section_at(ctx.cursor)
            if s:
                return [(s[1], s[2])], s[0]
    ranges, labels = [], []
    missing = []
    for name in op.get("sections") or []:
        hits = ctx.find_sections(str(name))
        if not hits:
            missing.append(str(name))
        for n, a, b in hits:
            if (a, b) not in ranges:
                ranges.append((a, b))
                labels.append(n)
    if missing and not ranges:
        names = ", ".join(s[0] for s in ctx.spans()) or "none - add some in the editor first"
        raise EditError("There's no section called \"%s\" in this chart (its sections: %s)." % (missing[0], names))
    s0, s1 = op.get("start_seconds"), op.get("end_seconds")
    if s0 is not None or s1 is not None:
        a = ctx.tick(_num(s0, 0.0))
        b = ctx.tick(_num(s1, 0.0)) if s1 is not None else ctx.end_tick
        if b > a:
            ranges.append((a, b))
            labels.append("%s-%s" % (_fmt(ctx.sec(a)), _fmt(ctx.sec(b))))
    if op.get("start_tick") is not None:
        a, b = int(op["start_tick"]), int(op.get("end_tick") or ctx.end_tick)
        if b > a:
            ranges.append((a, b))
            labels.append(op.get("label") or "measures %d-%d" % (ctx.measure_of(a), ctx.measure_of(b - 1)))
    if not ranges:
        return [(0, ctx.end_tick + 1)], "the whole song"
    if len(labels) > 4:
        label = ", ".join(labels[:3]) + " and %d more" % (len(labels) - 3)
    else:
        label = ", ".join(labels)
    return sorted(ranges), label


def pick_diffs(ctx, op):
    """(difficulties to edit, rebuild the lower ones from Expert afterwards?)"""
    d = op.get("difficulty") or "current"
    if d == "all":
        return list(DIFFS), False
    if d in DIFFS:
        return [d], False
    if op["action"] in GLOBAL_ACTIONS:
        return list(DIFFS), False
    if ctx.cur == "Expert" and op["action"] in REBUILD_AFTER:
        return ["Expert"], True
    return [ctx.cur], False


def _diff_label(diffs):
    return "every difficulty" if len(diffs) == 4 else ", ".join(diffs)


# ------------------------------------------------------------------------------------------ operations

def _edit_groups(ctx, diffs, ranges, fn):
    """Rewrite each chord/note group in range with fn(tick, notes, prev_new_notes) -> new notes."""
    changed = 0
    for d in diffs:
        t = ctx.track(d)
        keep = [n for n in t["notes"] if not _in(n["tick"], ranges)]
        g = _groups([n for n in t["notes"] if _in(n["tick"], ranges)])
        out, prev = [], None
        for tk in sorted(g):
            new = fn(tk, g[tk], prev)
            if _sig(new) != _sig(g[tk]):
                changed += 1
            out.extend(new)
            if new:
                prev = new
        t["notes"] = keep + out
    return changed


def op_easier(ctx, op, ranges, diffs):
    amt = _clamp(op.get("amount"), 0.35, 0.05, 0.8)
    res, removed, total = ctx.res, 0, 0
    for d in diffs:
        t = ctx.track(d)
        g = _groups([n for n in t["notes"] if _in(n["tick"], ranges)])
        ticks = sorted(g)
        total += len(ticks)
        if not ticks:
            continue
        score = {tk: _strength(tk, i, ticks, g, res) for i, tk in enumerate(ticks)}
        drop = set(sorted(ticks, key=lambda tk: (score[tk], -tk))[:int(round(len(ticks) * amt))])
        removed += len(drop)
        slim = set()
        for tk in ticks:
            if tk in drop:
                continue
            lanes = sorted(n["lane"] for n in g[tk] if n["lane"] != 7)
            if len(lanes) >= 3 and amt >= 0.25:
                slim.update((tk, ln) for ln in lanes[1:-1])
            elif len(lanes) == 2 and amt >= 0.5 and tk % res:
                slim.add((tk, lanes[1]))
        t["notes"] = [n for n in t["notes"] if not (_in(n["tick"], ranges) and
                                                    (n["tick"] in drop or (n["tick"], n["lane"]) in slim))]
    if not total:
        empty = [d for d in diffs if d != "Expert" and not ctx.track(d)["notes"]]
        if empty:
            raise EditError("This chart has no %s notes yet. Say \"rebuild the lower difficulties\" to make them "
                            "from Expert, then try again." % "/".join(empty))
        raise EditError("There are no %s notes there to remove." % "/".join(diffs))
    return "Removed %d of %d notes" % (removed, total), removed


def op_harder(ctx, op, ranges, diffs):
    amt = _clamp(op.get("amount"), 0.4, 0.05, 1.5)
    new = ctx.rechart(op.get("follow"), dense=True)
    res, added = ctx.res, 0
    spacing = {"Expert": res // 4, "Hard": res // 2, "Medium": res // 2, "Easy": res}
    for d in diffs:
        t = ctx.track(d)
        have = sorted({n["tick"] for n in t["notes"] if _in(n["tick"], ranges)})
        cg = _groups([n for n in new[d + "Single"]["notes"] if _in(n["tick"], ranges)])
        cands = sorted(cg)
        want = max(1, int(round(len(have) * amt))) if have else len(cands)
        chosen = []
        while len(chosen) < want:
            best = None
            for tk in cands:
                i = bisect.bisect_left(have, tk)
                dist = min(tk - have[i - 1] if i else 10 ** 9, have[i] - tk if i < len(have) else 10 ** 9)
                if dist < spacing[d]:
                    continue
                grid = 1.0 if tk % res == 0 else 0.6 if tk % max(1, res // 2) == 0 else 0.3
                sc = min(dist, 4 * res) / res + grid
                if best is None or sc > best[0]:
                    best = (sc, tk)
            if best is None:
                break
            bisect.insort(have, best[1])
            cands.remove(best[1])
            chosen.append(best[1])
        for tk in chosen:
            t["notes"].extend(dict(n) for n in cg[tk])
        added += len(chosen)
    if not added:
        return "Found no more notes in the audio there", 0
    return "Added %d notes from the audio" % added, added


def op_rechart(ctx, op, ranges, diffs):
    follow = op.get("follow") or "auto"
    new = ctx.rechart(follow)
    counts = {}
    for d in diffs:
        t = ctx.track(d)
        before = len(_groups([n for n in t["notes"] if _in(n["tick"], ranges)]))
        fresh = [dict(n) for n in new[d + "Single"]["notes"] if _in(n["tick"], ranges)]
        counts[d] = (len(_groups(fresh)), before)
        t["notes"] = [n for n in t["notes"] if not _in(n["tick"], ranges)] + fresh
        t["flags"] = [f for f in t["flags"] if not _in(f["tick"], ranges)]
    what = "" if follow == "auto" else " following the " + {"other": "synths", "beat": "beat (808s + drums)",
                                                             "piano": "keys"}.get(follow, follow)
    d = "Expert" if "Expert" in counts else next(iter(counts))
    after, before = counts[d]
    return "Re-charted%s (%d notes on %s, was %d)" % (what, after, d, before), max(1, sum(a for a, _ in counts.values()))


def op_remap(ctx, op, ranges, diffs):
    """New frets and held notes, same timing: each difficulty keeps its own notes where they are."""
    from qc import analyze
    follow = op.get("follow") or "auto"
    ticks = sorted({n["tick"] for d in diffs for n in ctx.track(d)["notes"] if _in(n["tick"], ranges)})
    if not ticks:
        raise EditError("There are no notes there to remap.")
    new = ctx.remap(ticks, follow)
    quarter, half = ctx.res // 4, ctx.res // 2
    changed = {}
    for d in diffs:
        t = ctx.track(d)
        groups, keep = {}, []
        for n in t["notes"]:
            if _in(n["tick"], ranges) and n["tick"] in new:
                groups.setdefault(n["tick"], []).append(n)
            else:
                keep.append(n)
        every = sorted({n["tick"] for n in t["notes"]})
        fresh = []
        for tk, old in groups.items():
            frets, held, rank, main = new[tk]
            frets = analyze.fold_frets(frets, main, rank, d)
            k = every.index(tk)
            if held and k + 1 < len(every):                 # end a 16th before the next note, as charts do
                held = min(held, every[k + 1] - tk - quarter)
            held = held if held >= half else 0
            lanes = sorted(7 if f < 0 else int(f) for f in frets)
            if lanes != sorted(n["lane"] for n in old) or held != max(n.get("len", 0) for n in old):
                changed[d] = changed.get(d, 0) + 1
            fresh += [{"tick": tk, "lane": lane, "len": held} for lane in lanes]
        t["notes"] = keep + fresh
    what = "" if follow == "auto" else " following the " + {"other": "synths", "beat": "beat (808s + drums)",
                                                             "piano": "keys"}.get(follow, follow)
    d = "Expert" if "Expert" in diffs else diffs[0]
    n_d = len(_groups([n for n in ctx.track(d)["notes"] if _in(n["tick"], ranges)]))
    return ("Remapped frets and held notes%s (%d of %d notes changed on %s)" % (what, changed.get(d, 0), n_d, d),
            max(1, sum(changed.values())))


def op_groove(ctx, op, ranges, diffs):
    """8th-note / half-note fills in looping, monotone stretches of Expert (qc\groove.py), keeping every note."""
    if not ctx.folder:
        raise EditError("This chart isn't linked to a song folder, so there's no audio to listen to.")
    from qc import analyze, groove
    from qc.notes import Event
    try:
        _, stems, duration = analyze.stems_for(ctx.folder, ctx.cache_dir, ctx.log)
    except FileNotFoundError:
        raise EditError("Couldn't find this song's audio file.")
    tm = analyze.chart_tempo_map(ctx.c, duration)
    t, res = ctx.track("Expert"), ctx.res
    by = {}
    for n in t["notes"]:
        by.setdefault(n["tick"], []).append(n)
    events = []
    for tk in sorted(by):
        fr = tuple(sorted({-1 if n["lane"] == 7 else n["lane"] for n in by[tk] if n["lane"] <= 4 or n["lane"] == 7}))
        if not fr:
            continue
        ev = Event(float(tm.pos_to_time(tk / res)), 0.5)
        ev.q, ev.frets, ev.fret, ev.open = tk / res, fr, fr[0], fr[0] < 0
        ln = max(n.get("len", 0) for n in by[tk])
        ev.sus_end = (tk + ln) / res if ln else None
        events.append(ev)
    events, report = groove.fill(events, tm, stems["mix"])
    added = []
    for ev in events:
        tk = int(round(ev.q * res))
        if ev.src != "fill" or not _in(tk, ranges):
            continue
        ln = int(round((ev.sus_end - ev.q) * res)) if ev.sus_end else 0
        added.append({"tick": tk, "lane": 7 if ev.fret < 0 else int(ev.fret), "len": max(0, ln)})
    if not added:
        raise EditError("I didn't find a repetitive stretch there that's charted one note per beat or with "
                        "scattered notes, so nothing needed filling.")
    t["notes"] = t["notes"] + added
    kinds = sorted({k for *_, k, n in report if n})
    return "Added %d fill notes (%s) on Expert in the repetitive parts" % (len(added), " and ".join(kinds)), len(added)


def op_clear(ctx, op, ranges, diffs):
    n = 0
    for d in diffs:
        t = ctx.track(d)
        n += len(_groups([x for x in t["notes"] if _in(x["tick"], ranges)]))
        t["notes"] = [x for x in t["notes"] if not _in(x["tick"], ranges)]
        t["flags"] = [f for f in t["flags"] if not _in(f["tick"], ranges)]
    return "Deleted %d notes" % n, n


def op_single_notes(ctx, op, ranges, diffs):
    def fn(tk, notes, prev):
        frets = sorted((n for n in notes if n["lane"] != 7), key=lambda n: n["lane"])
        return notes if len(frets) <= 1 else [frets[0]]
    n = _edit_groups(ctx, diffs, ranges, fn)
    return "Turned %d chords into single notes" % n, n


def op_add_chords(ctx, op, ranges, diffs):
    amt = _clamp(op.get("amount"), 0.3, 0.05, 1.0)
    res, made = ctx.res, 0
    for d in diffs:
        t = ctx.track(d)
        g = _groups([n for n in t["notes"] if _in(n["tick"], ranges)])
        ticks = sorted(g)
        singles = [i for i, tk in enumerate(ticks) if len(g[tk]) == 1 and g[tk][0]["lane"] != 7
                   and tk % max(1, res // 2) == 0
                   and (i == 0 or tk - ticks[i - 1] >= res // 2) and (i + 1 == len(ticks) or ticks[i + 1] - tk >= res // 2)]
        singles.sort(key=lambda i: -_strength(ticks[i], i, ticks, g, res))
        for i in singles[:int(round(len(singles) * amt))]:
            n = g[ticks[i]][0]
            f = n["lane"]
            other = f + 2 if f + 2 <= 4 else f - 2
            t["notes"].append({"tick": n["tick"], "lane": other, "len": n.get("len", 0)})
            made += 1
    return "Made %d chords" % made, made


def op_no_open(ctx, op, ranges, diffs):
    def fn(tk, notes, prev):
        if not any(n["lane"] == 7 for n in notes):
            return notes
        out = [n for n in notes if n["lane"] != 7]
        if not any(n["lane"] == 0 for n in out):
            o = next(n for n in notes if n["lane"] == 7)
            out.append({"tick": tk, "lane": 0, "len": o.get("len", 0)})
        return out
    n = _edit_groups(ctx, diffs, ranges, fn)
    return "Changed %d open notes to green" % n, n


def _shift(notes, k):
    frets = [n["lane"] for n in notes if n["lane"] != 7]
    if not frets:
        return notes
    k = max(-min(frets), min(4 - max(frets), k))
    return [dict(n, lane=n["lane"] + k) if n["lane"] != 7 else n for n in notes]


def op_mirror(ctx, op, ranges, diffs):
    n = _edit_groups(ctx, diffs, ranges, lambda tk, notes, prev: [dict(x, lane=4 - x["lane"]) if x["lane"] != 7 else x
                                                                   for x in notes])
    return "Mirrored %d notes" % n, n


def op_shift_lanes(ctx, op, ranges, diffs):
    k = int(round(_num(op.get("amount"), 1)))
    if k == 0:
        return "Nothing to shift", 0
    n = _edit_groups(ctx, diffs, ranges, lambda tk, notes, prev: _shift(notes, k))
    return "Moved %d notes %s" % (n, ("up %d lane" if k > 0 else "down %d lane") % abs(k) + ("s" if abs(k) > 1 else "")), n


def op_smooth(ctx, op, ranges, diffs):
    jump = max(1, int(round(_num(op.get("amount"), 2))))

    def fn(tk, notes, prev):
        cur = [n["lane"] for n in notes if n["lane"] != 7]
        before = [n["lane"] for n in (prev or []) if n["lane"] != 7]
        if not cur or not before:
            return notes
        diff = sum(cur) / len(cur) - sum(before) / len(before)
        if abs(diff) <= jump:
            return notes
        k = int(round(abs(diff) - jump)) * (-1 if diff > 0 else 1)
        return _shift(notes, k)
    n = _edit_groups(ctx, diffs, ranges, fn)
    return "Evened out %d big lane jumps" % n, n


def _copy_span(ctx, src, dst):
    """Copy every difficulty's notes and flags from section src onto section dst, repeating the source if
    dst is longer (ticks are beats, so copies line up musically even where the tempo differs)."""
    (sa, sb), (da, db) = src, dst
    length = max(1, sb - sa)
    for d in DIFFS:
        t = ctx.track(d)
        src_notes = [n for n in t["notes"] if sa <= n["tick"] < sb]
        src_flags = [f for f in t["flags"] if sa <= f["tick"] < sb]
        notes = [n for n in t["notes"] if not da <= n["tick"] < db]
        flags = [f for f in t["flags"] if not da <= f["tick"] < db]
        start = da
        while start < db:
            off = start - sa
            notes += [dict(n, tick=n["tick"] + off) for n in src_notes if n["tick"] + off < db]
            flags += [dict(f, tick=f["tick"] + off) for f in src_flags if f["tick"] + off < db]
            start += length
        t["notes"], t["flags"] = notes, flags


def _expert_count(ctx, span):
    return len({n["tick"] for n in ctx.track("Expert")["notes"] if span[1] <= n["tick"] < span[2]})


def op_match_repeats(ctx, op, ranges, diffs):
    everything = ctx.spans()
    targets = [s for s in everything if _in(s[1], ranges)]
    model = None
    if op.get("source_section"):
        found = ctx.find_sections(op["source_section"])
        if not found:
            raise EditError("There's no section called \"%s\"." % op["source_section"])
        model = found[0]
    done = {}
    for s in targets:
        kind = _base(s[0])
        if model is not None:
            first = model
        else:
            # the first appearance that has notes and is about as long as the longest one
            same = [x for x in everything if _base(x[0]) == kind and _expert_count(ctx, x)]
            if not same:
                continue
            longest = max(x[2] - x[1] for x in same)
            first = next(x for x in same if x[2] - x[1] >= 0.75 * longest)
        if s[1] == first[1]:
            continue
        _copy_span(ctx, (first[1], first[2]), (s[1], s[2]))
        done.setdefault(first[0], []).append(s[0])
    if not done:
        raise EditError("Couldn't find repeated sections to match. Sections with the same name (Chorus #1, "
                        "Chorus #2...) or CHarter's Part A, Part A 2... count as repeats.")
    n = sum(len(v) for v in done.values())
    return "Made %s" % "; ".join("%s match %s" % (", ".join(v), k) for k, v in done.items()), n


def op_copy_section(ctx, op, ranges, diffs):
    src = ctx.find_sections(op.get("source_section") or "")
    if not op.get("source_section") or not src:
        raise EditError("Which section should I copy from? Name it, like \"copy chorus 1 to chorus 3\".")
    src = src[0]
    if not _expert_count(ctx, src):
        raise EditError("%s has no notes to copy." % src[0])
    targets = [s for s in ctx.spans() if _in(s[1], ranges) and s[1] != src[1]]
    if not targets or ranges == [(0, ctx.end_tick + 1)]:
        raise EditError("Which section should get the copy of %s?" % src[0])
    for s in targets:
        _copy_span(ctx, (src[1], src[2]), (s[1], s[2]))
    return "Copied %s onto %s" % (src[0], ", ".join(s[0] for s in targets)), len(targets)


def op_snap(ctx, op, ranges, diffs):
    div = _num(op.get("amount"), 16) or 16
    step = ctx.res * 4.0 / div
    moved = 0
    for d in diffs:
        t = ctx.track(d)
        g = _groups([n for n in t["notes"] if _in(n["tick"], ranges)])
        out, used, fmove = [], set(), {}
        for tk in sorted(g):
            nt = int(round(round(tk / step) * step))
            if nt in used:
                continue
            used.add(nt)
            if nt != tk:
                moved += 1
                fmove[tk] = nt
            out.extend(dict(n, tick=nt) for n in g[tk])
        t["notes"] = [n for n in t["notes"] if not _in(n["tick"], ranges)] + out
        t["flags"] = [dict(f, tick=fmove.get(f["tick"], f["tick"])) for f in t["flags"]]
    name = {4: "quarter notes", 8: "8th notes", 12: "8th-note triplets", 16: "16th notes", 24: "16th-note triplets",
            32: "32nd notes"}.get(int(div), "1/%d notes" % int(div))
    return "Snapped %d notes to %s" % (moved, name), moved


def op_nudge(ctx, op, ranges, diffs):
    ms = _num(op.get("amount"), -20.0)
    if not ms:
        return "Nothing to move", 0

    def move(tk):
        return max(0, int(round(chartfile.sec_to_tick(ctx.c, ctx.sec(tk) + ms / 1000.0))))
    n = 0
    for d in diffs:
        t = ctx.track(d)
        n += len(_groups([x for x in t["notes"] if _in(x["tick"], ranges)]))
        t["notes"] = [dict(x, tick=move(x["tick"])) if _in(x["tick"], ranges) else x for x in t["notes"]]
        t["flags"] = [dict(f, tick=move(f["tick"])) if _in(f["tick"], ranges) else f for f in t["flags"]]
    return "Moved %d notes %d ms %s" % (n, abs(ms), "earlier" if ms < 0 else "later"), n


def op_sustains_on(ctx, op, ranges, diffs):
    room = _clamp(op.get("amount"), 1.0, 0.25, 8.0)
    res, n = ctx.res, 0
    for d in diffs:
        t = ctx.track(d)
        ticks = sorted({x["tick"] for x in t["notes"]})
        nxt = {tk: (ticks[i + 1] if i + 1 < len(ticks) else tk + 3 * res) for i, tk in enumerate(ticks)}
        for x in t["notes"]:
            if not _in(x["tick"], ranges):
                continue
            gap = nxt[x["tick"]] - x["tick"]
            if gap >= room * res:
                length = gap - res // 4
                if length > int(x.get("len", 0)):
                    x["len"] = int(length)
                    n += 1
    return "Added sustains to %d notes" % n, n


def op_sustains_off(ctx, op, ranges, diffs):
    n = 0
    for d in diffs:
        for x in ctx.track(d)["notes"]:
            if _in(x["tick"], ranges) and int(x.get("len", 0)) > 0:
                x["len"] = 0
                n += 1
    return "Removed %d sustains" % n, n


def op_add_star_power(ctx, op, ranges, diffs):
    res = ctx.res
    meas = 4 * res
    added = 0
    for d in diffs:
        t = ctx.track(d)
        ticks = sorted({x["tick"] for x in t["notes"] if _in(x["tick"], ranges)})
        if not ticks:
            continue
        for a, b in ranges:
            inside = [tk for tk in ticks if a <= tk < b]
            k = 0
            while k < len(inside):
                start = inside[k]
                phrase = [tk for tk in inside[k:] if tk < start + 2 * meas]
                if len(phrase) >= 2:
                    end = phrase[-1] + 1
                    if not any(sp["tick"] < end and start < sp["tick"] + sp["len"] for sp in t["sp"]):
                        t["sp"].append({"tick": start, "len": end - start})
                        if d == "Expert":
                            added += 1
                nxt = start + 12 * meas
                while k < len(inside) and inside[k] < nxt:
                    k += 1
    return "Added %d star power phrase%s" % (added, "" if added == 1 else "s"), added


def op_remove_star_power(ctx, op, ranges, diffs):
    n = 0
    for d in diffs:
        t = ctx.track(d)
        keep = [sp for sp in t["sp"] if not any(sp["tick"] < b and a < sp["tick"] + sp["len"] for a, b in ranges)]
        if d == "Expert":
            n = len(t["sp"]) - len(keep)
        t["sp"] = keep
    return "Removed %d star power phrases" % n, n


def op_taps(ctx, op, ranges, diffs):
    n = 0
    for d in diffs:
        t = ctx.track(d)
        have = {f["tick"] for f in t["flags"] if f["lane"] == 6}
        for tk, notes in _groups([x for x in t["notes"] if _in(x["tick"], ranges)]).items():
            if tk not in have and not any(x["lane"] == 7 for x in notes):
                t["flags"].append({"tick": tk, "lane": 6})
                n += d == "Expert"
    return "Made %d notes tap notes" % n, n


def op_no_taps(ctx, op, ranges, diffs):
    n = 0
    for d in diffs:
        t = ctx.track(d)
        before = len(t["flags"])
        t["flags"] = [f for f in t["flags"] if not (f["lane"] == 6 and _in(f["tick"], ranges))]
        n += (before - len(t["flags"])) if d == "Expert" else 0
    return "Removed %d tap marks" % n, n


def rebuild_lower(ctx, ranges):
    from qc import notes as qn
    res = ctx.res
    g = _groups([n for n in ctx.track("Expert")["notes"] if _in(n["tick"], ranges)])
    ticks = sorted(g)
    evs = []
    for i, tk in enumerate(ticks):
        lanes = sorted({-1 if n["lane"] == 7 else int(n["lane"]) for n in g[tk]})
        e = _Ev()
        e.q = tk / res
        e.frets = tuple(lanes)
        e.fret = next((ln for ln in lanes if ln >= 0), lanes[0])
        e.s = _strength(tk, i, ticks, g, res)
        length = max(int(n.get("len", 0)) for n in g[tk])
        e.sus_end = (tk + length) / res if length > 0 else None
        evs.append(e)
    tm = _ChartTime(ctx.c)
    cfg = qn.SETTINGS
    expert = [[e.q, tuple(e.frets), e.sus_end] for e in evs]
    lower = qn.lower_tracks(evs, expert, tm, cfg)
    for d in ("Hard", "Medium", "Easy"):
        out = lower[d]
        t = ctx.track(d)
        t["notes"] = [n for n in t["notes"] if not _in(n["tick"], ranges)]
        t["flags"] = [f for f in t["flags"] if not _in(f["tick"], ranges)]
        for q, frets, sus in out:
            tick = int(round(q * res))
            length = int(round((sus - q) * res)) if sus is not None else 0
            for f in frets:
                t["notes"].append({"tick": tick, "lane": 7 if f < 0 else int(f), "len": max(0, length)})


def op_rebuild(ctx, op, ranges, diffs):
    rebuild_lower(ctx, ranges)
    return "Rebuilt Hard, Medium and Easy from Expert", 1


def op_add_section(ctx, op, ranges, diffs):
    name = (op.get("name") or "").strip()
    if not name:
        raise EditError("What should the new section be called?")
    if ranges and ranges[0] != (0, ctx.end_tick + 1):
        tick = ranges[0][0]
    elif ctx.selection:
        tick = ctx.selection[0]
    else:
        tick = ctx.cursor or 0
    tick = ctx.measures[max(0, bisect.bisect_right(ctx.measures, tick) - 1)]
    for s in ctx.c.setdefault("sections", []):
        if s["tick"] == tick:
            old = s["name"]
            s["name"] = name
            return "Renamed %s to %s" % (old, name), 1
    ctx.c["sections"].append({"tick": tick, "name": name})
    ctx.c["sections"].sort(key=lambda s: s["tick"])
    return "Added section %s at measure %d" % (name, ctx.measure_of(tick)), 1


def op_rename_section(ctx, op, ranges, diffs):
    name = (op.get("name") or "").strip()
    if not name:
        raise EditError("What should the section be called?")
    tick = ctx.cursor if ranges == [(0, ctx.end_tick + 1)] else ranges[0][0]
    span = ctx.section_at(tick) if tick is not None else None
    if span is None:
        raise EditError("Which section should I rename?")
    for s in ctx.c.get("sections", []):
        if s["tick"] == span[1]:
            s["name"] = name
    return "Renamed %s to %s" % (span[0], name), 1


def op_remove_section(ctx, op, ranges, diffs):
    before = len(ctx.c.get("sections", []))
    whole = ranges == [(0, ctx.end_tick + 1)]
    if whole and not op.get("sections"):
        raise EditError("Which section marker should I remove?")
    ctx.c["sections"] = [s for s in ctx.c.get("sections", []) if not _in(s["tick"], ranges)]
    n = before - len(ctx.c["sections"])
    return "Removed %d section markers" % n, n


OPS = {"easier": op_easier, "harder": op_harder, "rechart": op_rechart, "remap": op_remap, "groove": op_groove, "clear": op_clear,
       "single_notes": op_single_notes, "add_chords": op_add_chords, "no_open": op_no_open, "mirror": op_mirror,
       "shift_lanes": op_shift_lanes, "smooth": op_smooth, "match_repeats": op_match_repeats,
       "copy_section": op_copy_section, "snap": op_snap, "nudge": op_nudge, "sustains_on": op_sustains_on,
       "sustains_off": op_sustains_off, "add_star_power": op_add_star_power,
       "remove_star_power": op_remove_star_power, "taps": op_taps, "no_taps": op_no_taps,
       "rebuild_difficulties": op_rebuild, "add_section": op_add_section, "rename_section": op_rename_section,
       "remove_section": op_remove_section}
assert set(OPS) == set(ACTIONS)


def apply(ctx, op):
    ranges, label = resolve(ctx, op)
    diffs, rebuild = pick_diffs(ctx, op)
    msg, n = OPS[op["action"]](ctx, op, ranges, diffs)
    if op["action"] in ("add_section", "rename_section", "remove_section", "rebuild_difficulties", "match_repeats",
                        "copy_section"):
        return msg + ".", n, msg
    text = "%s in %s (%s)." % (msg, label, _diff_label(diffs))
    if rebuild and n:
        rebuild_lower(ctx, ranges)
        text += " Hard, Medium and Easy were rebuilt to match."
    return text, n, msg


# ------------------------------------------------------------------------------------------ built-in reader

_ORD = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5,
        "5th": 5, "sixth": 6, "6th": 6, "last": -1, "final": -1}
_WORDNUM = {"one": 1, "a": 1, "two": 2, "three": 3, "four": 4}
_GENERIC = ("pre-chorus", "prechorus", "chorus", "verse", "bridge", "solo", "intro", "outro", "breakdown",
            "interlude", "refrain")
_NEG = r"\b(?:no|remove|without|delete|get rid of|lose|drop|take out|strip)\b"

_DETECT = [
    ("no_taps", _NEG + r"[^.]*\btaps?\b|\bun-?tap"),
    ("taps", r"\btaps?\b|\btapping\b"),
    ("remove_star_power", _NEG + r"[^.]*\b(?:star ?power|sp)\b"),
    ("add_star_power", r"\bstar ?power\b|\bsp phrases?\b"),
    ("sustains_off", _NEG + r"[^.]*\b(?:sustains?|holds?|long notes)\b|\bshorter notes\b"),
    ("sustains_on", r"\bsustain|\bhold(?:ing)? (?:the )?notes\b|\blonger notes\b|\blong notes\b"),
    ("no_open", _NEG + r"[^.]*\bopens?\b|\bopen notes? (?:to|into|as) green\b"),
    ("single_notes", _NEG + r"[^.]*\bchords?\b|\b(?:fewer|less) chords?\b|\bsingle notes?\b"),
    ("add_chords", r"\b(?:more|add|put in|use)\b[^.]*\bchords?\b|\bpower ?chords?\b|\bchordier\b"),
    ("rebuild_difficulties", r"\b(?:rebuild|regenerate|redo|re-do|remake|update|fix)\b[^.]*\b(?:difficulties|"
                             r"lower difficult|other difficult|easier difficult|hard,? medium|medium and easy)"),
    ("rename_section", r"\brename\b|\bcall (?:this|it|that)(?: section| part)?\b"),
    ("remove_section", _NEG + r"[^.]*\bsection (?:markers?|names?|labels?)\b"),
    ("add_section", r"\b(?:add|put|insert|mark|make|start)\b[^.]*\b(?:new )?section\b(?! markers? from)|\bmark (?:this|here)\b"),
    ("copy_section", r"\bcopy\b|\bpaste\b|\b(?:make|have|turn|set)\b.+\b(?:like|same as|identical to|a copy of|"
                     r"match(?:es)?)\s+(?:the\s+)?\w"),
    ("match_repeats", r"\bmatch(?:ing|es)?\b|\bconsistent\b|\bthe same\b|\bsame (?:every|each)\b|\bidentical\b"),
    ("nudge", r"\b\d+\s*ms\b|\bmillisec|\b(?:earlier|later)\b|\bnotes? (?:are|is|feel|seem)s? (?:a bit |a little |too )?"
              r"(?:late|early|behind|ahead|off)\b|\bout of sync\b|\bdelay\b"),
    ("snap", r"\bsnap|\bquantiz|\bon (?:the )?grid\b|\bline (?:them |it |the notes )?up\b|\bon (?:the )?beat\b|\bin time\b"),
    ("mirror", r"\bmirror|\bflip|\blefty\b"),
    ("shift_lanes", r"\b(?:shift|move|transpose|bump)\b[^.]*\b(?:up|down|higher|lower|left|right)\b"),
    ("smooth", r"\bsmooth|\bjump(?:s|y)\b|\ball over the place\b|\brandom\b|\bzig-?zag|\bflow(?:s|y)?\b|\bchaotic\b"),
    ("remap", r"\bre-?map|\bre-?fret|\b(?:redo|re-do|fix|new|better|choose|pick) (?:the |my |all the )?frets\b|"
              r"\bfrets? again\b|\bkeep (?:the |my )?(?:notes|timing)\b"),
    ("rechart", r"\bre-?chart|\bre-?do\b|\bre-?generate\b|\bfrom scratch\b|\bstart over\b|\bfollow(?:ing|s)?\b|"
                r"\b(?:chart|track|use) (?:the |it to the |to the )?(?:guitars?|vocals?|voice|singing|piano|keys|"
                r"synths?|bass|808s?|drums?|beat)\b"),
    ("groove", r"\brepetitive\b|\b(?:8th|eighth|half)[- ]notes?\b|\bgroove\b|\bfills\b"),
    ("harder", r"\bharder\b|\bmore (?:notes|dense|difficult|challenging|going on)\b|\bdenser\b|\bbusier\b|"
               r"\bfill (?:in|out|up|the gaps)\b|\badd (?:more |some )?notes\b|\btoo (?:easy|empty|sparse|simple|"
               r"boring)\b|\bempty (?:space|spots|parts|gaps)\b|\bgaps\b"),
    ("easier", r"\beasier\b|\bsimpler\b|\bsimplify\b|\bfewer notes\b|\bless (?:notes|dense|busy|hard|difficult)\b|"
               r"\bthin\b|\btoo (?:hard|many notes|dense|busy|fast|much)\b|\btone (?:it )?down\b|\bspars|\bnot as hard\b"),
    ("clear", r"\b(?:delete|clear|erase|remove|wipe)\b"),
]
_EXCLUDES = {"no_taps": {"taps"}, "remove_star_power": {"add_star_power"}, "sustains_off": {"sustains_on"},
             "single_notes": {"add_chords"}, "copy_section": {"match_repeats"}, "nudge": {"shift_lanes", "snap"},
             "rebuild_difficulties": {"rechart", "easier", "harder"}, "rename_section": {"add_section"},
             "remove_section": {"add_section"}, "rechart": {"harder"}, "remap": {"rechart", "clear"}}


def _detect_actions(cl):
    found = []
    for action, pat in _DETECT:
        if action == "clear" and found:
            continue
        if re.search(pat, cl):
            found.append(action)
    for a in list(found):
        for b in _EXCLUDES.get(a, ()):
            if b in found and a in found:
                found.remove(b)
    return found


def _amount(cl, action):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", cl)
    pct = float(m.group(1)) / 100 if m else None
    big = re.search(r"\b(?:a lot|lots|way|much|really|super|very|tons?|significantly|heaps)\b", cl)
    small = re.search(r"\b(?:a (?:little|bit|touch)|slightly|bit|tiny|tad|somewhat)\b", cl)
    half = re.search(r"\bhalf\b", cl)
    if action in ("easier", "add_chords"):
        return pct or (0.5 if half else 0.55 if big else 0.18 if small else None)
    if action == "harder":
        return pct or (0.8 if big else 0.2 if small else None)
    if action == "shift_lanes":
        m = re.search(r"\b(\d|one|two|three|four)\s+lanes?\b", cl)
        k = (int(m.group(1)) if m.group(1).isdigit() else _WORDNUM[m.group(1)]) if m else 1
        return -k if re.search(r"\b(?:down|lower|left)\b", cl) else k
    if action == "smooth":
        m = re.search(r"\b(\d)\s+lanes?\b", cl)
        return int(m.group(1)) if m else (1 if big else None)
    if action == "snap":
        for pat, div in ((r"32nd|thirty", 32), (r"16th[- ]?(?:note )?triplet|sextuplet", 24), (r"triplet", 12),
                         (r"16th|sixteenth", 16), (r"8th|eighth", 8), (r"quarter|4th", 4)):
            if re.search(pat, cl):
                return div
        return None
    if action == "nudge":
        m = re.search(r"(\d+)\s*(?:ms|millisec)", cl)
        ms = float(m.group(1)) if m else (40.0 if big else 10.0 if small else 20.0)
        later = re.search(r"\blater\b|\b(?:early|ahead)\b", cl) and not re.search(r"\bearlier\b|\b(?:late|behind)\b", cl)
        return ms if later else -ms
    if action == "sustains_on":
        return 0.5 if big else None
    return None


def _follow(cl):
    for pat, f in ((r"\bguitars?\b", "guitar"), (r"\bvocals?\b|\bvoice\b|\bsinging\b|\bsinger\b|\blyrics\b", "vocals"),
                   (r"\bpiano\b|\bkeys\b|\bkeyboards?\b", "piano"), (r"\bsynths?\b|\bsynthesizers?\b", "other"),
                   (r"\b808s?\b|\bdrums?\b|\bthe beat\b|\bkicks?\b|\bsnares?\b|\bhi-?hats?\b", "beat"),
                   (r"\bbass(?:line)?\b", "bass")):
        if re.search(pat, cl):
            return f
    return None


def _difficulty(cl):
    if re.search(r"\b(?:all|every|each)(?: the| of the)? difficult(?:y|ies)\b|\bon all\b|\beverywhere\b", cl):
        return "all"
    m = re.search(r"\b(?:on|in|for)\s+(expert|hard|medium|easy)\b(?!\s+(?:part|section|bit))", cl) or \
        re.search(r"\b(expert|hard|medium|easy)\s+(?:difficulty|chart|track|mode|level)\b", cl)
    return m.group(1).capitalize() if m else "current"


_ORD_RE = (r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|last|final)\s+"
           r"((?:part [a-z])|[a-z][a-z-]*)(?![\w-])")


def _kind_hits(word, keys):
    for w in (word, re.sub(r"es$", "", word), re.sub(r"s$", "", word)):
        hits = [nm for k, nm in keys if w and re.search(_word_re(w, False), k)]
        if hits:
            return hits
    return []


def _sections_in(text, ctx):
    """The sections a piece of text mentions: 'the second chorus', 'chorus 2', 'part a 2', 'the verses'.
    A common section word the chart doesn't have ('bridge') is returned as-is, so the user hears about it."""
    keys = [(_key(s[0]), s[0]) for s in ctx.spans()]
    found = []
    work = " " + re.sub(r"\s+", " ", text.lower().replace("#", " ")) + " "
    names = [nm for _, nm in keys]
    if not any(re.match(r"sections?\b", k) for k, _ in keys):    # "section 4" = the 4th section in the song
        for m in list(re.finditer(r"\bsection (\d+)\b", work)):
            n = int(m.group(1))
            if 1 <= n <= len(names):
                found.append(names[n - 1])
                work = work.replace(m.group(0), " ", 1)
    for m in list(re.finditer(_ORD_RE, work)):
        n = _ORD[m.group(1)]
        if m.group(2) == "section" and names:                     # "the fourth section", "the last section"
            if n == -1 or n <= len(names):
                found.append(names[n - 1 if n > 0 else -1])
                work = work.replace(m.group(0), " ", 1)
            continue
        same = _kind_hits(m.group(2), keys)
        if same and (n == -1 or n <= len(same)):
            found.append(same[n - 1 if n > 0 else -1])
            work = work.replace(m.group(0), " ", 1)
    for k, nm in sorted(keys, key=lambda x: -len(x[0])):        # specific names: "chorus 2", "main riff"
        if re.search(r"\d", k) or " " in k:
            pat = _word_re(k, False)
            if re.search(pat, work):
                found.append(nm)
                work = re.sub(pat, " ", work)
    kinds = sorted({_base(nm) for _, nm in keys} | set(_GENERIC), key=len, reverse=True)
    for w in kinds:                                             # kinds: "chorus" -> every chorus
        pat = _word_re(w)
        if re.search(pat, work):
            found += _kind_hits(w, keys) or [w]
            work = re.sub(pat, " ", work)
    return list(dict.fromkeys(found)), work


def _targets(cl, ctx):
    """Find what part of the song a clause talks about. Returns an op target dict, or None if it names none."""
    t = {"sections": _sections_in(cl, ctx)[0], "use_selection": False}
    t["sections"] = list(dict.fromkeys(t["sections"]))
    m = re.search(r"(\d+):(\d{2}(?:\.\d+)?)\s*(?:-|to|until|till|through|thru|and)\s*(\d+):(\d{2}(?:\.\d+)?)", cl)
    if m:
        t["start_seconds"] = int(m.group(1)) * 60 + float(m.group(2))
        t["end_seconds"] = int(m.group(3)) * 60 + float(m.group(4))
    else:
        m = re.search(r"\b(?:after|from|starting at)\s+(\d+):(\d{2})", cl)
        if m:
            t["start_seconds"] = int(m.group(1)) * 60 + float(m.group(2))
        m2 = re.search(r"\b(?:before|until|up to)\s+(\d+):(\d{2})", cl)
        if m2:
            t["start_seconds"] = t.get("start_seconds", 0.0)
            t["end_seconds"] = int(m2.group(1)) * 60 + float(m2.group(2))
        m3 = re.search(r"\bat\s+(\d+):(\d{2}(?:\.\d+)?)", cl)
        if m3 and "start_seconds" not in t:
            t["start_seconds"] = int(m3.group(1)) * 60 + float(m3.group(2))
    m = re.search(r"\bfirst (\d+) sec", cl)
    if m:
        t["start_seconds"], t["end_seconds"] = 0.0, float(m.group(1))
    m = re.search(r"\blast (\d+) sec", cl)
    if m:
        end = ctx.sec(ctx.end_tick - 4 * ctx.res)
        t["start_seconds"], t["end_seconds"] = max(0.0, end - float(m.group(1))), end + 5
    m = re.search(r"\b(?:measures?|bars?)\s*(\d+)\s*(?:-|to|through|thru|until|and)\s*(\d+)", cl) or \
        re.search(r"\b(?:measures?|bars?)\s*(\d+)\b()", cl)
    if m:
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        t["start_tick"], t["end_tick"] = ctx.measure_tick(a), ctx.measure_tick(b + 1)
        t["label"] = "measure %d" % a if a == b else "measures %d-%d" % (a, b)
    if re.search(r"\b(?:selection|selected|highlighted|these notes|this (?:part|bit|section|stretch|riff)|here)\b", cl):
        t["use_selection"] = True
    if re.search(r"\b(?:whole|entire|everything|all of it|the song|full song|the chart|throughout|every ?where)\b", cl):
        t["whole"] = True
    named = t["sections"] or t["use_selection"] or "start_seconds" in t or "start_tick" in t or t.get("whole")
    return t if named else None


def _name(text, action):
    m = re.search(r"""["“']([^"”']+)["”']""", text)
    if m:
        return m.group(1).strip()
    if action == "rename_section":
        m = re.search(r"\bcall (?:this|it|that)(?: section| part)?\s+(.+)$", text, re.I) or \
            re.search(r".*\b(?:to|as)\s+(.+)$", text, re.I)
    else:
        m = re.search(r"\b(?:called|named|labell?ed|as)\s+(.+?)(?:\s+(?:at|here|from|starting|on|in)\b.*)?$", text, re.I) \
            or re.search(r"\bsection\s+(.+?)\s+(?:here|at)\b", text, re.I)
    if m:
        return m.group(1).strip(" .!").strip() or None
    return None


def _source(cl, ctx, targets):
    """For copy_section / match_repeats: the section to copy from ('like part a', 'same as the first')."""
    m = re.search(r"\b(?:copy|from|like|same as|identical to|match(?:es)?|based on|as)\s+(?:the\s+)?(.+?)"
                  r"(?:\s+(?:to|onto|into|over|in|on|for)\b|$)", cl)
    if not m:
        return None
    piece = m.group(1).strip()
    om = re.match(r"^(first|1st|second|2nd|third|3rd|last|final)(?:\s+one)?$", piece)
    if om:
        if not targets:
            return None
        kind = _base(targets[0])
        same = [s[0] for s in ctx.spans() if _base(s[0]) == kind]
        n = _ORD[om.group(1)]
        return same[n - 1 if n > 0 else -1] if same and (n == -1 or n <= len(same)) else None
    real = {s[0] for s in ctx.spans()}
    found = [f for f in _sections_in(piece, ctx)[0] if f in real]
    return found[0] if found else None


def parse(text, ctx):
    """The built-in reader: plain-English request -> list of operations."""
    raw = re.split(r"\s*(?:[;.!?\n]+|,?\s+\b(?:and then|then|also|plus)\b)\s*|\s*,\s*|\s+\band\b\s+", text.strip())
    clauses = []
    pending = ""
    for c in raw:
        if not c:
            continue
        c = (pending + " and " + c).strip() if pending else c
        if _detect_actions(c.lower()):
            clauses.append(c)
            pending = ""
        else:
            pending = c
    if pending:
        if clauses:
            clauses[-1] = clauses[-1] + " and " + pending
        else:
            clauses.append(pending)
    ops, last_target = [], None
    for c in clauses:
        cl = c.lower()
        actions = _detect_actions(cl)
        if not actions:
            continue
        tcl = cl
        if "rename_section" in actions:                 # "rename chorus 2 to big chorus": target before "to"
            tcl = re.split(r"\s+(?:to|as)\s+", cl)[0]
        target = _targets(tcl, ctx)
        if target is None:
            target = dict(last_target) if last_target else (
                {"sections": [], "use_selection": True} if ctx.selection else {"sections": []})
        else:
            last_target = target
        if target.get("whole"):
            target = {"sections": []}
        for a in actions:
            op = {"action": a, "difficulty": _difficulty(cl), "amount": _amount(cl, a), "follow": _follow(cl),
                  "name": None, "source_section": None}
            op.update({k: v for k, v in target.items() if k != "whole"})
            if a in ("add_section", "rename_section"):
                op["name"] = _name(c, a)
                if a == "add_section":
                    op["sections"] = []
            if a in ("copy_section", "match_repeats"):
                src = _source(cl, ctx, [x for x in op.get("sections", []) if x in {s[0] for s in ctx.spans()}])
                op["source_section"] = src
                if src:
                    op["sections"] = [x for x in op.get("sections", []) if x != src]
                    if not op["sections"] and not op.get("use_selection"):
                        op["action"] = "match_repeats"
                elif a == "copy_section":
                    op["action"] = "match_repeats"
            if a == "harder" and op["follow"] is None:
                op["follow"] = "auto"
            ops.append(op)
    return ops


# ------------------------------------------------------------------------------------------ Claude reader

CLAUDE_MODEL = "claude-opus-5-5"
# models that accept the server-side refusal fallback
_FALLBACK_MODELS = ("claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")

_NULLABLE_NUM = {"anyOf": [{"type": "number"}, {"type": "null"}]}
_NULLABLE_STR = {"anyOf": [{"type": "string"}, {"type": "null"}]}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "ops": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": sorted(ACTIONS)},
                    "sections": {"type": "array", "items": {"type": "string"}},
                    "start_seconds": _NULLABLE_NUM,
                    "end_seconds": _NULLABLE_NUM,
                    "use_selection": {"type": "boolean"},
                    "difficulty": {"type": "string", "enum": ["current", "all"] + list(DIFFS)},
                    "amount": _NULLABLE_NUM,
                    "follow": {"anyOf": [{"type": "string", "enum": list(FOLLOW)}, {"type": "null"}]},
                    "name": _NULLABLE_STR,
                    "source_section": _NULLABLE_STR,
                },
                "required": ["action", "sections", "start_seconds", "end_seconds", "use_selection", "difficulty",
                             "amount", "follow", "name", "source_section"],
                "additionalProperties": False,
            },
        },
        "reply": {"type": "string"},
    },
    "required": ["ops", "reply"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You turn a player's request into edits on a Clone Hero guitar chart in CHarter Studio, \
a chart editor. The editor applies your edits with code, and the player can undo them.

Lanes are green, red, yellow, blue, orange, plus open notes (strum with no fret). The chart has four \
difficulties: Expert, Hard, Medium, Easy. Hard, Medium and Easy are usually built from Expert, so after an \
edit on Expert the editor rebuilds them over the same stretch by itself.

Edits you can make (action: what it does):
""" + "\n".join("- %s: %s" % kv for kv in ACTIONS.items()) + """

Each edit has these fields:
- sections: names from the chart's section table, written exactly as in the table. To edit every section of \
a kind, list each one (all choruses = every section whose name says chorus). When the song's sections have \
generic names (Part A, Part B, Part A 2...), choose the ones that fit the request by position and repetition, \
and say which you chose in the reply.
- start_seconds / end_seconds: a stretch of time, for requests like "from 1:20 to 1:45" or "the last 30 \
seconds". Otherwise null.
- use_selection: true when the player means what they selected ("this", "these notes", "here", "the \
selection"). If nothing is selected, "here" means the section at the playhead.
- An edit with no sections, null times and use_selection false covers the whole song.
- difficulty: "current" (the one on screen) unless the player names a difficulty or says all of them.
- amount, follow, name, source_section: as described for the action; null when not used or when the default fits.

Several edits run in order. Use only the edits needed. If the request can't be done with these edits, or isn't \
a request to change the chart, return no edits and say so in the reply.

reply: one or two short, friendly sentences to the player, in plain words, saying what will change. No \
jargon about fields or actions."""


def ask_claude(text, ctx, settings):
    try:
        import anthropic
    except ImportError:
        raise AIUnavailable("The Anthropic library isn't installed, so Claude can't be used.")
    model = (settings.get("ai_model") or CLAUDE_MODEL).strip()
    client = anthropic.Anthropic(api_key=settings["anthropic_api_key"], timeout=120.0, max_retries=2)
    kwargs = dict(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": "The chart:\n" + ctx.describe() + "\n\nThe player's request: " + text}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
    )
    if model in _FALLBACK_MODELS:
        # if the model declines, the API retries the same request on a fallback model in the same call
        kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    try:
        resp = client.beta.messages.create(**kwargs)
    except anthropic.AuthenticationError:
        raise AIUnavailable("Claude didn't accept the API key in Settings.")
    except anthropic.PermissionDeniedError:
        raise AIUnavailable("That API key isn't allowed to use %s." % model)
    except anthropic.NotFoundError:
        raise AIUnavailable("Claude model \"%s\" wasn't found (check Settings)." % model)
    except anthropic.RateLimitError:
        raise AIUnavailable("Claude is busy right now (rate limit).")
    except anthropic.APIStatusError as e:
        raise AIUnavailable("Claude returned an error (%s)." % e.status_code)
    except anthropic.APIConnectionError:
        raise AIUnavailable("Couldn't reach Claude (no internet connection?).")
    if resp.stop_reason == "refusal":
        raise AIUnavailable("Claude declined that request.")
    if resp.stop_reason == "max_tokens":
        raise AIUnavailable("Claude's answer was cut off.")
    out = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        data = json.loads(out)
    except ValueError:
        raise AIUnavailable("Claude's answer couldn't be read.")
    return clean_answer(data)


def clean_answer(data):
    """(ops, reply) from Claude's JSON answer, keeping only well-formed edits."""
    if not isinstance(data, dict):
        raise AIUnavailable("Claude's answer couldn't be read.")
    ops = []
    for op in data.get("ops") or []:
        if isinstance(op, dict) and op.get("action") in ACTIONS:
            op = dict(op)
            if op.get("follow") not in FOLLOW:
                op["follow"] = None
            if not isinstance(op.get("sections"), list):
                op["sections"] = []
            op.setdefault("use_selection", False)
            op.setdefault("difficulty", "current")
            ops.append(op)
    return ops, str(data.get("reply") or "").strip()


def run_ops(ops, chart, folder, difficulty="Expert", selection=None, cursor=None, cache_dir=None, log=None):
    """Apply edits given directly (the editor's buttons, such as Re-chart), with no text to read.
    Returns the same shape as run()."""
    ctx = Ctx(copy.deepcopy(chart), folder, difficulty, selection, cursor, cache_dir, log)
    ops, _ = clean_answer({"ops": ops})
    details, total, errors = [], 0, []
    for op in ops:
        try:
            line, n, _ = apply(ctx, op)
            details.append(line)
            total += n
        except EditError as e:
            errors.append(str(e))
    message = " ".join(details) if details else (errors[0] if errors else "Nothing changed.")
    return {"chart": ctx.c, "message": message, "details": details + errors, "ops": ops, "changed": total,
            "reader": "button"}


def claude_prompt(text, chart, folder, difficulty="Expert", selection=None, cursor=None):
    """The whole request for Claude as one piece of text, for the desktop app, which asks Claude itself
    (on the person's own Claude account, so no API key). Its answer comes back to run(claude=...)."""
    ctx = Ctx(copy.deepcopy(chart), folder, difficulty, selection, cursor, None, None)
    example = {"ops": [{"action": "easier", "sections": ["Chorus #2"], "start_seconds": None, "end_seconds": None,
                        "use_selection": False, "difficulty": "current", "amount": None, "follow": None,
                        "name": None, "source_section": None}],
               "reply": "Made the second chorus a bit easier."}
    return {"prompt": SYSTEM_PROMPT + "\n\nThe chart:\n" + ctx.describe() + "\n\nThe player's request: " + text.strip()
            + "\n\nAnswer with only one JSON object and no other text. It must match this JSON schema:\n"
            + json.dumps(OUTPUT_SCHEMA) + "\nExample: " + json.dumps(example)}


# ------------------------------------------------------------------------------------------ entry point

def run(text, chart, folder, difficulty="Expert", selection=None, cursor=None, settings=None, cache_dir=None,
        log=None, claude=None):
    """Apply a typed request to chart (chartfile data). Returns {chart, message, details, ops, changed, reader}.
    claude: Claude's answer when the desktop app asked Claude itself ({"answer": <its JSON>}), or why it
    couldn't ({"error": "..."}); then the built-in reader is used, with that note."""
    text = (text or "").strip()
    if not text:
        return {"chart": chart, "message": "Type what you'd like to change.", "details": [], "ops": [], "changed": 0}
    ctx = Ctx(copy.deepcopy(chart), folder, difficulty, selection, cursor, cache_dir, log)
    settings = settings or {}
    note, reply, ops, reader = "", None, None, "built-in"
    if claude is not None:
        try:
            if claude.get("error"):
                raise AIUnavailable(str(claude["error"]))
            ops, reply = clean_answer(claude.get("answer"))
            reader = "claude"
        except AIUnavailable as e:
            note = str(e) + " Used the built-in reader instead."
    elif settings.get("anthropic_api_key") and settings.get("ai_enabled", True):
        try:
            ops, reply = ask_claude(text, ctx, settings)
            reader = "claude"
        except AIUnavailable as e:
            note = str(e) + " Used the built-in reader instead."
    if ops is None:
        ops = parse(text, ctx)
    if not ops:
        msg = reply or HELP
        return {"chart": chart, "message": (note + " " + msg).strip(), "details": [], "ops": [], "changed": 0,
                "reader": reader}
    details, total, errors = [], 0, []
    for op in ops:
        try:
            line, n, _ = apply(ctx, op)
            details.append(line)
            total += n
        except EditError as e:
            errors.append(str(e))
    if reader == "claude" and reply:
        message = reply
    elif details:
        message = " ".join(details) if len(details) <= 3 else "Done: %d edits." % len(details)
    else:
        message = errors[0] if errors else "Nothing changed."
    if note:
        message = note + " " + message
    return {"chart": ctx.c, "message": message, "details": details + errors, "ops": ops, "changed": total,
            "reader": reader}
