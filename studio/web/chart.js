// Chart data helpers shared by the highway and the app.
// A chart is the JSON from qc/chartfile.py: {resolution, tempos, timesigs, sections, tracks: {ExpertSingle: {notes, flags, sp}}}

export const DIFFS = ["Expert", "Hard", "Medium", "Easy"];
const GUITAR_COLORS = ["#35d46f", "#ff4f63", "#ffd43b", "#3aa6ff", "#ff9636"];
const GUITAR_NAMES = ["Green", "Red", "Yellow", "Blue", "Orange"];
const DRUM_COLORS = ["#ff9636", "#ff4f63", "#ffd43b", "#3aa6ff", "#35d46f"];
const DRUM_NAMES = ["Kick", "Red", "Yellow", "Blue", "Green"];
// changed in place when the editor switches to drums (lane 0 = kick, 1-4 = red, yellow, blue, green pads)
export const LANE_COLORS = [...GUITAR_COLORS];
export const LANE_NAMES = [...GUITAR_NAMES];
// the instruments a chart can hold: [.chart track suffix, name]
export const INSTRUMENTS = [["Single", "Guitar"], ["DoubleBass", "Bass"], ["Keyboard", "Keys"], ["Drums", "Drums"]];
export const CYMBAL = 64;          // drums: a note on lane 64 + pad (66-68) makes that pad a cymbal
let INST = "Single";
export function instrument() { return INST; }
export function setInstrument(suffix) {
  INST = INSTRUMENTS.some(([s]) => s === suffix) ? suffix : "Single";
  const drums = INST === "Drums";
  LANE_COLORS.splice(0, 5, ...(drums ? DRUM_COLORS : GUITAR_COLORS));
  LANE_NAMES.splice(0, 5, ...(drums ? DRUM_NAMES : GUITAR_NAMES));
}
export const OPEN_LANE = 7;
export const OPEN_COLOR = "#b06bff";
export const TAP = 6;

export class TempoMap {
  constructor(chart) {
    this.res = chart.resolution || 192;
    const tempos = [...(chart.tempos || [])].sort((a, b) => a.tick - b.tick);
    if (!tempos.length || tempos[0].tick > 0) tempos.unshift({ tick: 0, bpm: tempos.length ? tempos[0].bpm : 120 });
    let sec = 0;
    this.pts = tempos.map((t, i) => {
      if (i) {
        const p = tempos[i - 1];
        sec += ((t.tick - p.tick) / this.res) * (60 / p.bpm);
      }
      return { tick: t.tick, bpm: t.bpm, sec };
    });
  }
  _byTick(tick) {
    let lo = 0, hi = this.pts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.pts[mid].tick <= tick) lo = mid; else hi = mid - 1;
    }
    return this.pts[lo];
  }
  _bySec(sec) {
    let lo = 0, hi = this.pts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.pts[mid].sec <= sec) lo = mid; else hi = mid - 1;
    }
    return this.pts[lo];
  }
  tickToSec(tick) {
    const p = this._byTick(tick);
    return p.sec + ((tick - p.tick) / this.res) * (60 / p.bpm);
  }
  secToTick(sec) {
    const p = this._bySec(sec);
    return p.tick + ((sec - p.sec) * p.bpm / 60) * this.res;
  }
  bpmAt(tick) { return this._byTick(tick).bpm; }
}

export function track(chart, diff) {
  chart.tracks = chart.tracks || {};
  const name = diff + INST;
  const t = chart.tracks[name] || (chart.tracks[name] = { notes: [], flags: [], sp: [], other: [] });
  t.notes = t.notes || []; t.flags = t.flags || []; t.sp = t.sp || []; t.other = t.other || [];
  return t;
}

export function sortTrack(t) {
  t.notes.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
  t.sp.sort((a, b) => a.tick - b.tick);
  t.flags.sort((a, b) => a.tick - b.tick || a.lane - b.lane);
}

// Remove duplicate notes (same tick and lane), open notes that share a tick with fretted notes, and flags
// that no longer sit on a note.
export function tidyTrack(t) {
  sortTrack(t);
  const seen = new Map();
  for (const n of t.notes) {
    const k = n.tick * 128 + n.lane;
    const prev = seen.get(k);
    if (!prev || (n.len || 0) > (prev.len || 0)) seen.set(k, n);
  }
  const byTick = new Map();
  for (const n of seen.values()) {
    if (!byTick.has(n.tick)) byTick.set(n.tick, []);
    byTick.get(n.tick).push(n);
  }
  const out = [];
  for (const group of byTick.values()) {
    const frets = group.filter((n) => n.lane !== OPEN_LANE);
    out.push(...(frets.length ? frets : group));
  }
  t.notes = out;
  const ticks = new Set(out.map((n) => n.tick));
  const fk = new Set();
  t.flags = t.flags.filter((f) => {
    const k = f.tick * 16 + f.lane;
    if (!ticks.has(f.tick) || fk.has(k)) return false;
    fk.add(k);
    return true;
  });
  sortTrack(t);
}

// first index i with arr[i].tick >= tick
export function lowerBound(arr, tick) {
  let lo = 0, hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid].tick < tick) lo = mid + 1; else hi = mid;
  }
  return lo;
}

export function noteCount(t) {
  let n = 0, last = -1;
  for (const x of t.notes) { if (x.tick !== last) { n++; last = x.tick; } }
  return n;
}

export function lastTick(chart) {
  let last = 0;
  for (const t of Object.values(chart.tracks || {})) {
    for (const n of t.notes || []) last = Math.max(last, n.tick + (n.len || 0));
  }
  for (const s of chart.sections || []) last = Math.max(last, s.tick);
  return last;
}

// Measure starts up to endTick: [{tick, num, den}]
export function measures(chart, endTick) {
  const res = chart.resolution || 192;
  let ts = [...(chart.timesigs || [])].sort((a, b) => a.tick - b.tick);
  if (!ts.length || ts[0].tick > 0) ts = [{ tick: 0, num: 4, den: 4 }, ...ts];
  const out = [];
  for (let k = 0; k < ts.length; k++) {
    const t = ts[k];
    const next = k + 1 < ts.length ? ts[k + 1].tick : endTick + 1;
    const len = Math.max(1, Math.round((t.num * res * 4) / (t.den || 4)));
    for (let tick = t.tick; tick < next; tick += len) out.push({ tick, num: t.num, den: t.den || 4, len });
  }
  return out;
}

// Sections with display names (repeats of a name get numbered, like the prompt reader) and end ticks.
export function sectionSpans(chart, endTick) {
  const secs = [...(chart.sections || [])].sort((a, b) => a.tick - b.tick);
  const count = {};
  for (const s of secs) count[s.name] = (count[s.name] || 0) + 1;
  const seen = {};
  return secs.map((s, i) => {
    let name = s.name;
    if (count[s.name] > 1) { seen[s.name] = (seen[s.name] || 0) + 1; name = `${s.name} #${seen[s.name]}`; }
    return { name, raw: s, tick: s.tick, end: i + 1 < secs.length ? secs[i + 1].tick : endTick };
  });
}

export function sectionKind(name) {
  return name.toLowerCase().replace(/[\s_#-]*\(?\d+[a-z]?\)?$/, "").trim();
}

export function fmtTime(sec, tenths = true) {
  const neg = sec < 0;
  sec = Math.abs(sec);
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  const ss = tenths ? s.toFixed(1).padStart(4, "0") : Math.floor(s).toString().padStart(2, "0");
  return (neg ? "-" : "") + m + ":" + ss;
}
