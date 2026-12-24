// CHarter Studio: library, playback, editing and prompt edits.

import {
  DIFFS, INSTRUMENTS, CYMBAL, instrument, setInstrument, LANE_COLORS, OPEN_LANE, TAP, TempoMap, track, tidyTrack, sortTrack, lowerBound, noteCount, lastTick,
  measures, sectionSpans, sectionKind, fmtTime,
} from "./chart.js";
import { Highway } from "./highway.js";
import { Preview3D } from "./preview3d.js";
import { LiveView } from "./live.js";
import { openCustomize } from "./customize.js";
import { openUpdate } from "./update.js";
import { checkVersion, openAbout, openVersions } from "./upkeep.js";
import {
  LOCAL, B, api, joinPath, readBytes, imageURL, importFile, connectClaude, getDesktop, findInstall, rememberInstall,
  startBridge, drawIcon, askClaude,
} from "./backend.js";

// song.ini "delay" (ms): where a chart's notes sit relative to its audio. audio time = chart time + S.offset
const DELAY_SIGN = -1;
const SNAPS = [[4, "1/4"], [8, "1/8"], [12, "1/12"], [16, "1/16"], [24, "1/24"], [32, "1/32"], [0, "Free"]];
const FOLLOWS = [["auto", "Auto (best part)"], ["guitar", "Guitar"], ["piano", "Keys / piano"], ["other", "Synths"],
  ["bass", "Bass"], ["vocals", "Vocals"], ["beat", "The beat (808s + drums)"]];

const $ = (s, el = document) => el.querySelector(s);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

// In-page dialogs: the desktop app (an artifact) allows no window.prompt / confirm.
function ask({ title, text = "", value = null, ok = "OK", cancel = "Cancel", danger = false }) {
  const m = $("#askModal"), input = $("#askInput"), okB = $("#askOk"), cancelB = $("#askCancel");
  $("#askTitle").textContent = title;
  $("#askText").textContent = text;
  input.hidden = value === null;
  input.value = value ?? "";
  okB.textContent = ok;
  okB.classList.toggle("danger", danger);
  cancelB.textContent = cancel;
  m.hidden = false;
  setTimeout(() => (value === null ? okB : input).focus(), 0);
  if (value !== null) input.select();
  return new Promise((resolve) => {
    const done = (v) => {
      m.hidden = true;
      $("#askForm").onsubmit = cancelB.onclick = m.onkeydown = m.onclick = null;
      resolve(v);
    };
    $("#askForm").onsubmit = (e) => { e.preventDefault(); done(value === null ? true : input.value); };
    cancelB.onclick = () => done(value === null ? false : null);
    m.onkeydown = (e) => { if (e.key === "Escape") { e.stopPropagation(); done(value === null ? false : null); } };
    m.onclick = (e) => { if (e.target === m) done(value === null ? false : null); };
  });
}
const askText = (title, value, text) => ask({ title, value: value || "", text, ok: "Save" });
const askConfirm = (title, text, ok = "OK") => ask({ title, text, ok, danger: true });

function toast(text, action) {
  const t = $("#toast");
  t.innerHTML = "";
  t.append(el("span", "", text));
  if (action) {
    const b = el("button", "btn small", action.label);
    b.onclick = () => { action.fn(); t.classList.remove("show"); };
    t.append(b);
  }
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), action ? 8000 : 3500);
}

// ---------------------------------------------------------------------------------------------- audio

class Player {
  constructor() {
    this.ctx = null; this.buf = null; this.src = null;
    this.playing = false; this.pos = 0; this.speed = 1; this.vol = 0.85;
    this.duration = 0; this.peaks = null;
  }
  ensure() {
    if (!this.ctx) {
      const ctx = (this.ctx = new AudioContext());
      this.gain = ctx.createGain();
      this.gain.gain.value = this.vol;
      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = -3; comp.ratio.value = 6;
      this.gain.connect(comp).connect(ctx.destination);
      this.fx = ctx.createGain();
      this.fx.gain.value = 0.55;
      this.fx.connect(ctx.destination);
      const n = Math.floor(ctx.sampleRate * 0.05);
      this.noise = ctx.createBuffer(1, n, ctx.sampleRate);
      const d = this.noise.getChannelData(0);
      for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (n * 0.18));
    }
    return this.ctx;
  }
  async load(sources, onProgress) {
    const ctx = this.ensure();
    this.pause();
    this.buf = null; this.peaks = null; this.duration = 0;
    let mix = null;
    for (let i = 0; i < sources.length; i++) {
      onProgress(i / sources.length);
      const ab = await readBytes(sources[i].url, sources[i].path);
      let b;
      try { b = await ctx.decodeAudioData(ab); } catch { continue; }
      if (!mix || b.length > mix.length) {
        const bigger = ctx.createBuffer(2, b.length, ctx.sampleRate);
        if (mix) for (let c = 0; c < 2; c++) bigger.getChannelData(c).set(mix.getChannelData(c));
        mix = bigger;
      }
      for (let c = 0; c < 2; c++) {
        const s = b.getChannelData(Math.min(c, b.numberOfChannels - 1)), d = mix.getChannelData(c);
        for (let k = 0; k < s.length; k++) d[k] += s[k];
      }
    }
    onProgress(1);
    if (!mix) throw new Error("couldn't read the audio");
    this.buf = mix;
    this.duration = mix.duration;
    this.peaks = this.makePeaks(mix);
  }
  makePeaks(buf) {
    const rate = 100, hop = Math.floor(buf.sampleRate / rate);
    const a = buf.getChannelData(0), b = buf.getChannelData(1);
    const out = new Float32Array(Math.ceil(a.length / hop));
    for (let i = 0; i < out.length; i++) {
      let m = 0;
      const end = Math.min(a.length, (i + 1) * hop);
      for (let k = i * hop; k < end; k += 4) m = Math.max(m, Math.abs(a[k] + b[k]));
      out[i] = m;
    }
    const sorted = Array.from(out).sort((x, y) => x - y);
    const top = sorted[Math.floor(sorted.length * 0.99)] || 1;
    for (let i = 0; i < out.length; i++) out[i] = Math.min(1, out[i] / top);
    return { data: out, rate };
  }
  now() {
    return this.playing ? this.startOffset + (this.ctx.currentTime - this.startedAt) * this.speed : this.pos;
  }
  ctxTime(audioSec) { return this.startedAt + (audioSec - this.startOffset) / this.speed; }
  play(at) {
    if (!this.buf) return false;
    const ctx = this.ensure();
    if (ctx.state === "suspended") ctx.resume();
    this.stopSrc();
    const s = ctx.createBufferSource();
    s.buffer = this.buf;
    s.playbackRate.value = this.speed;
    s.connect(this.gain);
    const lead = Math.max(0, -at);
    this.startOffset = at;
    this.startedAt = ctx.currentTime + 0.04;
    s.start(this.startedAt + lead / this.speed, Math.max(0, at));
    s.onended = () => { if (this.src === s) { this.pos = this.now(); this.playing = false; this.src = null; app.onEnded(); } };
    this.src = s;
    this.playing = true;
    return true;
  }
  stopSrc() {
    if (this.src) { const s = this.src; this.src = null; try { s.stop(); } catch { /* already stopped */ } }
  }
  pause() { if (this.playing) this.pos = this.now(); this.stopSrc(); this.playing = false; }
  seek(t) { if (this.playing) this.play(t); else this.pos = t; }
  setSpeed(v) { const t = this.now(); this.speed = v; if (this.playing) this.play(t); }
  setVolume(v) { this.vol = v; if (this.gain) this.gain.gain.value = v; }
  clap(when, strong) {
    const ctx = this.ctx;
    const s = ctx.createBufferSource();
    s.buffer = this.noise;
    const f = ctx.createBiquadFilter();
    f.type = "bandpass"; f.frequency.value = strong ? 1800 : 1400; f.Q.value = 0.9;
    s.connect(f).connect(this.fx);
    s.start(when);
  }
  click(when, accent) {
    const ctx = this.ctx;
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.frequency.value = accent ? 1760 : 1175;
    g.gain.setValueAtTime(0.0001, when);
    g.gain.exponentialRampToValueAtTime(0.5, when + 0.002);
    g.gain.exponentialRampToValueAtTime(0.0001, when + 0.05);
    o.connect(g).connect(this.fx);
    o.start(when); o.stop(when + 0.06);
  }
}

// ---------------------------------------------------------------------------------------------- state

const S = {
  songs: [], scope: "auto", search: "",
  song: null, chart: null, ini: {}, tm: null, diff: "Expert",
  time: 0, pps: 340, snap: 16, offset: 0,
  sel: new Set(), range: null, clipboard: null,
  undo: [], redo: [], dirty: false, version: 0,
  playing: false, clap: false, metro: false, view3d: false, full: false,
  ai: { ai_enabled: false, ai_model: "" },
  busy: false, follow: "auto", band: false,
  roll: false, tool: "draw", pane: "edit", iniDirty: false, playStart: 0,
  lib: { sort: "added", dir: 1, view: "list", group: "none", closed: [] },
};
try { Object.assign(S.lib, JSON.parse(localStorage.getItem("qc.library") || "{}")); } catch { /* defaults */ }
const player = new Player();

const app = {
  S, measures: [], sections: [], maxLen: 0, peaks: null, endTick: 0,
  redraw() { needDraw = true; },
  snapStep() { return S.snap ? ((S.chart?.resolution || 192) * 4) / S.snap : 0; },
  snapTick(t) { const st = this.snapStep(); return Math.max(0, st ? Math.round(Math.round(t / st) * st) : Math.round(t)); },
  snapshot,
  seek,
  setZoom(v) { S.pps = Math.max(60, Math.min(1800, v)); $("#zoom").value = Math.log(S.pps); this.redraw(); },
  toggleNote, deleteNotes, commitMove, commitEdit, liveMove, selectRange, selectionChanged, addSectionAt, sectionMenu,
  onEnded() { S.playing = false; updatePlayButton(); },
  togglePlay, toggleFull,
};
let hw = null;
let pv = null;
let needDraw = true;

// ---------------------------------------------------------------------------------------------- derived data

function cur() { return track(S.chart, S.diff); }

function rebuild() {
  S.tm = new TempoMap(S.chart);
  for (const d of DIFFS) if (S.chart.tracks?.[d + instrument()]) tidyTrack(track(S.chart, d));
  const res = S.chart.resolution || 192;
  const durTick = player.duration ? S.tm.secToTick(player.duration - S.offset) : 0;
  app.endTick = Math.max(lastTick(S.chart), durTick) + res * 4;
  app.measures = measures(S.chart, app.endTick + res * 8);
  app.sections = sectionSpans(S.chart, app.endTick);
  let ml = 0;
  for (const n of cur().notes) ml = Math.max(ml, n.len || 0);
  app.maxLen = ml;
  S.version++;
  renderDiffTabs();
  selectionChanged();
  renderChips();
  renderSections();
  scheduleChecks();
  app.redraw();
}

function duration() {
  const chartEnd = S.chart ? S.tm.tickToSec(app.endTick) : 0;
  return Math.max(player.duration ? player.duration - S.offset : 0, chartEnd, 1);
}

// ---------------------------------------------------------------------------------------------- undo / edits

function snapshot() { return JSON.stringify(S.chart); }
function markDirty(d = true) {
  S.dirty = d;
  $("#saveBtn").classList.toggle("dirty", d);
  $("#saveBtn").textContent = d ? "Save" : "Saved";
  $("#undoBtn").disabled = !S.undo.length;
  $("#redoBtn").disabled = !S.redo.length;
}
function pushUndo(snap) {
  S.undo.push(snap);
  if (S.undo.length > 200) S.undo.shift();
  S.redo = [];
  markDirty(true);
}
function restore(json) {
  S.chart = JSON.parse(json);
  S.sel = new Set();
  S.range = null;
  rebuild();
}
function edit(fn) {
  const snap = snapshot();
  const changed = fn();
  if (changed === false) return;
  for (const d of DIFFS) if (S.chart.tracks?.[d + instrument()]) tidyTrack(track(S.chart, d));
  pushUndo(snap);
  rebuild();
}
function undo() {
  if (!S.undo.length) return;
  S.redo.push(snapshot());
  restore(S.undo.pop());
  markDirty(true);
}
function redo() {
  if (!S.redo.length) return;
  S.undo.push(snapshot());
  restore(S.redo.pop());
  markDirty(true);
}
function revertTo(snap) {
  const now = snapshot();
  restore(snap);
  pushUndo(now);
  toast("Went back to before that edit. Ctrl+Z brings it back.");
}

function toggleNote(tick, lane, fromClick) {
  const t = cur();
  edit(() => {
    const i = t.notes.findIndex((n) => n.tick === tick && n.lane === lane);
    if (i >= 0) {
      if (fromClick) return false;
      t.notes.splice(i, 1);
      return true;
    }
    if (lane === OPEN_LANE) t.notes = t.notes.filter((n) => n.tick !== tick);
    else t.notes = t.notes.filter((n) => !(n.tick === tick && n.lane === OPEN_LANE));
    t.notes.push({ tick, lane, len: 0 });
    sortTrack(t);
    return true;
  });
}

function deleteNotes(list) {
  if (!list.length) return;
  const kill = new Set(list);
  edit(() => { cur().notes = cur().notes.filter((n) => !kill.has(n)); S.sel = new Set(); });
}

function liveMove() { sortTrack(cur()); }

function commitMove(snap, orig, dt) {
  const t = cur();
  if (dt) {
    const moved = new Map();
    for (const o of orig.values()) moved.set(o.tick, o.tick + dt);
    t.flags = t.flags.map((f) => (moved.has(f.tick) ? { ...f, tick: moved.get(f.tick) } : f));
  }
  tidyTrack(t);
  pushUndo(snap);
  rebuild();
}

// an edit made by dragging (the chart already changed): tidy, record the undo step, redraw
function commitEdit(snap) {
  for (const d of DIFFS) if (S.chart.tracks?.[d + instrument()]) tidyTrack(track(S.chart, d));
  pushUndo(snap);
  rebuild();
}

function selectRange(a, b) {
  S.range = [a, b];
  S.sel = new Set(cur().notes.filter((n) => n.tick >= a && n.tick <= b));
  selectionChanged();
}

function selBounds() {
  if (S.range) return [S.range[0], S.range[1]];
  if (!S.sel.size) return null;
  const ticks = [...S.sel].map((n) => n.tick);
  return [Math.min(...ticks), Math.max(...ticks)];
}

function selTicks() { return [...new Set([...S.sel].map((n) => n.tick))].sort((a, b) => a - b); }

const tools = {
  mirror() { edit(() => { for (const n of S.sel) if (n.lane !== OPEN_LANE) n.lane = 4 - n.lane; }); },
  single() {
    edit(() => {
      const t = cur();
      const ticks = new Set(selTicks());
      const keep = new Map();
      for (const n of t.notes) {
        if (!ticks.has(n.tick) || n.lane === OPEN_LANE) continue;
        if (!keep.has(n.tick) || n.lane < keep.get(n.tick).lane) keep.set(n.tick, n);
      }
      t.notes = t.notes.filter((n) => !ticks.has(n.tick) || n.lane === OPEN_LANE || keep.get(n.tick) === n);
      S.sel = new Set([...S.sel].filter((n) => t.notes.includes(n)));
    });
  },
  chord() {
    edit(() => {
      const t = cur();
      const counts = new Map();
      for (const n of t.notes) counts.set(n.tick, (counts.get(n.tick) || 0) + 1);
      for (const n of [...S.sel]) {
        if (n.lane === OPEN_LANE || counts.get(n.tick) > 1) continue;
        const other = n.lane + 2 <= 4 ? n.lane + 2 : n.lane - 2;
        const add = { tick: n.tick, lane: other, len: n.len || 0 };
        t.notes.push(add);
        S.sel.add(add);
      }
    });
  },
  sustain(k) {
    const step = app.snapStep() || (S.chart.resolution || 192) / 4;
    edit(() => { for (const n of S.sel) n.len = Math.max(0, (n.len || 0) + k * step); });
  },
  tap() {
    edit(() => {
      const t = cur();
      if (instrument() === "Drums") {           // on drums, T makes yellow/blue/green pads cymbals, or toms again
        const pads = [...S.sel].filter((n) => n.lane >= 2 && n.lane <= 4);
        const key = (tk, l) => tk * 128 + l;
        const marks = new Map(t.notes.filter((n) => n.lane > CYMBAL && n.lane <= CYMBAL + 4).map((n) => [key(n.tick, n.lane - CYMBAL), n]));
        const all = pads.length && pads.every((n) => marks.has(key(n.tick, n.lane)));
        if (all) {
          const drop = new Set(pads.map((n) => marks.get(key(n.tick, n.lane))));
          t.notes = t.notes.filter((n) => !drop.has(n));
        } else {
          for (const n of pads) if (!marks.has(key(n.tick, n.lane))) t.notes.push({ tick: n.tick, lane: n.lane + CYMBAL, len: 0 });
        }
        return;
      }
      const ticks = selTicks();
      const has = new Set(t.flags.filter((f) => f.lane === TAP).map((f) => f.tick));
      const all = ticks.every((tk) => has.has(tk));
      if (all) t.flags = t.flags.filter((f) => !(f.lane === TAP && ticks.includes(f.tick)));
      else for (const tk of ticks) if (!has.has(tk)) t.flags.push({ tick: tk, lane: TAP });
    });
  },
  starPower() {
    const b = selBounds();
    if (!b) return;
    edit(() => {
      const t = cur();
      const hit = t.sp.filter((sp) => sp.tick <= b[1] && sp.tick + sp.len > b[0]);
      if (hit.length) t.sp = t.sp.filter((sp) => !hit.includes(sp));
      else t.sp.push({ tick: b[0], len: Math.max(1, b[1] - b[0] + 1) });
    });
  },
  move(dt, dl) {
    if (!S.sel.size) return;
    const notes = [...S.sel];
    const frets = notes.filter((n) => n.lane !== OPEN_LANE).map((n) => n.lane);
    if (dl && frets.length) dl = Math.max(-Math.min(...frets), Math.min(4 - Math.max(...frets), dl));
    if (dt < 0) dt = Math.max(dt, -Math.min(...notes.map((n) => n.tick)));
    if (!dt && !dl) return;
    edit(() => {
      const t = cur();
      const ticks = new Set(selTicks());
      if (dt) t.flags = t.flags.map((f) => (ticks.has(f.tick) ? { ...f, tick: f.tick + dt } : f));
      for (const n of notes) { n.tick += dt; if (n.lane !== OPEN_LANE) n.lane += dl; }
      if (S.range) S.range = [S.range[0] + dt, S.range[1] + dt];
    });
  },
  copy(cut) {
    if (!S.sel.size) return;
    const base = Math.min(...[...S.sel].map((n) => n.tick));
    const ticks = new Set(selTicks());
    S.clipboard = {
      notes: [...S.sel].map((n) => ({ tick: n.tick - base, lane: n.lane, len: n.len || 0 })),
      flags: cur().flags.filter((f) => ticks.has(f.tick)).map((f) => ({ tick: f.tick - base, lane: f.lane })),
    };
    toast(`${cut ? "Cut" : "Copied"} ${S.clipboard.notes.length} notes`);
    if (cut) deleteNotes([...S.sel]);
  },
  paste() {
    if (!S.clipboard) return;
    const at = app.snapTick(S.tm.secToTick(S.time));
    edit(() => {
      const t = cur();
      const added = S.clipboard.notes.map((n) => ({ tick: n.tick + at, lane: n.lane, len: n.len }));
      const end = Math.max(...added.map((n) => n.tick));
      t.notes = t.notes.filter((n) => n.tick < at || n.tick > end).concat(added);
      t.flags = t.flags.filter((f) => f.tick < at || f.tick > end)
        .concat(S.clipboard.flags.map((f) => ({ tick: f.tick + at, lane: f.lane })));
      S.sel = new Set(added);
      S.range = null;
    });
  },
  selectAll() { S.sel = new Set(cur().notes); S.range = null; selectionChanged(); app.redraw(); },
  quantize() {
    const step = app.snapStep();
    if (!step) { toast("Pick a snap value first: Free doesn't quantize."); return; }
    edit(() => {
      const t = cur();
      const moved = new Map();
      for (const n of S.sel) {
        const q = app.snapTick(n.tick);
        if (q !== n.tick) { moved.set(n.tick, q); n.tick = q; }
      }
      if (!moved.size) return false;
      t.flags = t.flags.map((f) => (moved.has(f.tick) ? { ...f, tick: moved.get(f.tick) } : f));
    });
  },
  hopo() { toggleFlag(5); },
  open() {
    const sel = [...S.sel];
    const allOpen = sel.every((n) => n.lane === OPEN_LANE);
    edit(() => {
      const t = cur();
      if (allOpen) { for (const n of sel) n.lane = 0; return; }
      const ticks = new Map();
      for (const n of sel) ticks.set(n.tick, Math.max(ticks.get(n.tick) || 0, n.len || 0));
      t.notes = t.notes.filter((n) => !ticks.has(n.tick));
      const added = [...ticks].map(([tick, len]) => ({ tick, lane: OPEN_LANE, len }));
      t.notes.push(...added);
      S.sel = new Set(added);
    });
  },
  toLane(lane) {
    if (lane === OPEN_LANE) { tools.open(); return; }
    edit(() => { for (const n of S.sel) n.lane = lane; });
  },
  sustainBeats(beats) {
    const res = S.chart.resolution || 192;
    edit(() => { for (const n of S.sel) n.len = Math.max(0, Math.round(beats * res)); });
  },
};

// forced HOPO / strum (flag 5) or tap (flag 6) on the selected notes' ticks
function toggleFlag(lane) {
  edit(() => {
    const t = cur();
    const ticks = selTicks();
    const has = new Set(t.flags.filter((f) => f.lane === lane).map((f) => f.tick));
    if (ticks.every((tk) => has.has(tk))) t.flags = t.flags.filter((f) => !(f.lane === lane && ticks.includes(f.tick)));
    else for (const tk of ticks) if (!has.has(tk)) t.flags.push({ tick: tk, lane });
  });
}

async function addSectionAt(tick) {
  const name = await askText("New section", "", "It starts at this measure.");
  if (!name || !name.trim()) return;
  const m = app.measures[Math.max(0, lowerBound(app.measures, tick + 1) - 1)];
  edit(() => {
    const secs = (S.chart.sections = S.chart.sections || []);
    const same = secs.find((s) => s.tick === m.tick);
    if (same) same.name = name.trim();
    else secs.push({ tick: m.tick, name: name.trim() });
    secs.sort((a, b) => a.tick - b.tick);
  });
}

async function sectionMenu(span) {
  const name = await askText(`Rename "${span.name}"`, span.raw.name, "Clear the box to remove this section marker.");
  if (name === null) return;
  edit(() => {
    if (name.trim()) span.raw.name = name.trim();
    else S.chart.sections = S.chart.sections.filter((s) => s !== span.raw);
  });
}

// ---------------------------------------------------------------------------------------------- transport

function seek(t) {
  const dur = duration();
  S.time = Math.max(-2, Math.min(dur, t));
  if (S.playing) { player.seek(S.time + S.offset); schedTo = S.time + S.offset; }
  app.redraw();
}

let schedTo = 0;
function togglePlay() {
  if (!S.chart) return;
  if (S.playing) {
    player.pause();
    S.playing = false;
    S.time = player.now() - S.offset;
  } else {
    if (!player.buf) { toast("The audio is still loading..."); return; }
    if (S.time >= duration() - 0.05) S.time = 0;
    S.playStart = S.time;
    player.play(S.time + S.offset);
    schedTo = S.time + S.offset;
    S.playing = true;
  }
  updatePlayButton();
  app.redraw();
}

function updatePlayButton() {
  $("#playBtn").classList.toggle("playing", S.playing);
  $("#playBtn").title = S.playing ? "Pause (Space)" : "Play (Space)";
}

function scheduleSounds() {
  if (!S.playing || !(S.clap || S.metro)) { schedTo = player.now(); return; }
  const now = player.now();
  const until = now + 0.15 * player.speed;
  if (schedTo < now - 0.05) schedTo = now - 0.05;
  if (until <= schedTo) return;
  const a = S.tm.secToTick(schedTo - S.offset), b = S.tm.secToTick(until - S.offset);
  if (S.clap) {
    const notes = cur().notes;
    let last = -1;
    for (let i = lowerBound(notes, a); i < notes.length && notes[i].tick < b; i++) {
      const n = notes[i];
      if (n.tick <= a && i > 0 && schedTo > 0 || n.tick === last) continue;
      last = n.tick;
      const when = player.ctxTime(S.tm.tickToSec(n.tick) + S.offset);
      if (when >= player.ctx.currentTime - 0.01) player.clap(Math.max(when, player.ctx.currentTime), false);
    }
  }
  if (S.metro) {
    for (let i = Math.max(0, lowerBound(app.measures, a) - 1); i < app.measures.length && app.measures[i].tick < b; i++) {
      const m = app.measures[i];
      const beat = m.len / m.num;
      for (let k = 0; k < m.num; k++) {
        const tk = m.tick + k * beat;
        if (tk < a || tk >= b) continue;
        const when = player.ctxTime(S.tm.tickToSec(tk) + S.offset);
        if (when >= player.ctx.currentTime - 0.01) player.click(Math.max(when, player.ctx.currentTime), k === 0);
      }
    }
  }
  schedTo = until;
}

function frame() {
  if (S.playing) {
    S.time = player.now() - S.offset;
    scheduleSounds();
    needDraw = true;
  }
  if (S.view3d && pv) {
    if (needDraw || pv.busy()) {                 // the 3D view keeps animating while its effects play out
      needDraw = false;
      pv.draw();
      drawMinimap();
      $("#timeNow").textContent = fmtTime(Math.max(0, S.time));
      updateLCD();
    }
  } else if (needDraw && hw) {
    needDraw = false;
    hw.draw();
    drawMinimap();
    $("#timeNow").textContent = fmtTime(Math.max(0, S.time));
    updateLCD();
  }
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------------------------------------- minimap

let mini = { version: -1, bins: null };
function drawMinimap() {
  const cv = $("#minimap");
  if (!S.chart) return;
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const dur = duration();
  const yOf = (sec) => h - 6 - (Math.max(0, sec) / dur) * (h - 12);
  if (mini.version !== S.version || mini.h !== h || mini.diff !== S.diff) {
    const bins = new Float32Array(Math.max(1, Math.floor(h / 3)));
    for (const n of cur().notes) {
      const k = Math.floor((S.tm.tickToSec(n.tick) / dur) * bins.length);
      if (k >= 0 && k < bins.length) bins[k]++;
    }
    const top = Math.max(1, ...bins);
    mini = { version: S.version, h, diff: S.diff, bins: bins.map((b) => b / top) };
  }
  const kinds = {};
  let hue = 200;
  for (const s of app.sections) {
    const k = sectionKind(s.raw.name);
    if (!(k in kinds)) { kinds[k] = hue; hue = (hue + 67) % 360; }
    const ya = yOf(S.tm.tickToSec(s.tick)), yb = yOf(S.tm.tickToSec(s.end));
    g.fillStyle = `hsla(${kinds[k]},70%,60%,0.16)`;
    g.fillRect(0, yb, w, ya - yb);
    g.fillStyle = `hsla(${kinds[k]},80%,65%,0.8)`;
    g.fillRect(0, ya - 1, w, 2);
  }
  const bh = (h - 12) / mini.bins.length;
  for (let i = 0; i < mini.bins.length; i++) {
    const v = mini.bins[i];
    if (!v) continue;
    g.fillStyle = `rgba(215,222,227,${0.25 + 0.55 * v})`;
    const y = h - 6 - (i + 1) * bh;
    g.fillRect(8, y, Math.max(2, v * (w - 22)), Math.max(1, bh - 0.5));
  }
  g.fillStyle = "rgba(143,243,255,0.9)";
  for (const sp of cur().sp) {
    const ya = yOf(S.tm.tickToSec(sp.tick)), yb = yOf(S.tm.tickToSec(sp.tick + sp.len));
    g.fillRect(w - 6, yb, 3, Math.max(2, ya - yb));
  }
  if (S.view3d && pv) {
    const ya = yOf(S.time), yb = yOf(S.time + pv.ahead());
    g.fillStyle = "rgba(255,154,60,0.18)";
    g.fillRect(1, yb, w - 2, ya - yb);
  } else if (hw && hw.L) {
    const vt = S.time + (hw.L.strikeY) / S.pps, vb = S.time - (hw.L.h - hw.L.strikeY) / S.pps;
    const ya = yOf(vb), yb = yOf(vt);
    g.fillStyle = "rgba(255,154,60,0.16)";
    g.strokeStyle = "rgba(255,170,90,0.85)";
    g.lineWidth = 1;
    g.fillRect(1, yb, w - 2, ya - yb);
    g.strokeRect(1.5, yb + 0.5, w - 3, ya - yb);
  }
  const yp = yOf(S.time);
  g.fillStyle = "#fff";
  g.fillRect(0, yp - 1, w, 2);
}

function setupMinimap() {
  const cv = $("#minimap");
  let dragging = false;
  const go = (e) => {
    const rc = cv.getBoundingClientRect();
    const f = 1 - (e.clientY - rc.top - 6) / (rc.height - 12);
    const t = Math.max(0, Math.min(1, f)) * duration();
    const L = hw?.L;
    seek(L ? t - (L.strikeY - L.h / 2) / S.pps * 0 : t);
  };
  cv.addEventListener("pointerdown", (e) => { dragging = true; cv.setPointerCapture(e.pointerId); go(e); });
  cv.addEventListener("pointermove", (e) => { if (dragging) go(e); });
  cv.addEventListener("pointerup", () => { dragging = false; });
  cv.addEventListener("wheel", (e) => { e.preventDefault(); seek(S.time - e.deltaY / S.pps * 3); }, { passive: false });
}

// ---------------------------------------------------------------------------------------------- library

async function loadSongs() {
  try {
    S.songs = await api(`/api/songs?scope=${S.scope}`);
    // Clone Hero allows rich-text tags in song.ini (<color=#f00>, <b>): show and sort the plain text
    for (const x of S.songs) for (const f of ["title", "artist", "album", "genre"]) if (x[f]) x[f] = x[f].replace(/<[^>]*>/g, "").trim();
  } catch (e) {
    S.songs = [];
  }
  renderSongs();
}

function initials(s) {
  return (s || "?").split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0].toUpperCase()).join("");
}

function artEl(song, size) {
  if (song.art) {
    const img = el("img", "art");
    img.loading = "lazy";
    img.alt = "";
    const url = `/api/song/${song.id}/art/${encodeURIComponent(song.art)}`;
    const path = B.info && song.folder != null ? joinPath(B.info.songs_dir, song.folder, song.art) : null;
    imageURL(url, path).then((src) => { img.src = src; }).catch(() => { img.replaceWith(artEl({ ...song, art: null }, size)); });
    return img;
  }
  const d = el("div", "art placeholder", initials(song.title));
  let h = 0;
  for (const c of song.title || "") h = (h * 31 + c.charCodeAt(0)) % 360;
  d.style.background = `linear-gradient(135deg, hsl(${h},70%,45%), hsl(${(h + 60) % 360},70%,35%))`;
  if (size) d.style.fontSize = size;
  return d;
}

const SORTS = {
  added: (a, b) => b.added - a.added,
  modified: (a, b) => b.modified - a.modified,
  title: (a, b) => cmp(a.title, b.title),
  artist: (a, b) => cmp(a.artist, b.artist) || cmp(a.album, b.album) || cmp(a.title, b.title),
  album: (a, b) => cmp(a.album, b.album) || cmp(a.title, b.title),
  year: (a, b) => (parseInt(b.year) || 0) - (parseInt(a.year) || 0) || cmp(a.title, b.title),
  length: (a, b) => (b.length || 0) - (a.length || 0),
};
const GROUP_EMPTY = { artist: "Unknown artist", album: "Unknown album", genre: "No genre" };
function cmp(a, b) {
  a = (a || "").trim(); b = (b || "").trim();
  if (!a || !b) return a ? -1 : b ? 1 : 0;          // blanks last
  return a.localeCompare(b, undefined, { sensitivity: "base", numeric: true });
}
function saveLib() { try { localStorage.setItem("qc.library", JSON.stringify(S.lib)); } catch { /* not kept */ } }
function ago(ts) {
  if (!ts) return "";
  const d = Date.now() / 1000 - ts;
  if (d < 3600) return Math.max(1, Math.round(d / 60)) + "m ago";
  if (d < 86400) return Math.round(d / 3600) + "h ago";
  if (d < 86400 * 7) return Math.round(d / 86400) + "d ago";
  return new Date(ts * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}
function splitArtists(a) {
  // "The Weeknd, Playboi Carti feat. Madonna" -> three artists. Only commas and feat/ft/featuring split,
  // so band names with "&", "and" or "with" stay whole
  const parts = (a || "").split(/\s*,\s*|\s+(?:feat\.?|ft\.?|featuring)\s+|\s*[(\[](?:feat\.?|ft\.?|featuring)\s+|[)\]]/i);
  const seen = new Set(), out = [];
  for (const p of parts.map((x) => (x || "").trim()).filter(Boolean)) {
    const k = p.toLowerCase();
    if (!seen.has(k)) { seen.add(k); out.push(p); }
  }
  return out;
}

function songMeta(s) {
  const k = S.lib.sort;
  if (k === "added") return ago(s.added);
  if (k === "modified") return ago(s.modified);
  if (k === "year") return s.year || "";
  return s.length ? fmtTime(s.length, false) : "";
}

function renderSongs() {
  const list = $("#songList");
  list.innerHTML = "";
  const q = S.search.trim().toLowerCase();
  const songs = S.songs.filter((s) => !q || `${s.title} ${s.artist} ${s.album} ${s.genre} ${s.charter} ${s.year}`.toLowerCase().includes(q));
  songs.sort(SORTS[S.lib.sort] || SORTS.added);
  if (S.lib.dir < 0) songs.reverse();
  $("#libCount").textContent = `${songs.length} song${songs.length === 1 ? "" : "s"}`;
  for (const b of document.querySelectorAll("#groupChips button")) b.classList.toggle("on", b.dataset.group === S.lib.group);
  $("#sortSel").value = S.lib.sort;
  $("#viewList").classList.toggle("on", S.lib.view === "list");
  $("#viewGrid").classList.toggle("on", S.lib.view === "grid");
  if (!songs.length) {
    list.append(el("div", "list-empty", S.songs.length ? "No songs match." :
      (S.scope === "auto" ? "No charts yet. Click New chart or drop songs here." : "No charts found in your Songs folder.")));
    return;
  }
  const item = (s) => {
    const active = S.song && S.song.id === s.id;
    if (S.lib.view === "grid") {
      const card = el("button", "song-card" + (active ? " active" : ""));
      card.title = [s.title, s.artist, s.album].filter(Boolean).join(" · ");
      card.append(artEl(s), el("div", "song-title", s.title), el("div", "song-sub", s.artist || "Unknown artist"));
      card.onclick = () => openSong(s.id);
      return card;
    }
    const it = el("button", "song-item" + (active ? " active" : ""));
    it.append(artEl(s));
    const txt = el("div", "song-text");
    txt.append(el("div", "song-title", s.title));
    txt.append(el("div", "song-sub", [s.artist || "Unknown artist", S.lib.group !== "album" && s.album].filter(Boolean).join(" · ")));
    it.append(txt);
    const meta = el("div", "song-meta");
    meta.append(el("div", "", songMeta(s)));
    const badge = el("span", "badge " + (s.auto ? "auto" : "human"), s.auto ? "AUTO" : (s.charter || "Chart").replace(/<[^>]*>/g, "").slice(0, 12));
    meta.append(badge);
    it.append(meta);
    it.onclick = () => openSong(s.id);
    return it;
  };
  const box = () => (S.lib.view === "grid" ? el("div", "song-grid") : el("div", "song-rows"));
  if (S.lib.group === "none") {
    const b = box();
    for (const s of songs) b.append(item(s));
    list.append(b);
    return;
  }
  const key = S.lib.group;
  const groups = new Map();
  // "Drake & 21 Savage" splits only when both are artists in the library on their own, so "Simon & Garfunkel" stays
  const solo = new Set(key === "artist" ? S.songs.flatMap((x) => splitArtists(x.artist)).map((x) => x.toLowerCase()) : []);
  const joint = (p) => {
    const sub = p.split(/\s+(?:&|and|x|\+)\s+/i);
    return sub.length > 1 && sub.every((x) => solo.has(x.toLowerCase())) ? sub : [p];
  };
  for (const s of songs) {
    // like Spotify, a song with several artists ("A, B feat. C") is listed under each of them
    const ks = key === "artist" ? [...new Set(splitArtists(s.artist).flatMap(joint))] : [(s[key] || "").trim()];
    for (const k0 of ks.length ? ks : [""]) {
      const k = k0 || GROUP_EMPTY[key];
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(s);
    }
  }
  let names = [...groups.keys()];
  // alphabetical sorts list the groups A-Z; date and length sorts keep the order of each group's first song
  if (["title", "artist", "album"].includes(S.lib.sort)) names.sort((a, b) => cmp(a, b) * (S.lib.dir < 0 ? -1 : 1));
  for (const k of names) {
    const ss = groups.get(k);
    const closed = S.lib.closed.includes(key + ":" + k);
    const head = el("button", "group-head" + (closed ? " closed" : ""));
    const caret = el("span", "caret", "▾");
    const gart = artEl(ss.find((x) => x.art) || ss[0]);
    gart.classList.add("gart");
    head.append(caret, gart, el("span", "", k), el("span", "count", String(ss.length)));
    head.onclick = () => {
      const id = key + ":" + k;
      S.lib.closed = closed ? S.lib.closed.filter((x) => x !== id) : [...S.lib.closed, id];
      saveLib();
      renderSongs();
    };
    list.append(head);
    if (closed) continue;
    const b = box();
    for (const s of ss) b.append(item(s));
    list.append(b);
  }
}

// ---------------------------------------------------------------------------------------------- charting jobs

let jobsSeen = new Map();
let jobCards = new Map();        // job id -> its card: kept while nothing on it changes, so a click never lands on a button being redrawn
let pollTimer = 0;
function schedulePoll(ms) { clearTimeout(pollTimer); pollTimer = setTimeout(pollJobs, ms); }
async function pollJobs() {
  let jobs = [];
  try { jobs = await api("/api/jobs"); } catch { schedulePoll(4000); return; }
  S.jobs = jobs;
  const box = $("#jobs"), cards = new Map();
  const visible = jobs.filter((j) => j.status !== "cancelled" && (j.status !== "done" || Date.now() / 1000 - (j.finished || j.started || 0) < 900)).slice(-6).reverse();
  const lastLine = (j) => ((j.log || []).filter((l) => l && !l.startsWith("===")).slice(-1)[0] || "Starting...").replace(/^\[\s*[\d.]+s\]\s*/, "");
  const act = (x, what, id) => async () => {
    x.disabled = true;
    try { await api("/api/jobs/" + what, { method: "POST", body: { id } }); } catch { x.disabled = false; }
    schedulePoll(100);
  };
  const jobCard = (j) => {
    const card = el("div", "job " + j.status);
    const top = el("div", "job-top");
    top.append(el("div", "job-name", j.file.replace(/\.[^.]+$/, "")));
    top.append(el("span", "job-status", { waiting: "Waiting", working: j.kind === "update" ? "Updating" : "Charting", done: "Done", failed: "Failed" }[j.status]));
    card.append(top);
    if (j.status === "working" || j.status === "waiting") {
      card.append(el("div", "bar"));
      card.append(el("div", "job-log", lastLine(j)));
      const btns = el("div", "job-btns");
      if (j.kind !== "update") {
        const w = el("button", "btn small", "Watch");
        w.title = "See what CHarter is finding as it charts this song";
        w.onclick = () => watchJob(j.id);
        btns.append(w);
      }
      if (j.status === "waiting" || !j.kind) {
        const x = el("button", "btn small ghost", j.cancel ? "Stopping…" : "Cancel");
        x.disabled = !!j.cancel;
        x.onclick = act(x, "cancel", j.id);
        btns.append(x);
      }
      if (btns.children.length) card.append(btns);
    } else if (j.status === "failed") {
      const why = el("div", "job-log", j.error || "Something went wrong.");
      why.title = j.error || "";
      const btns = el("div", "job-btns");
      for (const [label, what] of [["Try again", "retry"], ["Dismiss", "dismiss"]]) {
        const x = el("button", "btn small" + (what === "dismiss" ? " ghost" : ""), label);
        x.onclick = act(x, what, j.id);
        btns.append(x);
      }
      card.append(why, btns);
    } else if (j.song) {
      const btns = el("div", "job-btns");
      const b = el("button", "btn small", "Open");
      b.onclick = () => openSong(j.song);
      btns.append(b);
      if (j.kind !== "update") {
        const w = el("button", "btn small ghost", "How it was made");
        w.onclick = () => watchJob(j.id);
        btns.append(w);
      }
      card.append(btns);
    }
    return card;
  };
  for (const j of visible) {
    const key = JSON.stringify([j.status, j.kind, j.file, j.song, j.error, !!j.cancel]);
    let c = jobCards.get(j.id);
    if (!c || c.key !== key) c = { key, card: jobCard(j) };
    else if (j.status === "working" || j.status === "waiting") {
      const line = c.card.querySelector(".job-log"), text = lastLine(j);
      if (line.textContent !== text) line.textContent = text;
    }
    cards.set(j.id, c);
    const prev = jobsSeen.get(j.id);
    if (prev && prev !== "done" && j.status === "done" && j.kind === "band") {
      mergeBand(j).then((open) => {
        const msg = (j.summary || "Added drums, bass and keys") + (open ? ". Pick the instrument above the highway." : "");
        toast(msg, open ? null : { label: "Open", fn: () => openSong(j.song) });
      }).catch(() => toast(j.summary || "Added drums, bass and keys"));
    } else if (prev && prev !== "done" && j.status === "done" && j.kind === "update") {
      loadSongs();
      const open = S.song && S.song.id === j.song;
      toast(j.file.replace(/^Update: /, "") + ": " + (j.summary || "updated").replace(/\.$/, "") + (open ? ". Reopen the song to see it." : "."),
            { label: "Open", fn: () => openSong(j.song) });
    } else if (prev && prev !== "done" && j.status === "done") {
      loadSongs();
      toast(`Charted: ${j.file.replace(/\.[^.]+$/, "")}`, { label: "Open", fn: () => openSong(j.song) });
    }
    if (prev && prev !== "failed" && j.status === "failed") toast(`Couldn't chart ${j.file}: ${j.error}`);
    jobsSeen.set(j.id, j.status);
  }
  jobCards = cards;
  const want = [...cards.values()].map((c) => c.card);
  if (want.length !== box.children.length || want.some((c, i) => box.children[i] !== c)) box.replaceChildren(...want);
  const active = jobs.some((j) => j.status === "working" || j.status === "waiting");
  schedulePoll(active ? 1200 : 4000);
}

// can STRUM (inside OCTAVE) chart drums, bass and keys here? (the server checks)
function bandInfo() {
  return (B.info && B.info.band) || (S.info && S.info.band) || { ok: false, why: "This CHarter version can't run STRUM." };
}
function bandOn() { return !!(S.band && bandInfo().ok); }

async function setupBand() {
  if (!B.info) { try { S.info = await api("/api/info"); } catch { /* the checkbox stays off */ } }
  try { S.band = localStorage.getItem("qc.band") === "1"; } catch { /* off */ }
  const bc = $("#bandChk"), bi = bandInfo();
  bc.checked = S.band && bi.ok;
  bc.disabled = !bi.ok;
  $("#bandRow").classList.toggle("off", !bi.ok);
  $("#bandRow").title = bi.ok ? "Also chart drums, bass and keys with STRUM, the open-source charter inside OCTAVE. Adds a few minutes per song." +
    (bi.lyrics ? "" : " (Lyrics need OCTAVE's lyrics tool, which isn't installed.)")
    : "Drums, bass and keys come from STRUM, the charter inside OCTAVE. " + (bi.why || "It isn't set up here.");
  bc.onchange = () => { S.band = bc.checked; try { localStorage.setItem("qc.band", S.band ? "1" : "0"); } catch { /* not kept */ } };
}
async function newChart() {
  const btn = $("#newChart");
  btn.disabled = true;
  btn.textContent = "Pick your songs...";
  try {
    const { paths } = await api("/api/pick", { method: "POST", body: {} });
    if (paths && paths.length) {
      const { jobs } = await api("/api/chart", { method: "POST", body: { paths, follow: S.follow, band: bandOn() } });
      schedulePoll(300);
      if (jobs && jobs.length) watchJob(jobs[0]);
    }
  } catch (e) {
    toast("Couldn't open the file picker: " + e.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<span class="plus">+</span> New chart`;
  }
}

async function uploadAndChart(files) {
  const audio = [...files].filter((f) => /\.(mp3|ogg|opus|flac|wav|m4a|aac|wma|aiff)$/i.test(f.name));
  if (!audio.length) { toast("Drop audio files (mp3, flac, ogg, wav, m4a...)"); return; }
  toast(`Adding ${audio.length} song${audio.length > 1 ? "s" : ""}...`);
  const paths = [];
  for (const f of audio) paths.push(await importFile(f));
  const { jobs } = await api("/api/chart", { method: "POST", body: { paths, follow: S.follow, band: bandOn() } });
  schedulePoll(300);
  if (jobs && jobs.length) watchJob(jobs[0]);
}

// ---------------------------------------------------------------------------------------------- live charting view

let live = null;
function watchJob(id) {
  closeMenus();
  $("#liveModal").hidden = false;
  live.watch(id);
  renderLive();
}

function hideLive() {
  $("#liveModal").hidden = true;
  live.stop();
  const lv = live;
  if (lv.status === "working" || lv.status === "waiting") toast("Still charting. Click Watch on the job to see it again.");
}

function renderLiveSteps() {
  const ol = $("#liveSteps");
  ol.innerHTML = "";
  const split = live.data.split;
  for (const s of live.stepState()) {
    const li = el("li", s.state);
    li.append(el("span", "ic", s.state === "done" ? "\u2713" : s.state === "fail" ? "\u2715" : ""));
    let name = s.name;
    if (s.key === "stems" && s.state === "now") name += split ? ` (${Math.round(split.done * 100)}%)` : " (loading the AI model)";
    li.append(el("span", "", name));
    li.append(el("span", "secs", s.secs != null && s.state !== "todo" ? `${s.secs.toFixed(1)} s` : ""));
    ol.append(li);
  }
}

function renderLive() {
  const lv = live, song = lv.data.song;
  const name = song ? `${song.artist} - ${song.title}` : (lv.file || "").replace(/\.[^.]+$/, "");
  const add = !!(song && song.kind === "band");        // adding drums, bass and keys to a chart that exists
  $("#liveTitle").textContent = (add
    ? ({ done: "Added parts to: ", failed: "Couldn't add parts to: ", waiting: "Waiting to add parts to: " }[lv.status] || "Adding drums, bass & keys: ")
    : ({ done: "Charted: ", failed: "Couldn't chart: ", waiting: "Waiting to chart: " }[lv.status] || "Charting: ")) + name;
  renderLiveSteps();
  const n = lv.data.notes, b = lv.data.beat, bits = [];
  if (b) bits.push(`${b.bpm} BPM`);
  if (n && !add) bits.push(`${n.counts.Expert} notes on Expert, ${n.chords} chords`, `Hard ${n.counts.Hard}, Medium ${n.counts.Medium}, Easy ${n.counts.Easy}`);
  const bd = lv.data.band;
  if (bd && bd.parts) bits.push(Object.entries(bd.parts).map(([k, v]) => `${k} ${v.length} notes`).join(", ") + " on Expert (STRUM)");
  if (n && n.star_power && !add) bits.push(`${n.star_power.length} star power phrases`);
  if (lv.data.sections) bits.push(`${lv.data.sections.sections.length} sections`);
  const stats = $("#liveStats");
  stats.className = "live-stats" + (lv.status === "failed" ? " err" : "");
  stats.textContent = lv.status === "failed" ? "It stopped: " + (lv.error || "something went wrong.") : bits.join("   \u00b7   ");
  $("#liveOpen").hidden = !(lv.status === "done" && lv.song);
  const next = (S.jobs || []).find((j) => j.id !== lv.job && (j.status === "working" || j.status === "waiting"));
  $("#liveNext").hidden = !next || !(lv.status === "done" || lv.status === "failed");
  $("#liveNext").onclick = () => next && watchJob(next.id);
}

// ---------------------------------------------------------------------------------------------- editor

async function openSong(id) {
  if (S.song && S.song.id === id) return;
  if (S.dirty && !(await askConfirm("Discard your changes?", "This song has unsaved edits. Open the other song and lose them?", "Discard"))) return;
  player.pause();
  S.playing = false;
  updatePlayButton();
  let d;
  try {
    d = await api(`/api/song/${id}/chart`);
  } catch (e) {
    toast("Couldn't open that chart: " + e.message);
    return;
  }
  S.song = { id, ...d };
  S.chart = d.chart;
  S.ini = d.ini || {};
  S.offset = DELAY_SIGN * (parseFloat(S.ini.delay || "0") || 0) / 1000;
  setInstrument("Single");
  S.diff = DIFFS.find((x) => noteCount(track(S.chart, x)) > 0) || "Expert";
  S.undo = []; S.redo = []; S.sel = new Set(); S.range = null;
  player.duration = 0; app.peaks = null;
  rebuild();
  markDirty(false);
  const first = cur().notes[0];
  S.time = first ? Math.max(0, S.tm.tickToSec(first.tick) - 1.5) : 0;
  $("#empty").hidden = true;
  $("#editor").hidden = false;
  document.body.classList.remove("nosong");
  S.iniDirty = false;
  renderHeader();
  renderSongPane();
  renderSongs();
  resetChat();
  loadCover();
  app.redraw();
  const urls = (d.audio || []).map((n, i) => ({
    url: `/api/song/${id}/audio/${encodeURIComponent(n)}`, path: d.audio_paths && d.audio_paths[i],
  }));
  const ov = $("#audioLoading");
  ov.hidden = false;
  ov.textContent = "Loading audio...";
  try {
    await player.load(urls, (f) => { ov.textContent = `Loading audio... ${Math.round(f * 100)}%`; });
    if (S.song.id !== id) return;
    app.peaks = player.peaks;
    rebuild();
    $("#timeTotal").textContent = fmtTime(duration(), false);
  } catch (e) {
    toast("Couldn't load this song's audio: " + e.message);
  } finally {
    ov.hidden = true;
  }
}

function renderHeader() {
  const s = S.song;
  const art = $("#songArt");
  art.innerHTML = "";
  art.append(artEl({ title: s.ini.name || s.folder, art: s.art, id: s.id, folder: s.folder }, "20px"));
  art.classList.toggle("findable", !s.art);
  art.title = s.art ? "" : "No album cover: click to find one";
  art.onclick = s.art ? null : findCover;
  $("#songTitle").textContent = s.ini.name || s.folder.split(/[\\/]/).pop();
  const charter = (s.ini.charter || "").replace(/<[^>]*>/g, "");
  $("#songSub").textContent = [s.ini.artist, charter && `charted by ${charter}`].filter(Boolean).join("  ·  ");
  $("#timeTotal").textContent = fmtTime(duration(), false);
}

// the instruments this chart has (guitar always; bass, keys and drums when they have notes)
function chartInstruments() {
  return INSTRUMENTS.filter(([suf]) => suf === "Single" || DIFFS.some((d) => (S.chart?.tracks?.[d + suf]?.notes || []).length));
}

function switchInstrument(suf) {
  if (suf === instrument()) return;
  setInstrument(suf);
  S.diff = DIFFS.find((x) => noteCount(track(S.chart, x)) > 0) || "Expert";
  S.sel = new Set();
  S.range = null;
  rebuild();
  renderCopyDiff();
  const name = INSTRUMENTS.find(([s]) => s === suf)[1];
  hint(suf === "Drums" ? "Drums: the first lane is the kick, then red, yellow, blue and green pads; hollow gems are cymbals."
    : `Showing ${name}. Edits here change the ${name.toLowerCase()} part.`);
}

function renderDiffTabs() {
  const ib = $("#instTabs");
  if (ib) {
    ib.innerHTML = "";
    const have = S.chart ? chartInstruments() : [];
    ib.hidden = have.length < 2;
    for (const [suf, name] of have) {
      const b = el("button", suf === instrument() ? "on" : "", name);
      b.onclick = () => switchInstrument(suf);
      ib.append(b);
    }
  }
  const box = $("#diffTabs");
  box.innerHTML = "";
  for (const d of DIFFS) {
    const n = S.chart ? noteCount(track(S.chart, d)) : 0;
    const b = el("button", "diff" + (d === S.diff ? " on" : ""));
    b.append(el("span", "dname", d), el("span", "dcount", n ? `${n}` : "empty"));
    b.onclick = () => { S.diff = d; S.sel = new Set(); S.range = null; rebuild(); renderCopyDiff(); };
    box.append(b);
  }
}

function selectionChanged() {
  const info = $("#selInfo");
  const tb = $("#tools");
  if (!S.chart) return;
  const n = S.sel.size;
  tb.classList.toggle("disabled", !n);
  if (n) {
    const b = selBounds();
    const a = S.tm.tickToSec(b[0]), z = S.tm.tickToSec(b[1]);
    info.innerHTML = "";
    info.append(el("b", "", `${n} note${n > 1 ? "s" : ""} selected`),
      el("span", "", `  ${fmtTime(a)} – ${fmtTime(z)}`));
  } else {
    const t = cur();
    const cnt = noteCount(t);
    const chords = (() => { let c = 0, last = -1, k = 0; for (const x of t.notes) { if (x.lane > 7) continue; if (x.tick === last) { k++; if (k === 1) c++; } else { k = 0; last = x.tick; } } return c; })();
    const opens = t.notes.filter((x) => x.lane === OPEN_LANE).length;
    const first = t.notes[0], lastN = t.notes[t.notes.length - 1];
    const span = first ? S.tm.tickToSec(lastN.tick) - S.tm.tickToSec(first.tick) : 0;
    info.innerHTML = "";
    info.append(el("b", "", `${S.diff}: ${cnt} notes`),
      el("span", "", `  ${chords} chords · ${opens} open · ${span ? (cnt / span).toFixed(1) : 0} notes/sec · ${t.sp.length} star power`));
  }
  updateProps();
  app.redraw();
}

// ---------------------------------------------------------------------------------------------- prompt chat

function examples() {
  const kinds = {};
  for (const s of app.sections) {
    const k = sectionKind(s.raw.name);
    kinds[k] = (kinds[k] || 0) + 1;
  }
  const named = Object.keys(kinds).find((k) => k.includes("chorus"));
  const rep = named || Object.entries(kinds).filter(([k]) => !/intro|outro/.test(k)).sort((a, b) => b[1] - a[1])[0]?.[0];
  const pretty = (k) => k.replace(/\b\w/g, (c) => c.toUpperCase());
  const R = rep ? pretty(rep) : null;
  const out = [];
  if (R) {
    out.push(`Make the ${R} easier`);
    if (kinds[rep] > 1) out.push(`Make every ${R} match the first one`);
    out.push(`Add star power to the ${R}`);
  } else {
    out.push("Make it easier");
  }
  out.push("More notes in the quiet parts", "Smooth out the big jumps", "Re-chart the selection following the guitar",
    "No open notes", "Move everything 10 ms earlier");
  return out;
}

function renderChips() {
  const box = $("#chips");
  if (!box || !S.chart) return;
  if (renderChips.version === S.song?.id + ":" + app.sections.length) return;
  renderChips.version = S.song?.id + ":" + app.sections.length;
  box.innerHTML = "";
  for (const ex of examples()) {
    const c = el("button", "chip", ex);
    c.onclick = () => { $("#promptText").value = ex; $("#promptText").focus(); };
    box.append(c);
  }
}

function resetChat() {
  const chat = $("#chat");
  chat.innerHTML = "";
  renderChips.version = null;
  renderChips();
  const hello = el("div", "msg app intro");
  hello.append(el("div", "", "Tell me how to change this chart. I can make parts easier or busier, re-chart a part " +
    "from the audio, make repeats match, fix timing, add star power, rename sections and more. Select notes first " +
    "to edit just that stretch."));
  chat.append(hello);
}

function addMsg(role, text) {
  const chat = $("#chat");
  const m = el("div", "msg " + role);
  if (text) m.append(el("div", "", text));
  chat.append(m);
  chat.scrollTop = chat.scrollHeight;
  return m;
}

async function sendPrompt() {
  const box = $("#promptText");
  const text = box.value.trim();
  if (!text || !S.chart || S.busy) return;
  box.value = "";
  if (instrument() !== "Single") switchInstrument("Single");   // prompt edits work on the guitar part
  addMsg("user", text);
  const pending = addMsg("app pending");
  const slow = /chart|follow|more notes|harder|denser|busier|fill|gaps|empty/i.test(text);
  const working = slow ? "Listening to the song... the first time in a song this can take a minute." : "Working...";
  const status = el("div", "small", B.sample || S.ai.ai_enabled ? "Asking Claude..." : working);
  pending.append(el("div", "dots", ""), status);
  S.busy = true;
  $("#promptGo").disabled = true;
  try {
    const before = snapshot();
    const body = { text, chart: S.chart, difficulty: S.diff, selection: selBounds(), cursor: Math.max(0, Math.round(S.tm.secToTick(S.time))) };
    if (B.sample) {
      // the desktop app: Claude reads the request on the person's own Claude account, then CHarter applies it
      const { prompt } = await api(`/api/song/${S.song.id}/prompt_context`, { method: "POST", body });
      body.claude = await askClaude(prompt);
      status.textContent = working;
    }
    const res = await api(`/api/song/${S.song.id}/prompt`, { method: "POST", body });
    pending.classList.remove("pending");
    pending.innerHTML = "";
    const after = JSON.stringify(res.chart);
    const changed = after !== before;
    if (changed) {
      S.chart = res.chart;
      S.sel = new Set();
      S.range = null;
      pushUndo(before);
      rebuild();
    }
    pending.append(el("div", "", res.message || (changed ? "Done." : "Nothing changed.")));
    if (res.details && res.details.length > 1) {
      const ul = el("ul", "details");
      for (const d of res.details) ul.append(el("li", "", d));
      pending.append(ul);
    }
    const foot = el("div", "msg-foot");
    foot.append(el("span", "reader " + (res.reader === "claude" ? "claude" : ""), res.reader === "claude" ? "Claude" : "Built-in"));
    if (changed) {
      const u = el("button", "link", "Undo this");
      u.onclick = () => { revertTo(before); u.disabled = true; u.textContent = "Undone"; };
      foot.append(u);
    }
    pending.append(foot);
  } catch (e) {
    pending.classList.remove("pending");
    pending.classList.add("error");
    pending.innerHTML = "";
    pending.append(el("div", "", "That didn't work: " + e.message));
  } finally {
    S.busy = false;
    $("#promptGo").disabled = false;
    $("#chat").scrollTop = $("#chat").scrollHeight;
  }
}

// ---------------------------------------------------------------------------------------------- re-chart / remap

const RC_MODES = {
  remap: { go: "Remap", text: "Keeps every note exactly where it is and picks its frets and held notes again from the audio, with the newest fret model. Use it when the timing is right but the frets feel off." },
  rechart: { go: "Re-chart", text: "Listens to the song again and writes new notes from scratch, so hand edits in that part are replaced. Use it when notes are missing, extra or following the wrong instrument." },
  band: { go: "Add parts", text: "Charts drums, bass and keys with STRUM (the open-source charter inside OCTAVE) on this chart's own beat, and adds them as new instruments. Only parts this chart doesn't have yet are added; the guitar chart isn't touched.", note: "Runs in the background (a few minutes per song; the first time STRUM gets set up) and saves the chart when it's done, keeping a backup of the old one. Clone Hero shows lyrics only when OCTAVE's lyrics tool is installed." },
  groove: { go: "Fill", text: "Finds the parts where the song loops and the chart is just one note per beat (or a few scattered notes), and adds 8th notes in between on a moving fret pattern, or a steady held half-note pulse. Every repeat plays the same, and no existing note changes.", note: "Adds to Expert only; Hard, Medium and Easy stay as they are. Undo takes the fills back out." },
};
const RC_NOTE = "Every difficulty is redone. The first time in a song, CHarter listens to it (about a minute). Undo brings the old chart back.";

function setRcMode(mode) {
  S.rcMode = mode;
  for (const b of $("#rcMode").children) b.classList.toggle("on", b.dataset.mode === mode);
  $("#rcModeText").textContent = RC_MODES[mode].text;
  $("#rcGo").textContent = RC_MODES[mode].go;
  $("#rcFollowL").hidden = mode === "groove" || mode === "band";
  $("#rcScope").parentElement.hidden = mode === "band";
  $("#rcNote").textContent = RC_MODES[mode].note || RC_NOTE;
}

function openRechart() {
  if (!S.chart || !S.song) return;
  closeMenus();
  const hasSel = !!selBounds();
  const scope = $("#rcScope");
  scope.options[1].disabled = !hasSel;
  scope.options[1].textContent = hasSel ? "Only the selected notes" : "Only the selected notes (select some first)";
  scope.value = hasSel ? "sel" : "song";
  $("#rcFollow").value = S.follow || "auto";
  const bb = $("#rcBandBtn"), bi = bandInfo();
  const missing = INSTRUMENTS.filter(([suf]) => suf !== "Single" && !chartInstruments().some(([s]) => s === suf));
  bb.disabled = !bi.ok || !missing.length;
  bb.title = !bi.ok ? (bi.why || "STRUM isn't set up") : !missing.length ? "This chart already has drums, bass and keys"
    : "Adds " + missing.map(([, n]) => n.toLowerCase()).join(", ");
  if (bb.disabled && S.rcMode === "band") S.rcMode = "remap";
  setRcMode(S.rcMode || (instrument() !== "Single" && !bb.disabled ? "band" : "remap"));
  const st = $("#rcStatus");
  st.hidden = true;
  st.className = "pub-result";
  $("#rcGo").disabled = $("#rcCancel").disabled = false;
  $("#rechartModal").hidden = false;
}

async function runBand() {
  const st = $("#rcStatus");
  st.hidden = false;
  st.className = "pub-result busy";
  st.textContent = "Starting...";
  $("#rcGo").disabled = $("#rcCancel").disabled = true;
  try {
    if (S.dirty) await save();          // the job saves the chart, so it starts from what's on screen
    const { job } = await api(`/api/song/${S.song.id}/band`, { method: "POST", body: {} });
    $("#rechartModal").hidden = true;
    S.bandJobs = (S.bandJobs || new Set()).add(job);
    schedulePoll(300);
    watchJob(job);
  } catch (e) {
    st.className = "pub-result err";
    st.textContent = "That didn't work: " + e.message;
  } finally {
    $("#rcGo").disabled = $("#rcCancel").disabled = false;
  }
}

// a band job finished: bring its new instruments into the chart that's open, keeping any edits made meanwhile
async function mergeBand(j) {
  if (!S.song || S.song.id !== j.song) return false;
  const d = await api(`/api/song/${j.song}/chart`);
  let n = 0;
  for (const [name, t] of Object.entries(d.chart.tracks || {})) {
    if (!/(DoubleBass|Keyboard|Drums)$/.test(name) || (S.chart.tracks?.[name]?.notes || []).length) continue;
    S.chart.tracks[name] = t;
    n++;
  }
  if (!S.chart.events?.some((e) => /lyric /.test(e[1])) && d.chart.events?.some((e) => /lyric /.test(e[1]))) S.chart.events = d.chart.events;
  if (n) rebuild();
  return n > 0;
}

async function runRechart() {
  if (!S.chart || !S.song || S.busy) return;
  if (S.rcMode === "band") { runBand(); return; }
  const mode = S.rcMode || "remap", useSel = $("#rcScope").value === "sel" && !!selBounds();
  const follow = $("#rcFollow").value;
  const st = $("#rcStatus");
  st.hidden = false;
  st.className = "pub-result busy";
  st.textContent = ({ remap: "Choosing frets", groove: "Looking for the parts that loop" }[mode] || "Charting") + "... the first time in a song this takes about a minute.";
  S.busy = true;
  $("#rcGo").disabled = $("#rcCancel").disabled = true;
  const t0 = performance.now();
  try {
    const before = snapshot();
    const op = { action: mode, sections: [], start_seconds: null, end_seconds: null, use_selection: useSel, difficulty: mode === "groove" ? "Expert" : "all", follow };
    const body = { ops: [op], chart: S.chart, difficulty: S.diff, selection: selBounds(), cursor: Math.max(0, Math.round(S.tm.secToTick(S.time))) };
    const res = await api(`/api/song/${S.song.id}/ops`, { method: "POST", body });
    const changed = JSON.stringify(res.chart) !== before;
    if (changed) {
      setInstrument("Single");                 // these modes change the guitar part
      S.chart = res.chart;
      S.sel = new Set();
      S.range = null;
      pushUndo(before);
      rebuild();
    }
    $("#rechartModal").hidden = true;
    const secs = Math.round((performance.now() - t0) / 1000);
    const msg = (res.message || (changed ? "Done." : "Nothing changed.")) + (secs > 3 ? ` (${secs} s)` : "");
    toast(msg, changed ? { label: "Undo", fn: () => revertTo(before) } : null);
    hint(msg);
  } catch (e) {
    st.className = "pub-result err";
    st.textContent = "That didn't work: " + e.message;
  } finally {
    S.busy = false;
    $("#rcGo").disabled = $("#rcCancel").disabled = false;
  }
}

// ---------------------------------------------------------------------------------------------- saving & settings

async function save() {
  if (!S.chart || !S.song) return;
  const btn = $("#saveBtn");
  btn.textContent = "Saving...";
  try {
    const body = { chart: S.chart };
    if (S.iniDirty) body.ini = S.ini;
    await api(`/api/song/${S.song.id}/save`, { method: "POST", body });
    S.iniDirty = false;
    markDirty(false);
    toast("Saved. A backup of the old chart is in the song's .qc_backups folder.");
    loadSongs();
  } catch (e) {
    btn.textContent = "Save";
    toast("Couldn't save: " + e.message);
  }
}

async function loadSettings() {
  if (LOCAL || B.bridge) try { S.ai = await api("/api/settings"); } catch { /* server not ready */ }
  const badge = $("#aiBadge");
  if (!LOCAL) {
    badge.textContent = B.sample ? "Claude" : "Built-in";
    badge.className = "ai-badge" + (B.sample ? " on" : "");
    badge.title = B.sample ? "Prompts are read by Claude on your Claude account" : "Claude isn't available here, so the built-in reader handles prompts";
    return;
  }
  badge.textContent = S.ai.ai_enabled ? "Claude" : "Built-in";
  badge.className = "ai-badge" + (S.ai.ai_enabled ? " on" : "");
  badge.title = S.ai.ai_enabled ? `Prompts are read by Claude (${S.ai.ai_model})` : "Add an Anthropic API key in Settings to let Claude read any wording";
}

function fmtSize(b) { return b >= 1e9 ? (b / 1e9).toFixed(1) + " GB" : Math.round(b / 1e6) + " MB"; }
function showOptions() {
  const o = S.ai.options;
  $("#optFields").hidden = !o;                       // an older helper doesn't have them
  if (!o) return;
  $("#optDensity").value = o.density; $("#optDevice").value = o.device; $("#optCache").value = o.cache_gb;
  $("#optVideos").checked = o.make_videos; $("#optHighways").checked = o.make_highways; $("#optOnline").checked = o.online_lookup;
  $("#cacheSize").textContent = `Split songs use ${fmtSize(S.ai.cache_bytes || 0)}.`;
}
async function saveOptions() {
  const options = { density: $("#optDensity").value, device: $("#optDevice").value, cache_gb: Number($("#optCache").value),
    make_videos: $("#optVideos").checked, make_highways: $("#optHighways").checked, online_lookup: $("#optOnline").checked };
  try { await api("/api/settings", { method: "POST", body: { options } }); S.ai.options = options; } catch (e) { toast("Couldn't save that setting: " + e.message); }
}

function openSettings() {
  const m = $("#settingsModal");
  showOptions();
  loadSettings().then(showOptions);
  const info = B.info || S.info;
  if (info && info.auto_dir) $("#autoDirPath").textContent = info.auto_dir;
  else api("/api/info").then((i) => { S.info = i; $("#autoDirPath").textContent = i.auto_dir; }).catch(() => {});
  if (!LOCAL) {
    $("#keyState").textContent = B.sample ? "Using your Claude account." : "Claude isn't available right now.";
    $("#planNote").hidden = false;
    $("#keyFields").hidden = true;
    $("#removeKey").hidden = $("#saveSettings").hidden = true;
    $("#closeSettings").textContent = "Close";
    m.hidden = false;
    return;
  }
  $("#keyState").textContent = S.ai.ai_enabled ? "A key is saved on this PC." : "No key saved.";
  $("#apiKey").value = "";
  $("#aiModel").value = S.ai.ai_model || "";
  $("#removeKey").hidden = !S.ai.ai_enabled;
  m.hidden = false;
}

async function saveSettings(remove) {
  const body = { ai_model: $("#aiModel").value.trim() };
  const key = $("#apiKey").value.trim();
  if (remove) body.anthropic_api_key = "";
  else if (key) body.anthropic_api_key = key;
  await api("/api/settings", { method: "POST", body });
  $("#apiKey").value = "";
  await loadSettings();
  $("#settingsModal").hidden = true;
  toast(remove ? "Key removed. The built-in reader handles prompts." : (S.ai.ai_enabled ? "Saved. Claude will read your prompts." : "Saved."));
}

// ---------------------------------------------------------------------------------------------- keyboard

function onKey(e) {
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  if (!$("#settingsModal").hidden) { if (e.key === "Escape") $("#settingsModal").hidden = true; return; }
  for (const id of ["#aboutModal", "#versionsModal"]) if (!$(id).hidden) { if (e.key === "Escape") $(id).hidden = true; return; }
  if (!$("#publishModal").hidden) { if (e.key === "Escape") $("#publishModal").hidden = true; return; }
  if (!$("#liveModal").hidden) { if (e.key === "Escape") hideLive(); return; }
  if (!$("#rechartModal").hidden) { if (e.key === "Escape" && !S.busy) $("#rechartModal").hidden = true; return; }
  if (e.shiftKey && !(e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "r" && S.chart) { e.preventDefault(); openRechart(); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "n") { e.preventDefault(); newChart(); return; }
  if (e.key === "Escape") closeMenus();
  if (!S.chart) return;
  const ctrl = e.ctrlKey || e.metaKey;
  const k = e.key.toLowerCase();
  const step = app.snapStep() || (S.chart.resolution || 192) / 4;
  const at = () => (hw.hover ? hw.hover.tick : app.snapTick(S.tm.secToTick(S.time)));
  let used = true;
  if (k === "escape" && S.full) toggleFull();
  else if (k === " ") togglePlay();
  else if (k === "v" && !ctrl) toggle3d();
  else if (k === "f" && !ctrl && S.view3d) toggleFull();
  else if (ctrl && k === "z" && !e.shiftKey) undo();
  else if (ctrl && (k === "y" || (k === "z" && e.shiftKey))) redo();
  else if (ctrl && k === "s") save();
  else if (ctrl && k === "a") tools.selectAll();
  else if (ctrl && k === "c") tools.copy(false);
  else if (ctrl && k === "x") tools.copy(true);
  else if (ctrl && k === "v") tools.paste();
  else if (!ctrl && ["1", "2", "3", "4", "5"].includes(k)) toggleNote(at(), Number(k) - 1);
  else if (!ctrl && (k === "6" || k === "o")) toggleNote(at(), OPEN_LANE);
  else if (k === "delete" || k === "backspace") deleteNotes([...S.sel]);
  else if (k === "escape") { S.sel = new Set(); S.range = null; selectionChanged(); }
  else if (k === "arrowup") { if (S.sel.size) tools.move(step, 0); else seek(S.tm.tickToSec(S.tm.secToTick(S.time) + step)); }
  else if (k === "arrowdown") { if (S.sel.size) tools.move(-step, 0); else seek(S.tm.tickToSec(Math.max(0, S.tm.secToTick(S.time) - step))); }
  else if (k === "arrowleft") { if (S.sel.size) tools.move(0, -1); }
  else if (k === "arrowright") { if (S.sel.size) tools.move(0, 1); }
  else if (k === "pageup") jumpMeasure(1);
  else if (k === "pagedown") jumpMeasure(-1);
  else if (k === "home") seek(0);
  else if (k === "end") seek(duration());
  else if (k === "[") tools.sustain(-1);
  else if (k === "]") tools.sustain(1);
  else if (k === "m" && S.sel.size) tools.mirror();
  else if (k === "t" && S.sel.size) tools.tap();
  else if (k === "p" && S.sel.size) tools.starPower();
  else if (k === "c" && !ctrl) { S.clap = !S.clap; syncToggles(); }
  else if (!ctrl && k === "b") setTool("draw");
  else if (!ctrl && k === "e") setTool("select");
  else if (!ctrl && k === "d") setTool("erase");
  else if (!ctrl && k === "r") setView(S.roll && !S.view3d ? "highway" : "roll");
  else if (!ctrl && k === "q" && S.sel.size) tools.quantize();
  else if (!ctrl && k === "h" && S.sel.size) tools.hopo();
  else if (k === "?") $("#help").classList.toggle("show");
  else if (k === "=" || k === "+") app.setZoom(S.pps * 1.2);
  else if (k === "-") app.setZoom(S.pps / 1.2);
  else used = false;
  if (used) { e.preventDefault(); app.redraw(); }
}

function jumpMeasure(dir) {
  const tick = S.tm.secToTick(S.time);
  const i = lowerBound(app.measures, tick + (dir > 0 ? 1 : 0));
  const m = app.measures[Math.max(0, Math.min(app.measures.length - 1, dir > 0 ? i : i - 1))];
  if (m) seek(S.tm.tickToSec(m.tick));
}

function syncToggles() {
  $("#clapBtn").classList.toggle("on", S.clap);
  $("#metroBtn").classList.toggle("on", S.metro);
}

// ---------------------------------------------------------------------------------------------- 3D view and covers

function toggle3d() {
  if (!S.chart && !S.view3d) return;
  S.view3d = !S.view3d;
  if (!S.view3d && S.full) toggleFull();
  $("#highway").hidden = S.view3d;
  $("#preview3d").hidden = !S.view3d;
  $("#pvBar").hidden = !S.view3d;
  $("#view3dBtn").classList.toggle("on", S.view3d);
  $("#zoomLabel").textContent = S.view3d ? "Note speed" : "Zoom";
  $("#help").classList.remove("show");
  syncView();
  app.redraw();
}

function toggleFull() {
  S.full = !S.full;
  $("#hwWrap").classList.toggle("full", S.full);
  $("#pvFullText").textContent = S.full ? "Exit full screen" : "Full screen";
  try {
    if (S.full && !document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
    else if (!S.full && document.fullscreenElement) document.exitFullscreen().catch(() => {});
  } catch { /* the window stays as it is; the view still fills it */ }
  app.redraw();
}

function loadCover() {
  const s = S.song;
  if (!pv) return;
  if (!s || !s.art) { pv.setCover(null); return; }
  const url = `/api/song/${s.id}/art/${encodeURIComponent(s.art)}`;
  imageURL(url, s.art_path).then((src) => { if (S.song === s) pv.setCover(src); }).catch(() => pv.setCover(null));
}

async function findCover() {
  const s = S.song;
  if (!s || s.art) return;
  toast("Looking for the album cover...");
  try {
    const r = await api(`/api/song/${s.id}/cover`, { method: "POST", body: {} });
    if (!r.art) { toast("No cover found for this song. Put an album.jpg in its folder to add one."); return; }
    s.art = r.art; s.art_path = r.art_path;
    renderHeader();
    loadCover();
    loadSongs();
    toast(r.status === "online" ? "Found the album cover online." : "Took the album cover from the song file.");
  } catch (e) {
    toast("Couldn't look for a cover: " + e.message);
  }
}

async function findAllCovers() {
  const b = $("#coversBtn");
  b.disabled = true;
  toast("Finding album covers for your Auto Charts...");
  try {
    const r = await api("/api/covers", { method: "POST", body: {} });
    const got = r.tags + r.online;
    let text = got ? `Added ${got} album cover${got > 1 ? "s" : ""}.` : "Every Auto Chart already has a cover.";
    if (r.missing.length) text += ` None found for: ${r.missing.slice(0, 3).join(", ")}${r.missing.length > 3 ? "..." : ""}`;
    toast(text);
    loadSongs();
  } catch (e) {
    toast("Couldn't look for covers: " + e.message);
  } finally {
    b.disabled = false;
  }
}

// ---------------------------------------------------------------------------------------------- workspace
// The top bar (menus, transport LCDs, hint bar), the view and tool switches, and the inspector's panes:
// note tools, song info and timing, sections, chart checks, and publishing to Bridge (Chorus Encore).

const LANE_LABELS = ["G", "R", "Y", "B", "O"];
const TOOL_HINTS = {
  draw: "Draw: click to add a note, drag a note to move it, right-click to delete. Piano roll: drag a block's end to set its sustain.",
  select: "Select: drag a box around notes. Shift adds to the selection.",
  erase: "Erase: click or sweep over notes to delete them.",
};

function hint(text) { const h = $("#hintText"); if (h && text) h.textContent = text; }

let menusOpen = null;
function closeMenus() { for (const m of document.querySelectorAll(".menu")) m.classList.remove("open"); menusOpen = null; }

function needSel(fn) { return () => { if (!S.sel.size) { toast("Select some notes first."); return; } fn(); }; }
// ------------------------------------------------------------------ upkeep: versions, deleting, song details, restart
function bringBack(chart, when) {
  const now = snapshot();
  restore(JSON.stringify(chart));
  pushUndo(now);
  toast(`This is the version from ${when}. Save to keep it, or press Ctrl+Z to go back.`);
}

async function trashSong() {
  const s = S.song;
  if (!s) return;
  const name = s.ini.name || s.folder.split(/[\\/]/).pop();
  if (!(await askConfirm(`Move "${name}" to the Recycle Bin?`,
    "The whole song folder goes: chart, audio, cover, video and older versions. You can restore it from the Windows Recycle Bin.", "Move to Recycle Bin"))) return;
  player.pause(); S.playing = false; updatePlayButton();
  try {
    await api(`/api/song/${s.id}/trash`, { method: "POST", body: {} });
  } catch (e) { toast("Couldn't delete it: " + e.message); return; }
  if (S.view3d) toggle3d();
  S.song = null; S.dirty = false;
  $("#empty").hidden = false;
  $("#editor").hidden = true;
  document.body.classList.add("nosong");
  loadSongs();
  toast(`Moved "${name}" to the Recycle Bin. Scan your songs in Clone Hero to update its list.`);
}

async function findDetails() {
  const s = S.song, b = $("#iniFind");
  if (!s) return;
  b.disabled = true;
  try {
    const r = await api(`/api/song/${s.id}/details`, { method: "POST", body: { ini: { name: S.ini.name || "", artist: S.ini.artist || "" } } });
    if (S.song !== s) return;
    const got = [];
    if (r.swapped) { setIni("name", r.name); setIni("artist", r.artist); got.push("title and artist (they were swapped)"); }
    for (const k of ["album", "year", "genre"]) if (r.found && r.found[k] && !S.ini[k]) { setIni(k, r.found[k]); got.push(k); }
    renderSongPane(); renderHeader(); scheduleChecks();
    toast(got.length ? `Filled in ${got.join(", ")}. Save to keep it.` : r.found ? "Nothing to add: the details are already filled in." : "This song wasn't found online.");
  } catch (e) { toast("Couldn't look the song up: " + e.message); } finally { b.disabled = false; }
}

function swapNames() {
  if (!S.song) return;
  const t = S.ini.name || "";
  setIni("name", S.ini.artist || ""); setIni("artist", t);
  renderSongPane(); renderHeader();
}

async function restartApp() {
  if (S.dirty) { toast("Save your chart first, then restart."); return; }
  if (!LOCAL) {                                       // the desktop app: start its helper again
    if ((S.jobs || []).some((j) => j.status === "working" || j.status === "waiting")) { toast("Wait until the songs being charted are done."); return; }
    const old = B.bridge;
    if (old) { old.onExit = null; old.stop(); }
    B.bridge = null;
    launch();
    return;
  }
  try { await api("/api/restart", { method: "POST", body: {} }); } catch (e) { toast("Couldn't restart: " + e.message); return; }
  toast("Restarting CHarter…");
  const before = Date.now() / 1000;
  for (let i = 0; i < 60; i++) {
    await sleep(500);
    try { const v = await api("/api/version"); if (v.started > before - 1) { location.reload(); return; } } catch { /* not up yet */ }
  }
  toast("CHarter didn't come back. Close this window and open it again.");
}

const ACTIONS = {
  versions: () => S.song && openVersions(S.song, bringBack), trash: () => trashSong(), about: () => openAbout(),
  newChart: () => newChart(), save: () => save(), settings: () => openSettings(), covers: () => findAllCovers(),
  reveal: () => S.song && api(`/api/song/${S.song.id}/reveal`, { method: "POST", body: {} }),
  publish: () => openPublish(),
  undo: () => undo(), redo: () => redo(),
  cut: needSel(() => tools.copy(true)), copy: needSel(() => tools.copy(false)), paste: () => tools.paste(),
  selectAll: () => tools.selectAll(), delete: needSel(() => deleteNotes([...S.sel])),
  quantize: needSel(() => tools.quantize()), mirror: needSel(() => tools.mirror()), single: needSel(() => tools.single()),
  chord: needSel(() => tools.chord()), hopo: needSel(() => tools.hopo()), tap: needSel(() => tools.tap()),
  starPower: needSel(() => tools.starPower()),
  viewHighway: () => setView("highway"), viewRoll: () => setView("roll"), view3d: () => setView("3d"),
  zoomIn: () => app.setZoom(S.pps * 1.25), zoomOut: () => app.setZoom(S.pps / 1.25),
  help: () => $("#help").classList.toggle("show"),
  updateCharts: () => openUpdate({ toast, onQueued: () => schedulePoll(300) }),
  customColors: () => openCustomize({ toast, tab: "colors" }),
  customHighway: () => openCustomize({ toast, tab: "highway" }),
  customSongHighways: () => openCustomize({ toast, tab: "song" }),
  customIcon: () => openCustomize({ toast, tab: "icon" }),
  customBackground: () => openCustomize({ toast, tab: "bg" }),
  paneEdit: () => setPane("edit"), paneSong: () => setPane("song"), paneSections: () => setPane("sections"),
  paneCheck: () => setPane("check"),
  addSection: () => addSectionAt(S.tm.secToTick(Math.max(0, S.time))),
  prompt: () => $("#promptText").focus(),
  rechart: () => openRechart(),
};

function setTool(t) {
  S.tool = t;
  for (const b of document.querySelectorAll("#toolSeg button")) b.classList.toggle("on", b.dataset.tool === t);
  $("#highway").dataset.hint = TOOL_HINTS[t];
  hint(TOOL_HINTS[t]);
  app.redraw();
}

function setView(v) {
  if (v === "3d") { if (!S.view3d) toggle3d(); return; }
  if (S.view3d) toggle3d();
  S.roll = v === "roll";
  if (hw) hw.hover = null;
  syncView();
  app.redraw();
}

function syncView() {
  const v = S.view3d ? "3d" : S.roll ? "roll" : "highway";
  for (const b of document.querySelectorAll("#viewSeg button")) b.classList.toggle("on", b.dataset.view === v);
}

function setPane(name) {
  S.pane = name;
  for (const b of document.querySelectorAll("#sideTabs button")) b.classList.toggle("on", b.dataset.pane === name);
  for (const p of document.querySelectorAll(".pane")) p.hidden = p.dataset.pane !== name;
  if (name === "check") renderChecks();
  if (name === "song") renderSongPane();
}

// ------------------------------------------------------------------ transport read-outs
let lcdLast = "";
function measureAt(tick) {
  const ms = app.measures;
  const i = Math.max(0, lowerBound(ms, tick + 1) - 1);
  return [i, ms[i]];
}
function updateLCD() {
  if (!S.chart || !app.measures.length) return;
  const tick = S.tm.secToTick(Math.max(0, S.time));
  const [i, m] = measureAt(tick);
  if (!m) return;
  const beatLen = m.len / m.num;
  const pos = `${i + 1}:${Math.min(m.num, Math.floor((tick - m.tick) / beatLen) + 1)}`;
  const bpm = S.tm.bpmAt(tick).toFixed(1), sig = `${m.num}/${m.den}`;
  const key = pos + bpm + sig + S.version;
  if (key === lcdLast) return;
  lcdLast = key;
  $("#lcdPos").textContent = pos;
  $("#lcdBpm").textContent = bpm;
  $("#lcdSig").textContent = sig;
  if (document.activeElement !== $("#bpmIn")) $("#bpmIn").value = +(+bpm).toFixed(3);
  if (document.activeElement !== $("#tsNum")) { $("#tsNum").value = m.num; $("#tsDen").value = String(m.den); }
  const secs = app.sections;
  let here = -1;
  for (let k = 0; k < secs.length; k++) if (secs[k].tick <= tick && tick < secs[k].end) here = k;
  document.querySelectorAll("#secList .sec").forEach((n, k) => n.classList.toggle("here", k === here));
}

// ------------------------------------------------------------------ note tools pane
function laneButtons(box, fn) {
  box.innerHTML = "";
  LANE_LABELS.forEach((lab, l) => {
    const b = el("button", "", lab);
    b.style.setProperty("--c", LANE_COLORS[l]);
    b.title = ["Green", "Red", "Yellow", "Blue", "Orange"][l];
    b.dataset.lane = l;
    b.onclick = () => fn(l);
    box.append(b);
  });
  const o = el("button", "", "▬");
  o.style.setProperty("--c", "#b06bff");
  o.title = "Open note";
  o.dataset.lane = OPEN_LANE;
  o.onclick = () => fn(OPEN_LANE);
  box.append(o);
}

function updateProps() {
  const g = $("#propGroup");
  if (!g || !S.chart) return;
  const n = S.sel.size;
  g.classList.toggle("off", !n);
  const lanes = new Set([...S.sel].map((x) => x.lane));   // light up the lanes the selection is on
  for (const btn of $("#laneMove").children) btn.classList.toggle("on", lanes.has(+btn.dataset.lane));
  if (!n) { $("#propPos").textContent = "–"; $("#propSus").value = ""; $("#propSus").placeholder = ""; return; }
  const b = selBounds();
  const pos = (tick) => {
    const [i, m] = measureAt(tick);
    const beat = (tick - m.tick) / (m.len / m.num) + 1;
    return `${i + 1}:${+beat.toFixed(2)}`;
  };
  $("#propPos").textContent = b[0] === b[1] ? `bar ${pos(b[0])} · ${fmtTime(S.tm.tickToSec(b[0]))}` : `bar ${pos(b[0])} → ${pos(b[1])}`;
  const res = S.chart.resolution || 192;
  const lens = [...S.sel].map((x) => (x.len || 0) / res);
  const same = lens.every((v) => Math.abs(v - lens[0]) < 1e-6);
  if (document.activeElement !== $("#propSus")) $("#propSus").value = same ? +lens[0].toFixed(3) : "";
  $("#propSus").placeholder = same ? "" : "mixed";
}

function selectWhere(test, label) {
  const t = cur();
  const base = S.sel.size ? [...S.sel] : (S.range ? t.notes.filter((n) => n.tick >= S.range[0] && n.tick <= S.range[1]) : t.notes);
  const per = new Map();
  for (const n of t.notes) per.set(n.tick, (per.get(n.tick) || 0) + 1);
  const keep = base.filter((n) => test(n, per.get(n.tick)));
  S.sel = new Set(keep);
  selectionChanged();
  app.redraw();
  toast(`${keep.length} ${label} selected`);
}

function renderCopyDiff() {
  const sel = $("#copyDiffTo");
  if (!sel) return;
  sel.innerHTML = "";
  for (const d of DIFFS) if (d !== S.diff) { const o = el("option", "", `${S.diff} → ${d}`); o.value = d; sel.append(o); }
}

async function copyDiff() {
  const to = $("#copyDiffTo").value;
  const src = cur(), dst = track(S.chart, to);
  if (!src.notes.length) { toast(`${S.diff} has no notes to copy.`); return; }
  if (dst.notes.length && !(await askConfirm(`Replace ${to}?`, `${to} has ${noteCount(dst)} notes. Replace them with a copy of ${S.diff}?`, "Replace"))) return;
  edit(() => {
    dst.notes = src.notes.map((n) => ({ ...n }));
    dst.flags = src.flags.map((f) => ({ ...f }));
    dst.sp = src.sp.map((x) => ({ ...x }));
  });
  toast(`Copied ${S.diff} to ${to}. Undo with Ctrl+Z.`);
}

async function clearDiff() {
  if (!cur().notes.length) return;
  if (!(await askConfirm(`Clear ${S.diff}?`, `Delete all ${noteCount(cur())} notes of ${S.diff}? You can undo this.`, "Clear"))) return;
  edit(() => { const t = cur(); t.notes = []; t.flags = []; t.sp = []; S.sel = new Set(); });
}

// ------------------------------------------------------------------ song pane (song.ini, timing)
const INI_FORM = [["name", "Title"], ["artist", "Artist"], ["album", "Album"], ["genre", "Genre"], ["year", "Year"],
  ["charter", "Charter"], ["loading_phrase", "Loading text"]];
function setIni(k, v) {
  S.ini[k] = v;
  S.iniDirty = true;
  markDirty(true);
}
function renderSongPane() {
  if (!S.song) return;
  const f = $("#iniForm");
  f.innerHTML = "";
  for (const [k, label] of INI_FORM) {
    const lab = el("label", "", label);
    const inp = el("input");
    inp.type = "text";
    inp.spellcheck = false;
    inp.value = S.ini[k] || "";
    if (["name", "artist", "album", "genre", "year", "charter"].includes(k) && !inp.value) lab.classList.add("warn-dot");
    inp.oninput = () => {
      setIni(k, inp.value);
      lab.classList.toggle("warn-dot", !inp.value && k !== "loading_phrase");
      if (k === "name" || k === "artist" || k === "charter") renderHeader();
    };
    f.append(lab, inp);
  }
  $("#iniDelay").value = parseFloat(S.ini.delay || "0") || 0;
  const p = parseFloat(S.ini.preview_start_time || "");
  $("#previewAt").textContent = isFinite(p) && p > 0 ? fmtTime(p / 1000) : "not set";
}
function setDelay(ms) {
  ms = Math.round(ms);
  $("#iniDelay").value = ms;
  setIni("delay", String(ms));
  S.offset = DELAY_SIGN * ms / 1000;
  app.redraw();
}
function setTempoHere() {
  const bpm = Number($("#bpmIn").value);
  if (!(bpm >= 20 && bpm <= 400)) { toast("Tempo must be between 20 and 400 BPM."); return; }
  const [, m] = measureAt(S.tm.secToTick(Math.max(0, S.time)));
  edit(() => {
    S.chart.tempos = (S.chart.tempos || []).filter((t) => t.tick !== m.tick);
    S.chart.tempos.push({ tick: m.tick, bpm: Math.round(bpm * 1000) / 1000 });
    S.chart.tempos.sort((a, b) => a.tick - b.tick);
  });
  toast(`Tempo ${bpm} BPM from this measure on. Notes keep their beats, so they move in time.`);
}
function setSigHere() {
  const num = Math.round(Number($("#tsNum").value)), den = Number($("#tsDen").value);
  if (!(num >= 1 && num <= 16)) { toast("The top number must be 1 to 16."); return; }
  const [, m] = measureAt(S.tm.secToTick(Math.max(0, S.time)));
  edit(() => {
    S.chart.timesigs = (S.chart.timesigs || []).filter((t) => t.tick !== m.tick);
    S.chart.timesigs.push({ tick: m.tick, num, den });
    S.chart.timesigs.sort((a, b) => a.tick - b.tick);
  });
}

// ------------------------------------------------------------------ sections pane
function renderSections() {
  const box = $("#secList");
  if (!box || !S.chart) return;
  box.innerHTML = "";
  const notes = cur().notes;
  $("#secCount").textContent = `${app.sections.length} section${app.sections.length === 1 ? "" : "s"}`;
  if (!app.sections.length) { box.append(el("div", "list-empty", "No sections yet. Add one at the playhead, or double-click the strip beside the notes.")); return; }
  for (const span of app.sections) {
    const row = el("div", "sec");
    const cnt = lowerBound(notes, span.end) - lowerBound(notes, span.tick);
    const x = el("button", "x", "×");
    x.title = "Remove this section marker";
    x.onclick = (e) => { e.stopPropagation(); edit(() => { S.chart.sections = S.chart.sections.filter((q) => q !== span.raw); }); };
    row.append(el("span", "st", fmtTime(S.tm.tickToSec(span.tick), false)), el("span", "nm", span.name), el("span", "ct", `${cnt}`), x);
    row.title = "Click: jump here · Double-click: rename · Shift+click: select its notes";
    row.onclick = (e) => {
      if (e.shiftKey) selectRange(span.tick, span.end - 1);
      else seek(S.tm.tickToSec(span.tick));
    };
    row.ondblclick = () => sectionMenu(span);
    box.append(row);
  }
}

// ------------------------------------------------------------------ checks
let checkTimer = 0;
function scheduleChecks() { clearTimeout(checkTimer); checkTimer = setTimeout(renderChecks, 250); }

function runChecks() {
  const out = [];
  if (!S.chart || !S.song) return out;
  const ini = S.ini || {};
  const need = [["name", "title", 1], ["artist", "artist", 1], ["charter", "charter", 1], ["album", "album", 0], ["genre", "genre", 0], ["year", "year", 0]];
  const missing = need.filter(([k]) => !String(ini[k] || "").trim());
  if (missing.length) out.push({ lv: missing.some((m) => m[2]) ? "bad" : "warn", text: "Song info is missing the " + missing.map((m) => m[1]).join(", "), small: "Fill it in on the Song tab.", pane: "song" });
  else out.push({ lv: "ok", text: "Song info is complete" });
  if (/quick charter|charter \(auto\)|\(auto\)/i.test(ini.charter || "")) out.push({ lv: "warn", text: "Made by the auto-charter", small: "Chorus Encore wants charts made by the person who submits them. Edit it by hand and keep the credit honest." });
  out.push(S.song.art ? { lv: "ok", text: "Has an album cover" } : { lv: "warn", text: "No album cover", small: "Click the cover square in the title bar to find one." });
  const tm = S.tm;
  for (const d of DIFFS) {
    const t = track(S.chart, d);
    if (!t.notes.length) { out.push({ lv: d === "Expert" ? "bad" : "warn", text: `${d} has no notes`, small: d === "Expert" ? "" : "Charts on Chorus Encore usually have every difficulty. Copy notes on the Notes tab is a start." }); continue; }
    let gaps = 0, short = 0, firstGap = null, firstShort = null;
    for (const x of t.notes) {
      if (!x.len) continue;
      const a = tm.tickToSec(x.tick), end = tm.tickToSec(x.tick + x.len);
      if (end - a < 0.2) { short++; if (firstShort === null) firstShort = x.tick; }
      const j = lowerBound(t.notes, x.tick + 1);
      if (j < t.notes.length && tm.tickToSec(t.notes[j].tick) - end < 0.06) { gaps++; if (firstGap === null) firstGap = x.tick; }
    }
    if (gaps) out.push({ lv: "warn", text: `${d}: ${gaps} sustain${gaps > 1 ? "s end" : " ends"} too close to the next note`, small: "Leave at least 60 ms. Fix sustain gaps does it.", tick: firstGap, diff: d });
    if (short) out.push({ lv: "warn", text: `${d}: ${short} sustain${short > 1 ? "s" : ""} shorter than 200 ms`, small: "Tiny sustains read as mistakes. Fix sustain gaps removes them.", tick: firstShort, diff: d });
    if (d === "Expert") {
      out.push(t.sp.length ? { lv: "ok", text: `Expert has ${t.sp.length} star power phrase${t.sp.length > 1 ? "s" : ""}` }
        : { lv: "warn", text: "Expert has no star power", small: "Select a stretch of notes and press P." });
      if (!gaps && !short) out.push({ lv: "ok", text: "Expert sustains are clean" });
    }
  }
  const secs = (S.chart.sections || []).length;
  out.push(secs ? { lv: "ok", text: `${secs} sections` } : { lv: "warn", text: "No sections", small: "Practice mode uses them. Add some on the Sections tab.", pane: "sections" });
  if (player.duration) {
    const end = player.duration - S.offset;
    const late = DIFFS.reduce((k, d) => k + track(S.chart, d).notes.filter((n) => tm.tickToSec(n.tick) > end).length, 0);
    if (late) out.push({ lv: "bad", text: `${late} note${late > 1 ? "s are" : " is"} after the audio ends` });
  }
  const first = cur().notes[0];
  if (first && tm.tickToSec(first.tick) + S.offset < 1.5) out.push({ lv: "warn", text: "The first note comes very early", small: "Players get less than 1.5 s to get ready. A delay in song info or a later first note helps.", tick: first.tick, diff: S.diff });
  return out;
}

function renderChecks() {
  const list = runChecks();
  const box = $("#checkList");
  if (!box) return list;
  box.innerHTML = "";
  const order = { bad: 0, warn: 1, ok: 2 };
  list.sort((a, b) => order[a.lv] - order[b.lv]);
  for (const c of list) {
    const row = el("div", "chk " + c.lv);
    const tx = el("div", "tx", c.text);
    if (c.small) tx.append(el("small", "", c.small));
    row.append(el("span", "ic", { ok: "✓", warn: "!", bad: "✕" }[c.lv]), tx);
    if (c.tick != null || c.pane) {
      const go = el("button", "sbtn go", c.pane ? "Open" : "Go");
      go.onclick = () => {
        if (c.pane) { setPane(c.pane); return; }
        if (c.diff && c.diff !== S.diff) { S.diff = c.diff; S.sel = new Set(); rebuild(); renderCopyDiff(); }
        seek(S.tm.tickToSec(c.tick) - 0.5);
      };
      row.append(go);
    }
    box.append(row);
  }
  const bad = list.filter((c) => c.lv === "bad").length, warn = list.filter((c) => c.lv === "warn").length;
  $("#checkSum").textContent = bad || warn ? `${bad} problem${bad === 1 ? "" : "s"}, ${warn} warning${warn === 1 ? "" : "s"}` : "all good";
  const badge = $("#checkBadge");
  badge.hidden = false;
  badge.className = "tbadge" + (bad ? "" : warn ? " warn" : " ok");
  badge.textContent = bad || warn || "✓";
  return list;
}

function fixGaps() {
  const tm = S.tm;
  let changed = 0;
  edit(() => {
    for (const d of DIFFS) {
      const t = track(S.chart, d);
      for (const x of t.notes) {
        if (!x.len) continue;
        const j = lowerBound(t.notes, x.tick + 1);
        let len = x.len;
        if (j < t.notes.length) {
          const limit = tm.secToTick(tm.tickToSec(t.notes[j].tick) - 0.075) - x.tick;
          len = Math.min(len, Math.floor(limit));
        }
        if (len > 0 && tm.tickToSec(x.tick + len) - tm.tickToSec(x.tick) < 0.2) len = 0;
        len = Math.max(0, len);
        if (len !== x.len) { x.len = len; changed++; }
      }
    }
    if (!changed) return false;
  });
  toast(changed ? `Fixed ${changed} sustain${changed > 1 ? "s" : ""}.` : "No sustains needed fixing.");
}

// ------------------------------------------------------------------ publish to Bridge (Chorus Encore)
let lastPublish = null;
async function openPublish() {
  if (!S.song) return;
  const m = $("#publishModal");
  const list = runChecks();
  const box = $("#pubChecks");
  box.innerHTML = "";
  const order = { bad: 0, warn: 1, ok: 2 };
  for (const c of list.sort((a, b) => order[a.lv] - order[b.lv])) {
    const row = el("div", "chk " + c.lv);
    const tx = el("div", "tx", c.text);
    if (c.small) tx.append(el("small", "", c.small));
    row.append(el("span", "ic", { ok: "✓", warn: "!", bad: "✕" }[c.lv]), tx);
    box.append(row);
  }
  const charter = (S.ini.charter || "").replace(/quick charter/i, "CHarter");   // the app's old name
  $("#pubCharter").value = charter;
  $("#pubAutoNote").hidden = !/quick charter|charter \(auto\)|\(auto\)/i.test(charter);
  $("#pubResult").hidden = true;
  $("#pubReveal").hidden = true;
  $("#pubFiles").textContent = "";
  m.hidden = false;
  try {
    const info = await api(`/api/song/${S.song.id}/publish_info`, { method: "POST", body: {} });
    $("#pubDest").value = info.dest;
    const v = info.files.find((f) => f.name.toLowerCase() === "video.webm");
    $("#pubVideo").disabled = !v;
    $("#pubVideoSize").textContent = v ? `(+${(v.size / 2 ** 20).toFixed(0)} MB)` : "(this song has none)";
    const rest = info.files.filter((f) => f.name.toLowerCase() !== "video.webm");
    $("#pubFiles").textContent = "Packs: " + rest.map((f) => `${f.name} (${(f.size / 2 ** 20).toFixed(1)} MB)`).join(", ") + " · song info as metadata";
    if (info.art && info.art.size) {
      const [w, h] = info.art.size;
      if (w !== h || w < 500) {
        const row = el("div", "chk warn");
        row.append(el("span", "ic", "!"), el("div", "tx", `Album cover is ${w}×${h}`));
        row.lastChild.append(el("small", "", "Chorus Encore prefers a square cover of at least 500×500."));
        box.prepend(row);
      }
    }
  } catch (e) {
    $("#pubFiles").textContent = "Couldn't read the song folder: " + e.message;
  }
}

async function doPublish() {
  const btn = $("#pubGo");
  const res = $("#pubResult");
  const charter = $("#pubCharter").value.trim();
  if (!charter) { toast("Fill in the charter credit."); $("#pubCharter").focus(); return; }
  btn.disabled = true;
  btn.textContent = "Packing...";
  res.hidden = true;
  try {
    if (charter !== (S.ini.charter || "")) { setIni("charter", charter); renderHeader(); }
    const r = await api(`/api/song/${S.song.id}/publish`, { method: "POST", body: {
      dest: $("#pubDest").value.trim(), remember_dest: $("#pubRemember").checked, video: $("#pubVideo").checked,
      ini: { ...S.ini, charter }, chart: S.chart } });
    lastPublish = r;
    res.className = "pub-result";
    res.textContent = `Exported ${r.name} (${(r.size / 2 ** 20).toFixed(1)} MB) to ${r.path}. It read back correctly. Next: upload it and apply, as below.`;
    res.hidden = false;
    $("#pubReveal").hidden = false;
  } catch (e) {
    res.className = "pub-result err";
    res.textContent = "Couldn't export: " + e.message;
    res.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Export .sng";
  }
}

// ------------------------------------------------------------------ wiring
function setupWorkspace() {
  // menus: click to open; while one is open, pointing at another opens it
  for (const m of document.querySelectorAll(".menu")) {
    const b = m.querySelector(".menu-btn");
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      const was = m.classList.contains("open");
      closeMenus();
      if (!was) { m.classList.add("open"); menusOpen = m; }
    });
    b.addEventListener("mouseenter", () => { if (menusOpen && menusOpen !== m) { closeMenus(); m.classList.add("open"); menusOpen = m; } });
  }
  document.addEventListener("click", (e) => { if (menusOpen && !e.target.closest(".menu-pop")) closeMenus(); });
  for (const b of document.querySelectorAll("[data-act]")) {
    b.addEventListener("click", (e) => { e.stopPropagation(); closeMenus(); const f = ACTIONS[b.dataset.act]; if (f) f(); });
  }
  // hint bar: whatever the mouse points at
  document.addEventListener("mouseover", (e) => {
    const t = e.target.closest("[data-hint], [title]");
    if (t) hint(t.dataset.hint || t.getAttribute("title"));
  });
  for (const b of document.querySelectorAll("#viewSeg button")) b.onclick = () => setView(b.dataset.view);
  for (const b of document.querySelectorAll("#toolSeg button")) b.onclick = () => setTool(b.dataset.tool);
  for (const b of document.querySelectorAll("#sideTabs button")) b.onclick = () => setPane(b.dataset.pane);
  $("#stopBtn").onclick = () => { if (S.playing) togglePlay(); seek(S.playStart || 0); };
  setTool("draw");

  // library sorter
  $("#sortSel").onchange = (e) => { S.lib.sort = e.target.value; S.lib.dir = 1; saveLib(); renderSongs(); };
  $("#sortDir").onclick = () => { S.lib.dir = -S.lib.dir; saveLib(); renderSongs(); };
  $("#viewList").onclick = () => { S.lib.view = "list"; saveLib(); renderSongs(); };
  $("#viewGrid").onclick = () => { S.lib.view = "grid"; saveLib(); renderSongs(); };
  for (const b of document.querySelectorAll("#groupChips button")) b.onclick = () => { S.lib.group = b.dataset.group; saveLib(); renderSongs(); };

  // note tools
  $("#tQuant").onclick = needSel(() => tools.quantize());
  $("#tHopo").onclick = needSel(() => tools.hopo());
  $("#tOpen").onclick = needSel(() => tools.open());
  laneButtons($("#laneSelect"), (l) => selectWhere((n) => n.lane === l, l === OPEN_LANE ? "open notes" : ["green", "red", "yellow", "blue", "orange"][l] + " notes"));
  laneButtons($("#laneMove"), (l) => { if (S.sel.size) tools.toLane(l); });
  for (const b of document.querySelectorAll("[data-sel]")) {
    b.onclick = () => {
      const k = b.dataset.sel;
      if (k === "chords") selectWhere((n, c) => c > 1, "chord notes");
      else if (k === "singles") selectWhere((n, c) => c === 1, "single notes");
      else if (k === "sustains") selectWhere((n) => (n.len || 0) > 0, "held notes");
      else if (k === "section") {
        const tick = S.tm.secToTick(Math.max(0, S.time));
        const span = app.sections.find((x) => x.tick <= tick && tick < x.end);
        if (span) { selectRange(span.tick, span.end - 1); toast(`Selected ${span.name}`); } else toast("The playhead isn't in a section.");
      }
    };
  }
  $("#propSus").onchange = () => { const v = Number($("#propSus").value); if (S.sel.size && v >= 0) tools.sustainBeats(v); };
  $("#copyDiffBtn").onclick = copyDiff;
  $("#clearDiffBtn").onclick = clearDiff;
  renderCopyDiff();

  // song pane
  $("#iniDelay").onchange = () => setDelay(Number($("#iniDelay").value) || 0);
  for (const b of document.querySelectorAll("[data-nudge]")) b.onclick = () => setDelay((Number($("#iniDelay").value) || 0) + Number(b.dataset.nudge));
  $("#previewHere").onclick = () => {
    const ms = Math.max(0, Math.round((S.time + S.offset) * 1000));
    setIni("preview_start_time", String(ms));
    $("#previewAt").textContent = fmtTime(ms / 1000);
  };
  $("#bpmSet").onclick = setTempoHere;
  $("#tsSet").onclick = setSigHere;

  // sections and checks
  $("#secAdd").onclick = () => addSectionAt(S.tm.secToTick(Math.max(0, S.time)));
  $("#checkRun").onclick = () => { renderChecks(); toast("Checked."); };
  $("#fixGaps").onclick = fixGaps;
  $("#publishBtn").onclick = openPublish;
  $("#pubGo").onclick = doPublish;
  $("#pubClose").onclick = () => { $("#publishModal").hidden = true; };
  $("#pubReveal").onclick = () => lastPublish && api(`/api/song/${S.song.id}/reveal_publish`, { method: "POST", body: { path: lastPublish.path } });
}

// ---------------------------------------------------------------------------------------------- setup

function setup() {
  hw = new Highway($("#highway"), app);
  new ResizeObserver(() => app.redraw()).observe($("#highway"));
  pv = new Preview3D($("#preview3d"), app, player);
  new ResizeObserver(() => app.redraw()).observe($("#preview3d"));
  $("#view3dBtn").onclick = toggle3d;
  $("#pvEditBtn").onclick = toggle3d;
  $("#pvFullBtn").onclick = toggleFull;
  $("#coversBtn").onclick = findAllCovers;
  document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement && S.full) toggleFull(); });
  setupMinimap();

  $("#newChart").onclick = newChart;
  const fs = $("#followSel");
  for (const [v, label] of FOLLOWS) { const o = el("option", "", label); o.value = v; fs.append(o); }
  fs.onchange = () => { S.follow = fs.value; };
  setupBand();
  for (const b of document.querySelectorAll("#scopeSeg button")) {
    b.onclick = () => {
      S.scope = b.dataset.scope;
      for (const x of document.querySelectorAll("#scopeSeg button")) x.classList.toggle("on", x === b);
      loadSongs();
    };
  }
  $("#search").oninput = (e) => { S.search = e.target.value; renderSongs(); };
  $("#settingsBtn").onclick = openSettings;
  $("#saveSettings").onclick = () => saveSettings(false);
  $("#removeKey").onclick = () => saveSettings(true);
  $("#closeSettings").onclick = () => { $("#settingsModal").hidden = true; };
  const rcf = $("#rcFollow");
  for (const [v, label] of FOLLOWS) { const o = el("option", "", label); o.value = v; rcf.append(o); }
  for (const b of $("#rcMode").children) b.onclick = () => setRcMode(b.dataset.mode);
  $("#rcGo").onclick = runRechart;
  $("#rcCancel").onclick = () => { if (!S.busy) $("#rechartModal").hidden = true; };
  $("#rechartBtn").onclick = openRechart;
  live = new LiveView($("#liveModal"), (url) => api(url));
  live.onUpdate = renderLive;
  let lastSteps = 0;
  live.onFrame = () => { const t = performance.now(); if (t - lastSteps > 200) { lastSteps = t; renderLiveSteps(); } };
  $("#liveHide").onclick = hideLive;
  $("#liveOpen").onclick = () => { const id = live.song; $("#liveModal").hidden = true; live.stop(); if (id) openSong(id); };
  $("#aiBadge").onclick = openSettings;
  $("#iniFind").onclick = findDetails;
  $("#iniSwap").onclick = swapNames;
  for (const id of ["optDensity", "optDevice", "optCache", "optVideos", "optHighways", "optOnline"]) $("#" + id).onchange = saveOptions;
  $("#cacheClear").onclick = async () => {
    try { const r = await api("/api/cache/clear", { method: "POST", body: {} }); toast(`Freed ${fmtSize(r.freed)}.`); await loadSettings(); showOptions(); } catch (e) { toast("Couldn't clear it: " + e.message); }
  };

  $("#saveBtn").onclick = save;
  $("#undoBtn").onclick = undo;
  $("#redoBtn").onclick = redo;
  $("#folderBtn").onclick = () => S.song && api(`/api/song/${S.song.id}/reveal`, { method: "POST", body: {} });

  $("#playBtn").onclick = togglePlay;
  $("#backBtn").onclick = () => seek(0);
  const speed = $("#speed");
  for (const v of [0.25, 0.5, 0.75, 1, 1.25]) { const o = el("option", "", `${Math.round(v * 100)}%`); o.value = v; speed.append(o); }
  speed.value = 1;
  speed.onchange = () => { player.setSpeed(Number(speed.value)); schedTo = player.now(); };
  $("#volume").oninput = (e) => player.setVolume(Number(e.target.value));
  $("#clapBtn").onclick = () => { S.clap = !S.clap; syncToggles(); };
  $("#metroBtn").onclick = () => { S.metro = !S.metro; syncToggles(); };
  const snap = $("#snap");
  for (const [v, label] of SNAPS) { const o = el("option", "", label); o.value = v; snap.append(o); }
  snap.value = S.snap;
  snap.onchange = () => { S.snap = Number(snap.value); app.redraw(); };
  const zoom = $("#zoom");
  zoom.min = Math.log(60); zoom.max = Math.log(1800); zoom.step = 0.01; zoom.value = Math.log(S.pps);
  zoom.oninput = () => app.setZoom(Math.exp(Number(zoom.value)));
  $("#helpBtn").onclick = () => $("#help").classList.toggle("show");

  for (const [id, fn] of Object.entries({
    tMirror: tools.mirror, tSingle: tools.single, tChord: tools.chord, tSusMinus: () => tools.sustain(-1),
    tSusPlus: () => tools.sustain(1), tTap: tools.tap, tSP: tools.starPower, tDelete: () => deleteNotes([...S.sel]),
  })) $("#" + id).onclick = () => { if (S.sel.size) fn(); };

  $("#promptForm").onsubmit = (e) => { e.preventDefault(); sendPrompt(); };
  $("#promptText").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendPrompt(); }
  });

  document.addEventListener("keydown", onKey);
  window.addEventListener("beforeunload", (e) => { if (S.dirty) { e.preventDefault(); e.returnValue = ""; } });

  // drag & drop songs anywhere
  let depth = 0;
  window.addEventListener("dragenter", (e) => { if ([...e.dataTransfer.types].includes("Files")) { depth++; $("#dropOverlay").classList.add("show"); } });
  window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) $("#dropOverlay").classList.remove("show"); });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    depth = 0;
    $("#dropOverlay").classList.remove("show");
    if (e.dataTransfer.files.length) uploadAndChart(e.dataTransfer.files).catch((err) => toast("Upload failed: " + err.message));
  });
  $("#emptyNew").onclick = newChart;

  setupWorkspace();
  syncToggles();
  requestAnimationFrame(frame);
  if (LOCAL) {
    // the local server closes itself a while after its last page is gone
    setInterval(() => fetch("/api/ping").catch(() => {}), 10000);
    fetch("/api/ping").catch(() => {});
    start();
  } else {
    boot();
  }
}

let versionTimer = 0;
function start() {
  loadSettings();
  checkVersion({ toast, onRestart: restartApp });
  clearInterval(versionTimer);
  versionTimer = setInterval(() => checkVersion(), 60000);
  pollJobs();
  loadSongs().then(openFromLink, () => {});
}

// Links into the Studio: #song=<id> opens that chart (&t=<seconds> at that point, &view=highway|roll|3d),
// #open=settings|about opens that dialog, #customize=<tab> opens Customize Clone Hero on a tab (colors, highway, song, bg, icon). Handy for bookmarks
// and for the README's screenshots.
async function openFromLink() {
  const h = new URLSearchParams(location.hash.slice(1));
  if (h.get("song")) {
    await openSong(h.get("song"));
    if (h.get("view")) setView(h.get("view"));
    if (h.get("t")) seek(+h.get("t"));
  }
  if (h.get("open") === "settings") openSettings();
  if (h.get("open") === "about") openAbout();
  if (h.get("customize")) openCustomize({ toast, tab: h.get("customize") });
}

// ---------------------------------------------------------------------------------------------- the desktop app

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function bootScreen({ text, button = null, small = "", path = false, title = "CHarter Studio" }) {
  $("#boot").hidden = false;
  $("#bootTitle").textContent = title;
  $("#bootText").textContent = text;
  const go = $("#bootGo");
  go.hidden = !button;
  if (button) {
    go.textContent = button.label;
    go.disabled = false;
    go.onclick = () => { go.disabled = true; button.fn(); };
  }
  $("#bootSmall").textContent = small;
  $("#bootPath").hidden = !path;
}

async function boot() {
  bootScreen({ text: "Starting..." });
  const desk = await getDesktop();
  if (!desk?.fs) {
    // a browser or Claude's panel: offer to install (or open) the desktop app
    const offer = (state) => {
      if (state === "opened" || state === "cancelled") { $("#bootGo").disabled = false; return; }
      const open = state === "installed" && desk.install.open;
      if (open || state === "available") {
        bootScreen({
          text: open ? "CHarter Studio is installed on this computer." :
            "Install CHarter Studio as an app to chart and edit your Clone Hero songs. It runs CHarter from your QuickCharter folder, and your prompts are read by Claude on your own Claude account, so there's no API key to set up.",
          button: {
            label: open ? "Open the app" : "Install as app",
            fn: () => desk.install[open ? "open" : "request"]().then(offer, (e) => { $("#bootGo").disabled = false; toast(e.message); }),
          },
        });
      } else {
        bootScreen({ text: "CHarter Studio works only as a desktop app: install it from the Claude desktop app on your PC, then open it from your apps." });
      }
    };
    offer(desk ? await desk.install.state().catch(() => "unavailable") : "unavailable");
    return;
  }
  desk.app.dock.setIcon(drawIcon(256)).catch(() => {});
  connectClaude().then(() => loadSettings());
  connect();
}

// CHarter on this PC needs the app's full access: its files and its Python.
async function connect() {
  const perms = B.desk.permissions;
  let st = await perms.state("full-access").catch(() => "unavailable");
  for (let i = 0; st === "unavailable" && i < 8; i++) {   // not known yet while the app signs in
    await sleep(1000);
    st = await perms.state("full-access").catch(() => "unavailable");
  }
  if (st === "granted") { launch(); return; }
  if (st === "prompt") {
    bootScreen({
      text: "This app runs CHarter on this PC: it opens and saves your Clone Hero songs and runs the charting engine in your QuickCharter folder. Claude's desktop app will ask you to allow that.",
      button: {
        label: "Allow and start",
        fn: async () => {
          const r = await perms.request(["full-access"]).catch(() => null);
          if (r && r["full-access"] === "granted") launch(); else connect();
        },
      },
    });
    return;
  }
  if (st === "denied") {
    bootScreen({
      text: "File access is turned off for this app, so it can't reach CHarter on this PC.",
      button: { label: "Open permissions", fn: () => perms.manage().then(connect, () => connect()) },
    });
    return;
  }
  bootScreen({
    text: "This app can't get file access on this PC right now. If you just installed it, close it and open it again.",
    button: { label: "Try again", fn: connect },
  });
}

async function launch() {
  bootScreen({ text: "Starting CHarter..." });
  let where;
  try {
    where = await findInstall();
  } catch (e) {
    bootScreen({ text: "Couldn't look for CHarter on this PC.", small: e.message, button: { label: "Try again", fn: connect } });
    return;
  }
  if (!where.ok) {
    bootScreen({
      text: `CHarter isn't in ${where.dir}. Type the folder it's in: the one with "CHarter Studio.bat" and the .venv folder.`,
      path: true,
      button: {
        label: "Use this folder",
        fn: () => {
          const dir = $("#bootDir").value.trim().replace(/^"|"$/g, "");
          if (dir) rememberInstall(dir);
          launch();
        },
      },
    });
    $("#bootDir").value = where.dir;
    return;
  }
  try {
    await startBridge(where, (code) => {
      const tail = B.bridge ? B.bridge.errTail.join("").slice(-600) : "";
      bootScreen({
        text: `CHarter stopped unexpectedly${code != null ? ` (code ${code})` : ""}. Your open chart is kept: restart, then save it.`,
        small: tail,
        button: { label: "Restart CHarter", fn: launch },
      });
    });
  } catch (e) {
    bootScreen({ text: "CHarter didn't start.", small: e.message, button: { label: "Try again", fn: launch } });
    return;
  }
  $("#boot").hidden = true;
  start();
}

setup();
