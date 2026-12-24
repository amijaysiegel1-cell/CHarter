// CHarter Studio: watch a new song being charted. Each step of the charting sends what it found (the waveform,
// the instruments it split out, the part it follows, the beat, the notes it heard and the frets it chose), and
// this draws them as they arrive, DAW style: one row per track over the whole song, plus a close-up.

import { LANE_COLORS, OPEN_COLOR, fmtTime } from "./chart.js";

export const LIVE_STEPS = [
  ["read", "Reading the audio"],
  ["stems", "Splitting it into instruments"],
  ["lead", "Choosing the part to follow"],
  ["beat", "Finding the beat"],
  ["notes", "Hearing the notes"],
  ["frets", "Choosing frets and held notes"],
  ["sections", "Finding the sections"],
  ["band", "Charting drums, bass and keys"],
  ["save", "Saving the chart"],
  ["video", "Making the background video"],
];

const STEMS = [["vocals", "Vocals", "#ff7ab6"], ["guitar", "Guitar", "#ff9636"], ["piano", "Keys", "#3aa6ff"],
  ["other", "Synths", "#b06bff"], ["bass", "Bass / 808", "#35d46f"], ["drums", "Drums", "#ffd43b"]];
const PART = { guitar: ["Guitar", "#ff9636"], piano: ["Keys", "#3aa6ff"], other: ["Synths", "#b06bff"],
  bass: ["Bass", "#35d46f"], vocals: ["Vocals", "#ff7ab6"], beat: ["Beat", "#ffd43b"], drums: ["Drums", "#ffd43b"] };
const GUT = 78;          // row labels
const CLOSE = 9;         // seconds shown in the close-up
const ROWS = [["ruler", 15], ["mix", 38, "Mix"], ...STEMS.map(([k, l, c]) => ["stem:" + k, 14, l, c]),
  ["lead", 16, "Following"], ["heard", 14, "Heard"], ["notes", 52, "Notes"], ["band", 24, "Band"],
  ["sections", 16, "Sections"]];
const BAND = [["drums", "#ffd43b"], ["bass", "#35d46f"], ["keys", "#3aa6ff"]];
const GAP = 3, CLOSE_H = 84;

const partInfo = (p) => {
  const bits = String(p).split("+").map((x) => PART[x] || [x, "#9aa6ae"]);
  return [bits.map((b) => b[0]).join(" + "), bits[0][1]];
};

export class LiveView {
  constructor(root, api) {
    this.root = root;
    this.api = api;
    this.canvas = root.querySelector("canvas");
    this.ctx = this.canvas.getContext("2d");
    this.job = null;
    this.hoverT = null;
    this.raf = 0;
    this.canvas.onmousemove = (e) => {
      const r = this.canvas.getBoundingClientRect();
      const d = this.data.audio;
      const x = e.clientX - r.left;
      this.hoverT = d && x > GUT ? Math.max(0, Math.min(d.duration, ((x - GUT) / (r.width - GUT - 8)) * d.duration)) : null;
    };
    this.canvas.onmouseleave = () => { this.hoverT = null; };
    new ResizeObserver(() => this.size()).observe(this.canvas);
    this.reset();
  }

  reset() {
    this.data = {};
    this.arrived = {};
    this.steps = [];
    this.rev = -1;
    this.status = "waiting";
    this.elapsed = 0;
    this.got = performance.now();
  }

  // ------------------------------------------------------------------------------------------- data

  watch(jobId) {
    if (this.job !== jobId) { this.reset(); this.job = jobId; }
    this.open = true;
    this.poll();
    this.loop();
  }

  stop() { this.open = false; clearTimeout(this.timer); cancelAnimationFrame(this.raf); }

  async poll() {
    clearTimeout(this.timer);
    if (!this.open || this.job == null) return;
    const id = this.job;
    try {
      const res = await this.api(`/api/jobs/${id}/live?since=${this.rev}`);
      if (id !== this.job) return;
      const now = performance.now();
      for (const [k, v] of Object.entries(res.data || {})) {
        if (!(k in this.data) || k === "split") this.arrived[k] = this.arrived[k] && k === "split" ? this.arrived[k] : now;
        this.data[k] = v;
      }
      this.rev = res.rev;
      this.steps = res.steps || [];
      this.status = res.status;
      this.error = res.error;
      this.song = res.song;
      this.file = res.file;
      this.elapsed = res.elapsed;
      this.got = now;
      this.onUpdate && this.onUpdate(this);
    } catch { /* the server is busy; try again */ }
    if (this.open && (this.status === "working" || this.status === "waiting")) this.timer = setTimeout(() => this.poll(), 450);
  }

  stepState() {
    // [{key, name, state: done|now|todo, secs}] in pipeline order, with the steps this song really has
    const seen = new Map(this.steps.map((s, i) => [s.key, i]));
    const finished = this.status === "done" || this.status === "failed";
    const live = this.elapsed + (finished ? 0 : (performance.now() - this.got) / 1000);
    const out = [];
    const addOnly = this.data.song && this.data.song.kind === "band";   // adding parts to a chart that exists
    for (const [key, name] of LIVE_STEPS) {
      if ((key === "video" || key === "band" || addOnly) && !seen.has(key)) continue;
      const i = seen.get(key);
      if (i == null) { out.push({ key, name, state: "todo" }); continue; }
      const s = this.steps[i], next = this.steps[i + 1];
      const end = next ? next.t : (finished ? live : null);
      out.push({ key, name: key === "lead" && this.data.lead ? "Following: " + this.leadText() : name,
        state: next || finished ? (this.status === "failed" && !next ? "fail" : "done") : "now",
        secs: end != null ? end - s.t : live - s.t });
    }
    return out;
  }

  leadText() {
    const segs = this.data.lead ? this.data.lead.segments : [];
    const tot = {};
    for (const [a, b, p] of segs) tot[p] = (tot[p] || 0) + (b - a);
    const all = Object.values(tot).reduce((x, y) => x + y, 0) || 1;
    return Object.entries(tot).sort((a, b) => b[1] - a[1]).slice(0, 3)
      .map(([p, s]) => `${partInfo(p)[0]} ${Math.round((100 * s) / all)}%`).join(", ");
  }

  // ------------------------------------------------------------------------------------------- drawing

  size() {
    const r = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.W = r.width; this.H = r.height;
    this.canvas.width = Math.max(1, Math.round(r.width * dpr));
    this.canvas.height = Math.max(1, Math.round(r.height * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  loop() {
    cancelAnimationFrame(this.raf);
    const tick = () => {
      if (!this.open) return;
      this.draw();
      this.onFrame && this.onFrame(this);
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  // how far a stage's reveal animation has got, 0..1
  reveal(stage, ms) {
    if (!(stage in this.arrived)) return 0;
    return Math.min(1, (performance.now() - this.arrived[stage]) / ms);
  }

  draw() {
    const g = this.ctx, W = this.W, H = this.H;
    if (!W) { this.size(); if (!this.W) return; }
    g.clearRect(0, 0, W, H);
    g.fillStyle = "#15181b";
    g.fillRect(0, 0, W, H);
    const a = this.data.audio;
    const font = (px, w = 600) => `${w} ${px}px "Segoe UI", system-ui, sans-serif`;
    if (!a) {
      g.fillStyle = "#9aa6ae";
      g.font = font(13);
      g.textAlign = "center";
      g.fillText(this.status === "waiting" ? "Waiting for the song before it to finish..."
        : this.steps.length ? "Reading the audio..." : "Starting up (loading CHarter's listening models)...", W / 2, H / 2);
      g.textAlign = "left";
      return;
    }
    const dur = a.duration, x0 = GUT, x1 = W - 8;
    const X = (t) => x0 + (t / dur) * (x1 - x0);

    // row positions
    const rows = {};
    let y = 4;
    const showBand = !!this.data.band || this.steps.some((s) => s.key === "band");
    for (const [key, h, label, color] of ROWS) {
      if (key === "band" && !showBand) continue;
      rows[key] = { y, h, label, color }; y += h + GAP;
    }
    const gridTop = rows.mix.y, gridBot = rows.sections.y + rows.sections.h;

    // labels and row backgrounds
    for (const [key, r] of Object.entries(rows)) {
      if (key === "ruler") continue;
      g.fillStyle = "#1b1f23";
      g.fillRect(x0, r.y, x1 - x0, r.h);
      g.fillStyle = r.color || "#9aa6ae";
      g.font = font(10.5);
      g.textBaseline = "middle";
      g.fillText(r.label, 8, r.y + r.h / 2);
    }

    // ruler: a labelled tick every 5 s to 1 min, whatever leaves room for the labels
    g.fillStyle = "#6f7b83";
    g.font = font(9.5, 500);
    const every = [5, 10, 15, 30, 60, 120].find((s) => ((x1 - x0) * s) / dur >= 44) || 120;
    for (let t = 0; t <= dur; t += every) {
      const x = X(t);
      g.fillRect(x, rows.ruler.y + 9, 1, 6);
      if (x < x1 - 20) g.fillText(fmtTime(t, false), x + 3, rows.ruler.y + 6);
    }

    // beat grid, drawn in from left to right when the beat is found
    const beat = this.data.beat;
    if (beat) {
      const k = this.reveal("beat", 1200);
      const lim = X(dur * k);
      // bar lines (every 4 beats), or every 2, 4, 8 bars when zoomed out: never closer than 8 px
      const first = beat.first || 0;
      const pxPerBeat = (x1 - x0) / (dur / (60 / (beat.bpm || 120)));
      const stride = [4, 8, 16, 32, 64].find((b) => b * pxPerBeat >= 8) || 64;
      beat.beats.forEach((t, i) => {
        const x = X(t);
        if (x > lim) return;
        const pos = first + i;
        if (pos % stride === 0) g.fillStyle = "rgba(255,255,255,.08)";
        else if (pxPerBeat >= 6 && pos % 4 === 0) g.fillStyle = "rgba(255,255,255,.05)";
        else if (pxPerBeat >= 6) g.fillStyle = "rgba(255,255,255,.025)";
        else return;
        g.fillRect(Math.round(x), gridTop, 1, gridBot - gridTop);
      });
    }

    // mix waveform
    const mix = rows.mix, mid = mix.y + mix.h / 2;
    const n = a.wave.length, bw = (x1 - x0) / n;
    const kw = this.reveal("audio", 700);
    g.fillStyle = "#7c8a94";
    for (let i = 0; i < n * kw; i++) {
      const v = a.wave[i] * (mix.h / 2 - 2);
      g.fillRect(x0 + i * bw, mid - v, Math.max(1, bw), Math.max(1, v * 2));
    }

    // instruments: while splitting, a sweep across the rows; then each instrument's loudness
    const split = this.data.split, stems = this.data.stems;
    for (const [k, , color] of STEMS) {
      const r = rows["stem:" + k];
      if (stems && stems.levels[k]) {
        const lv = stems.levels[k], m = lv.length, w = (x1 - x0) / m;
        const ks = this.reveal("stems", 900);
        g.fillStyle = color;
        for (let i = 0; i < m * ks; i++) {
          const v = lv[i];
          if (v < 0.08) continue;
          const h = Math.max(1, v * (r.h - 2));
          g.globalAlpha = 0.25 + 0.75 * v;
          g.fillRect(x0 + i * w, r.y + r.h - 1 - h, Math.max(1, w), h);
        }
        g.globalAlpha = 1;
      } else if (stems) {
        g.fillStyle = "#3a4248";
        g.font = font(9.5, 500);
        g.fillText("not in this song", x0 + 6, r.y + r.h / 2);
      } else if (split) {
        const px = x0 + (x1 - x0) * split.done;
        const grad = g.createLinearGradient(x0, 0, px, 0);
        grad.addColorStop(0, color + "10");
        grad.addColorStop(1, color + "55");
        g.fillStyle = grad;
        g.fillRect(x0, r.y + 2, px - x0, r.h - 4);
      }
    }
    if (split && !stems) {
      const px = x0 + (x1 - x0) * split.done;
      g.fillStyle = "#ff9a3c";
      g.fillRect(px - 1, rows["stem:vocals"].y, 2, rows["stem:drums"].y + rows["stem:drums"].h - rows["stem:vocals"].y);
      g.font = font(10);
      g.fillText(Math.round(split.done * 100) + "%", Math.min(px + 5, x1 - 30), rows["stem:vocals"].y + 7);
    }

    // the part followed, section by section
    const lead = this.data.lead;
    if (lead) {
      const r = rows.lead, kl = this.reveal("lead", 800);
      for (const [s, e, p] of lead.segments) {
        if (s > dur * kl) continue;
        const [name, color] = partInfo(p);
        const xa = X(s), xb = X(Math.min(e, dur * kl));
        g.fillStyle = color + "40";
        g.fillRect(xa, r.y + 1, xb - xa, r.h - 2);
        g.fillStyle = color;
        g.fillRect(xa, r.y + 1, xb - xa, 2);
        if (xb - xa > 46) { g.font = font(9.5); g.fillStyle = "#dfe5e9"; g.fillText(name, xa + 4, r.y + r.h / 2 + 1); }
      }
    }

    // onsets heard, then the ones kept as notes
    const heard = this.data.heard, kept = this.data.kept, r = rows.heard;
    if (heard) {
      const kh = this.reveal("heard", 1500);
      g.fillStyle = "rgba(154,166,174,.35)";
      for (const t of heard.times) if (t <= dur * kh) g.fillRect(X(t), r.y + 3, 1, r.h - 6);
    }
    if (kept) {
      const kk = this.reveal("kept", 1500);
      g.fillStyle = "rgba(223,229,233,.55)";
      for (const t of kept.times) if (t <= dur * kk) g.fillRect(X(t), r.y + 2, 1, r.h - 4);
    }

    // notes: swept in by a playhead when they arrive
    const notes = this.data.notes;
    const nr = rows.notes, laneH = (nr.h - 4) / 5;
    let sweepT = null, playT = null;
    if (notes) {
      const ms = Math.max(2500, Math.min(7000, dur * 28));
      const kn = this.reveal("notes", ms);
      const lim = dur * kn;
      if (kn < 1) sweepT = lim;
      else if (notes.expert.length) {
        // once they're all in, the close-up plays through the chart at the song's speed, round and round
        const t0 = notes.expert[0][0] - 1, t1 = notes.expert[notes.expert.length - 1][0] + 1;
        playT = t0 + (((performance.now() - this.arrived.notes - ms) / 1000) % Math.max(1, t1 - t0));
      }
      this.drawNotes(g, notes.expert, lim, (t) => X(t), nr.y + 2, laneH, 1.6, false);
      const fills = this.data.fills ? this.data.fills.runs : [];
      for (const [s, e, kind] of fills) {                 // the looping stretches that got 8th / half-note fills
        if (s > lim) continue;
        g.fillStyle = "rgba(255,154,60,.10)";
        g.fillRect(X(s), nr.y, X(Math.min(e, lim)) - X(s), nr.h);
        g.fillStyle = "rgba(255,194,122,.9)";
        g.font = font(8.5);
        if (X(e) - X(s) > 40) g.fillText(kind === "8ths" ? "+8ths" : "+half notes", X(s) + 3, nr.y + 7);
      }
      const sp = notes.star_power || [];
      g.fillStyle = "rgba(120,220,255,.16)";
      for (const [s, e] of sp) if (s <= lim) g.fillRect(X(s), nr.y, X(Math.min(e, lim)) - X(s), nr.h);
      if (sweepT != null) {
        g.fillStyle = "#ff9a3c";
        g.fillRect(X(sweepT) - 1, gridTop, 2, gridBot - gridTop);
      }
    } else if (kept || heard) {
      g.fillStyle = "#3a4248";
      g.font = font(10, 500);
      g.fillText("choosing frets...", x0 + 6, nr.y + nr.h / 2);
    }

    // drums, bass and keys from STRUM: one thin lane each, a tick per Expert note
    if (rows.band) {
      const br = rows.band, band = this.data.band, bp = this.data.band_progress;
      if (band && band.parts) {
        const kb = this.reveal("band", 1500), subH = (br.h - 2) / BAND.length;
        BAND.forEach(([k, col], i) => {
          const ts = band.parts[k] || [];
          g.fillStyle = col;
          for (const [t] of ts) if (t <= dur * kb) g.fillRect(X(t), br.y + 1 + i * subH, 1, Math.max(1, subH - 1));
        });
      } else {
        g.fillStyle = band && band.error ? "#e0796b" : "#7d8a93";
        g.font = font(9.5, 500);
        let msg = "STRUM is charting drums, bass and keys...";
        if (band && band.error) msg = "No drums, bass or keys: " + band.error;
        else if (bp && bp.message) {
          const p = bp.percent == null ? null : bp.percent <= 1 ? bp.percent * 100 : bp.percent;
          msg = "STRUM: " + bp.message + (p != null ? ` (${Math.round(p)}%)` : "");
        }
        g.fillText(msg.slice(0, 140), x0 + 6, br.y + br.h / 2 + 3);
      }
    }

    // sections
    const secs = this.data.sections;
    if (secs) {
      const sr = rows.sections, ks = this.reveal("sections", 900);
      secs.sections.forEach(([t, name], i) => {
        if (t > dur * ks) return;
        const xa = X(Math.max(0, t)), xb = X(i + 1 < secs.sections.length ? secs.sections[i + 1][0] : dur);
        g.fillStyle = i % 2 ? "#2c3338" : "#343c42";
        g.fillRect(xa, sr.y + 1, xb - xa - 1, sr.h - 2);
        g.fillStyle = "#dfe5e9";
        g.font = font(9.5);
        if (xb - xa > 30) {
          g.save(); g.beginPath(); g.rect(xa, sr.y, xb - xa - 3, sr.h); g.clip();
          g.fillText(name, xa + 3, sr.y + sr.h / 2 + 1);
          g.restore();
        }
      });
    }

    // hover line
    if (this.hoverT != null) {
      g.fillStyle = "rgba(255,255,255,.5)";
      g.fillRect(X(this.hoverT), gridTop, 1, gridBot - gridTop);
    }

    // close-up: the notes around the hovered or sweeping point, as gems
    const cy = gridBot + 8, ch = Math.min(CLOSE_H, H - cy - 4);
    if (ch < 30) return;
    g.fillStyle = "#101315";
    g.fillRect(x0, cy, x1 - x0, ch);
    g.fillStyle = "#9aa6ae";
    g.font = font(10.5);
    g.fillText("Close-up", 8, cy + 10);
    const focus = this.hoverT != null ? this.hoverT : sweepT != null ? sweepT : playT;
    if (playT != null && this.hoverT == null) {
      g.fillStyle = "rgba(255,154,60,.6)";
      g.fillRect(X(playT), gridTop, 1, gridBot - gridTop);
    }
    if (!notes || focus == null) {
      g.font = font(10, 500);
      g.fillStyle = "#5d6870";
      g.fillText(notes ? "Point at the song above to look closer" : "The notes show up here as they're placed", 8, cy + 26);
      if (!notes) return;
    }
    const f = focus != null ? focus : 0;
    g.fillStyle = "#5d6870";
    g.font = font(10, 500);
    if (focus != null) g.fillText(fmtTime(f), 8, cy + 26);
    if (this.hoverT == null && playT != null) g.fillText("point to look", 8, cy + 40);
    const ca = f - CLOSE / 2, cw = x1 - x0;
    const CX = (t) => x0 + ((t - ca) / CLOSE) * cw;
    const ll = (ch - 12) / 5;
    for (let l = 0; l < 5; l++) {
      g.fillStyle = "rgba(255,255,255,.05)";
      g.fillRect(x0, cy + 6 + ll * l + ll / 2, cw, 1);
    }
    if (beat) {
      beat.beats.forEach((t, i) => {
        if (t < ca || t > ca + CLOSE) return;
        g.fillStyle = (beat.first + i) % 4 === 0 ? "rgba(255,255,255,.16)" : "rgba(255,255,255,.06)";
        g.fillRect(CX(t), cy, 1, ch);
      });
    }
    if (focus != null) {
      g.save();
      g.beginPath(); g.rect(x0, cy, cw, ch); g.clip();
      const lim = sweepT != null ? sweepT : Infinity;
      this.drawNotes(g, notes.expert.filter((nn) => nn[0] > ca - 2 && nn[0] < ca + CLOSE + 1), lim, CX, cy + 6, ll, 0, true);
      g.restore();
      g.fillStyle = "#ff9a3c";
      g.fillRect(CX(f) - 1, cy, 2, ch);
    }
  }

  drawNotes(g, list, lim, X, top, laneH, minW, gems) {
    for (const [t, frets, end] of list) {
      if (t > lim) continue;
      const x = X(t);
      for (const fr of frets) {
        const open = fr < 0;
        const color = open ? OPEN_COLOR : LANE_COLORS[fr];
        if (end && end > t) {
          const xe = X(Math.min(end, lim));
          g.fillStyle = color;
          g.globalAlpha = 0.55;
          const th = gems ? 5 : Math.max(2, laneH * 0.35);
          if (open) g.fillRect(x, top + laneH * 2.5 - th / 2, xe - x, th);
          else g.fillRect(x, top + laneH * fr + laneH / 2 - th / 2, xe - x, th);
          g.globalAlpha = 1;
        }
        g.fillStyle = color;
        if (open) {
          g.fillRect(x - (gems ? 2 : 0.5), top, gems ? 4 : Math.max(1, minW), laneH * 5);
        } else if (gems) {
          const cyy = top + laneH * fr + laneH / 2, rad = Math.min(7, laneH * 0.42);
          g.beginPath(); g.arc(x, cyy, rad, 0, Math.PI * 2); g.fill();
          g.fillStyle = "rgba(255,255,255,.75)";
          g.beginPath(); g.arc(x, cyy, rad * 0.38, 0, Math.PI * 2); g.fill();
        } else {
          g.fillRect(x, top + laneH * fr + 0.5, Math.max(1, minW), laneH - 1);
        }
      }
    }
  }
}
