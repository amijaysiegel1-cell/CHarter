// The 3D preview: the chart on a perspective highway, played by an autoplayer that hits every note, over an
// animated background made from the song's album cover. Read-only: editing happens in the 2D highway.

import { LANE_COLORS, OPEN_LANE, OPEN_COLOR, TAP, track } from "./chart.js";

const FORCE = 5;               // forced (flipped) hammer-on flag
const STAR = "#8ff3ff";
const HALF = 2.5;              // half the highway's width; a lane is 1 unit wide
const Z_FAR = 24;              // how far ahead of the strike line the highway reaches
const Z_BACK = -1.6;           // and how far behind it
const CAM_Y = 4.4, CAM_Z = -5.6, PITCH = 0.45;
const GEM_R = 0.36, GEM_H = 0.16;
const SP_BEATS = 32;           // a full star power bar lasts 32 beats
const MULT_COLORS = ["#aab3c8", "#ffd43b", "#35d46f", "#c07bff"];
const FONT = "'Segoe UI Variable Display', 'Segoe UI', system-ui, sans-serif";
const BRAND = [[124, 92, 255], [255, 94, 168]];

function hexRgb(hex) { const n = parseInt(hex.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }
function shade(hex, f) {
  let [r, g, b] = hexRgb(hex);
  if (f >= 0) { r += (255 - r) * f; g += (255 - g) * f; b += (255 - b) * f; }
  else { r *= 1 + f; g *= 1 + f; b *= 1 + f; }
  return `rgb(${r | 0},${g | 0},${b | 0})`;
}
const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// first index i with arr[i] > v
function upper(arr, v) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] <= v) lo = mid + 1; else hi = mid; }
  return lo;
}

// The cover's most vivid colours, for the highway's rails and the stage lights. null for a grey cover.
// How bright the cover is overall (0-1), so a pale cover gets a darker veil.
function brightness(img) {
  const c = document.createElement("canvas");
  c.width = c.height = 8;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(img, 0, 0, 8, 8);
  try {
    const d = g.getImageData(0, 0, 8, 8).data;
    let s = 0;
    for (let i = 0; i < d.length; i += 4) s += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
    return s / (d.length / 4) / 255;
  } catch { return 0.5; }
}

function palette(img) {
  const c = document.createElement("canvas");
  c.width = c.height = 32;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(img, 0, 0, 32, 32);
  let d;
  try { d = g.getImageData(0, 0, 32, 32).data; } catch { return null; }
  const bins = Array.from({ length: 12 }, () => ({ w: 0, r: 0, g: 0, b: 0 }));
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i], gg = d[i + 1], b = d[i + 2];
    const mx = Math.max(r, gg, b), mn = Math.min(r, gg, b);
    const s = mx ? (mx - mn) / mx : 0, v = mx / 255;
    if (s < 0.22 || v < 0.22) continue;
    let h;
    if (mx === r) h = ((gg - b) / (mx - mn) + 6) % 6;
    else if (mx === gg) h = (b - r) / (mx - mn) + 2;
    else h = (r - gg) / (mx - mn) + 4;
    const bin = bins[Math.floor((h / 6) * 12) % 12], w = s * s * v;
    bin.w += w; bin.r += r * w; bin.g += gg * w; bin.b += b * w;
  }
  const order = bins.map((b, i) => [b.w, i]).sort((a, b) => b[0] - a[0]);
  if (order[0][0] < 1.5) return null;
  const vivid = (i) => {
    const b = bins[i];
    const c3 = [b.r / b.w, b.g / b.w, b.b / b.w];
    const m = Math.max(...c3) || 1;
    return c3.map((x) => Math.min(255, (x / m) * 245));
  };
  const first = order[0][1];
  const second = order.find(([w, i]) => w > order[0][0] * 0.15 && Math.min(Math.abs(i - first), 12 - Math.abs(i - first)) >= 2);
  const a = vivid(first);
  const b = second ? vivid(second[1]) : [a[2], a[0], a[1]];
  return [a, b];
}

export class Preview3D {
  constructor(canvas, app, player) {
    this.cv = canvas;
    this.g = canvas.getContext("2d");
    this.hc = document.createElement("canvas");          // the highway is drawn here, then faded into the distance
    this.hg = this.hc.getContext("2d");
    this.app = app;
    this.player = player;
    this.sim = null; this.simKey = "";
    this.parts = []; this.rings = []; this.popups = [];
    this.flash = new Float64Array(8).fill(-1e9);
    this.lastT = null; this.lastWall = performance.now(); this.lastFx = 0;
    this.shownScore = 0;
    this.secIdx = -1; this.secWall = -1e9;
    this.cover = null; this.coverBlur = null; this.colors = BRAND;
    this.c = Math.cos(PITCH); this.s = Math.sin(PITCH);
    this.F = 1; this.cx = 0; this.cy = 0;
    canvas.addEventListener("click", () => app.togglePlay());
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const S = app.S;
      if (S.chart) app.seek(S.time - (e.deltaY / S.pps) * 0.9 * (e.shiftKey ? 4 : 1));
    }, { passive: false });
  }

  get S() { return this.app.S; }

  // ------------------------------------------------------------------ the cover
  setCover(src) {
    this.cover = null; this.coverBlur = null; this.colors = BRAND;
    this.app.redraw();
    if (!src) return;
    const img = new Image();
    img.onload = () => {
      if (this.coverSrc !== src) return;
      this.cover = img;
      const b = document.createElement("canvas");            // a tiny, softened copy: scaled up, it is a blur
      b.width = b.height = 48;
      const bg = b.getContext("2d");
      bg.filter = "blur(2px)";
      bg.drawImage(img, -4, -4, 56, 56);
      this.coverBlur = b;
      this.colors = palette(img) || BRAND;
      this.veil = clamp(0.42 + 0.45 * brightness(img), 0.5, 0.8);
      this.app.redraw();
    };
    this.coverSrc = src;
    img.src = src;
  }

  // ------------------------------------------------------------------ projection
  P(x, y, z) {
    const dy = y - CAM_Y, dz = z - CAM_Z;
    const yc = dy * this.c + dz * this.s;
    const zc = -dy * this.s + dz * this.c;
    const k = this.F / zc;
    return [this.cx + x * k, this.cy - yc * k, k];
  }

  fit(w, h) {
    this.F = 1; this.cx = 0; this.cy = 0;
    const p0 = this.P(0, 0, 0), pf = this.P(0, 0, Z_FAR);
    this.F = Math.min((h * 0.66) / (p0[1] - pf[1]), (w * 0.47) / ((HALF + 0.15) * p0[2]));
    this.cx = w / 2;
    this.cy = h * 0.8 - this.F * p0[1];
  }

  ahead() { return Z_FAR / this.speed(); }
  speed() { return this.S.pps / 26; }     // highway units per second: the zoom slider sets the note speed

  // where the song is for the eye: what is playing now has left the speakers a moment later
  viewTime() {
    const S = this.S, ctx = this.player.ctx;
    if (!S.playing || !ctx) return S.time;
    const lat = Math.min(0.3, (ctx.outputLatency || 0) + (ctx.baseLatency || 0));
    return S.time - lat * this.player.speed;
  }

  busy() {
    return this.S.playing || this.parts.length > 0 || this.popups.length > 0 || performance.now() - this.lastFx < 1500;
  }

  // ------------------------------------------------------------------ the autoplayer's run, worked out ahead
  buildSim() {
    const S = this.S, t = track(S.chart, S.diff), tm = S.tm, res = S.chart.resolution || 192;
    const flags = new Map();
    for (const f of t.flags) { if (!flags.has(f.tick)) flags.set(f.tick, new Set()); flags.get(f.tick).add(f.lane); }
    const groups = [];
    const notes = t.notes;
    for (let i = 0; i < notes.length;) {
      let j = i, len = 0;
      const lanes = [];
      while (j < notes.length && notes[j].tick === notes[i].tick) { lanes.push(notes[j].lane); len = Math.max(len, notes[j].len || 0); j++; }
      const tick = notes[i].tick;
      groups.push({ tick, sec: tm.tickToSec(tick), lanes, notes: notes.slice(i, j), len,
                    endSec: len ? tm.tickToSec(tick + len) : tm.tickToSec(tick) });
      i = j;
    }
    // hammer-ons the way Clone Hero decides them for .chart files, and taps
    const hopoGap = (res * 65) / 192;
    groups.forEach((g, k) => {
      const fl = flags.get(g.tick) || new Set();
      const prev = groups[k - 1];
      const natural = !!prev && g.lanes.length === 1 && g.tick - prev.tick <= hopoGap && !prev.lanes.includes(g.lanes[0]);
      g.tap = fl.has(TAP);
      g.hopo = !g.tap && (fl.has(FORCE) ? !natural : natural);
    });
    // star power phrases
    const sp = [...t.sp].sort((a, b) => a.tick - b.tick);
    let gi = 0;
    for (const p of sp) {
      while (gi < groups.length && groups[gi].tick < p.tick) gi++;
      let last = null;
      for (let k = gi; k < groups.length && groups[k].tick < p.tick + p.len; k++) { groups[k].sp = true; last = groups[k]; }
      if (last) last.spEnd = true;
    }
    // the run: streak, multiplier, star power (used as soon as half the bar is full), score
    let combo = 0, score = 0, meter = 0, active = false, actTick = 0, meterTick = 0, sus = 0;
    const spans = [];
    let maxSus = 0;
    for (const g of groups) {
      if (active) {
        const left = meter - (g.tick - meterTick) / res / SP_BEATS;
        if (left <= 0) {
          spans.push([tm.tickToSec(actTick), tm.tickToSec(meterTick + meter * SP_BEATS * res)]);
          active = false; meter = 0;
        } else meter = left;
      }
      meterTick = g.tick;
      combo++;
      const base = Math.min(4, 1 + Math.floor(combo / 10));
      const mult = base * (active ? 2 : 1);
      score += 50 * g.lanes.length * mult;
      g.susPts = g.len ? Math.round(25 * (g.len / res) * mult) : 0;
      sus += g.susPts;
      g.cumSus = sus;
      g.score = score;
      g.combo = combo; g.base = base; g.mult = mult; g.inSP = active;
      if (g.spEnd) meter = Math.min(1, meter + 0.25);
      if (!active && meter >= 0.5) { active = true; actTick = g.tick; g.activate = true; }
      g.meter = meter; g.active = active;
      maxSus = Math.max(maxSus, g.endSec - g.sec);
    }
    if (active) spans.push([tm.tickToSec(actTick), tm.tickToSec(meterTick + meter * SP_BEATS * res)]);
    this.sim = { groups, secs: groups.map((g) => g.sec), spans, maxSus, res };
  }

  stateAt(t) {
    const { groups, secs, spans, maxSus, res } = this.sim;
    const i = upper(secs, t) - 1;
    const st = { combo: 0, base: 1, mult: 1, score: 0, meter: 0, active: false, nps: 0 };
    st.active = spans.some(([a, b]) => t >= a && t < b);
    st.nps = (upper(secs, t + 1) - upper(secs, t - 1)) / 2;
    if (i < 0) return st;
    const g = groups[i];
    st.combo = g.combo; st.base = g.base; st.mult = g.base * (st.active ? 2 : 1);
    let score = g.score + g.cumSus;
    for (let j = i; j >= 0 && groups[j].sec > t - maxSus - 0.01; j--) {        // sustains still being held
      const h = groups[j];
      if (h.susPts && t < h.endSec) score -= h.susPts * (1 - (t - h.sec) / (h.endSec - h.sec));
    }
    st.score = Math.max(0, Math.round(score));
    st.meter = g.meter;
    if (st.active) st.meter = Math.max(0, g.meter - (this.S.tm.secToTick(t) - g.tick) / res / SP_BEATS);
    return st;
  }

  // ------------------------------------------------------------------ drawing
  draw() {
    const S = this.S, cv = this.cv, g = this.g, dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) return;
    const cw = Math.round(w * dpr), ch = Math.round(h * dpr);
    if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; this.hc.width = cw; this.hc.height = ch; }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.w = w; this.h = h;
    if (!S.chart) { g.clearRect(0, 0, w, h); return; }
    const key = S.version + "|" + S.diff;
    if (this.simKey !== key || !this.sim) { this.simKey = key; this.buildSim(); }
    this.fit(w, h);
    const t = this.viewTime();
    const wall = performance.now();
    const dt = Math.min(0.05, (wall - this.lastWall) / 1000);
    this.lastWall = wall;
    if (S.playing && this.lastT !== null && t > this.lastT && t - this.lastT < 0.25) this.fire(this.lastT, t, wall);
    this.lastT = t;

    const st = this.stateAt(t);
    const tick = S.tm.secToTick(t);
    const res = S.chart.resolution || 192;
    const phase = (((tick % res) + res) % res) / res;
    const pulse = S.playing ? Math.exp(-phase * 5) : 0.25;

    this.drawBackground(g, w, h, wall, pulse, st.active);
    this.drawHighway(t, wall, pulse, st.active);
    g.drawImage(this.hc, 0, 0, w, h);
    this.drawEffects(g, t, wall, dt);
    this.drawHud(g, w, h, t, wall, st);
  }

  drawBackground(g, w, h, wall, pulse, spOn) {
    const [a, b] = spOn ? [[143, 243, 255], [90, 160, 255]] : this.colors;
    if (this.coverBlur) {
      const s = Math.max(w, h) * (1.25 + 0.06 * Math.sin(wall / 9000) + 0.015 * pulse);
      const x = (w - s) / 2 + Math.sin(wall / 13000) * w * 0.05, y = (h - s) / 2 + Math.cos(wall / 11000) * h * 0.05;
      g.save();
      g.imageSmoothingQuality = "high";
      g.translate(w / 2, h / 2);
      g.rotate(Math.sin(wall / 17000) * 0.05);
      g.translate(-w / 2, -h / 2);
      g.drawImage(this.coverBlur, x, y, s, s);
      g.restore();
      g.fillStyle = `rgba(6,7,12,${(this.veil || 0.58) - 0.08 * pulse})`;
      g.fillRect(0, 0, w, h);
    } else {
      const bg = g.createLinearGradient(0, 0, 0, h);
      bg.addColorStop(0, "#120f24");
      bg.addColorStop(1, "#07080d");
      g.fillStyle = bg;
      g.fillRect(0, 0, w, h);
    }
    // stage lights fanning up from the end of the highway, brighter on the beat
    const far = this.P(0, 0, Z_FAR);
    g.save();
    g.globalCompositeOperation = "lighter";
    for (let i = 0; i < 6; i++) {
      const col = i % 2 ? b : a;
      const ang = -Math.PI / 2 + (i - 2.5) * 0.33 + Math.sin(wall / 2600 + i * 1.7) * 0.18;
      const len = h * 1.1, spread = 0.07;
      const gr = g.createLinearGradient(far[0], far[1], far[0] + Math.cos(ang) * len, far[1] + Math.sin(ang) * len);
      gr.addColorStop(0, rgba(col, 0.16 + 0.14 * pulse));
      gr.addColorStop(1, rgba(col, 0));
      g.fillStyle = gr;
      g.beginPath();
      g.moveTo(far[0], far[1]);
      g.lineTo(far[0] + Math.cos(ang - spread) * len, far[1] + Math.sin(ang - spread) * len);
      g.lineTo(far[0] + Math.cos(ang + spread) * len, far[1] + Math.sin(ang + spread) * len);
      g.closePath();
      g.fill();
    }
    const glow = g.createRadialGradient(far[0], far[1], 0, far[0], far[1], h * 0.5);
    glow.addColorStop(0, rgba(a, 0.22 + 0.12 * pulse));
    glow.addColorStop(1, rgba(a, 0));
    g.fillStyle = glow;
    g.fillRect(0, 0, w, h);
    g.restore();
    const vig = g.createRadialGradient(w / 2, h * 0.55, Math.min(w, h) * 0.35, w / 2, h * 0.55, Math.max(w, h) * 0.85);
    vig.addColorStop(0, "rgba(0,0,0,0)");
    vig.addColorStop(1, "rgba(0,0,0,0.6)");
    g.fillStyle = vig;
    g.fillRect(0, 0, w, h);
  }

  quad(g, x0, x1, z0, z1, y = 0) {
    const a = this.P(x0, y, z0), b = this.P(x1, y, z0), c = this.P(x1, y, z1), d = this.P(x0, y, z1);
    g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.lineTo(c[0], c[1]); g.lineTo(d[0], d[1]); g.closePath();
  }

  drawHighway(t, wall, pulse, spOn) {
    const S = this.S, g = this.hg, dpr = window.devicePixelRatio || 1, w = this.w, h = this.h;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const v = this.speed(), tm = S.tm;
    const zOf = (sec) => (sec - t) * v;
    const [a] = spOn ? [[143, 243, 255]] : this.colors;

    // the board
    this.quad(g, -HALF - 0.14, HALF + 0.14, Z_BACK, Z_FAR);
    g.fillStyle = spOn ? "rgba(14,34,48,0.93)" : "rgba(9,11,19,0.9)";
    g.fill();
    for (let l = 0; l < 5; l += 2) {
      this.quad(g, l - HALF, l - HALF + 1, Z_BACK, Z_FAR);
      g.fillStyle = "rgba(255,255,255,0.022)";
      g.fill();
    }
    g.strokeStyle = "rgba(255,255,255,0.08)";
    g.lineWidth = 1;
    for (let l = 1; l < 5; l++) {
      const p = this.P(l - HALF, 0, Z_BACK), q = this.P(l - HALF, 0, Z_FAR);
      g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke();
    }
    // rails, in the cover's colour (cyan during star power), pulsing on the beat
    for (const side of [-1, 1]) {
      const x0 = side * HALF, x1 = side * (HALF + 0.14);
      this.quad(g, Math.min(x0, x1), Math.max(x0, x1), Z_BACK, Z_FAR);
      g.fillStyle = rgba(a, 0.55 + 0.45 * pulse);
      g.fill();
      g.save();
      g.globalCompositeOperation = "lighter";
      this.quad(g, Math.min(x0, x1) - 0.12, Math.max(x0, x1) + 0.12, Z_BACK, Z_FAR);
      g.fillStyle = rgba(a, 0.08 + 0.12 * pulse);
      g.fill();
      g.restore();
    }

    // beat and measure lines
    const ms = this.app.measures;
    const tickA = tm.secToTick(t + Z_BACK / v), tickB = tm.secToTick(t + Z_FAR / v);
    let mi = 0;
    while (mi < ms.length && ms[mi].tick + ms[mi].len < tickA) mi++;
    for (; mi < ms.length && ms[mi].tick <= tickB; mi++) {
      const m = ms[mi], beat = m.len / m.num;
      for (let k = 0; k < m.num; k++) {
        const tk = m.tick + k * beat;
        if (tk < tickA || tk > tickB) continue;
        const z = zOf(tm.tickToSec(tk));
        const th = k === 0 ? 0.07 : 0.035;
        this.quad(g, -HALF, HALF, z - th, z + th, 0.005);
        g.fillStyle = k === 0 ? "rgba(255,255,255,0.30)" : "rgba(255,255,255,0.12)";
        g.fill();
      }
    }

    // strike line and the five pads
    this.quad(g, -HALF, HALF, -0.05, 0.05, 0.006);
    g.fillStyle = "rgba(255,255,255,0.55)";
    g.fill();
    const held = this.heldLanes(t);
    for (let l = 0; l < 5; l++) {
      const x = l - 2;
      const lit = held.has(l) ? 1 : clamp(1 - (wall - this.flash[l]) / 160, 0, 1);
      this.ellipseOnPlane(g, x, 0, 0.44, 0.008);
      g.fillStyle = lit ? shade(LANE_COLORS[l], 0.1) : "#0b0e17";
      g.globalAlpha = lit ? 0.55 + 0.45 * lit : 1;
      g.fill();
      g.globalAlpha = 1;
      g.lineWidth = Math.max(2, 0.07 * this.P(x, 0, 0)[2]);
      g.strokeStyle = LANE_COLORS[l];
      g.stroke();
      this.ellipseOnPlane(g, x, 0, 0.2, 0.01);
      g.fillStyle = lit ? "rgba(255,255,255,0.85)" : "rgba(255,255,255,0.07)";
      g.fill();
    }
    if (held.has(OPEN_LANE) || wall - this.flash[5] < 160) {
      this.quad(g, -HALF, HALF, -0.2, 0.2, 0.01);
      g.fillStyle = `rgba(176,107,255,${held.has(OPEN_LANE) ? 0.45 : 0.45 * (1 - (wall - this.flash[5]) / 160)})`;
      g.fill();
    }

    // notes, far to near: sustains first, then gems
    const sim = this.sim, groups = sim.groups;
    const i0 = upper(sim.secs, t - sim.maxSus - 0.01), i1 = upper(sim.secs, t + Z_FAR / v);
    for (let i = i0; i < i1; i++) {
      const gr = groups[i];
      if (!gr.len || gr.endSec <= t) continue;
      const z0 = Math.max(0, zOf(gr.sec)), z1 = Math.min(Z_FAR, zOf(gr.endSec));
      if (z1 <= z0) continue;
      const on = gr.sec <= t;
      for (const n of gr.notes) {
        if (!n.len) continue;
        const ze = Math.min(Z_FAR, zOf(tm.tickToSec(n.tick + n.len)));
        if (ze <= z0) continue;
        const open = n.lane === OPEN_LANE;
        const col = gr.sp ? STAR : open ? OPEN_COLOR : LANE_COLORS[n.lane];
        const x = open ? 0 : n.lane - 2, wd = open ? HALF * 1.7 : 0.17;
        if (on) {
          g.save();
          g.globalCompositeOperation = "lighter";
          g.fillStyle = col; g.globalAlpha = 0.25;
          this.tail(g, x, z0, ze, wd * 2.4, true, wall);
          g.restore();
        }
        g.fillStyle = col;
        g.globalAlpha = open ? 0.35 : on ? 1 : 0.85;
        this.tail(g, x, z0, ze, wd, on, wall);
        g.globalAlpha = 1;
      }
    }
    for (let i = i1 - 1; i >= i0; i--) {
      const gr = groups[i];
      if (gr.sec <= t) continue;
      const z = zOf(gr.sec);
      if (z > Z_FAR + 1) continue;
      for (const n of gr.notes) {
        if (n.lane === OPEN_LANE) this.openGem(g, z, gr.sp, gr.hopo);
        else if (n.lane >= 0 && n.lane <= 4) this.gem(g, n.lane - 2, z, LANE_COLORS[n.lane], gr.sp, gr.hopo, gr.tap);
      }
    }

    // fade the far end into the distance
    const yFar = this.P(0, 0, Z_FAR)[1], yFade = this.P(0, 0, Z_FAR * 0.68)[1];
    g.save();
    g.globalCompositeOperation = "destination-out";
    const fade = g.createLinearGradient(0, yFar - 4, 0, yFade);
    fade.addColorStop(0, "rgba(0,0,0,1)");
    fade.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = fade;
    g.fillRect(0, 0, w, yFade);
    g.restore();
  }

  heldLanes(t) {
    const out = new Set();
    const sim = this.sim, groups = sim.groups;
    for (let i = upper(sim.secs, t) - 1; i >= 0 && groups[i].sec > t - sim.maxSus - 0.01; i--) {
      const gr = groups[i];
      if (!gr.len || t >= gr.endSec) continue;
      for (const n of gr.notes) if (n.len && t < this.S.tm.tickToSec(n.tick + n.len)) out.add(n.lane);
    }
    return out;
  }

  ellipseOnPlane(g, x, z, r, y = 0) {
    const c = this.P(x, y, z), near = this.P(x, y, z - r), far = this.P(x, y, z + r);
    g.beginPath();
    g.ellipse(c[0], (near[1] + far[1]) / 2, r * c[2], Math.max(0.5, (near[1] - far[1]) / 2), 0, 0, Math.PI * 2);
    return c;
  }

  tail(g, x, z0, z1, wd, held, wall) {
    const segs = held ? Math.max(2, Math.ceil((z1 - z0) / 0.3)) : 1;
    const L = [], R = [];
    for (let i = 0; i <= segs; i++) {
      const z = z0 + ((z1 - z0) * i) / segs;
      const wob = held ? Math.sin(z * 2.3 - wall * 0.02) * 0.07 * Math.min(1, z / 1.5 + 0.3) : 0;
      L.push(this.P(x - wd / 2 + wob, 0.012, z));
      R.push(this.P(x + wd / 2 + wob, 0.012, z));
    }
    g.beginPath();
    g.moveTo(L[0][0], L[0][1]);
    for (let i = 1; i < L.length; i++) g.lineTo(L[i][0], L[i][1]);
    for (let i = R.length - 1; i >= 0; i--) g.lineTo(R[i][0], R[i][1]);
    g.closePath();
    g.fill();
  }

  gem(g, x, z, color, star, hopo, tap) {
    const base = star ? STAR : color;
    const top = this.P(x, GEM_H, z), k = top[2], rx = GEM_R * k, cx = top[0];
    const tn = this.P(x, GEM_H, z - GEM_R)[1], tf = this.P(x, GEM_H, z + GEM_R)[1];
    const bn = this.P(x, 0, z - GEM_R)[1], bf = this.P(x, 0, z + GEM_R)[1];
    const ryT = Math.max(0.5, (tn - tf) / 2), cyT = (tn + tf) / 2;
    const ryB = Math.max(0.5, (bn - bf) / 2), cyB = (bn + bf) / 2;
    // shadow on the board
    g.beginPath(); g.ellipse(cx, cyB + ryB * 0.2, rx * 1.12, ryB * 1.12, 0, 0, Math.PI * 2);
    g.fillStyle = "rgba(0,0,0,0.38)"; g.fill();
    // side
    g.beginPath();
    g.moveTo(cx - rx, cyT);
    g.lineTo(cx - rx, cyB);
    g.ellipse(cx, cyB, rx, ryB, 0, Math.PI, 0, true);
    g.lineTo(cx + rx, cyT);
    g.closePath();
    g.fillStyle = shade(base, -0.5); g.fill();
    // top face
    const gr = g.createLinearGradient(cx, cyT - ryT, cx, cyT + ryT);
    gr.addColorStop(0, shade(base, 0.45));
    gr.addColorStop(0.5, base);
    gr.addColorStop(1, shade(base, -0.25));
    g.beginPath(); g.ellipse(cx, cyT, rx, ryT, 0, 0, Math.PI * 2);
    g.fillStyle = gr; g.fill();
    g.lineWidth = Math.max(1, rx * 0.09);
    g.strokeStyle = shade(base, hopo ? 0.75 : 0.25); g.stroke();
    if (tap) {
      g.beginPath(); g.ellipse(cx, cyT, rx * 0.56, ryT * 0.56, 0, 0, Math.PI * 2);
      g.fillStyle = "#0a0c14"; g.fill();
      g.lineWidth = Math.max(1, rx * 0.08); g.strokeStyle = shade(base, 0.45); g.stroke();
    } else if (hopo) {
      // hammer-ons: a bright ring, no cap
      g.beginPath(); g.ellipse(cx, cyT, rx * 0.6, ryT * 0.6, 0, 0, Math.PI * 2);
      g.lineWidth = Math.max(1.5, rx * 0.17); g.strokeStyle = "rgba(255,255,255,0.95)"; g.stroke();
    } else {
      g.beginPath(); g.ellipse(cx, cyT, rx * 0.42, ryT * 0.42, 0, 0, Math.PI * 2);
      g.fillStyle = "rgba(255,255,255,0.95)"; g.fill();
      g.lineWidth = Math.max(1, rx * 0.06); g.strokeStyle = shade(base, -0.35); g.stroke();
    }
  }

  openGem(g, z, star, hopo) {
    const c = star ? STAR : OPEN_COLOR, d = 0.12, hgt = 0.07, x0 = -HALF + 0.12, x1 = HALF - 0.12;
    const fl = this.P(x0, 0, z - d), fr = this.P(x1, 0, z - d), tl = this.P(x0, hgt, z - d), tr = this.P(x1, hgt, z - d);
    g.beginPath(); g.moveTo(fl[0], fl[1]); g.lineTo(fr[0], fr[1]); g.lineTo(tr[0], tr[1]); g.lineTo(tl[0], tl[1]); g.closePath();
    g.fillStyle = shade(c, -0.45); g.fill();
    this.quad(g, x0, x1, z - d, z + d, hgt);
    g.fillStyle = hopo ? shade(c, 0.35) : c; g.fill();
    g.lineWidth = 1.5; g.strokeStyle = shade(c, 0.5); g.stroke();
  }

  // ------------------------------------------------------------------ the autoplayer's hits
  fire(a, b, wall) {
    const sim = this.sim, groups = sim.groups;
    for (let i = upper(sim.secs, a); i < groups.length && groups[i].sec <= b; i++) {
      const gr = groups[i];
      this.lastFx = wall;
      for (const lane of gr.lanes) {
        if (lane === OPEN_LANE) {
          this.flash[5] = wall;
          for (let l = 0; l < 5; l++) this.burst(l - 2, OPEN_COLOR, 5);
        } else if (lane >= 0 && lane <= 4) {
          this.flash[lane] = wall;
          this.rings.push({ x: lane - 2, t0: wall, col: gr.sp ? STAR : LANE_COLORS[lane] });
          this.burst(lane - 2, gr.sp ? STAR : LANE_COLORS[lane], 12);
        }
      }
      const prev = groups[i - 1];
      if (gr.activate) this.popup("STAR POWER!", STAR, true);
      else if (gr.spEnd) this.popup("Star power +25%", STAR, false);
      if (prev && gr.base > prev.base && gr.combo > 1) this.popup(gr.base + "x", MULT_COLORS[gr.base - 1], true);
      if (gr.combo % 100 === 0 || (gr.combo === 50)) this.popup(gr.combo + " note streak!", "#ffffff", false);
    }
  }

  burst(x, col, n) {
    const p = this.P(x, 0.1, 0), k = p[2];
    for (let i = 0; i < n; i++) {
      this.parts.push({ x: p[0] + (Math.random() - 0.5) * GEM_R * k, y: p[1],
                        vx: (Math.random() - 0.5) * 3.2 * k, vy: -(2.5 + Math.random() * 5) * k,   // px per second
                        life: 0, max: 0.3 + Math.random() * 0.35, col, size: 1.5 + Math.random() * 2, k });
    }
    if (this.parts.length > 600) this.parts.splice(0, this.parts.length - 600);
  }

  popup(text, color, big) { this.popups.push({ text, color, big, t0: performance.now() }); }

  drawEffects(g, t, wall, dt) {
    const S = this.S;
    // sparks from the lanes still being held
    if (S.playing) {
      for (const lane of this.heldLanes(t)) {
        if (lane === OPEN_LANE) continue;
        if (Math.random() < 0.6) this.burst(lane - 2, LANE_COLORS[lane], 1);
        this.lastFx = wall;
      }
    }
    g.save();
    g.globalCompositeOperation = "lighter";
    // flares over the pads
    for (let l = 0; l < 5; l++) {
      const age = (wall - this.flash[l]) / 1000;
      if (age > 0.25) continue;
      const p = this.P(l - 2, 0.15, 0), r = 1.1 * p[2], a = 1 - age / 0.25;
      const gr = g.createRadialGradient(p[0], p[1], 0, p[0], p[1], r);
      gr.addColorStop(0, `rgba(255,255,255,${0.75 * a})`);
      gr.addColorStop(0.3, rgba(hexRgb(LANE_COLORS[l]), 0.55 * a));
      gr.addColorStop(1, rgba(hexRgb(LANE_COLORS[l]), 0));
      g.fillStyle = gr;
      g.fillRect(p[0] - r, p[1] - r, r * 2, r * 2);
      // a short column of light
      const top = this.P(l - 2, 1.6, 0);
      const col = g.createLinearGradient(0, p[1], 0, top[1]);
      col.addColorStop(0, rgba(hexRgb(LANE_COLORS[l]), 0.5 * a));
      col.addColorStop(1, rgba(hexRgb(LANE_COLORS[l]), 0));
      g.fillStyle = col;
      const cw = GEM_R * 0.8 * p[2];
      g.fillRect(p[0] - cw / 2, top[1], cw, p[1] - top[1]);
    }
    // rings spreading over the board
    this.rings = this.rings.filter((r) => wall - r.t0 < 320);
    for (const r of this.rings) {
      const f = (wall - r.t0) / 320;
      this.ellipseOnPlane(g, r.x, 0, 0.4 + 0.55 * f, 0.02);
      g.lineWidth = Math.max(1, 0.06 * this.P(r.x, 0, 0)[2] * (1 - f));
      g.strokeStyle = rgba(hexRgb(r.col), 0.8 * (1 - f));
      g.stroke();
    }
    // sparks
    const grav = 14;
    this.parts = this.parts.filter((p) => (p.life += dt) < p.max);
    for (const p of this.parts) {
      p.vy += grav * p.k * dt;
      p.x += p.vx * dt; p.y += p.vy * dt;
      const a = 1 - p.life / p.max;
      g.strokeStyle = rgba(hexRgb(p.col), a);
      g.lineWidth = p.size;
      g.beginPath(); g.moveTo(p.x, p.y); g.lineTo(p.x - p.vx * 0.025, p.y - p.vy * 0.025); g.stroke();
    }
    g.restore();
  }

  // ------------------------------------------------------------------ score, cover card, section names
  drawHud(g, w, h, t, wall, st) {
    const S = this.S;
    const small = w < 720;
    // the cover and song names, top left
    const ini = (S.song && S.song.ini) || {};
    const cs = clamp(Math.min(w * 0.15, h * 0.2), 64, 170);
    const x0 = 20, y0 = 18 + Math.sin(wall / 1500) * 3;
    g.save();
    g.shadowColor = "rgba(0,0,0,0.6)"; g.shadowBlur = 24; g.shadowOffsetY = 8;
    g.beginPath(); g.roundRect(x0, y0, cs, cs, 10);
    g.fillStyle = "#1d2230"; g.fill();
    g.restore();
    g.save();
    g.beginPath(); g.roundRect(x0, y0, cs, cs, 10); g.clip();
    if (this.cover) g.drawImage(this.cover, x0, y0, cs, cs);
    else {
      const gr = g.createLinearGradient(x0, y0, x0 + cs, y0 + cs);
      gr.addColorStop(0, "#7c5cff"); gr.addColorStop(1, "#ff5ea8");
      g.fillStyle = gr; g.fillRect(x0, y0, cs, cs);
      g.fillStyle = "rgba(255,255,255,0.9)";
      g.font = `700 ${cs * 0.3}px ${FONT}`; g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText((ini.name || "?").trim().slice(0, 1).toUpperCase(), x0 + cs / 2, y0 + cs / 2);
    }
    g.restore();
    g.textAlign = "left"; g.textBaseline = "top";
    const fit = (s, max) => { while (s.length > 1 && g.measureText(s).width > max) s = s.slice(0, -2) + "…"; return s; };
    g.font = `700 ${small ? 13 : 15}px ${FONT}`; g.fillStyle = "#fff";
    g.fillText(fit(ini.name || "", cs * 1.5), x0, y0 + cs + 10);
    g.font = `500 ${small ? 11 : 13}px ${FONT}`; g.fillStyle = "rgba(220,226,240,0.75)";
    g.fillText(fit(ini.artist || "", cs * 1.5), x0, y0 + cs + (small ? 28 : 31));

    // score panel, top right
    const pw = small ? 170 : 210, px = w - pw - 18, py = 18;
    g.fillStyle = "rgba(8,10,16,0.62)";
    g.beginPath(); g.roundRect(px, py, pw, small ? 112 : 124, 12); g.fill();
    g.strokeStyle = "rgba(255,255,255,0.08)"; g.lineWidth = 1; g.stroke();
    g.font = `700 10px ${FONT}`; g.fillStyle = "rgba(200,210,235,0.6)";
    g.fillText("AUTOPLAY", px + 14, py + 11);
    g.textAlign = "right";
    g.fillText(S.diff.toUpperCase(), px + pw - 14, py + 11);
    // the score counts up instead of jumping
    const diff = st.score - this.shownScore;
    this.shownScore = Math.abs(diff) > 4000 || diff < 0 ? st.score : this.shownScore + Math.ceil(diff * 0.25);
    g.font = `800 ${small ? 24 : 28}px ${FONT}`; g.fillStyle = "#fff";
    g.fillText(this.shownScore.toLocaleString("en-US"), px + pw - 14, py + 28);
    // multiplier badge
    const mx = px + 34, my = py + 48, mr = small ? 18 : 21;
    const mcol = st.active ? STAR : MULT_COLORS[st.base - 1];
    g.beginPath(); g.arc(mx, my, mr, 0, Math.PI * 2);
    g.fillStyle = "rgba(255,255,255,0.06)"; g.fill();
    g.lineWidth = 4; g.strokeStyle = "rgba(255,255,255,0.12)"; g.stroke();
    const prog = st.base >= 4 ? 1 : (st.combo % 10) / 10;
    g.beginPath(); g.arc(mx, my, mr, -Math.PI / 2, -Math.PI / 2 + prog * Math.PI * 2);
    g.strokeStyle = mcol; g.stroke();
    g.textAlign = "center"; g.textBaseline = "middle";
    g.font = `800 ${small ? 14 : 16}px ${FONT}`; g.fillStyle = mcol;
    g.fillText(st.mult + "x", mx, my + 1);
    g.textAlign = "right"; g.textBaseline = "top";
    g.font = `600 12px ${FONT}`; g.fillStyle = "rgba(220,226,240,0.8)";
    g.fillText(`Streak ${st.combo}`, px + pw - 14, py + (small ? 58 : 64));
    g.fillStyle = "rgba(200,210,235,0.55)";
    g.fillText(`${st.nps.toFixed(1)} notes/sec`, px + pw - 14, py + (small ? 74 : 81));
    // star power meter
    const by = py + (small ? 94 : 104), bw = pw - 28;
    g.fillStyle = "rgba(255,255,255,0.08)";
    g.beginPath(); g.roundRect(px + 14, by, bw, 8, 4); g.fill();
    if (st.meter > 0) {
      const gr = g.createLinearGradient(px + 14, 0, px + 14 + bw, 0);
      gr.addColorStop(0, "#5fd8ff"); gr.addColorStop(1, STAR);
      g.fillStyle = gr;
      g.beginPath(); g.roundRect(px + 14, by, Math.max(8, bw * st.meter), 8, 4); g.fill();
      if (st.active) { g.save(); g.shadowColor = STAR; g.shadowBlur = 12; g.fill(); g.restore(); }
    }
    g.fillStyle = "rgba(255,255,255,0.35)";
    g.fillRect(px + 14 + bw / 2 - 0.5, by - 2, 1, 12);

    // section name, top centre, for a few seconds after it starts
    const secs = this.app.sections;
    const tick = S.tm.secToTick(t);
    let si = -1;
    for (let i = 0; i < secs.length && secs[i].tick <= tick; i++) si = i;
    if (si !== this.secIdx) { this.secIdx = si; this.secWall = S.playing ? wall : -1e9; }
    const sAge = (wall - this.secWall) / 1000;
    if (si >= 0 && sAge < 3.2) {
      const a = sAge < 0.25 ? sAge / 0.25 : sAge > 2.6 ? 1 - (sAge - 2.6) / 0.6 : 1;
      g.textAlign = "center"; g.textBaseline = "middle";
      g.font = `700 ${small ? 15 : 18}px ${FONT}`;
      const name = secs[si].raw.name;
      const tw = g.measureText(name).width;
      g.fillStyle = `rgba(8,10,16,${0.55 * a})`;
      g.beginPath(); g.roundRect(w / 2 - tw / 2 - 18, 22, tw + 36, 34, 17); g.fill();
      g.fillStyle = `rgba(255,201,168,${a})`;
      g.fillText(name, w / 2, 39);
    }

    // popups
    this.popups = this.popups.filter((p) => wall - p.t0 < 1400);
    let stack = 0;                                    // popups at the same moment stack instead of overlapping
    for (const p of this.popups) {
      const age = (wall - p.t0) / 1000;
      const a = age < 0.1 ? age / 0.1 : age > 0.9 ? 1 - (age - 0.9) / 0.5 : 1;
      const sc = 0.8 + 0.2 * Math.min(1, age / 0.12);
      g.save();
      g.translate(w / 2, h * 0.36 - age * 18 + stack);
      stack += p.big ? (small ? 38 : 50) : (small ? 26 : 32);
      g.scale(sc, sc);
      g.textAlign = "center"; g.textBaseline = "middle";
      g.font = `800 ${p.big ? (small ? 30 : 40) : (small ? 18 : 22)}px ${FONT}`;
      g.shadowColor = p.color; g.shadowBlur = 18;
      g.fillStyle = p.color; g.globalAlpha = clamp(a, 0, 1);
      g.fillText(p.text, 0, 0);
      g.restore();
    }

    // paused: how to start
    if (!S.playing) {
      const cx = w / 2, cy = h * 0.42;
      g.fillStyle = "rgba(8,10,16,0.55)";
      g.beginPath(); g.arc(cx, cy, 38, 0, Math.PI * 2); g.fill();
      g.lineWidth = 2; g.strokeStyle = "rgba(255,255,255,0.35)"; g.stroke();
      g.fillStyle = "#fff";
      g.beginPath(); g.moveTo(cx - 11, cy - 16); g.lineTo(cx + 17, cy); g.lineTo(cx - 11, cy + 16); g.closePath(); g.fill();
      g.textAlign = "center"; g.textBaseline = "middle";
      g.font = `600 14px ${FONT}`;
      const hint = "Click or press Space to watch the autoplayer", hw = g.measureText(hint).width + 32;
      g.fillStyle = "rgba(8,10,16,0.72)";
      g.beginPath(); g.roundRect(cx - hw / 2, cy + 50, hw, 30, 15); g.fill();
      g.fillStyle = "rgba(235,240,250,0.9)";
      g.fillText(hint, cx, cy + 65);
    }
  }
}
