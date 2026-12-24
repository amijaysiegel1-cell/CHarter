// The note editor. Two looks over the same drawing and editing code:
//  - highway: like Clone Hero, notes come down toward the strike line (time flows upward);
//  - piano roll (S.roll): like a DAW's piano roll, time flows left to right, each lane is a row (green at the
//    bottom), notes are blocks whose length is their sustain, and dragging a block's end changes the sustain.
// Everything is drawn in "highway space" (lanes across, time up); the piano roll maps that space onto the
// canvas turned a quarter turn (and mirrored, so green is the bottom row). Text is drawn upright on top.

import { LANE_COLORS, OPEN_LANE, OPEN_COLOR, TAP, CYMBAL, instrument, track, lowerBound, fmtTime } from "./chart.js";

const STAR = "#8ff3ff";

function shade(hex, f) {
  const n = parseInt(hex.slice(1), 16);
  let r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
  if (f >= 0) { r += (255 - r) * f; g += (255 - g) * f; b += (255 - b) * f; }
  else { r *= 1 + f; g *= 1 + f; b *= 1 + f; }
  return `rgb(${r | 0},${g | 0},${b | 0})`;
}

export class Highway {
  constructor(canvas, app) {
    this.cv = canvas;
    this.g = canvas.getContext("2d");
    this.app = app;
    this.hover = null;
    this.drag = null;
    this.hits = [];
    this.flash = new Float64Array(8);
    this.lastTime = null;
    this.L = null;
    this.roll = false;
    canvas.addEventListener("pointerdown", (e) => this.onDown(e));
    canvas.addEventListener("pointermove", (e) => this.onMove(e));
    canvas.addEventListener("pointerup", (e) => this.onUp(e));
    canvas.addEventListener("pointerleave", () => { if (!this.drag) { this.hover = null; this.app.redraw(); } });
    canvas.addEventListener("wheel", (e) => this.onWheel(e), { passive: false });
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("dblclick", (e) => this.onDouble(e));
  }

  get S() { return this.app.S; }

  layout() {
    const cw = this.cv.clientWidth, ch = this.cv.clientHeight;
    if (this.roll) {
      // highway space is the canvas turned: its width is the canvas height. Lanes fill the height between a
      // marker strip at the bottom (sections, range selection) and the bar ruler at the top.
      const w = ch, h = cw;
      const x0 = 34, top = 26;
      const laneW = Math.max(18, (w - x0 - top) / 5);
      return { w, h, laneW, boardW: laneW * 5, x0, strikeY: h - Math.round(Math.max(150, h * 0.2)), keyW: 34, cw, ch };
    }
    const w = cw, h = ch;
    const laneW = Math.max(50, Math.min(88, (w - 260) / 5));
    const boardW = laneW * 5;
    const x0 = Math.round((w - boardW) / 2 + 40);
    const strikeY = Math.round(h - Math.max(86, h * 0.13));
    return { w, h, laneW, boardW, x0, strikeY, cw, ch };
  }
  // highway space -> canvas pixels (and back)
  toScreen(x, y) { return this.roll ? [this.L.cw - y, this.L.ch - x] : [x, y]; }
  fromScreen(x, y) { return this.roll ? [this.L.ch - y, this.L.cw - x] : [x, y]; }
  // upright text at a point of highway space
  text(str, x, y, align = "left", base = "middle") {
    const g = this.g;
    if (!this.roll) { g.textAlign = align; g.textBaseline = base; g.fillText(str, x, y); return; }
    const [sx, sy] = this.toScreen(x, y);
    const dpr = window.devicePixelRatio || 1;
    g.save();
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.textAlign = align; g.textBaseline = base;
    g.fillText(str, sx, sy);
    g.restore();
  }
  yOf(sec) { return this.L.strikeY - (sec - this.S.time) * this.S.pps; }
  secOf(y) { return this.S.time + (this.L.strikeY - y) / this.S.pps; }
  yTick(tick) { return this.yOf(this.S.tm.tickToSec(tick)); }
  tickAtY(y, snap = true) {
    const t = this.S.tm.secToTick(this.secOf(y));
    return snap ? this.app.snapTick(t) : Math.round(t);
  }
  laneAtX(x) {
    const L = this.L;
    if (x < L.x0 || x >= L.x0 + L.boardW) return null;
    return Math.min(4, Math.floor((x - L.x0) / L.laneW));
  }
  laneX(lane) { return this.L.x0 + this.L.laneW * (lane + 0.5); }

  // ------------------------------------------------------------------ drawing
  draw() {
    const S = this.S;
    const cv = this.cv, g = this.g, dpr = window.devicePixelRatio || 1;
    const cw = Math.round(cv.clientWidth * dpr), ch = Math.round(cv.clientHeight * dpr);
    if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; }
    this.roll = !!S.roll;
    const L = (this.L = this.layout());
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, L.cw, L.ch);
    if (this.roll) g.setTransform(0, -dpr, -dpr, 0, L.cw * dpr, L.ch * dpr);
    if (!S.chart) return;
    if (this.roll) { this.drawRoll(L); return; }
    const tm = S.tm;
    const tTop = this.secOf(-20), tBot = this.secOf(L.h + 20);
    const tickTop = tm.secToTick(tTop), tickBot = tm.secToTick(tBot);

    // board
    const bx = L.x0, bw = L.boardW;
    const bg = g.createLinearGradient(0, 0, 0, L.h);
    bg.addColorStop(0, "rgba(24,28,31,0.35)");
    bg.addColorStop(0.35, "#181c1f");
    bg.addColorStop(1, "#1b2023");
    g.fillStyle = bg;
    g.fillRect(bx - 10, 0, bw + 20, L.h);
    for (let l = 0; l < 5; l++) {
      g.fillStyle = l % 2 ? "rgba(255,255,255,0.018)" : "rgba(0,0,0,0.06)";
      g.fillRect(bx + l * L.laneW, 0, L.laneW, L.h);
    }
    g.strokeStyle = "rgba(255,255,255,0.05)";
    g.lineWidth = 1;
    for (let l = 1; l < 5; l++) {
      const x = Math.round(bx + l * L.laneW) + 0.5;
      g.beginPath(); g.moveTo(x, 0); g.lineTo(x, L.h); g.stroke();
    }
    g.fillStyle = "rgba(255,255,255,0.10)";
    g.fillRect(bx - 10, 0, 3, L.h);
    g.fillRect(bx + bw + 7, 0, 3, L.h);

    this.drawWave(L);

    // range selection band
    if (S.range) {
      const ya = this.yTick(S.range[0]), yb = this.yTick(S.range[1]);
      g.fillStyle = "rgba(255,154,60,0.12)";
      g.fillRect(bx - 10, yb, bw + 20, ya - yb);
      g.fillStyle = "rgba(255,154,60,0.9)";
      g.fillRect(bx - 34, yb, 4, ya - yb);
    }

    this.drawGrid(L, tickBot, tickTop);
    this.drawSections(L, tickBot, tickTop);

    const t = track(S.chart, S.diff);
    // star power phrases: glowing rails on both sides
    const spSet = [];
    for (const sp of t.sp) {
      if (sp.tick > tickTop || sp.tick + sp.len < tickBot) { spSet.push(sp); continue; }
      spSet.push(sp);
      const ya = this.yTick(sp.tick), yb = this.yTick(sp.tick + sp.len);
      g.save();
      g.shadowColor = STAR; g.shadowBlur = 12;
      g.fillStyle = "rgba(143,243,255,0.85)";
      g.fillRect(bx - 10, yb, 3, ya - yb);
      g.fillRect(bx + bw + 7, yb, 3, ya - yb);
      g.restore();
    }
    const inSP = (tick) => {
      let lo = 0, hi = t.sp.length - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1, sp = t.sp[mid];
        if (tick < sp.tick) hi = mid - 1;
        else if (tick >= sp.tick + sp.len) lo = mid + 1;
        else return true;
      }
      return false;
    };
    const taps = new Set(t.flags.filter((f) => f.lane === TAP).map((f) => f.tick));
    // drums: cymbals (a marker on lane 66-68) are drawn hollow, like a ring
    const cyms = instrument() === "Drums"
      ? new Set(t.notes.filter((n) => n.lane > CYMBAL && n.lane <= CYMBAL + 4).map((n) => n.tick * 8 + n.lane - CYMBAL)) : null;

    // notes: sustains first, then gems
    const notes = t.notes;
    const maxLen = this.app.maxLen || 0;
    const i0 = lowerBound(notes, tickBot - maxLen);
    const i1 = lowerBound(notes, tickTop + 1);
    const r = Math.min(L.laneW * 0.34, 26);
    this.hits = [];
    for (let i = i0; i < i1; i++) {
      const n = notes[i];
      if (!n.len) continue;
      const ya = this.yTick(n.tick), yb = this.yTick(n.tick + n.len);
      const star = inSP(n.tick);
      const col = n.lane === OPEN_LANE ? OPEN_COLOR : LANE_COLORS[n.lane] || "#888";
      g.fillStyle = star ? "rgba(143,243,255,0.75)" : col;
      g.globalAlpha = 0.8;
      if (n.lane === OPEN_LANE) {
        g.globalAlpha = 0.35;
        g.fillRect(bx + 10, yb, bw - 20, ya - yb);
      } else {
        const x = this.laneX(n.lane);
        g.beginPath();
        g.roundRect(x - 6, yb, 12, ya - yb, 6);
        g.fill();
      }
      g.globalAlpha = 1;
    }
    for (let i = i0; i < i1; i++) {
      const n = notes[i];
      if (n.tick < tickBot) continue;
      const y = this.yTick(n.tick);
      const star = inSP(n.tick);
      const sel = S.sel.has(n);
      if (n.lane === OPEN_LANE) {
        this.openBar(g, bx + 6, bw - 12, y, star, sel);
        this.hits.push({ n, x0: bx, x1: bx + bw, y, open: true });
      } else if (n.lane >= 0 && n.lane <= 4) {
        const x = this.laneX(n.lane);
        this.gem(g, x, y, r, LANE_COLORS[n.lane], { star, tap: taps.has(n.tick) || (cyms && cyms.has(n.tick * 8 + n.lane)), sel });
        this.hits.push({ n, x, y, r });
      }
    }

    // fade the far end of the highway
    const fade = g.createLinearGradient(0, 0, 0, L.h * 0.22);
    fade.addColorStop(0, "rgba(31,36,39,1)");
    fade.addColorStop(1, "rgba(31,36,39,0)");
    g.fillStyle = fade;
    g.fillRect(bx - 40, 0, bw + 80, L.h * 0.22);

    this.drawStrike(L, r, notes);

    // hover ghost
    if (this.hover && !this.drag && this.hover.lane !== null) {
      const y = this.yTick(this.hover.tick);
      g.globalAlpha = 0.35;
      if (this.hover.lane === OPEN_LANE) this.openBar(g, bx + 6, bw - 12, y, false, false);
      else this.gem(g, this.laneX(this.hover.lane), y, r, LANE_COLORS[this.hover.lane], {});
      g.globalAlpha = 1;
    }
    if (this.drag && this.drag.type === "box") {
      const d = this.drag;
      g.fillStyle = "rgba(255,154,60,0.12)";
      g.strokeStyle = "rgba(255,170,90,0.9)";
      g.lineWidth = 1;
      const x = Math.min(d.x, d.x2), y = Math.min(d.y, d.y2), w = Math.abs(d.x2 - d.x), h = Math.abs(d.y2 - d.y);
      g.fillRect(x, y, w, h);
      g.strokeRect(x + 0.5, y + 0.5, w, h);
    }
  }

  drawWave(L) {
    const pk = this.app.peaks;
    if (!pk) return;
    const g = this.g, S = this.S;
    const cx = L.x0 + L.boardW / 2, half = L.boardW * 0.47;
    const off = S.offset;
    const step = 2;
    g.beginPath();
    const right = [];
    for (let y = 0; y <= L.h; y += step) {
      const a = (this.secOf(y + step) + off) * pk.rate, b = (this.secOf(y) + off) * pk.rate;
      let m = 0;
      for (let k = Math.max(0, Math.floor(a)); k <= Math.min(pk.data.length - 1, Math.ceil(b)); k++) m = Math.max(m, pk.data[k]);
      right.push([y, m]);
    }
    g.moveTo(cx, 0);
    for (const [y, m] of right) g.lineTo(cx + m * half, y);
    for (let i = right.length - 1; i >= 0; i--) g.lineTo(cx - right[i][1] * half, right[i][0]);
    g.closePath();
    g.fillStyle = "rgba(170,185,195,0.10)";
    g.fill();
  }

  drawGrid(L, tickBot, tickTop) {
    const g = this.g, S = this.S, res = S.chart.resolution || 192;
    const ms = this.app.measures;
    let i = Math.max(0, lowerBound(ms, tickBot) - 1);
    const bx = L.x0, bw = L.boardW;
    const step = this.app.snapStep();
    g.font = "600 11px 'Segoe UI Variable Text', 'Segoe UI', system-ui, sans-serif";
    g.textAlign = "left";
    g.textBaseline = "middle";
    for (; i < ms.length && ms[i].tick <= tickTop; i++) {
      const m = ms[i];
      const beatLen = m.len / m.num;
      const pxPerBeat = Math.abs(this.yTick(m.tick) - this.yTick(m.tick + beatLen));
      if (step && step < beatLen && (pxPerBeat * step) / beatLen > 9) {
        g.strokeStyle = "rgba(255,255,255,0.035)";
        g.lineWidth = 1;
        g.beginPath();
        for (let tk = m.tick; tk < m.tick + m.len; tk += step) {
          if ((tk - m.tick) % beatLen === 0) continue;
          const y = Math.round(this.yTick(tk)) + 0.5;
          g.moveTo(bx, y); g.lineTo(bx + bw, y);
        }
        g.stroke();
      }
      for (let b = 0; b < m.num; b++) {
        const y = Math.round(this.yTick(m.tick + b * beatLen)) + 0.5;
        if (y < -5 || y > L.h + 5) continue;
        if (b === 0) {
          g.strokeStyle = "rgba(255,255,255,0.32)";
          g.lineWidth = 2;
        } else {
          g.strokeStyle = "rgba(255,255,255,0.11)";
          g.lineWidth = 1;
        }
        g.beginPath(); g.moveTo(bx, y); g.lineTo(bx + bw, y); g.stroke();
        if (b === 0) {
          g.fillStyle = "rgba(255,255,255,0.35)";
          g.fillText(String(i + 1), bx + bw + 16, y);
        }
      }
    }
    // tempo changes
    g.fillStyle = "rgba(255,200,90,0.75)";
    for (const p of S.tm.pts) {
      if (p.tick < tickBot || p.tick > tickTop || (p.tick === 0 && S.tm.pts.length === 1)) continue;
      const y = this.yTick(p.tick);
      g.fillText(Math.round(p.bpm) + " bpm", bx + bw + 40, y);
    }
  }

  drawSections(L, tickBot, tickTop) {
    const g = this.g;
    const bx = L.x0;
    g.font = "600 12px 'Segoe UI Variable Text', 'Segoe UI', system-ui, sans-serif";
    g.textBaseline = "middle";
    this.sectionHits = [];
    for (const s of this.app.sections) {
      if (s.tick < tickBot - 2000 || s.tick > tickTop) continue;
      const y = Math.round(this.yTick(s.tick)) + 0.5;
      g.strokeStyle = "rgba(255,138,76,0.55)";
      g.lineWidth = 2;
      g.beginPath(); g.moveTo(bx - 10, y); g.lineTo(bx + this.L.boardW + 10, y); g.stroke();
      const w = g.measureText(s.name).width + 18;
      const x = bx - 44 - w;
      g.fillStyle = "rgba(255,138,76,0.16)";
      g.strokeStyle = "rgba(255,138,76,0.6)";
      g.lineWidth = 1;
      g.beginPath(); g.roundRect(x, y - 11, w, 22, 11); g.fill(); g.stroke();
      g.fillStyle = "#ffc9a8";
      g.textAlign = "left";
      g.fillText(s.name, x + 9, y + 0.5);
      this.sectionHits.push({ s, x, y, w });
    }
  }

  drawStrike(L, r, notes) {
    const g = this.g, S = this.S;
    const y = L.strikeY;
    // flashes for notes that just passed the strike line
    const now = performance.now();
    if (S.playing && this.lastTime !== null && S.time > this.lastTime) {
      const a = S.tm.secToTick(this.lastTime), b = S.tm.secToTick(S.time);
      for (let i = lowerBound(notes, a); i < notes.length && notes[i].tick <= b; i++) {
        if (notes[i].tick > a) this.flash[notes[i].lane === OPEN_LANE ? 5 : notes[i].lane] = now;
      }
    }
    this.lastTime = S.time;
    g.fillStyle = "rgba(0,0,0,0.35)";
    g.fillRect(L.x0 - 10, y, L.boardW + 20, L.h - y);
    g.strokeStyle = "rgba(255,255,255,0.55)";
    g.lineWidth = 2;
    g.beginPath(); g.moveTo(L.x0 - 10, y + 0.5); g.lineTo(L.x0 + L.boardW + 10, y + 0.5); g.stroke();
    const openAge = now - this.flash[5];
    if (openAge < 140) {
      g.fillStyle = `rgba(176,107,255,${0.5 * (1 - openAge / 140)})`;
      g.fillRect(L.x0, y - 8, L.boardW, 16);
    }
    for (let l = 0; l < 5; l++) {
      const x = this.laneX(l);
      const age = now - this.flash[l];
      const lit = age < 140 ? 1 - age / 140 : 0;
      g.save();
      if (lit) { g.shadowColor = LANE_COLORS[l]; g.shadowBlur = 24 * lit; }
      g.beginPath(); g.arc(x, y, r * 0.95, 0, Math.PI * 2);
      g.fillStyle = lit ? shade(LANE_COLORS[l], 0.2 * lit) : "#121518";
      g.globalAlpha = lit ? 0.35 + 0.65 * lit : 1;
      g.fill();
      g.globalAlpha = 1;
      g.lineWidth = 4;
      g.strokeStyle = LANE_COLORS[l];
      g.stroke();
      g.restore();
      g.beginPath(); g.arc(x, y, r * 0.42, 0, Math.PI * 2);
      g.fillStyle = "rgba(255,255,255,0.08)";
      g.fill();
    }
    // time readout
    g.font = "600 12px 'Segoe UI Variable Text', 'Segoe UI', system-ui, sans-serif";
    g.textAlign = "right";
    g.textBaseline = "middle";
    g.fillStyle = "rgba(255,255,255,0.55)";
    g.fillText(fmtTime(S.time), L.x0 - 18, y);
  }

  gem(g, x, y, r, color, o) {
    const base = o.star ? STAR : color;
    g.save();
    if (o.sel) {
      g.beginPath(); g.arc(x, y, r + 5, 0, Math.PI * 2);
      g.fillStyle = "rgba(255,255,255,0.9)";
      g.shadowColor = "#fff"; g.shadowBlur = 14;
      g.fill();
      g.shadowBlur = 0;
    }
    g.beginPath(); g.ellipse(x, y + 3, r, r * 0.8, 0, 0, Math.PI * 2);
    g.fillStyle = "rgba(0,0,0,0.45)";
    g.fill();
    const grd = g.createRadialGradient(x - r * 0.3, y - r * 0.35, r * 0.1, x, y, r);
    grd.addColorStop(0, shade(base, 0.55));
    grd.addColorStop(0.55, base);
    grd.addColorStop(1, shade(base, -0.35));
    g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2);
    g.fillStyle = grd;
    g.fill();
    g.lineWidth = 2.5;
    g.strokeStyle = shade(base, -0.55);
    g.stroke();
    if (o.tap) {
      g.beginPath(); g.arc(x, y, r * 0.55, 0, Math.PI * 2);
      g.fillStyle = "#111416";
      g.fill();
      g.lineWidth = 2;
      g.strokeStyle = shade(base, 0.4);
      g.stroke();
    } else {
      g.beginPath(); g.arc(x, y, r * 0.38, 0, Math.PI * 2);
      g.fillStyle = "rgba(255,255,255,0.92)";
      g.fill();
      g.beginPath(); g.arc(x, y, r * 0.38, 0, Math.PI * 2);
      g.lineWidth = 1.5;
      g.strokeStyle = shade(base, -0.3);
      g.stroke();
    }
    g.restore();
  }

  openBar(g, x, w, y, star, sel) {
    g.save();
    if (sel) { g.shadowColor = "#fff"; g.shadowBlur = 12; }
    const grd = g.createLinearGradient(0, y - 7, 0, y + 7);
    const c = star ? STAR : OPEN_COLOR;
    grd.addColorStop(0, shade(c, 0.45));
    grd.addColorStop(1, shade(c, -0.3));
    g.beginPath(); g.roundRect(x, y - 7, w, 14, 7);
    g.fillStyle = grd;
    g.fill();
    g.lineWidth = sel ? 3 : 1.5;
    g.strokeStyle = sel ? "#fff" : shade(c, -0.5);
    g.stroke();
    g.restore();
  }

  // ------------------------------------------------------------------ piano roll
  drawRoll(L) {
    const S = this.S, g = this.g, tm = S.tm;
    const tTop = this.secOf(-20), tBot = this.secOf(L.h + 20);
    const tickTop = tm.secToTick(tTop), tickBot = tm.secToTick(tBot);
    const bx = L.x0, bw = L.boardW;
    // rows: darker and lighter like a keyboard's keys
    g.fillStyle = "#262d32";
    g.fillRect(0, 0, L.w, L.h);
    for (let l = 0; l < 5; l++) {
      g.fillStyle = l % 2 ? "#323a40" : "#2c3439";
      g.fillRect(bx + l * L.laneW, 0, L.laneW, L.h);
    }
    g.fillStyle = "rgba(0,0,0,0.35)";
    for (let l = 0; l <= 5; l++) g.fillRect(Math.round(bx + l * L.laneW), 0, 1, L.h);
    // marker strip (bottom) and ruler (top)
    g.fillStyle = "#1d2226";
    g.fillRect(0, 0, bx, L.h);
    g.fillStyle = "#3a4349";
    g.fillRect(bx + bw, 0, L.w - bx - bw, L.h);
    this.drawWave(L);
    if (S.range) {
      const ya = this.yTick(S.range[0]), yb = this.yTick(S.range[1]);
      g.fillStyle = "rgba(255,154,60,0.12)";
      g.fillRect(bx, yb, bw, ya - yb);
      g.fillStyle = "rgba(255,154,60,0.9)";
      g.fillRect(4, yb, 6, ya - yb);
    }
    this.drawRollGrid(L, tickBot, tickTop);

    const t = track(S.chart, S.diff);
    for (const sp of t.sp) {
      if (sp.tick > tickTop || sp.tick + sp.len < tickBot) continue;
      const ya = this.yTick(sp.tick), yb = this.yTick(sp.tick + sp.len);
      g.fillStyle = "rgba(143,243,255,0.10)";
      g.fillRect(bx, yb, bw, ya - yb);
      g.fillStyle = "rgba(143,243,255,0.9)";
      g.fillRect(bx + bw, yb, 3, ya - yb);
    }
    const inSP = (tick) => t.sp.some((sp) => tick >= sp.tick && tick < sp.tick + sp.len);
    const taps = new Set(t.flags.filter((f) => f.lane === TAP).map((f) => f.tick));
    const forced = new Set(t.flags.filter((f) => f.lane === 5).map((f) => f.tick));
    const notes = t.notes;
    const maxLen = this.app.maxLen || 0;
    const i0 = lowerBound(notes, tickBot - maxLen);
    const i1 = lowerBound(notes, tickTop + 1);
    const res = S.chart.resolution || 192;
    const minPx = 12;
    const th = Math.max(8, Math.min(L.laneW * 0.62, 38));
    this.hits = [];
    for (let i = i0; i < i1; i++) {
      const n = notes[i];
      const y0 = this.yTick(n.tick);
      let y1 = n.len ? this.yTick(n.tick + n.len) : y0 - Math.max(minPx, Math.abs(this.yTick(n.tick + res / 4) - y0) * 0.9);
      if (y0 - y1 < minPx) y1 = y0 - minPx;
      const sel = S.sel.has(n), star = inSP(n.tick);
      if (n.lane === OPEN_LANE) {
        this.block(g, bx + 3, bx + bw - 3, y0, y1, star ? STAR : OPEN_COLOR, sel, 0.55);
        this.hits.push({ n, block: true, x0: bx, x1: bx + bw, y0, y1 });
      } else if (n.lane >= 0 && n.lane <= 4) {
        const cx = this.laneX(n.lane);
        this.block(g, cx - th / 2, cx + th / 2, y0, y1, star ? STAR : LANE_COLORS[n.lane], sel, 1, taps.has(n.tick), forced.has(n.tick));
        this.hits.push({ n, block: true, x0: cx - L.laneW / 2, x1: cx + L.laneW / 2, y0, y1 });
      }
    }
    this.drawRollKeys(L, notes);
    if (this.hover && !this.drag && this.hover.lane !== null) {
      const y0 = this.yTick(this.hover.tick), y1 = y0 - minPx;
      g.globalAlpha = 0.35;
      if (this.hover.lane === OPEN_LANE) this.block(g, bx + 3, bx + bw - 3, y0, y1, OPEN_COLOR, false, 0.55);
      else { const cx = this.laneX(this.hover.lane); this.block(g, cx - th / 2, cx + th / 2, y0, y1, LANE_COLORS[this.hover.lane], false, 1); }
      g.globalAlpha = 1;
    }
    if (this.drag && this.drag.type === "box") {
      const d = this.drag;
      g.fillStyle = "rgba(255,154,60,0.12)";
      g.strokeStyle = "rgba(255,170,90,0.9)";
      g.lineWidth = 1;
      const x = Math.min(d.x, d.x2), y = Math.min(d.y, d.y2), w = Math.abs(d.x2 - d.x), h = Math.abs(d.y2 - d.y);
      g.fillRect(x, y, w, h);
      g.strokeRect(x + 0.5, y + 0.5, w, h);
    }
  }

  drawRollGrid(L, tickBot, tickTop) {
    const g = this.g, S = this.S;
    const ms = this.app.measures;
    const bx = L.x0, bw = L.boardW;
    const step = this.app.snapStep();
    g.font = "600 11px 'Segoe UI', system-ui, sans-serif";
    g.fillStyle = "#c9d3d9";
    for (let i = Math.max(0, lowerBound(ms, tickBot) - 1); i < ms.length && ms[i].tick <= tickTop; i++) {
      const m = ms[i];
      const beatLen = m.len / m.num;
      const pxPerBeat = Math.abs(this.yTick(m.tick) - this.yTick(m.tick + beatLen));
      if (step && step < beatLen && (pxPerBeat * step) / beatLen > 7) {
        g.fillStyle = "rgba(0,0,0,0.22)";
        for (let tk = m.tick; tk < m.tick + m.len; tk += step) {
          if ((tk - m.tick) % beatLen === 0) continue;
          g.fillRect(bx, Math.round(this.yTick(tk)), bw, 1);
        }
      }
      for (let b = 0; b < m.num; b++) {
        const y = Math.round(this.yTick(m.tick + b * beatLen));
        if (y < -5 || y > L.h + 5) continue;
        g.fillStyle = b === 0 ? "rgba(0,0,0,0.75)" : "rgba(0,0,0,0.42)";
        g.fillRect(bx, y, bw, b === 0 ? 2 : 1);
        g.fillStyle = b === 0 ? "#9aa7af" : "#5d6a72";
        g.fillRect(bx + bw, y, b === 0 ? L.w - bx - bw : 6, 1);
        if (b === 0) {
          g.fillStyle = "#dfe6ea";
          this.text(String(i + 1), bx + bw + (L.w - bx - bw) / 2, y - 4, "left", "middle");
        }
      }
    }
    g.fillStyle = "#ffcf73";
    for (const p of S.tm.pts) {
      if (p.tick < tickBot || p.tick > tickTop || (p.tick === 0 && S.tm.pts.length === 1)) continue;
      const y = this.yTick(p.tick);
      g.fillRect(bx + bw, y, 6, 2);
      this.text(Math.round(p.bpm) + " BPM", bx + bw + 4, y - 4, "left", "bottom");
    }
    // sections: flags in the marker strip
    this.sectionHits = [];
    g.font = "600 11px 'Segoe UI', system-ui, sans-serif";
    for (const s of this.app.sections) {
      if (s.tick < tickBot - 4000 || s.tick > tickTop) continue;
      const y = Math.round(this.yTick(s.tick));
      g.fillStyle = "rgba(255,154,60,0.55)";
      g.fillRect(bx, y, bw, 1);
      g.fillStyle = "#ff9a3c";
      g.fillRect(2, y - 1, bx - 4, 3);
      const wpx = g.measureText(s.name).width + 14;
      g.fillStyle = "rgba(255,154,60,0.18)";
      g.fillRect(2, y - wpx, bx - 4, wpx);
      g.fillStyle = "#ffd2a8";
      this.text(s.name, 4, y - 6, "left", "middle");
      // hit box in highway space: the strip from y - w to y
      this.sectionHits.push({ s, x: 0, y: y - wpx / 2, w: bx, roll: true, h: wpx });
    }
  }

  drawRollKeys(L, notes) {
    const g = this.g, S = this.S;
    const y = L.strikeY;
    const now = performance.now();
    if (S.playing && this.lastTime !== null && S.time > this.lastTime) {
      const a = S.tm.secToTick(this.lastTime), b = S.tm.secToTick(S.time);
      for (let i = lowerBound(notes, a); i < notes.length && notes[i].tick <= b; i++) {
        if (notes[i].tick > a) this.flash[notes[i].lane === OPEN_LANE ? 5 : notes[i].lane] = now;
      }
    }
    this.lastTime = S.time;
    // what has played already is dimmed; a narrow key column at the far left lights up as notes pass
    const ky = L.h - L.keyW;
    g.fillStyle = "rgba(10,12,14,0.28)";
    g.fillRect(L.x0, y, L.boardW, ky - y);
    g.fillStyle = "#16191c";
    g.fillRect(L.x0, ky, L.boardW, L.keyW);
    for (let l = 0; l < 5; l++) {
      const cx = this.laneX(l);
      const age = now - this.flash[l];
      const lit = age < 160 ? 1 - age / 160 : 0;
      const kx = cx - L.laneW / 2 + 2, kw = L.laneW - 4;
      g.fillStyle = lit ? shade(LANE_COLORS[l], -0.1 + 0.3 * lit) : shade(LANE_COLORS[l], -0.55);
      g.fillRect(kx, ky + 3, kw, L.keyW - 6);
      g.fillStyle = LANE_COLORS[l];
      g.fillRect(kx, ky + 3, kw, 3);
    }
    g.fillStyle = "#ff9a3c";
    g.fillRect(L.x0, y - 1, L.boardW, 2);
    g.fillStyle = "#f1f4f6";
    g.font = "700 11px 'Segoe UI', system-ui, sans-serif";
    const names = ["G", "R", "Y", "B", "O"];
    for (let l = 0; l < 5; l++) this.text(names[l], this.laneX(l), ky + L.keyW / 2 + 1, "center", "middle");
  }

  block(g, xa, xb, y0, y1, color, sel, alpha = 1, tap = false, forced = false) {
    // a note block from y0 (its start) to y1 (its end), across xa..xb
    const x = Math.min(xa, xb), w = Math.abs(xb - xa), top = Math.min(y0, y1), h = Math.abs(y0 - y1);
    g.save();
    g.globalAlpha *= alpha;
    const grd = g.createLinearGradient(x, 0, x + w, 0);
    grd.addColorStop(0, shade(color, -0.25));
    grd.addColorStop(0.55, color);
    grd.addColorStop(1, shade(color, 0.28));
    g.fillStyle = grd;
    g.fillRect(x, top, w, h);
    g.fillStyle = shade(color, -0.55);
    g.fillRect(x, y0 - 3, w, 3);                       // the note's start: a darker edge
    g.strokeStyle = sel ? "#ffffff" : shade(color, -0.6);
    g.lineWidth = sel ? 2 : 1;
    g.strokeRect(x + 0.5, top + 0.5, w - 1, h - 1);
    if (tap) { g.fillStyle = "rgba(10,12,14,0.75)"; g.fillRect(x + w * 0.3, y0 - 8, w * 0.4, 4); }
    if (forced) { g.fillStyle = "rgba(255,255,255,0.85)"; g.fillRect(x + w - 4, y0 - 9, 3, 6); }
    if (sel) { g.fillStyle = "rgba(255,255,255,0.18)"; g.fillRect(x, top, w, h); }
    g.restore();
  }

  // ------------------------------------------------------------------ editing
  pos(e) {
    const rc = this.cv.getBoundingClientRect();
    const [x, y] = this.L ? this.fromScreen(e.clientX - rc.left, e.clientY - rc.top) : [e.clientX - rc.left, e.clientY - rc.top];
    return { x, y };
  }

  hitTest(x, y) {
    for (let i = this.hits.length - 1; i >= 0; i--) {
      const h = this.hits[i];
      if (h.block) {
        if (x >= h.x0 && x <= h.x1 && y >= h.y1 - 4 && y <= h.y0 + 2) return h;
      } else if (h.open) {
        if (x >= h.x0 && x <= h.x1 && Math.abs(y - h.y) <= 9) return h;
      } else if ((x - h.x) ** 2 + (y - h.y) ** 2 <= (h.r + 3) ** 2) return h;
    }
    return null;
  }

  atEnd(h, y) {
    // is y on the grab handle at the end of a note block? On a long block, its last quarter (8 to 14 px)
    if (!h || !h.block || h.n.lane === OPEN_LANE) return false;
    const len = h.y0 - h.y1, grab = len >= 32 ? Math.max(8, Math.min(14, len * 0.25)) : 4;  // short blocks: mostly a move handle
    return y <= h.y1 + grab && y >= h.y1 - 4;
  }

  onDown(e) {
    const S = this.S;
    if (!S.chart || !this.L) return;
    this.cv.focus();
    const { x, y } = this.pos(e);
    const h = this.hitTest(x, y);
    if (e.button === 2) {
      if (h) this.app.deleteNotes(S.sel.has(h.n) ? [...S.sel] : [h.n]);
      else {
        const sec = (this.sectionHits || []).find((s) => s.roll ? x >= s.x && x <= s.x + s.w && Math.abs(y - s.y) <= s.h / 2
          : x >= s.x && x <= s.x + s.w && Math.abs(y - s.y) < 12);
        if (sec) this.app.sectionMenu(sec.s);
      }
      return;
    }
    if (e.button !== 0) return;
    this.cv.setPointerCapture(e.pointerId);
    const lane = this.laneAtX(x);
    const tool = S.tool || "draw";
    if (h && tool === "erase") {
      this.app.deleteNotes(S.sel.has(h.n) ? [...S.sel] : [h.n]);
      this.drag = { type: "erase" };
      return;
    }
    if (this.atEnd(h, y) || (h && e.altKey && this.roll)) {
      // the end of a note block: drag to set the sustain
      if (!S.sel.has(h.n)) S.sel = new Set([h.n]);
      this.drag = { type: "sustain", n: h.n, snapshot: this.app.snapshot(), orig: new Map([...S.sel].map((n) => [n, n.len || 0])),
                    startTick: this.tickAtY(y, false), moved: false };
      this.app.selectionChanged();
      return;
    }
    if (h) {
      if (e.shiftKey || e.ctrlKey) {
        if (S.sel.has(h.n)) S.sel.delete(h.n); else S.sel.add(h.n);
      } else if (!S.sel.has(h.n)) {
        S.sel = new Set([h.n]);
      }
      S.range = null;
      this.drag = { type: "move", x, y, startTick: this.tickAtY(y), startLane: lane ?? h.n.lane, moved: false };
      this.app.selectionChanged();
    } else if (lane !== null) {
      this.drag = { type: tool === "select" || tool === "erase" ? "box" : "press", x, y, x2: x, y2: y,
                    add: e.shiftKey || e.ctrlKey, tick: this.tickAtY(y), lane: e.altKey ? OPEN_LANE : lane, tool };
    } else if (x < this.L.x0) {
      const tk = this.tickAtY(y);
      this.drag = { type: "range", a: tk, x, y };
    } else {
      this.drag = { type: "scrub", y, time0: S.time };
    }
    this.app.redraw();
  }

  onMove(e) {
    const S = this.S;
    if (!S.chart || !this.L) return;
    const { x, y } = this.pos(e);
    const lane = this.laneAtX(x);
    this.hover = lane === null || (S.tool && S.tool !== "draw") ? null : { tick: this.tickAtY(y), lane: e.altKey ? OPEN_LANE : lane };
    const d = this.drag;
    if (!d) {
      const h = this.hitTest(x, y);
      const atEnd = this.atEnd(h, y);
      this.cv.style.cursor = S.tool === "erase" ? "not-allowed" : atEnd ? (this.roll ? "ew-resize" : "ns-resize") : h ? "move" : "crosshair";
    }
    if (d) {
      if (d.type === "press" && Math.hypot(x - d.x, y - d.y) > 5) d.type = "box";
      if (d.type === "box") {
        d.x2 = x; d.y2 = y;
        const x0 = Math.min(d.x, x), x1 = Math.max(d.x, x), y0 = Math.min(d.y, y), y1 = Math.max(d.y, y);
        const inBox = this.hits.filter((h) => (h.open ? h.x1 >= x0 && h.x0 <= x1 : h.x >= x0 && h.x <= x1) && h.y >= y0 && h.y <= y1)
          .map((h) => h.n);
        S.sel = new Set(d.add ? [...(d.base || (d.base = [...S.sel])), ...inBox] : inBox);
        S.range = null;
        this.app.selectionChanged();
      } else if (d.type === "move") {
        const step = this.app.snapStep() || 1;
        const dt = Math.round((this.tickAtY(y, false) - d.startTick) / step) * step;
        let dl = (lane ?? d.startLane) - d.startLane;
        if (!d.moved && (dt !== 0 || dl !== 0)) {
          d.moved = true;
          d.snapshot = this.app.snapshot();
          d.orig = new Map([...S.sel].map((n) => [n, { tick: n.tick, lane: n.lane }]));
          if (instrument() === "Drums") {       // a cymbal's marker moves with its pad
            const t = track(S.chart, S.diff);
            d.cym = new Map();
            for (const n of d.orig.keys()) {
              const m = n.lane >= 2 && n.lane <= 4 && t.notes.find((x) => x.tick === n.tick && x.lane === n.lane + CYMBAL);
              if (m) d.cym.set(n, m);
            }
          }
        }
        if (d.moved) {
          const frets = [...d.orig.values()].filter((o) => o.lane !== OPEN_LANE).map((o) => o.lane);
          if (frets.length) dl = Math.max(-Math.min(...frets), Math.min(4 - Math.max(...frets), dl));
          const minTick = Math.min(...[...d.orig.values()].map((o) => o.tick));
          const dtc = Math.max(-minTick, dt);
          for (const [n, o] of d.orig) {
            n.tick = o.tick + dtc;
            if (o.lane !== OPEN_LANE) n.lane = o.lane + dl;
          }
          if (d.cym) for (const [n, m] of d.cym) { m.tick = n.tick; m.lane = n.lane >= 2 ? n.lane + CYMBAL : 127; }
          d.dt = dtc;
          this.app.liveMove();
        }
      } else if (d.type === "sustain") {
        const step = this.app.snapStep() || 1;
        const dt = Math.round((this.tickAtY(y, false) - d.startTick) / step) * step;
        if (dt !== 0) d.moved = true;
        for (const [n, len0] of d.orig) n.len = Math.max(0, len0 + dt);
      } else if (d.type === "erase") {
        const h = this.hitTest(x, y);
        if (h) this.app.deleteNotes([h.n]);
      } else if (d.type === "range") {
        const b = this.tickAtY(y);
        this.app.selectRange(Math.min(d.a, b), Math.max(d.a, b));
      } else if (d.type === "scrub") {
        this.app.seek(d.time0 + (y - d.y) / S.pps);
      }
    }
    this.app.redraw();
  }

  onUp(e) {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    const S = this.S;
    if (d.type === "press") {
      if (S.sel.size && !d.add) {
        S.sel = new Set();
        S.range = null;
        this.app.selectionChanged();
      } else {
        this.app.toggleNote(d.tick, d.lane, true);
      }
    } else if (d.type === "move" && d.moved) {
      if (d.cym) {                              // kick and red can't be cymbals: drop those markers
        const t = track(S.chart, S.diff);
        t.notes = t.notes.filter((x) => x.lane !== 127);
      }
      this.app.commitMove(d.snapshot, d.orig, d.dt || 0);
    } else if (d.type === "sustain" && d.moved) {
      this.app.commitEdit(d.snapshot);
    } else if (d.type === "box" && d.x2 === d.x && d.y2 === d.y && !d.add) {
      S.sel = new Set();
      S.range = null;
      this.app.selectionChanged();
    } else if (d.type === "range" && S.range && S.range[1] - S.range[0] < 2) {
      S.range = null;
      this.app.selectionChanged();
    }
    this.app.redraw();
  }

  onDouble(e) {
    const { x, y } = this.pos(e);
    if (x < this.L.x0 - 10) this.app.addSectionAt(this.tickAtY(y));
  }

  onWheel(e) {
    e.preventDefault();
    const S = this.S;
    if (!S.chart) return;
    if (e.ctrlKey) {
      this.app.setZoom(S.pps * Math.exp(-e.deltaY * 0.0015));
    } else {
      const k = (e.shiftKey ? 4 : 1) * (this.roll ? -1 : 1);
      this.app.seek(S.time - (e.deltaY / S.pps) * 0.9 * k);
    }
  }
}
