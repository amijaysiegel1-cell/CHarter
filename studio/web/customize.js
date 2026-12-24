// Customize Clone Hero: color profiles (notes, fret buttons, held notes, flames, Star Power), highways (still
// and animated), song highways from album covers, and CHarter's song-list icon. Everything is saved where
// Clone Hero looks for it (Documents\Clone Hero\Custom, or the song's own folder); see qc/custom.py.
import { api, imageURL } from "./backend.js";

const $ = (s, r = document) => r.querySelector(s);
const LANES = ["green", "red", "yellow", "blue", "orange"];
const LANE_LABEL = ["Green", "Red", "Yellow", "Blue", "Orange", "Open"];

// ---------------------------------------------------------------- color helpers
const hexRgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const rgbHex = (r, g, b) => "#" + [r, g, b].map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("").toUpperCase();
const mix = (h, to, t) => { const a = hexRgb(h), b = hexRgb(to); return rgbHex(...a.map((v, i) => v + (b[i] - v) * t)); };
const lighten = (h, t) => mix(h, "#FFFFFF", t);
const darken = (h, t) => mix(h, "#000000", t);
const rgba = (h, a) => { const [r, g, b] = hexRgb(h); return `rgba(${r},${g},${b},${a})`; };

// Presets: [green, red, yellow, blue, orange, open], Star Power, hit flame
const PRESETS = {
  "Clone Hero": null,
  "CHarter": [["#35D46F", "#FF4F63", "#FFD23B", "#3FA9FF", "#FF9A3C", "#B45CFF"], "#5CF2FF", "#FFB76D"],
  "Neon": [["#39FF14", "#FF2079", "#FFE700", "#00E5FF", "#FF6F00", "#B026FF"], "#00FFF0", "#FF5EE1"],
  "Pastel": [["#9BE7A8", "#F7A1A8", "#FBE7A1", "#A1C8F7", "#F7C8A1", "#D6A1F7"], "#BFF5FF", "#FFE0C2"],
  "Colorblind-safe": [["#009E73", "#D55E00", "#F0E442", "#0072B2", "#E69F00", "#CC79A7"], "#56B4E9", "#E69F00"],
  "Fire & Ice": [["#7CF7FF", "#FF3B1F", "#FFC300", "#2F7BFF", "#FF7A00", "#C9F3FF"], "#A8F0FF", "#FF5A1F"],
  "Monochrome": [["#F2F2F2", "#D0D0D0", "#B0B0B0", "#909090", "#707070", "#FFFFFF"], "#7FE9FF", "#FFFFFF"],
  "Gold & Black": [["#FFE08A", "#FFC94D", "#F5B700", "#D99A00", "#B37A00", "#FFF1C1"], "#FFFFFF", "#FFD24D"],
};

const HIGHWAY_STYLES = {
  wood: "Fretboard (wood)", carbon: "Carbon fiber", neon: "Neon grid", gradient: "Gradient", stars: "Starfield",
  solid: "Solid color", cover: "Album art", image: "Your image",
};

// ---------------------------------------------------------------- the color profile model
class Profile {
  constructor(colors) { this.c = JSON.parse(JSON.stringify(colors)); }
  get(sec, k) { return (this.c[sec] || {})[k] || "#FFFFFF"; }
  set(sec, k, v) { (this.c[sec] = this.c[sec] || {})[k] = v.toUpperCase(); }
  lane(i, kind) {                                    // i: 0..4 lanes, 5 = open
    const l = LANES[i];
    if (i === 5) return this.get("guitar", { note: "note_open", button: "note_open", light: "striker_head_light_open", held: "sustain_open" }[kind]);
    return this.get("guitar", { note: `note_${l}`, button: `striker_cover_${l}`, light: `striker_head_light_${l}`, held: `sustain_${l}` }[kind]);
  }
  setLane(i, kind, v) {
    const g = (k, val = v) => this.set("guitar", k, val);
    if (i === 5) {
      if (kind === "note") { g("note_open"); g("note_anim_open", lighten(v, 0.6)); this.set("other", "striker_hit_flame_open", v); }
      if (kind === "light") g("striker_head_light_open");
      if (kind === "held") g("sustain_open");
      return;
    }
    const l = LANES[i];
    if (kind === "note") { g(`note_${l}`); g(`note_anim_${l}`, lighten(v, 0.35)); }
    if (kind === "button") { g(`striker_cover_${l}`); g(`striker_head_cover_${l}`); }
    if (kind === "light") g(`striker_head_light_${l}`);
    if (kind === "held") g(`sustain_${l}`);
  }
  base() { return this.get("guitar", "striker_base_green"); }
  setBase(v) { LANES.forEach((l) => this.set("guitar", `striker_base_${l}`, v)); }
  sp() { return this.get("guitar", "note_sp_phrase"); }
  setSP(v) {
    ["note_sp_active", "note_sp_phrase_active", "note_sp_phrase", "sustain_sp_active", "sustain_sp_phrase_active", "sustain_sp_phrase"]
      .forEach((k) => this.set("guitar", k, v));
    ["note_anim_sp_active", "note_anim_sp_phrase"].forEach((k) => this.set("guitar", k, lighten(v, 0.3)));
    this.set("other", "general_sp", v);
    this.set("other", "combo_sp_active", darken(v, 0.2));
    this.set("other", "sp_bar_arrow", lighten(v, 0.5));
    this.set("other", "sp_gain_lightning", darken(v, 0.15));
    this.set("other", "striker_hit_flame_sp_active", v);
    this.set("other", "striker_hit_particles_sp_active", v);
  }
  flame() { return this.get("other", "striker_hit_flame"); }
  setFlame(v) { this.set("other", "striker_hit_flame", v); this.set("other", "striker_hit_particles", darken(v, 0.1)); this.set("other", "striker_hold_spark", mix(v, "#FF0000", 0.4)); }
  applyPreset(p) {
    const [lanes, sp, flame] = p;
    lanes.forEach((c, i) => { this.setLane(i, "note", c); this.setLane(i, "held", c); if (i < 5) { this.setLane(i, "button", c); this.setLane(i, "light", lighten(c, 0.15)); } else this.setLane(5, "light", c); });
    this.setSP(sp);
    this.setFlame(flame);
  }
  matchDrums() {                                     // drums follow the guitar lanes: red, yellow, blue, green; kick = orange
    for (const l of ["green", "red", "yellow", "blue"]) {
      const n = this.get("guitar", `note_${l}`), b = this.get("guitar", `striker_cover_${l}`), lt = this.get("guitar", `striker_head_light_${l}`);
      this.set("drums", `tom_${l}`, n); this.set("drums", `tom_anim_${l}`, lighten(n, 0.3));
      this.set("drums", `cym_${l}`, lighten(n, 0.12)); this.set("drums", `cym_anim_${l}`, lighten(n, 0.4));
      this.set("drums", `drums_striker_cover_${l}`, b); this.set("drums", `drums_striker_head_cover_${l}`, b);
      this.set("drums", `drums_striker_head_light_${l}`, lt);
      this.set("drums", `drums_striker_base_${l}`, this.base());
    }
    const k = this.get("guitar", "note_orange");
    this.set("drums", "note_kick", k); this.set("drums", "note_anim_kick", lighten(k, 0.4));
    this.set("other", "striker_hit_flame_kick", k);
    const sp = this.sp();
    ["tom_sp_active", "tom_sp_phrase", "tom_sp_phrase_active", "cym_sp_active", "cym_sp_phrase", "cym_sp_phrase_active"].forEach((x) => this.set("drums", x, sp));
  }
}

// ---------------------------------------------------------------- a small perspective highway preview
class Preview {
  constructor(canvas) {
    this.cv = canvas; this.g = canvas.getContext("2d");
    this.prof = null; this.tex = null; this.t0 = performance.now(); this.raf = 0; this.notes = this.makeNotes();
  }
  makeNotes() {
    const out = [];
    const pat = [0, 1, 2, 1, 3, 2, 4, 5, 0, 2, 1, 3, 4, 3, 2, 0];
    for (let i = 0; i < 32; i++) out.push({ beat: i * 0.5, lane: pat[i % pat.length], sp: i % 16 >= 12 && i % 16 <= 13, sus: i % 8 === 6 ? 1.2 : 0 });
    return out;
  }
  start() { const f = () => { this.draw(); this.raf = requestAnimationFrame(f); }; cancelAnimationFrame(this.raf); this.raf = requestAnimationFrame(f); }
  stop() { cancelAnimationFrame(this.raf); this.raf = 0; }
  geo(z) {                                           // z 0 = strike line, 1 = far end -> y, half width
    const W = this.cv.width, H = this.cv.height, k = 2.4, s = 1 / (1 + k * z), sF = 1 / (1 + k);
    const f = (s - sF) / (1 - sF);
    return { y: H * 0.06 + (H * 0.86 - H * 0.06) * f, hw: W * (0.13 + (0.43 - 0.13) * f) };
  }
  zOfY(y) {
    const H = this.cv.height, k = 2.4, sF = 1 / (1 + k);
    const f = (y - H * 0.06) / (H * 0.8), s = sF + f * (1 - sF);
    return (1 / s - 1) / k;
  }
  draw() {
    const g = this.g, W = this.cv.width, H = this.cv.height, p = this.prof;
    const t = (performance.now() - this.t0) / 1000, speed = 0.55, cx = W / 2;
    g.fillStyle = "#0b0d10"; g.fillRect(0, 0, W, H);
    if (this.bg && this.bg.width) {                 // a background picture, cropped to the preview's shape
      const s = Math.max(W / this.bg.width, H / this.bg.height), bw = this.bg.width * s, bh = this.bg.height * s;
      g.drawImage(this.bg, (W - bw) / 2, (H - bh) / 2, bw, bh);
    }
    // highway surface: the texture, row by row in perspective, scrolling toward the player
    const top = this.geo(1), bot = this.geo(0);
    if (this.tex && this.tex.width) {
      const th = this.tex.height, tw = this.tex.width;
      for (let y = Math.floor(top.y); y < bot.y; y += 2) {
        const z = this.zOfY(y), { hw } = this.geo(z);
        const v = ((z * 1.6 + t * speed * 0.8) % 1 + 1) % 1;
        g.drawImage(this.tex, 0, Math.floor((1 - v) * (th - 1)), tw, 1, cx - hw, y, hw * 2, 2.5);
      }
    } else {
      g.fillStyle = "#15191d";
      g.beginPath(); g.moveTo(cx - top.hw, top.y); g.lineTo(cx + top.hw, top.y); g.lineTo(cx + bot.hw, bot.y); g.lineTo(cx - bot.hw, bot.y); g.fill();
      g.strokeStyle = "rgba(255,255,255,.08)";
      for (let i = 1; i < 5; i++) { g.beginPath(); g.moveTo(cx - top.hw + top.hw * 2 * i / 5, top.y); g.lineTo(cx - bot.hw + bot.hw * 2 * i / 5, bot.y); g.stroke(); }
    }
    // fade the far end
    const fog = g.createLinearGradient(0, top.y, 0, top.y + H * 0.25);
    fog.addColorStop(0, "#0b0d10"); fog.addColorStop(1, "rgba(11,13,16,0)");
    g.fillStyle = fog; g.fillRect(0, top.y - 2, W, H * 0.25);
    if (!p) return;
    const laneX = (lane, z) => { const { hw } = this.geo(z); return cx - hw + hw * 2 * (lane + 0.5) / 5; };
    const beatNow = t * 2.2, view = 4.5;
    const hits = [];
    // held notes first (under the gems)
    for (const n of this.notes) {
      for (const rep of [0, 16]) {
        const b = n.beat + rep - (beatNow % 16);
        if (!n.sus || n.lane === 5) continue;
        const z0 = Math.max(0, b / view), z1 = Math.min(1, (b + n.sus) / view);
        if (z1 <= 0 || z0 >= 1) continue;
        const a = this.geo(z0), c = this.geo(z1), col = n.sp ? p.sp() : p.lane(n.lane, "held");
        const w0 = a.hw * 0.07, w1 = c.hw * 0.07, x0 = laneX(n.lane, z0), x1 = laneX(n.lane, z1);
        g.fillStyle = rgba(col, 0.85);
        g.beginPath(); g.moveTo(x0 - w0, a.y); g.lineTo(x1 - w1, c.y); g.lineTo(x1 + w1, c.y); g.lineTo(x0 + w0, a.y); g.fill();
      }
    }
    // strikers (the fret buttons)
    const pressed = new Set();
    for (const n of this.notes) for (const rep of [0, 16]) { const b = n.beat + rep - (beatNow % 16); if (b > -0.25 && b < 0.08) { pressed.add(n.lane); if (b < 0.02) hits.push(n); } }
    for (let i = 0; i < 5; i++) {
      const x = laneX(i, 0), r = bot.hw / 5 * 0.42, y = bot.y;
      g.fillStyle = p.base(); g.beginPath(); g.ellipse(x, y + 4, r * 1.05, r * 0.5, 0, 0, Math.PI * 2); g.fill();
      g.fillStyle = darken(p.lane(i, "button"), 0.25); g.beginPath(); g.ellipse(x, y, r, r * 0.48, 0, 0, Math.PI * 2); g.fill();
      g.fillStyle = pressed.has(i) ? p.lane(i, "light") : p.lane(i, "button");
      g.beginPath(); g.ellipse(x, y - 3, r * 0.72, r * 0.32, 0, 0, Math.PI * 2); g.fill();
      if (pressed.has(i)) { g.fillStyle = rgba(p.lane(i, "light"), 0.35); g.beginPath(); g.ellipse(x, y - 3, r * 1.4, r * 0.7, 0, 0, Math.PI * 2); g.fill(); }
    }
    // gems
    const list = [];
    for (const n of this.notes) for (const rep of [0, 16]) { const b = n.beat + rep - (beatNow % 16); if (b >= 0 && b < view) list.push([b / view, n]); }
    list.sort((a, b) => b[0] - a[0]);
    for (const [z, n] of list) {
      const { y, hw } = this.geo(z), col = n.sp ? p.sp() : p.lane(n.lane, "note");
      if (n.lane === 5) {                              // open note: a bar across the highway
        g.fillStyle = col; g.fillRect(cx - hw * 0.92, y - hw * 0.025, hw * 1.84, hw * 0.05);
        continue;
      }
      const x = laneX(n.lane, z), r = hw / 5 * 0.4;
      g.fillStyle = "#111"; g.beginPath(); g.ellipse(x, y + r * 0.12, r * 1.02, r * 0.5, 0, 0, Math.PI * 2); g.fill();
      g.fillStyle = col; g.beginPath(); g.ellipse(x, y, r, r * 0.45, 0, 0, Math.PI * 2); g.fill();
      g.fillStyle = "rgba(255,255,255,.85)"; g.beginPath(); g.ellipse(x, y - r * 0.05, r * 0.42, r * 0.16, 0, 0, Math.PI * 2); g.fill();
    }
    // hit flames
    for (const n of hits) {
      const x = n.lane === 5 ? cx : laneX(n.lane, 0), y = bot.y - 10, fc = n.sp ? p.sp() : n.lane === 5 ? p.get("other", "striker_hit_flame_open") : p.flame();
      const gr = g.createRadialGradient(x, y, 2, x, y - 12, bot.hw / 5);
      gr.addColorStop(0, rgba(lighten(fc, 0.5), 0.95)); gr.addColorStop(1, rgba(fc, 0));
      g.fillStyle = gr; g.beginPath(); g.ellipse(x, y - 10, bot.hw / 7, bot.hw / 4, 0, 0, Math.PI * 2); g.fill();
    }
  }
}

// ---------------------------------------------------------------- highway designer (512 x 1024, seamless top to bottom)
function rng(seed) { let s = seed >>> 0 || 1; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

function drawHighway(cv, o, img, t = 0) {
  const W = 512, H = 1024, g = cv.getContext("2d");
  cv.width = W; cv.height = H;
  const a = o.colorA, b = o.colorB, r = rng(o.seed || 7);
  g.save();
  if (o.style === "wood") {
    g.fillStyle = darken(a, 0.35); g.fillRect(0, 0, W, H);
    for (let i = 0; i < 220; i++) {                    // grain: long wavy strands, wrapped top/bottom
      const x = r() * W, w = 1 + r() * 3, col = r() < 0.5 ? lighten(a, 0.1 + r() * 0.15) : darken(a, 0.45 + r() * 0.2);
      g.strokeStyle = rgba(col, 0.35 + r() * 0.3); g.lineWidth = w; g.beginPath();
      const amp = 2 + r() * 6, ph = r() * 6.28;
      for (let y = -4; y <= H + 4; y += 8) g.lineTo(x + Math.sin(y / H * 6.283 * 2 + ph) * amp, y);
      g.stroke();
    }
    for (let y = 0; y < H; y += H / 4) {               // frets (metal bars)
      const gr = g.createLinearGradient(0, y - 5, 0, y + 5);
      gr.addColorStop(0, "rgba(0,0,0,0)"); gr.addColorStop(0.45, rgba(b, 0.9)); gr.addColorStop(0.55, "#FFFFFF"); gr.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = gr; g.fillRect(0, y - 5, W, 10);
    }
  } else if (o.style === "carbon") {
    g.fillStyle = "#0d0f12"; g.fillRect(0, 0, W, H);
    const s = 16;
    for (let y = 0; y < H; y += s) for (let x = 0; x < W; x += s) {
      const on = ((x / s + y / s) % 2) === 0, gr = g.createLinearGradient(x, y, x + (on ? s : 0), y + (on ? 0 : s));
      gr.addColorStop(0, darken(a, 0.85)); gr.addColorStop(0.5, darken(a, 0.55)); gr.addColorStop(1, darken(a, 0.85));
      g.fillStyle = gr; g.fillRect(x + 1, y + 1, s - 2, s - 2);
    }
  } else if (o.style === "neon") {
    g.fillStyle = darken(b, 0.88); g.fillRect(0, 0, W, H);
    const pulse = 0.65 + 0.35 * Math.sin(t * 6.283);
    g.shadowColor = a; g.shadowBlur = 14 * pulse; g.strokeStyle = rgba(a, 0.55 * pulse + 0.2); g.lineWidth = 2;
    for (let y = 0; y < H; y += 64) { g.beginPath(); g.moveTo(0, y); g.lineTo(W, y); g.stroke(); }
    for (let x = 0; x <= W; x += 64) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); }
    g.shadowBlur = 0;
  } else if (o.style === "gradient") {
    const gr = g.createLinearGradient(0, 0, W, 0);
    gr.addColorStop(0, darken(a, 0.5)); gr.addColorStop(0.5, darken(b, 0.45)); gr.addColorStop(1, darken(a, 0.5));
    g.fillStyle = gr; g.fillRect(0, 0, W, H);
  } else if (o.style === "stars") {
    g.fillStyle = darken(b, 0.9); g.fillRect(0, 0, W, H);
    for (let i = 0; i < 420; i++) {
      const x = r() * W, y = r() * H, s = r() * 1.8 + 0.3, tw = 0.5 + 0.5 * Math.sin(t * 6.283 + i);
      g.fillStyle = rgba(r() < 0.2 ? a : "#FFFFFF", (0.35 + 0.65 * r()) * (0.6 + 0.4 * tw));
      g.beginPath(); g.arc(x, y, s, 0, 6.283); g.fill();
    }
  } else if (o.style === "solid") {
    g.fillStyle = darken(a, 0.6); g.fillRect(0, 0, W, H);
  } else if ((o.style === "cover" || o.style === "image") && img) {
    const s = Math.max(W / img.width, H / img.height), w = img.width * s, h = img.height * s;
    g.filter = `blur(${o.blur}px)`;
    // mirrored above and below so the blur stays seamless where Clone Hero repeats the image
    g.drawImage(img, (W - w) / 2, (H - h) / 2, w, h);
    g.save(); g.translate(0, (H - h) / 2); g.scale(1, -1); g.drawImage(img, (W - w) / 2, 0, w, h); g.restore();
    g.save(); g.translate(0, (H - h) / 2 + 2 * h); g.scale(1, -1); g.drawImage(img, (W - w) / 2, 0, w, h); g.restore();
    g.filter = "none";
  } else {
    g.fillStyle = "#15191d"; g.fillRect(0, 0, W, H);
  }
  g.restore();
  // tint, brightness and the edge shade
  if (o.tint > 0) { g.globalCompositeOperation = "color"; g.fillStyle = rgba(o.tintColor, o.tint); g.fillRect(0, 0, W, H); g.globalCompositeOperation = "source-over"; }
  if (o.brightness !== 1) {
    if (o.brightness < 1) { g.fillStyle = `rgba(0,0,0,${1 - o.brightness})`; g.fillRect(0, 0, W, H); }
    else { g.globalCompositeOperation = "screen"; g.fillStyle = `rgba(255,255,255,${(o.brightness - 1) * 0.6})`; g.fillRect(0, 0, W, H); g.globalCompositeOperation = "source-over"; }
  }
  const edge = g.createLinearGradient(0, 0, W, 0);
  edge.addColorStop(0, "rgba(0,0,0,.45)"); edge.addColorStop(0.15, "rgba(0,0,0,0)"); edge.addColorStop(0.85, "rgba(0,0,0,0)"); edge.addColorStop(1, "rgba(0,0,0,.45)");
  g.fillStyle = edge; g.fillRect(0, 0, W, H);
  if (o.lanes !== "none") {
    g.fillStyle = rgba(o.laneColor, o.lanes === "strong" ? 0.45 : 0.16);
    for (let i = 1; i < 5; i++) g.fillRect(Math.round(W * i / 5) - (o.lanes === "strong" ? 2 : 1), 0, o.lanes === "strong" ? 4 : 2, H);
  }
  if (o.beats) { g.fillStyle = "rgba(255,255,255,.08)"; for (let y = 0; y < H; y += H / 4) g.fillRect(0, y, W, 3); }
  if (o.rails) {
    const pulse = o.animate === "pulse" ? 0.6 + 0.4 * Math.sin(t * 6.283) : 1;
    g.fillStyle = rgba(o.railColor, 0.9 * pulse); g.fillRect(0, 0, 8, H); g.fillRect(W - 8, 0, 8, H);
  }
  if (o.animate === "shimmer") {                       // a soft band of light moving down the board
    const y = (t % 1) * H, gr = g.createLinearGradient(0, y - 160, 0, y + 160);
    gr.addColorStop(0, "rgba(255,255,255,0)"); gr.addColorStop(0.5, "rgba(255,255,255,.12)"); gr.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = gr; g.fillRect(0, y - 160, W, 320); g.fillRect(0, y - 160 - H, W, 320);
  }
}

// ---------------------------------------------------------------- the dialog
const S = { info: null, prof: null, preview: null, hw: null, hwImg: null, tab: "colors", toast: () => {} };

function html() {
  return `
  <div class="cust-head">
    <h2>Customize Clone Hero</h2>
    <div class="tabs cust-tabs">
      <button data-ct="colors" class="on">Notes &amp; buttons</button>
      <button data-ct="highway">Highway</button>
      <button data-ct="song">Song highways</button>
      <button data-ct="bg">Background</button>
      <button data-ct="icon">Song icon</button>
    </div>
  </div>
  <div class="cust-body">
    <div class="cust-left">
      <section data-cp="colors">
        <div class="cust-row">
          <label class="pfield-l">Profile <select id="cuProfile"></select></label>
          <label class="pfield-l grow">Name <input id="cuName" type="text" value="CHarter" spellcheck="false"></label>
        </div>
        <div class="cust-presets" id="cuPresets"></div>
        <div class="cust-presets"><button class="btn small ghost" id="cuFromCover">Colors from an album cover…</button><select id="cuCoverPick" hidden></select></div>
        <table class="cust-grid"><thead><tr><th></th>${LANE_LABEL.map((l) => `<th>${l}</th>`).join("")}</tr></thead><tbody id="cuLanes"></tbody></table>
        <div class="cust-row cust-extras">
          <label>Button rims <input type="color" id="cuBase"></label>
          <label>Star Power <input type="color" id="cuSP"></label>
          <label>Hit flames <input type="color" id="cuFlame"></label>
          <label class="chk"><input type="checkbox" id="cuDrums" checked> Drums match these colors</label>
        </div>
        <details class="cust-all"><summary>Every color setting (${"advanced"})</summary><div id="cuAll"></div></details>
        <p class="ask-text">Saved to Custom\\Colors. In Clone Hero, restart it, press Start on your profile, then pick <b>Color Profile</b>. Clone Hero can't swap the shape of notes or buttons, only their colors.</p>
        <div class="cust-actions"><span class="grow"></span><button class="btn primary" id="cuSaveColors">Save color profile</button></div>
      </section>
      <section data-cp="highway" hidden>
        <div class="cust-row">
          <label class="pfield-l">Style <select id="hwStyle">${Object.entries(HIGHWAY_STYLES).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select></label>
          <label class="pfield-l" id="hwCoverL" hidden>Song <select id="hwCover"></select></label>
          <label class="pfield-l" id="hwFileL" hidden>Image <input type="file" id="hwFile" accept="image/*"></label>
        </div>
        <div class="cust-row cust-extras">
          <label>Main color <input type="color" id="hwA" value="#8a5a2b"></label>
          <label>Second color <input type="color" id="hwB" value="#c9c9c9"></label>
          <label>Tint <input type="color" id="hwTintC" value="#ff9a3c"></label>
          <label class="sl">Tint amount <input type="range" id="hwTint" min="0" max="0.8" step="0.05" value="0"></label>
          <label class="sl">Brightness <input type="range" id="hwBright" min="0.3" max="1.4" step="0.05" value="0.8"></label>
          <label class="sl" id="hwBlurL">Blur <input type="range" id="hwBlur" min="0" max="24" step="1" value="6"></label>
        </div>
        <div class="cust-row cust-extras">
          <label class="pfield-l">Lane lines <select id="hwLanes"><option value="soft">Soft</option><option value="strong">Strong</option><option value="none">None</option></select></label>
          <label>Lines <input type="color" id="hwLaneC" value="#ffffff"></label>
          <label class="chk"><input type="checkbox" id="hwRails" checked> Side rails</label>
          <label>Rails <input type="color" id="hwRailC" value="#ff9a3c"></label>
          <label class="chk"><input type="checkbox" id="hwBeats" checked> Beat lines</label>
          <button class="btn small ghost" id="hwShuffle" title="A new random pattern (wood, stars)">Shuffle</button>
        </div>
        <div class="cust-row cust-extras">
          <label class="pfield-l">Motion <select id="hwAnim"><option value="none">None (still image)</option><option value="pulse">Pulsing glow (animated)</option><option value="shimmer">Shimmer (animated)</option></select></label>
          <label class="pfield-l grow">Name <input id="hwName" type="text" value="CHarter Fretboard" spellcheck="false"></label>
        </div>
        <p class="ask-text" id="hwNote">Saved to Custom\\Highways (512 x 1024, the size Clone Hero recommends). Animated ones are recorded as a VP8 video loop into Custom\\Video Highways. Restart Clone Hero, then pick it under your profile's <b>Highway</b>.</p>
        <div class="cust-actions"><span class="grow"></span><button class="btn primary" id="hwSave">Save highway</button></div>
      </section>
      <section data-cp="song" hidden>
        <p class="ask-text">Each auto chart can carry its own highway made from its album cover. Clone Hero uses it when <b>Settings › Gameplay › Song Highways</b> is on, and puts your profile's highway back for songs without one. New charts get one automatically in the style chosen here.</p>
        <div class="cust-row">
          <label class="pfield-l">Style <select id="shStyle"><option value="cover-lanes">Cover with lanes</option><option value="cover">Cover only</option><option value="glass">Frosted glass</option><option value="dark">Dark</option></select></label>
          <label class="pfield-l grow">Preview with <select id="shSong"></select></label>
        </div>
        <p class="ask-text" id="shCount"></p>
        <div class="cust-actions">
          <button class="btn ghost danger-text" id="shRemove">Remove them all</button>
          <span class="grow"></span>
          <button class="btn ghost" id="shOne">Make for this song</button>
          <button class="btn primary" id="shAll">Make for every auto chart</button>
        </div>
      </section>
      <section data-cp="bg" hidden>
        <div class="cust-row">
          <label class="pfield-l">Style <select id="bgStyle">
            <option value="cover">Album cover, blurred</option>
            <option value="wall">Album wall (your auto charts)</option>
            <option value="gradient">Gradient</option>
            <option value="stars">Night sky</option>
            <option value="image">Your own picture</option></select></label>
          <label class="pfield-l" id="bgCoverL">Song <select id="bgCover"></select></label>
          <label class="pfield-l" id="bgFileL" hidden>Picture <input type="file" id="bgFile" accept="image/*"></label>
        </div>
        <div class="cust-row cust-extras">
          <label id="bgAL">Main color <input type="color" id="bgA" value="#1d2b64"></label>
          <label id="bgBL">Second color <input type="color" id="bgB" value="#f8a03c"></label>
          <label class="sl" id="bgBlurL">Blur <input type="range" id="bgBlur" min="0" max="40" step="1" value="18"></label>
          <label class="sl">Brightness <input type="range" id="bgBright" min="0.2" max="1.2" step="0.05" value="0.55"></label>
          <label class="chk"><input type="checkbox" id="bgVignette" checked> Darker edges</label>
          <button class="btn small ghost" id="bgShuffle" title="A new random arrangement (album wall, night sky)">Shuffle</button>
        </div>
        <div class="cust-row"><label class="pfield-l grow">Name <input id="bgName" type="text" value="CHarter Background" spellcheck="false"></label></div>
        <p class="ask-text">The picture behind the highway, 1920 x 1080. Saved to Custom\\Image Backgrounds. Restart Clone Hero and choose it as the background image in its settings. Songs that bring their own background still show theirs while Song Backgrounds is on.</p>
        <div class="cust-actions"><span class="grow"></span><button class="btn primary" id="bgSave">Save background</button></div>
      </section>
      <section data-cp="icon" hidden>
        <div class="cust-icon-row"><canvas id="icCanvas" width="96" height="96"></canvas>
          <p class="ask-text">CHarter's logo as a song-list icon, so auto charts are easy to spot in Clone Hero. It goes into Custom\\Game Icons, and new charts use it. Restart Clone Hero and rescan your songs to see it.</p></div>
        <p class="ask-text" id="icState"></p>
        <div class="cust-actions"><span class="grow"></span>
          <button class="btn ghost" id="icInstall">Install the icon</button>
          <button class="btn primary" id="icApply">Install and show it on every auto chart</button></div>
      </section>
    </div>
    <div class="cust-right">
      <canvas id="cuPreview" width="420" height="520"></canvas>
      <canvas id="hwFlat" class="cust-flat" width="512" height="1024" hidden></canvas>
      <canvas id="bgFlat" class="cust-bg" width="1920" height="1080" hidden></canvas>
    </div>
  </div>
  <div class="modal-actions">
    <button class="btn ghost" id="cuReveal">Open the Custom folder</button>
    <span class="grow"></span>
    <button class="btn ghost" id="cuClose">Close</button>
  </div>`;
}

function hwOptions() {
  return {
    style: $("#hwStyle").value, colorA: $("#hwA").value, colorB: $("#hwB").value, tintColor: $("#hwTintC").value,
    tint: +$("#hwTint").value, brightness: +$("#hwBright").value, blur: +$("#hwBlur").value, lanes: $("#hwLanes").value,
    laneColor: $("#hwLaneC").value, rails: $("#hwRails").checked, railColor: $("#hwRailC").value, beats: $("#hwBeats").checked,
    animate: $("#hwAnim").value, seed: S.seed || 7,
  };
}

function renderLanes() {
  const rows = [["note", "Notes"], ["held", "Held notes"], ["button", "Buttons"], ["light", "Button light"]];
  $("#cuLanes").innerHTML = rows.map(([k, label]) => `<tr><th>${label}</th>${LANE_LABEL.map((_, i) =>
    (i === 5 && k === "button") ? "<td></td>" : `<td><input type="color" data-lane="${i}" data-kind="${k}" value="${S.prof.lane(i, k).toLowerCase()}"></td>`).join("")}</tr>`).join("");
  $("#cuBase").value = S.prof.base().toLowerCase();
  $("#cuSP").value = S.prof.sp().toLowerCase();
  $("#cuFlame").value = S.prof.flame().toLowerCase();
  $("#cuAll").innerHTML = Object.entries(S.prof.c).map(([sec, kv]) => `<h4>[${sec}]</h4><div class="cust-allgrid">${Object.entries(kv).map(([k, v]) =>
    `<label title="${k}"><input type="color" data-sec="${sec}" data-key="${k}" value="${v.toLowerCase()}"><span>${k.replace(/_/g, " ")}</span></label>`).join("")}</div>`).join("");
}

function changed() { if ($("#cuDrums").checked) S.prof.matchDrums(); S.preview.prof = S.prof; }

async function loadProfile(name) {
  const r = name ? await api(`/api/custom/profile?name=${encodeURIComponent(name)}`) : { colors: S.info.defaults };
  S.prof = new Profile(r.colors);
  if (name) $("#cuName").value = name;
  renderLanes(); changed();
}

function coverOptions(sel, withNone) {
  const covers = S.info.covers || [];
  sel.innerHTML = (withNone ? `<option value="">Pick a song…</option>` : "") +
    covers.map((c, i) => `<option value="${i}">${c.artist ? c.artist + " – " : ""}${c.title}${c.has_highway ? "  ✓" : ""}</option>`).join("");
}

async function coverImage(i) {
  const c = (S.info.covers || [])[+i];
  if (!c) return null;
  const src = await imageURL(`/api/song/${encodeURIComponent(c.id)}/art/${encodeURIComponent(c.art)}`, c.art_path);
  return new Promise((res) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null); im.src = src; });
}

function paletteOf(img) {
  const cv = document.createElement("canvas"); cv.width = cv.height = 40;
  const g = cv.getContext("2d"); g.drawImage(img, 0, 0, 40, 40);
  const d = g.getImageData(0, 0, 40, 40).data, buckets = new Map();
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i], gg = d[i + 1], b = d[i + 2], mx = Math.max(r, gg, b), mn = Math.min(r, gg, b);
    if (mx < 60 || (mx - mn) / mx < 0.3) continue;
    const k = (r >> 5) * 64 + (gg >> 5) * 8 + (b >> 5), e = buckets.get(k) || [0, 0, 0, 0];
    e[0] += r; e[1] += gg; e[2] += b; e[3]++; buckets.set(k, e);
  }
  const cols = [...buckets.values()].sort((a, b) => b[3] - a[3]).map((e) => rgbHex(e[0] / e[3], e[1] / e[3], e[2] / e[3]));
  return cols;
}

function hue(h) { const [r, g, b] = hexRgb(h).map((v) => v / 255), mx = Math.max(r, g, b), mn = Math.min(r, g, b); if (mx === mn) return 0; const d = mx - mn; let x = mx === r ? (g - b) / d + (g < b ? 6 : 0) : mx === g ? (b - r) / d + 2 : (r - g) / d + 4; return x * 60; }

async function presetFromCover(i) {
  const img = await coverImage(i);
  if (!img) return;
  let cols = paletteOf(img).slice(0, 12);
  if (cols.length < 5) cols = cols.concat(PRESETS.CHarter[0]).slice(0, 6);
  // keep the lanes' usual order of hues (green, red, yellow, blue, orange) as far as the cover allows
  const want = [120, 0, 55, 215, 30], used = new Set(), lanes = [];
  for (const w of want) {
    let best = -1, bd = 1e9;
    cols.forEach((c, j) => { if (used.has(j)) return; const d = Math.min(Math.abs(hue(c) - w), 360 - Math.abs(hue(c) - w)); if (d < bd) { bd = d; best = j; } });
    used.add(best); lanes.push(lighten(cols[best], 0.15));
  }
  lanes.push(lighten(cols[0], 0.5));
  S.prof.applyPreset([lanes, lighten(cols[cols.length > 5 ? 5 : 0], 0.4), lighten(cols[0], 0.3)]);
  $("#cuName").value = (S.info.covers[+i].title || "Album").slice(0, 40) + " colors";
  renderLanes(); changed();
}

// ---------------------------------------------------------------- backgrounds (1920 x 1080)
function bgOptions() {
  return { style: $("#bgStyle").value, colorA: $("#bgA").value, colorB: $("#bgB").value, blur: +$("#bgBlur").value,
           brightness: +$("#bgBright").value, vignette: $("#bgVignette").checked, seed: S.bgSeed || 11 };
}

function coverFit(g, img, W, H) {
  const s = Math.max(W / img.width, H / img.height), w = img.width * s, h = img.height * s;
  g.drawImage(img, (W - w) / 2, (H - h) / 2, w, h);
}

function drawBackground(cv, o, img, wall) {
  const W = 1920, H = 1080, g = cv.getContext("2d"), r = rng(o.seed);
  cv.width = W; cv.height = H;
  g.save();
  g.fillStyle = "#000"; g.fillRect(0, 0, W, H);
  if ((o.style === "cover" || o.style === "image") && img) {
    g.filter = o.blur ? `blur(${o.blur}px)` : "none";
    const m = o.blur * 3;                            // overdraw so the blur doesn't fade at the edges
    g.translate(-m, -m); coverFit(g, img, W + 2 * m, H + 2 * m); g.translate(m, m);
    g.filter = "none";
  } else if (o.style === "wall" && wall && wall.length) {
    const tiles = wall.slice(), cols = 8, size = W / cols, rows = Math.ceil(H / size) + 1;
    for (let i = tiles.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [tiles[i], tiles[j]] = [tiles[j], tiles[i]]; }
    g.filter = o.blur ? `blur(${Math.round(o.blur / 4)}px)` : "none";
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const im = tiles[(y * cols + x) % tiles.length];
      g.drawImage(im, x * size - (y % 2) * size / 2, y * size - size / 3, size, size);
      if (y % 2) g.drawImage(im, cols * size - size / 2, y * size - size / 3, size, size);
    }
    g.filter = "none";
  } else {
    const gr = g.createLinearGradient(0, 0, W, H);
    gr.addColorStop(0, o.colorA); gr.addColorStop(1, o.style === "stars" ? darken(o.colorA, 0.8) : o.colorB);
    g.fillStyle = gr; g.fillRect(0, 0, W, H);
    if (o.style === "stars") {
      const glow = g.createRadialGradient(W * 0.5, H * 1.1, 50, W * 0.5, H * 1.1, H);
      glow.addColorStop(0, rgba(o.colorB, 0.45)); glow.addColorStop(1, rgba(o.colorB, 0));
      g.fillStyle = glow; g.fillRect(0, 0, W, H);
      for (let i = 0; i < 900; i++) {
        const x = r() * W, y = r() * H, s = r() < 0.04 ? 1.6 + r() * 1.6 : 0.5 + r() * 1.1;
        g.fillStyle = `rgba(255,255,255,${(0.35 + r() * 0.65).toFixed(2)})`;
        g.beginPath(); g.arc(x, y, s, 0, 6.283); g.fill();
      }
    }
  }
  // brightness, then the edges
  if (o.brightness < 1) { g.fillStyle = `rgba(0,0,0,${(1 - o.brightness).toFixed(3)})`; g.fillRect(0, 0, W, H); }
  else if (o.brightness > 1) { g.fillStyle = `rgba(255,255,255,${(o.brightness - 1).toFixed(3)})`; g.fillRect(0, 0, W, H); }
  if (o.vignette) {
    const v = g.createRadialGradient(W / 2, H / 2, H * 0.35, W / 2, H / 2, W * 0.62);
    v.addColorStop(0, "rgba(0,0,0,0)"); v.addColorStop(1, "rgba(0,0,0,0.75)");
    g.fillStyle = v; g.fillRect(0, 0, W, H);
  }
  g.restore();
}

async function wallImages() {
  if (S.wall) return S.wall;
  const covers = (S.info.covers || []).slice(0, 48);
  S.wall = (await Promise.all(covers.map((_, i) => coverImage(i)))).filter(Boolean);
  return S.wall;
}

async function redrawBackground() {
  const o = bgOptions(), cv = $("#bgFlat");
  $("#bgCoverL").hidden = o.style !== "cover"; $("#bgFileL").hidden = o.style !== "image";
  $("#bgBlurL").hidden = o.style === "gradient" || o.style === "stars";
  $("#bgAL").hidden = $("#bgBL").hidden = !(o.style === "gradient" || o.style === "stars");
  if (o.style === "cover" && !S.bgImg && (S.info.covers || []).length) S.bgImg = await coverImage($("#bgCover").value || 0);
  const wall = o.style === "wall" ? await wallImages() : null;
  drawBackground(cv, o, o.style === "image" ? S.bgFile : S.bgImg, wall);
  S.preview.bg = cv;
}

async function saveBackground() {
  const name = $("#bgName").value.trim() || "CHarter Background";
  await redrawBackground();
  const r = await api("/api/custom/background", { method: "POST", body: { name, image: $("#bgFlat").toDataURL("image/jpeg", 0.92) } });
  S.toast(`Background saved: ${r.path}. Restart Clone Hero to pick it.`);
}

function redrawHighway() {
  const o = hwOptions(), flat = $("#hwFlat");
  const needs = o.style === "cover" || o.style === "image";
  $("#hwCoverL").hidden = o.style !== "cover"; $("#hwFileL").hidden = o.style !== "image";
  $("#hwBlurL").hidden = !needs;
  drawHighway(flat, o, needs ? S.hwImg : null, (performance.now() / 1000) % 1);
  S.preview.tex = flat;
}

async function saveHighway() {
  const o = hwOptions(), name = $("#hwName").value.trim() || "CHarter Fretboard", flat = $("#hwFlat");
  if (o.animate === "none") {
    drawHighway(flat, o, S.hwImg, 0);
    const r = await api("/api/custom/highway", { method: "POST", body: { name, png: flat.toDataURL("image/png") } });
    S.toast(`Highway saved: ${r.path}. Restart Clone Hero to pick it.`);
    return;
  }
  // animated: draw every frame of a 4-second loop (two 2-second cycles) and let ffmpeg encode them as VP8
  const btn = $("#hwSave"); btn.disabled = true; btn.textContent = "Making a 4-second loop…";
  S.recording = true;
  try {
    const fps = 30, loop = 2.0, frames = [];
    for (let i = 0; i < fps * loop * 2; i++) {
      drawHighway(flat, o, S.hwImg, ((i / fps) / loop) % 1);
      frames.push(flat.toDataURL("image/jpeg", 0.92));
      if (i % 10 === 0) await new Promise((r) => setTimeout(r, 0));     // keep the window responsive
    }
    const r = await api("/api/custom/video_highway", { method: "POST", body: { name, frames, fps } });
    S.toast(`Animated highway saved: ${r.path}. Restart Clone Hero to pick it.`);
  } finally { S.recording = false; btn.disabled = false; btn.textContent = "Save highway"; }
}

async function songPreview() {
  const i = $("#shSong").value, c = (S.info.covers || [])[+i];
  if (!c) return;
  const r = await api("/api/custom/song_highway_preview", { method: "POST", body: { song: c.id, style: $("#shStyle").value } });
  if (r.error) { S.toast(r.error); return; }
  const im = new Image(); im.onload = () => { S.preview.tex = im; }; im.src = r.png;
}

function showTab(t) {
  S.tab = t;
  $("#bgFlat").hidden = t !== "bg";
  $("#customModal .cust-right").classList.toggle("bg", t === "bg");      // smaller 3D preview beside the picture
  if (t === "bg") redrawBackground(); else S.preview.bg = null;
  document.querySelectorAll("#customModal [data-ct]").forEach((b) => b.classList.toggle("on", b.dataset.ct === t));
  document.querySelectorAll("#customModal [data-cp]").forEach((s) => (s.hidden = s.dataset.cp !== t));
  if (t === "highway") redrawHighway();
  else if (t === "song") songPreview();
  else S.preview.tex = null;
  if (t === "icon") drawIcon();
}

function drawIcon() {
  const g = $("#icCanvas").getContext("2d"), s = 3;
  g.clearRect(0, 0, 96, 96);
  const rr = (x, y, w, h, r, c) => { g.fillStyle = c; g.beginPath(); g.roundRect(x * s, y * s, w * s, h * s, r * s); g.fill(); };
  rr(0, 0, 32, 32, 6, "#2a3035"); rr(5, 18, 7, 5, 1.2, "#35d46f"); rr(13, 11, 7, 5, 1.2, "#ff4f63"); rr(21, 15, 7, 5, 1.2, "#ff9a3c");
  $("#icState").textContent = S.info.icon ? "The icon is installed in Clone Hero." : "The icon isn't installed yet.";
}

function wire(m) {
  m.querySelectorAll("[data-ct]").forEach((b) => (b.onclick = () => showTab(b.dataset.ct)));
  $("#cuClose").onclick = () => closeCustomize();
  $("#cuReveal").onclick = () => api("/api/custom/reveal", { method: "POST", body: {} });
  // colors
  $("#cuPresets").innerHTML = Object.keys(PRESETS).map((k) => `<button class="btn small ghost" data-preset="${k}">${k}</button>`).join("");
  $("#cuPresets").onclick = (e) => {
    const k = e.target.dataset.preset; if (!k) return;
    if (!PRESETS[k]) { S.prof = new Profile(S.info.defaults); } else S.prof.applyPreset(PRESETS[k]);
    if (PRESETS[k]) $("#cuName").value = k === "CHarter" ? "CHarter" : `CHarter ${k}`;
    renderLanes(); changed();
  };
  $("#cuFromCover").onclick = () => { const s = $("#cuCoverPick"); s.hidden = !s.hidden; };
  $("#cuCoverPick").onchange = (e) => e.target.value !== "" && presetFromCover(e.target.value);
  m.querySelector("[data-cp=colors]").addEventListener("input", (e) => {
    const t = e.target;
    if (t.dataset.lane) S.prof.setLane(+t.dataset.lane, t.dataset.kind, t.value);
    else if (t.dataset.sec) S.prof.set(t.dataset.sec, t.dataset.key, t.value);
    else if (t.id === "cuBase") S.prof.setBase(t.value);
    else if (t.id === "cuSP") S.prof.setSP(t.value);
    else if (t.id === "cuFlame") S.prof.setFlame(t.value);
    else return;
    changed();
  });
  $("#cuDrums").onchange = changed;
  $("#cuProfile").onchange = (e) => loadProfile(e.target.value);
  $("#cuSaveColors").onclick = async () => {
    const name = $("#cuName").value.trim() || "CHarter";
    changed();
    const r = await api("/api/custom/profile", { method: "POST", body: { name, colors: S.prof.c } });
    S.toast(`Color profile saved: ${r.path}. Restart Clone Hero, then pick it under Color Profile.`);
    refreshInfo();
  };
  // highway
  const hw = m.querySelector("[data-cp=highway]");
  hw.addEventListener("input", (e) => { if (e.target.id !== "hwName" && e.target.id !== "hwFile") redrawHighway(); });
  hw.addEventListener("change", (e) => { if (e.target.tagName === "SELECT" && e.target.id !== "hwCover") redrawHighway(); });
  $("#hwCover").onchange = async (e) => { S.hwImg = await coverImage(e.target.value); redrawHighway(); };
  $("#hwFile").onchange = (e) => {
    const f = e.target.files[0]; if (!f) return;
    const im = new Image(); im.onload = () => { S.hwImg = im; redrawHighway(); }; im.src = URL.createObjectURL(f);
  };
  $("#hwShuffle").onclick = () => { S.seed = (Math.random() * 1e9) | 0; redrawHighway(); };
  $("#hwSave").onclick = () => saveHighway().catch((e) => S.toast("Couldn't save the highway: " + e.message));
  $("#hwStyle").addEventListener("change", async () => {
    const st = $("#hwStyle").value;
    if (st === "cover" && !S.hwImg && (S.info.covers || []).length) { S.hwImg = await coverImage($("#hwCover").value || 0); redrawHighway(); }
    const presets = { wood: ["#8a5a2b", "#c9c9c9"], carbon: ["#5b6670", "#999999"], neon: ["#ff2bd6", "#2a0a4a"], gradient: ["#ff6a00", "#7a00ff"], stars: ["#7fd7ff", "#1a1036"], solid: ["#3a4752", "#999999"] };
    if (presets[st]) { $("#hwA").value = presets[st][0]; $("#hwB").value = presets[st][1]; redrawHighway(); }
  });
  // backgrounds
  const bg = m.querySelector("[data-cp=bg]");
  bg.addEventListener("input", (e) => { if (!["bgName", "bgFile", "bgCover"].includes(e.target.id)) redrawBackground(); });
  bg.addEventListener("change", (e) => { if (e.target.id === "bgStyle") redrawBackground(); });
  $("#bgCover").onchange = async (e) => { S.bgImg = await coverImage(e.target.value); redrawBackground(); };
  $("#bgFile").onchange = (e) => {
    const f = e.target.files[0]; if (!f) return;
    const im = new Image(); im.onload = () => { S.bgFile = im; redrawBackground(); }; im.src = URL.createObjectURL(f);
  };
  $("#bgShuffle").onclick = () => { S.bgSeed = (Math.random() * 1e9) | 0; redrawBackground(); };
  $("#bgSave").onclick = () => saveBackground().catch((e) => S.toast("Couldn't save the background: " + e.message));
  // song highways
  $("#shStyle").onchange = songPreview;
  $("#shSong").onchange = songPreview;
  const batch = async (body, label) => {
    const r = await api("/api/custom/song_highways", { method: "POST", body: { style: $("#shStyle").value, ...body } });
    S.toast(`${label}: ${r.made || 0} made, ${r.had || 0} already had one, ${r["no cover"] || 0} without a cover. Rescan songs in Clone Hero.`);
    refreshInfo();
  };
  $("#shAll").onclick = () => batch({ replace: true }, "Song highways");
  $("#shOne").onclick = () => { const c = (S.info.covers || [])[+$("#shSong").value]; if (c) batch({ song: c.id, replace: true }, c.title); };
  $("#shRemove").onclick = async () => {
    const r = await api("/api/custom/remove_song_highways", { method: "POST", body: {} });
    S.toast(`Removed ${r.removed} song highways.`); refreshInfo();
  };
  // icon
  $("#icInstall").onclick = async () => { const r = await api("/api/custom/icon", { method: "POST", body: {} }); S.toast("Icon installed: " + r.path); refreshInfo(); };
  $("#icApply").onclick = async () => {
    const r = await api("/api/custom/icon", { method: "POST", body: { apply: true } });
    S.toast(`Icon installed and added to ${r.changed} auto charts. Restart Clone Hero and rescan.`); refreshInfo();
  };
}

async function refreshInfo() {
  S.info = await api("/api/custom");
  const sel = $("#cuProfile"), cur = sel.value;
  sel.innerHTML = `<option value="">Clone Hero's defaults</option>` + S.info.profiles.map((p) => `<option>${p}</option>`).join("");
  sel.value = S.info.profiles.includes(cur) ? cur : "";
  const songSel = $("#shSong"), keep = songSel.value;
  coverOptions(songSel, false); if (keep) songSel.value = keep;
  coverOptions($("#cuCoverPick"), true);
  coverOptions($("#hwCover"), false);
  coverOptions($("#bgCover"), false);
  const covers = S.info.covers || [], have = covers.filter((c) => c.has_highway).length;
  $("#shCount").textContent = `${have} of ${covers.length} auto charts with a cover have their own highway.`;
  $("#shStyle").value = S.info.song_highway_style || "cover-lanes";
  if (S.tab === "icon") drawIcon();
}

export async function openCustomize({ toast, tab } = {}) {
  S.toast = toast || ((t) => console.log(t));
  if (tab) S.tab = tab;
  const m = $("#customModal");
  if (!m.dataset.built) {
    $(".cust-card", m).innerHTML = html();
    S.preview = new Preview($("#cuPreview"));
    wire(m);
    m.dataset.built = "1";
  }
  m.hidden = false;
  try {
    await refreshInfo();
    if (!S.prof) await loadProfile("");
  } catch (e) { S.toast("Couldn't read Clone Hero's custom folder: " + e.message); }
  S.preview.start();
  showTab(S.tab);
  // animated highway designs move in the preview too
  clearInterval(S.anim);
  S.anim = setInterval(() => { if (S.tab === "highway" && $("#hwAnim").value !== "none" && !S.recording) redrawHighway(); }, 1000 / 20);
}

export function closeCustomize() {
  $("#customModal").hidden = true;
  S.preview && S.preview.stop();
  clearInterval(S.anim);
}
