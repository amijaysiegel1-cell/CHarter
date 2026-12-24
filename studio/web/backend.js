// How the app reaches CHarter on this PC.
// - Opened by "CHarter Studio.bat" (the local server): plain HTTP to that server.
// - The Claude artifact installed as a desktop app: the same Python code runs as a helper process
//   (studio/bridge.py) that answers over stdin/stdout, files are read with the app's file access, and the
//   prompt box asks Claude on the person's own Claude account (no API key).

export const LOCAL = ["127.0.0.1", "localhost"].includes(location.hostname);
export const B = { mode: LOCAL ? "http" : "artifact", desk: null, sample: null, info: null, bridge: null };

const SEP = "\\";
export const joinPath = (...parts) => parts.filter(Boolean).join(SEP).replace(/[\\/]+/g, SEP);

class Bridge {
  constructor(desk, python, script, cwd) {
    this.desk = desk; this.python = python; this.script = script; this.cwd = cwd;
    this.next = 1; this.pending = new Map(); this.buf = ""; this.errTail = []; this.alive = false;
    this.onExit = null;
  }
  start() {
    return new Promise((resolve, reject) => {
      const p = (this.proc = this.desk.childProcess.spawn(this.python, ["-u", this.script], { cwd: this.cwd }));
      let started = false;
      p.stdout.on("data", (chunk) => {
        this.buf += chunk;
        let i;
        while ((i = this.buf.indexOf("\n")) >= 0) {
          const line = this.buf.slice(0, i).trim();
          this.buf = this.buf.slice(i + 1);
          if (!line) continue;
          let msg;
          try { msg = JSON.parse(line); } catch { continue; }
          if (msg.id === 0 && !started) { started = true; this.alive = true; resolve(msg.data); continue; }
          const w = this.pending.get(msg.id);
          if (!w) continue;
          this.pending.delete(msg.id);
          if (msg.status >= 400) w.reject(new Error((msg.data && msg.data.error) || `error ${msg.status}`));
          else w.resolve(msg.data);
        }
      });
      p.stderr.on("data", (chunk) => {
        this.errTail.push(chunk);
        if (this.errTail.length > 40) this.errTail.shift();
      });
      p.on("error", (e) => { if (!started) reject(e); });
      p.on("exit", (code) => {
        this.alive = false;
        const why = new Error("CHarter's helper stopped" + (code != null ? ` (code ${code})` : ""));
        for (const w of this.pending.values()) w.reject(why);
        this.pending.clear();
        if (!started) reject(new Error(why.message + ". " + this.errTail.join("").slice(-400)));
        else if (this.onExit) this.onExit(code);
      });
    });
  }
  call(method, path, body) {
    if (!this.alive) return Promise.reject(new Error("CHarter's helper isn't running"));
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.proc.stdin.write(JSON.stringify({ id, method, path, body: body ?? null }) + "\n").catch((e) => {
        this.pending.delete(id);
        reject(e);
      });
    });
  }
  stop() { try { this.proc && this.proc.kill(); } catch { /* gone */ } }
}

export async function api(path, opts = {}) {
  const method = opts.method || "GET";
  if (B.bridge) return B.bridge.call(method, path, opts.body);
  const init = { method, headers: {} };
  if (opts.body !== undefined) {
    if (opts.raw) init.body = opts.body;
    else { init.body = JSON.stringify(opts.body); init.headers["Content-Type"] = "application/json"; }
  }
  const r = await fetch(path, init);
  let data = null;
  try { data = await r.json(); } catch { /* empty */ }
  if (!r.ok) throw new Error((data && data.error) || `HTTP ${r.status}`);
  return data;
}

// The bytes of a song file: from the local server by URL, or straight from disk in the desktop app.
export async function readBytes(url, path) {
  if (B.bridge && path) {
    const u8 = await B.desk.fs.readFile(path);
    return u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
  }
  return (await fetch(url)).arrayBuffer();
}

const artCache = new Map();
export async function imageURL(url, path) {
  if (!(B.bridge && path)) return url;
  if (!artCache.has(path)) {
    const type = /\.png$/i.test(path) ? "image/png" : "image/jpeg";
    artCache.set(path, B.desk.fs.readFile(path, "base64").then((b64) => `data:${type};base64,${b64}`));
  }
  return artCache.get(path);
}

// Saves a file the person dropped on the window into CHarter's imports folder; returns its path.
export async function importFile(file) {
  if (!B.bridge) {
    const r = await api(`/api/upload?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file, raw: true });
    return r.path;
  }
  const name = file.name.replace(/[\\/:*?"<>|]/g, "_");
  await B.desk.fs.mkdir(B.info.import_dir, { recursive: true });
  const dest = joinPath(B.info.import_dir, name);
  await B.desk.fs.writeFile(dest, new Uint8Array(await file.arrayBuffer()));
  return dest;
}

// ------------------------------------------------------------------ the artifact: desktop app + Claude

export async function connectClaude() {
  if (typeof claude === "undefined" || !claude.use) return null;
  try { B.sample = await claude.use("sample"); } catch { B.sample = null; }
  return B.sample;
}

export async function getDesktop() {
  if (typeof claude === "undefined" || !claude.use) return null;
  try { B.desk = await claude.use("desktop"); } catch { B.desk = null; }
  return B.desk;
}

// Where CHarter lives on this PC: ~/QuickCharter unless the person chose another folder.
export async function findInstall() {
  const home = await B.desk.os.homedir();
  let dir = null;
  try { dir = localStorage.getItem("qc.appDir"); } catch { /* no storage */ }
  dir = dir || joinPath(home, "QuickCharter");
  // pythonw: no console window pops up next to the app
  let python = joinPath(dir, ".venv", "Scripts", "pythonw.exe");
  if (!(await B.desk.fs.exists(python))) python = joinPath(dir, ".venv", "Scripts", "python.exe");
  const script = joinPath(dir, "studio", "bridge.py");
  const ok = (await B.desk.fs.exists(python)) && (await B.desk.fs.exists(script));
  return { dir, python, script, ok };
}

export function rememberInstall(dir) {
  try { localStorage.setItem("qc.appDir", dir); } catch { /* no storage */ }
}

export async function startBridge(where, onExit) {
  const b = new Bridge(B.desk, where.python, where.script, where.dir);
  await b.start();
  b.onExit = onExit;
  B.bridge = b;
  B.info = await b.call("GET", "/api/info");
  return B.info;
}

// The app's icon: the purple-to-pink tile with three gems, drawn for the desktop app's window and taskbar.
export function drawIcon(size = 256) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d");
  const r = size * 0.22;
  const grad = g.createLinearGradient(0, 0, size, size);
  grad.addColorStop(0, "#7c5cff");
  grad.addColorStop(1, "#ff5ea8");
  g.fillStyle = grad;
  g.beginPath();
  g.roundRect(0, 0, size, size, r);
  g.fill();
  for (const [x, y, col] of [[0.36, 0.4, "#35d46f"], [0.64, 0.4, "#ff4f63"], [0.5, 0.66, "#ffd43b"]]) {
    g.fillStyle = "#fff";
    g.beginPath(); g.arc(x * size, y * size, size * 0.13, 0, Math.PI * 2); g.fill();
    g.fillStyle = col;
    g.beginPath(); g.arc(x * size, y * size, size * 0.08, 0, Math.PI * 2); g.fill();
  }
  return c.toDataURL("image/png");
}

// Ask Claude for the edits, on the person's own Claude account. Returns what run() expects as `claude`.
export async function askClaude(prompt, signal) {
  try {
    const answer = await B.sample.json(prompt, { signal, modelTier: "default" });
    return { answer };
  } catch (e) {
    const code = e && e.code;
    if (code === "cancelled") throw e;
    if (code === "not_granted" || code === "sampling_disabled" || code === "not_declared"
        || code === "capability_disabled" || code === "capability_removed") B.sample = null;
    const why = {
      not_granted: "Claude wasn't allowed for this app.",
      sampling_disabled: "Claude isn't available for this account.",
      rate_limited: e && e.reason === "usage_limit" ? "You've reached your Claude usage limit for now."
        : "Claude is busy right now.",
      session_expired: "Sign in to Claude again to use it here.",
      refused: "Claude declined that request.",
      invalid_json: "Claude's answer couldn't be read.",
      prompt_too_large: "This chart is too big to send to Claude.",
    }[code] || "Couldn't reach Claude.";
    return { error: why };
  }
}
