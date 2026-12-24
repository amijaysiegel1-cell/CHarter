// CHarter's upkeep: the "is this the newest version" chip, About / setup check, and a chart's older versions.
import { api } from "./backend.js";

const $ = (s, r = document) => r.querySelector(s);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const DIFFS = ["Expert", "Hard", "Medium", "Easy"];
const V = { info: null, onRestart: () => {}, toast: () => {} };

export async function checkVersion(opts) {
  Object.assign(V, opts || {});
  try { V.info = await api("/api/version"); } catch { return; }
  const i = V.info, chip = $("#verChip");
  chip.className = "ver-chip" + (i.restart || i.newer ? " act" : "");
  chip.textContent = i.restart ? "Restart to update" : i.newer ? `${i.newer.version} is out` : `v${i.version}`;
  chip.title = i.restart ? "CHarter's files are newer than this window. Click to restart with the new version."
    : i.newer ? "A newer CHarter is on GitHub. Click for details." : "Up to date. Click for details and a setup check.";
  chip.onclick = () => (i.restart ? V.onRestart() : openAbout());
}

export async function openAbout() {
  const m = $("#aboutModal");
  m.hidden = false;
  if (!V.info) await checkVersion();
  const i = V.info;
  $("#aboutClose").onclick = () => (m.hidden = true);
  m.onclick = (e) => { if (e.target === m) m.hidden = true; };
  $("#aboutRestart").hidden = !(i && i.restart);
  $("#aboutRestart").onclick = () => { m.hidden = true; V.onRestart(); };
  const v = $("#aboutVer");
  v.textContent = !i ? "Couldn't read the version." : `Version ${i.version}. ` + (i.restart
    ? "Its files changed after this window opened: restart to use them."
    : i.newer ? `Version ${i.newer.version} is out. Get it from ` : i.repo ? "This is the newest version." : "This window runs the version on this PC.");
  if (i && !i.restart && i.newer) {
    const code = el("code", "", i.newer.url);
    v.append(code);
  }
  const box = $("#aboutChecks");
  box.textContent = "Checking your setup…";
  try {
    const rows = await api("/api/doctor");
    box.innerHTML = "";
    for (const r of rows) {
      const row = el("div", "chk " + r.level);
      row.append(el("i", "", { ok: "✓", warn: "!", bad: "✕" }[r.level]));
      const t = el("div");
      t.append(el("b", "", r.name), el("span", "", r.text));
      if (r.fix) t.append(el("em", "", r.fix));
      row.append(t);
      box.append(row);
    }
  } catch (e) {
    box.textContent = "Couldn't check the setup: " + e.message;
  }
}

// A chart's older versions. use(chart, label) puts one in the editor as an edit that can be undone.
export async function openVersions(song, use) {
  const m = $("#versionsModal"), box = $("#verList");
  m.hidden = false;
  $("#verClose").onclick = () => (m.hidden = true);
  m.onclick = (e) => { if (e.target === m) m.hidden = true; };
  box.textContent = "Reading the older versions…";
  let list;
  try { list = await api(`/api/song/${song.id}/backups`); } catch (e) { box.textContent = "Couldn't read them: " + e.message; return; }
  if (!list.length) { box.textContent = "No older versions yet. CHarter keeps one each time you save or re-chart."; return; }
  box.innerHTML = "";
  for (const b of list) {
    const row = el("div", "up-row");
    const when = new Date(b.saved * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
    row.append(el("span", "up-name", when), el("span", "up-note", DIFFS.map((d) => `${d[0]} ${b.notes[d]}`).join(" · ")));
    const go = el("button", "btn small", "Bring back");
    go.onclick = async () => {
      go.disabled = true;
      try {
        const r = await api(`/api/song/${song.id}/backup?name=${encodeURIComponent(b.name)}`);
        m.hidden = true;
        use(r.chart, when);
      } catch (e) { go.disabled = false; V.toast("Couldn't open that version: " + e.message); }
    };
    row.append(go);
    box.append(row);
  }
}
