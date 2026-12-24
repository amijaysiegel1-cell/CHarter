// Update auto charts: bring charts made with older versions up to the newest models, in the background.
// "Re-chart" listens to each song again (about a minute each on the graphics card); "Hard, Medium and Easy only"
// remakes the lower difficulties from each chart's Expert (a few seconds each). Every chart is saved with a
// backup in its .qc_backups folder first.
import { api } from "./backend.js";

const $ = (s, r = document) => r.querySelector(s);
const S = { list: [], toast: () => {}, onQueued: () => {} };

function when(t) {
  const d = new Date(t * 1000);
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function render() {
  const box = $("#upList");
  box.innerHTML = "";
  for (const s of S.list) {
    const row = document.createElement("label");
    row.className = "up-row";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = s.id;
    cb.checked = !s.edited;
    const name = document.createElement("span");
    name.className = "up-name";
    name.textContent = (s.artist ? s.artist + " – " : "") + s.title;
    const note = document.createElement("span");
    note.className = "up-note";
    note.textContent = [s.edited ? "edited in the Studio" : "", s.follow ? "follows " + s.follow : "", when(s.modified)]
      .filter(Boolean).join(" · ");
    row.append(cb, name, note);
    box.append(row);
  }
  count();
}

function chosen() { return [...document.querySelectorAll("#upList input:checked")].map((c) => c.value); }

function count() {
  const n = chosen().length, mode = $("#upMode .on").dataset.mode;
  $("#upGo").textContent = n ? `Update ${n} chart${n > 1 ? "s" : ""}` : "Update";
  $("#upGo").disabled = !n;
  $("#upFollowL").hidden = mode !== "rechart";
  $("#upTime").textContent = n ? (mode === "rechart" ? `About ${Math.max(1, Math.round(n * 1.0))} minute${n > 1 ? "s" : ""} with a graphics card.`
    : `About ${Math.max(5, n * 3)} seconds.`) : "";
}

export async function openUpdate({ toast, onQueued } = {}) {
  S.toast = toast || S.toast;
  S.onQueued = onQueued || S.onQueued;
  const m = $("#updateModal");
  m.hidden = false;
  $("#upList").textContent = "Reading your auto charts…";
  if (!m.dataset.wired) {
    m.dataset.wired = "1";
    $("#upMode").onclick = (e) => {
      const b = e.target.closest("button"); if (!b) return;
      $("#upMode").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      $("#upModeText").textContent = b.dataset.mode === "rechart"
        ? "Listens to each song again with the newest models and writes new guitar notes on every difficulty. The tempo map, sections, star power and drums/bass/keys stay. Hand edits to the guitar part are replaced."
        : "Remakes Hard, Medium and Easy from each chart's Expert, the way human charters thin a chart. Expert stays as it is.";
      count();
    };
    $("#upList").onchange = count;
    $("#upAll").onclick = () => { document.querySelectorAll("#upList input").forEach((c) => (c.checked = true)); count(); };
    $("#upNone").onclick = () => { document.querySelectorAll("#upList input").forEach((c) => (c.checked = false)); count(); };
    $("#upCancel").onclick = () => (m.hidden = true);
    m.onclick = (e) => { if (e.target === m) m.hidden = true; };
    $("#upGo").onclick = async () => {
      const songs = chosen();
      if (!songs.length) return;
      const mode = $("#upMode .on").dataset.mode, follow = $("#upFollow").value;
      $("#upGo").disabled = true;
      try {
        const r = await api("/api/update_charts", { method: "POST", body: { songs, mode, follow: follow === "same" ? null : follow } });
        m.hidden = true;
        S.toast(`Updating ${r.jobs.length} chart${r.jobs.length > 1 ? "s" : ""} in the background. The old versions are kept in each song's .qc_backups folder.`);
        S.onQueued();
      } catch (e) {
        S.toast("Couldn't start the update: " + e.message);
        $("#upGo").disabled = false;
      }
    };
    $("#upMode button.on").click();
  }
  try {
    S.list = await api("/api/update_charts");
    if (!S.list.length) { $("#upList").textContent = "No auto charts yet."; count(); return; }
    render();
  } catch (e) {
    $("#upList").textContent = "Couldn't read the auto charts: " + e.message;
  }
}
