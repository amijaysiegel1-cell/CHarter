"""Developer tool: train the fret model (qc\\fretnet.py) on human charts and measure it honestly.

    python tools\\frets.py extract <cache_dir> [<cache_dir> ...] [--workers 4]
    python tools\\frets.py train   <cache_dir> [<cache_dir> ...] [--folds 5] [--save]

extract: for every song (<key>.json + <key>.npz + <key>.chart/.mid), puts a note at every human Expert note,
         runs the usual fret rules on them, and saves the model's input columns, the rules' frets and the
         human's frets as <key>_frets_f1.npz.
train:   cross-validation grouped by song (a song is never in both training and testing): how often the
         model's frets move the same way as the human's from note to note (the "contour" that
         tools\\score_library.py reports), against the rules on the same notes; then (--save) trains on
         every song and saves qc\\fret_model.pt.
"""

import argparse
import glob
import hashlib
import json
import os
import pickle
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import audio, chart, fretnet, notes, tempo  # noqa: E402
from qc import lead as leadmod  # noqa: E402
from qc import voices as voicemod  # noqa: E402

# f1: lead/drum columns; f2: + mix, per-stem, neighbour columns; f3: + sustains;
# f4 (QC_VOICES=1): f3 + each note outside guitar sections takes the pitch of the instrument it is played on
VOICES = os.environ.get("QC_VOICES") == "1"
VERSION = "f4" if VOICES else "f3"
MIN_HUMAN_NOTES = 60


def human_notes(cache, key, meta):
    """Times (s, on the audio's clock), shapes (fretnet numbering) and held lengths (s) of the human Expert
    notes."""
    p = os.path.join(cache, key + ".chart")
    if os.path.exists(p):
        h = chart.read_chart(p)
    else:
        with open(os.path.join(cache, key + ".mid"), "rb") as fh:
            h = chart.read_midi(fh.read())
    by_tick, length = {}, {}
    for tick, lane, ln in h["tracks"]["Expert"]:
        by_tick.setdefault(tick, set()).add(lane)
        length[tick] = max(length.get(tick, 0), int(ln))
    ticks = sorted(by_tick)
    times = np.array([h["to_sec"](t) for t in ticks]) - meta.get("delay", 0.0) / 1000.0
    shapes = np.array([0 if 7 in by_tick[t] else fretnet.shape_of(sorted(by_tick[t])) for t in ticks], dtype=np.int64)
    held = np.array([h["to_sec"](t + length[t]) - h["to_sec"](t) if length[t] > 0 else 0.0 for t in ticks])
    return times, shapes, held


def song_keys(caches):
    out = []
    for c in caches:
        for j in sorted(glob.glob(os.path.join(c, "*.json"))):
            key = os.path.splitext(os.path.basename(j))[0]
            if audio.has_stems(c, key) and (
                    os.path.exists(os.path.join(c, key + ".chart")) or os.path.exists(os.path.join(c, key + ".mid"))):
                out.append((c, key))
    return out


def extract_one(cache, key):
    out = os.path.join(cache, "%s_frets_%s.npz" % (key, VERSION))
    if os.path.exists(out):
        return "cached"
    with open(os.path.join(cache, key + ".json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    times, shapes, held = human_notes(cache, key, meta)
    if len(times) < MIN_HUMAN_NOTES:
        np.savez(out, skip=1)
        return "skipped (%d human notes)" % len(times)
    stems = audio.load_stems(cache, key)
    duration = len(stems["mix"]) / audio.SR
    ld = leadmod.build_lead(stems, "auto")
    tm_path = os.path.join(cache, key + "_tm.pkl")
    if os.path.exists(tm_path):
        with open(tm_path, "rb") as fh:
            tm = pickle.load(fh)
    else:
        tm, _ = tempo.build_tempo_map(stems, duration)
        with open(tm_path, "wb") as fh:
            pickle.dump(tm, fh)
    tag = hashlib.sha1(repr(ld.segments).encode()).hexdigest()[:8]
    p_path = os.path.join(cache, "%s_lead%s_pitch.npy" % (key, tag))
    if os.path.exists(p_path):
        bp = np.load(p_path)
    else:
        import soundfile as sf
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            wav = os.path.join(td, "lead.wav")
            sf.write(wav, ld.pitch_audio, audio.SR)
            bp = notes.detect_pitches(wav, min_freq=30 if ld.has_bass else 55)
        np.save(p_path, bp)
    if ld.has_bass and len(bp):              # as notes.find_candidates does
        bp = bp[[ld.source_at(s) in ("bass", "beat") or p >= 33 for s, p in zip(bp[:, 0], bp[:, 2])]]

    keep = (times >= 0) & (times < duration - 0.05)
    times, shapes, held = times[keep], shapes[keep], held[keep]
    # frets only: every human note stays. repeat_sim stays 0.9 (the charting default until 2026-12-20), so
    # extracted features match the ones the fret model was trained on
    cfg = dict(notes.SETTINGS, repeat_rhythm=0.0, repeat_sim=0.9)
    env = tempo.attack_envelope(ld.audio)
    events, index = [], {}
    for i, t in enumerate(times):
        a = max(0, int((t - 0.02) * audio.SR / tempo.FINE_HOP))
        b = max(a + 1, int((t + 0.03) * audio.SR / tempo.FINE_HOP))
        s = float(np.clip(env[a:b].max(), 0, 1.5)) if a < len(env) else 0.0
        ev = notes.Event(float(t), s)
        notes._attach_pitch(ev, bp, ld.source_at)
        events.append(ev)
        index[id(ev)] = i
    if VOICES:
        def stem_pitch(name, y):
            pp = os.path.join(cache, "%s_%s_pitch.npy" % (key, name))
            if os.path.exists(pp):
                return np.load(pp)
            import soundfile as sf
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                wav = os.path.join(td, name + ".wav")
                sf.write(wav, y, audio.SR)
                r = notes.detect_pitches(wav, min_freq=30 if name == "bass" else 55)
            np.save(pp, r)
            return r
        voicemod.Voices(stems, stem_pitch).apply(events, ld.source_at)
    tol_at = None
    if getattr(tm, "steady", False):
        tol_at = lambda t: cfg["snap_tol_steady"] if ld.source_at(t) == "beat" else cfg["snap_tol"]  # noqa: E731
    events = notes.quantize(events, tm, cfg["snap_tol"], tol_at)
    centroid_at, fallback_pitch = notes.centroid_fns(ld.audio)
    notes.drum_pitches(events, centroid_at, cfg)

    rec = {}

    def record(evs, probs, had_pitch):
        sound = fretnet.Sound(ld.audio, stems["drums"], stems, tm)
        rec["X"] = fretnet.static_features(evs, probs, had_pitch, sound, ld.source_at)
        rec["rule_pre"] = np.array([fretnet.shape_of(ev.frets) for ev in evs], dtype=np.int64)

    events = notes.place_frets(events, ld.audio, tm, cfg, ld.source_at, fallback_pitch, record)
    rule = np.array([fretnet.shape_of(ev.frets) for ev in events], dtype=np.int64)
    # which riff repeat each note belongs to, so the riff vote can be re-applied to the model's frets
    n = len(events)
    group, meas, slot = -np.ones(n, np.int64), -np.ones(n, np.int64), -np.ones(n, np.int64)
    found = notes.repeat_groups(events, ld.audio, tm, cfg["repeat_sim"]) if n >= 8 else None
    if found is not None:
        slots, groups = found
        pos = {id(ev): k for k, ev in enumerate(events)}
        for gi, g in enumerate(gg for gg in groups if len(gg) >= 2):
            for m in g:
                for sp, ev in slots.get(m, {}).items():
                    k = pos[id(ev)]
                    group[k], meas[k], slot[k] = gi, m, sp
    hidx = np.array([index[id(ev)] for ev in events], dtype=np.int64)
    t = np.array([ev.t for ev in events])
    # held lengths in beats of our tempo map: the human's, and the rules' (pitch tracker note lengths)
    sus = np.maximum(0.0, tm.time_to_pos(t + held[hidx]) - tm.time_to_pos(t))
    notes.assign_sustains(events, tm, cfg)
    rule_sus = np.array([(ev.sus_end - ev.q) if ev.sus_end is not None else 0.0 for ev in events])
    np.savez(out, X=rec["X"].astype(np.float16), t=t,
             q=np.array([ev.q for ev in events]), s=np.array([ev.s for ev in events], dtype=np.float32),
             sus=sus.astype(np.float32), rule_sus=rule_sus.astype(np.float32),
             y=shapes[hidx], rule_pre=rec["rule_pre"], rule=rule, group=group, meas=meas, slot=slot,
             name=meta.get("name", key), genre=meta.get("genre", ""), lead=leadmod.describe(ld.segments))
    return "ok: %d notes" % n


def _worker(args):
    c, key = args
    t = time.time()
    try:
        status = extract_one(c, key)
    except Exception as e:                          # noqa: BLE001
        status = "failed: %r" % e
    return key, status, time.time() - t


def cmd_extract(args):
    keys = song_keys(args.caches)
    if args.genre:
        keys = [(c, k) for c, k in keys if genre_of(song_genre(c, k)) == args.genre]
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for i, (key, status, dt) in enumerate(pool.imap_unordered(_worker, keys)):
                print("[%d/%d] %s %s (%.0fs)" % (i + 1, len(keys), key[:20], status, dt), flush=True)
    else:
        for i, k in enumerate(keys):
            key, status, dt = _worker(k)
            print("[%d/%d] %s %s (%.0fs)" % (i + 1, len(keys), key[:20], status, dt), flush=True)


# ---------------------------------------------------------------- training

def song_genre(cache, key):
    try:
        with open(os.path.join(cache, key + ".json"), encoding="utf-8") as fh:
            return json.load(fh).get("genre", "")
    except (OSError, ValueError):
        return ""


def feature_keys(caches):
    """Songs with extracted fret rows and a chart: stem caches, and harvest folders, which keep the rows
    (tools\\harvest.py --fret-features) but not the separated instruments."""
    out = []
    for c in caches:
        for p in sorted(glob.glob(os.path.join(c, "*_frets_%s.npz" % VERSION))):
            key = os.path.basename(p)[:-len("_frets_%s.npz" % VERSION)]
            if os.path.exists(os.path.join(c, key + ".json")):
                out.append((c, key))
    return out


def load_songs(caches, genre="", require=""):
    songs = []
    for c, key in feature_keys(caches):
        p = os.path.join(c, "%s_frets_%s.npz" % (key, VERSION))
        if require and not os.path.exists(os.path.join(c, "%s_frets_%s.npz" % (key, require))):
            continue        # A/B runs: only songs extracted both ways, so both sides see the same songs and folds
        if genre and genre_of(song_genre(c, key)) != genre:
            continue
        d = np.load(p, allow_pickle=False)
        if "skip" in d.files or len(d["y"]) < MIN_HUMAN_NOTES:
            continue
        songs.append({"key": key, "X": d["X"].astype(np.float32), "t": d["t"], "q": d["q"], "s": d["s"],
                      "y": d["y"], "rule_pre": d["rule_pre"], "rule": d["rule"], "group": d["group"],
                      "sus": d["sus"].astype(np.float64), "rule_sus": d["rule_sus"].astype(np.float64),
                      "meas": d["meas"], "slot": d["slot"], "name": str(d["name"]), "genre": str(d["genre"]),
                      "lead": str(d["lead"])})
    return songs


def unify(shapes, s, group, meas, slot):
    """notes.unify_repeats' fret vote, on shape numbers: every repeat of a riff takes the frets of its most
    typical repeat (or the strength-weighted vote where that one has no note)."""
    shapes = shapes.copy()
    for g in np.unique(group[group >= 0]):
        idx = np.where(group == g)[0]
        ms = sorted(set(meas[idx].tolist()))
        if len(ms) < 2:
            continue
        by_m = {m: {} for m in ms}
        for i in idx:
            by_m[meas[i]][slot[i]] = i

        def agreement(m):
            return sum(1 for m2 in ms if m2 != m for k, i in by_m[m].items()
                       if k in by_m[m2] and shapes[by_m[m2][k]] == shapes[i])
        medoid = max(ms, key=agreement)
        keys = sorted({k for m in ms for k in by_m[m]})
        new = {}
        for k in keys:
            have = [by_m[m][k] for m in ms if k in by_m[m]]
            if k in by_m[medoid]:
                sh = shapes[by_m[medoid][k]]
            else:
                votes = {}
                for i in have:
                    votes[shapes[i]] = votes.get(shapes[i], 0.0) + 1.0 + 0.1 * float(s[i])
                sh = max(votes, key=votes.get)
            for i in have:
                new[i] = sh
        for i, sh in new.items():
            shapes[i] = sh
    return shapes


def metrics(pred, y):
    rp, ry = fretnet.SHAPE_ROOT[pred], fretnet.SHAPE_ROOT[y]
    contour = float(np.mean(np.sign(np.diff(rp)) == np.sign(np.diff(ry)))) if len(y) > 1 else 0.0
    cp, cy = fretnet.SHAPE_SIZE[pred] > 1, fretnet.SHAPE_SIZE[y] > 1
    return {"contour": contour, "root": float(np.mean(rp == ry)), "shape": float(np.mean(pred == y)),
            "chordOK": float(np.mean(cp == cy)), "chords": float(np.mean(cp)), "open": float(np.mean(pred == 0))}


def trim_sus(beats, q):
    """As notes.finalize_sustains: end a quarter beat before the next note, and under half a beat is no sustain."""
    room = np.r_[np.diff(q), np.inf] - 0.25
    b = np.minimum(beats, room)
    return np.where(b >= 0.5, b, 0.0)


def sus_metrics(pred, human):
    """Held notes (>= half a beat): agreement per note, F1 over held notes, and for notes both hold, how
    close the lengths are."""
    ph, hh = pred >= 0.5, human >= 0.5
    tp = float(np.sum(ph & hh))
    prec, rec = tp / max(1.0, ph.sum()), tp / max(1.0, hh.sum())
    both = ph & hh
    ratio = np.abs(np.log2(np.maximum(pred[both], 1e-3) / np.maximum(human[both], 1e-3))) if both.any() else np.zeros(0)
    return {"susOK": float(np.mean(ph == hh)), "susF1": 2 * prec * rec / max(1e-9, prec + rec),
            "held": float(np.mean(ph)), "len25": float(np.mean(ratio <= np.log2(1.25))) if len(ratio) else 0.0,
            "lenErr": float(np.mean(ratio)) if len(ratio) else 0.0}


SUS_NAMES = ("susOK", "susF1", "held", "len25", "lenErr")


def song_inputs(song, keep=None):
    X, q, t = song["X"], song["q"], song["t"]
    if keep is not None:
        X, q, t = X[keep], q[keep], t[keep]
    return fretnet.inputs(X, q, t)


def train_net(songs, args, device, log=None):
    import torch
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    allX = np.vstack([song_inputs(s) for s in songs])
    mu = allX.mean(axis=0).astype(np.float32)
    sd = (allX.std(axis=0) + 1e-3).astype(np.float32)
    net = fretnet.FretNet(allX.shape[1], args.hidden, args.layers, args.dropout, args.attn).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    ce = torch.nn.CrossEntropyLoss(reduction="none")
    L = args.crop
    for step in range(args.steps):
        batch = rng.choice(len(songs), size=args.batch, replace=len(songs) < args.batch)
        xs, ys, ms, ws, us = [], [], [], [], []
        for b in batch:
            s = songs[b]
            n = len(s["y"])
            keep = rng.random(n) >= args.drop_notes if args.drop_notes > 0 else np.ones(n, bool)
            idx = np.where(keep)[0]
            if len(idx) > L:
                a = int(rng.integers(0, len(idx) - L + 1))
                idx = idx[a:a + L]
            x = (song_inputs(s, idx) - mu) / sd
            y = s["y"][idx]
            r = fretnet.SHAPE_ROOT[y]
            mv = np.r_[1, np.sign(np.diff(r)) + 1]
            w = np.ones(len(idx), np.float32)
            w[0] = 0.0                                  # the first note of a crop has no "move"
            xs.append(x)
            ys.append(y)
            ms.append(mv)
            ws.append(w)
            us.append(np.array([fretnet.sus_class(b) for b in s["sus"][idx]], dtype=np.int64))
        T = max(len(x) for x in xs)
        X = np.zeros((len(xs), T, xs[0].shape[1]), np.float32)
        Y = np.zeros((len(xs), T), np.int64)
        M = np.ones((len(xs), T), np.int64)
        Wm = np.zeros((len(xs), T), np.float32)
        Ws = np.zeros((len(xs), T), np.float32)
        U = np.zeros((len(xs), T), np.int64)
        for i, (x, y, mv, w, u) in enumerate(zip(xs, ys, ms, ws, us)):
            X[i, :len(x)], Y[i, :len(y)], M[i, :len(mv)], Wm[i, :len(w)], Ws[i, :len(y)] = x, y, mv, w, 1.0
            U[i, :len(u)] = u
        X, Y, M = torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device), torch.from_numpy(M).to(device)
        U = torch.from_numpy(U).to(device)
        Wm, Ws = torch.from_numpy(Wm).to(device), torch.from_numpy(Ws).to(device)
        lengths = torch.tensor([len(x) for x in xs])
        net.train()
        ls, lm, lu = net(X, lengths)
        loss_s = (ce(ls.reshape(-1, fretnet.N_SHAPES), Y.reshape(-1)) * Ws.reshape(-1)).sum() / Ws.sum()
        loss_m = (ce(lm.reshape(-1, 3), M.reshape(-1)) * Wm.reshape(-1)).sum() / Wm.sum().clamp(min=1)
        loss_u = (ce(lu.reshape(-1, fretnet.N_SUS), U.reshape(-1)) * Ws.reshape(-1)).sum() / Ws.sum()
        loss = loss_s + args.move_weight * loss_m + args.sus_weight * loss_u
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if log and (step + 1) % 500 == 0:
            log("  step %d  shape loss %.3f  move loss %.3f  sustain loss %.3f"
                % (step + 1, float(loss_s), float(loss_m), float(loss_u)))
    net.eval()
    return {"net": net.cpu(), "mu": mu, "sd": sd, "n_in": allX.shape[1], "hidden": args.hidden,
            "layers": args.layers, "attn": args.attn}


def train_nets(songs, args, device, log=None):
    """args.seeds networks with different seeds (an ensemble, averaged when predicting)."""
    models = []
    for k in range(args.seeds):
        a = argparse.Namespace(**dict(vars(args), seed=args.seed + 1000 * k))
        models.append(train_net(songs, a, device, log))
    return dict(models[0], nets=[m["net"] for m in models])


def evaluate(model, songs, w_moves, sus_biases=(-1.0, 0.0, 1.0)):
    """Per song: metrics of the rules (before and after the riff vote) and of the model (each move weight,
    with and without the riff vote); and the sustains of the rules and of the model (r["sus"])."""
    rows = []
    for s in songs:
        ls, lm, lu = fretnet.predict_logp(model, song_inputs(s), device="cpu")
        r = {"key": s["key"], "name": s["name"], "genre": s["genre"], "n": len(s["y"]),
             "rule": metrics(s["rule"], s["y"]), "rule_pre": metrics(s["rule_pre"], s["y"])}
        hs = s["sus"]
        r["sus"] = {"rule": sus_metrics(trim_sus(s["rule_sus"], s["q"]), hs)}
        for b in sus_biases:
            r["sus"]["net%+g" % b] = sus_metrics(fretnet.sustain_beats(lu, s["q"], b), hs)
        r["sus"]["human"] = sus_metrics(hs, hs)
        for w in w_moves:
            p = fretnet.decode(ls, lm, w)
            r["net%g" % w] = metrics(p, s["y"])
            r["net%g+u" % w] = metrics(unify(p, s["s"], s["group"], s["meas"], s["slot"]), s["y"])
        r["argmax"] = metrics(ls.argmax(axis=1), s["y"])
        rows.append(r)
    return rows


def report(rows, title):
    names = [k for k in rows[0] if isinstance(rows[0][k], dict) and k != "sus"]
    print("\n%s (%d songs; per-song averages)" % (title, len(rows)))
    print("%-12s %8s %8s %8s %8s %8s %8s" % ("frets", "contour", "root", "shape", "chordOK", "chords", "open"))
    for nm in names:
        print("%-12s" % nm + "".join(" %8.3f" % np.mean([r[nm][m] for r in rows])
                                     for m in ("contour", "root", "shape", "chordOK", "chords", "open")))
    if "sus" in rows[0]:
        print("%-12s" % "sustains" + "".join(" %8s" % m for m in SUS_NAMES))
        for nm in rows[0]["sus"]:
            print("%-12s" % nm + "".join(" %8.3f" % np.mean([r["sus"][nm][m] for r in rows]) for m in SUS_NAMES))


def genre_of(g):
    g = (g or "").lower()
    if any(x in g for x in ("hip", "rap", "trap")):
        return "hip-hop"
    if any(x in g for x in ("metal", "rock", "punk", "grunge", "alternative")):
        return "rock/metal"
    return "other"


def cmd_train(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    songs = load_songs(args.caches, args.genre, args.require)
    extra = load_songs(args.train_only, args.genre) if args.train_only else []
    if extra:                                    # never train on a copy of a scored song
        from tools import fetch_charts as fc
        def nk(s):
            a, _, t = s["name"].partition(" - ")
            return fc.norm(a), fc.norm(t)
        scored = {nk(s) for s in songs}
        extra = [s for s in extra if nk(s) not in scored]
    print("%d songs, %d notes (+%d train-only songs, %d notes)" % (
        len(songs), sum(len(s["y"]) for s in songs), len(extra), sum(len(s["y"]) for s in extra)), flush=True)
    w_moves = [float(w) for w in args.w_moves.split(",")]
    if args.folds > 1:
        rng = np.random.default_rng(1234)
        order = rng.permutation(len(songs))
        fold_of = np.empty(len(songs), np.int64)
        fold_of[order] = np.arange(len(songs)) % args.folds
        rows = []
        for f in range(args.folds):
            if args.only_fold >= 0 and f != args.only_fold:
                continue
            t0 = time.time()
            train = [s for s, k in zip(songs, fold_of) if k != f] + extra
            if args.train_frac < 1.0:                       # learning curves: same test songs, fewer to learn from
                keep = np.random.default_rng(7).random(len(train)) < args.train_frac
                train = [s for s, k in zip(train, keep) if k]
            test = [s for s, k in zip(songs, fold_of) if k == f]
            model = train_nets(train, args, device, log=lambda m: print(m, flush=True))
            fr = evaluate(model, test, w_moves)
            rows += fr
            report(fr, "fold %d (%.0f s)" % (f, time.time() - t0))
        report(rows, "ALL FOLDS")
        for g in ("rock/metal", "hip-hop", "other"):
            sub = [r for r in rows if genre_of(r["genre"]) == g]
            if sub:
                report(sub, "genre " + g)
        if args.out:
            with open(args.out, "wb") as fh:
                pickle.dump(rows, fh)
    if args.save:
        model = train_nets(songs + extra, args, device, log=lambda m: print(m, flush=True))
        path = args.save_path or fretnet.MODEL_PATH
        torch.save({"states": [n.state_dict() for n in model["nets"]], "n_in": model["n_in"],
                    "hidden": model["hidden"], "layers": model["layers"], "attn": model["attn"],
                    "mu": model["mu"], "sd": model["sd"], "w_move": args.w_move, "sustains": True,
                    "sus_bias": args.sus_bias,
                    "info": {"songs": len(songs) + len(extra), "version": VERSION, "steps": args.steps,
                             "trained": time.strftime("%Y-%m-%d %H:%M")}}, path)
        print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("caches", nargs="+")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--genre", default="", help="only songs of this genre group")
    t = sub.add_parser("train")
    t.add_argument("caches", nargs="+")
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--genre", default="", help="only songs of this genre group: rock/metal, hip-hop, other")
    t.add_argument("--require", default="", help="only songs that also have this extraction version (A/B)")
    t.add_argument("--only-fold", type=int, default=-1)
    t.add_argument("--train-frac", type=float, default=1.0, help="train on this share of each fold's training songs")
    t.add_argument("--train-only", nargs="*", default=[], help="folders whose songs are only trained on (harvest)")
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--crop", type=int, default=256)
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--dropout", type=float, default=0.25)
    t.add_argument("--attn", type=int, default=0, help="self-attention heads after the GRU (0 = none)")
    t.add_argument("--seeds", type=int, default=1, help="networks per model (an averaged ensemble)")
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--drop-notes", type=float, default=0.1)
    t.add_argument("--move-weight", type=float, default=0.5)
    t.add_argument("--sus-weight", type=float, default=0.5)
    t.add_argument("--sus-bias", type=float, default=0.0, help="sustain bias saved with the model")
    t.add_argument("--w-moves", default="0,1,2,4,8")
    t.add_argument("--w-move", type=float, default=1.0, help="move weight saved with the model")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="")
    t.add_argument("--save", action="store_true")
    t.add_argument("--save-path", default="")
    args = ap.parse_args()
    {"extract": cmd_extract, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
