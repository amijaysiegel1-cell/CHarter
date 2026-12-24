"""Developer tool: train the note-onset network (qc\\onsetnet.py) on human charts.

    python tools\\cnn.py prep  <cache> ...                       log-mel of every song's stems (<key>_mel.npy)
    python tools\\cnn.py train <cache> ... --fold 0 --out a.pt   train on the songs outside fold 0 (of 2),
                                                                 report note F1 on fold 0 (never seen)
    python tools\\cnn.py train <cache> ... --fold -1 --out c.pt  train on every song
    python tools\\cnn.py timemajor <cache> ...                   store spectrograms time-first (<key>_melT.npy):
                                                                 a training crop is then one disk read, not ~450
    python tools\\cnn.py feats <cache> ... --nets a.pt b.pt --version v4m
            per-candidate network features (<key>_cnn_<version>.npz) for learn.py train --cnn; each song
            is scored by the network that did not train on it (fold k -> nets[k])

Songs are split into 2 folds by a hash of their key, the same way every time.
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qc import audio, onsetnet  # noqa: E402
from tools import learn  # noqa: E402
from tools.compare import match  # noqa: E402


def fold_of(key, folds=2):
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % folds


def mel_file(c, k):
    """(path, time_first) of a song's spectrogram: <key>_melT.npy (frames, channels, mels) after `timemajor`,
    else <key>_mel.npy (channels, mels, frames); (None, False) if neither exists."""
    p = os.path.join(c, k + "_melT.npy")
    if os.path.exists(p):
        return p, True
    p = os.path.join(c, k + "_mel.npy")
    return (p, False) if os.path.exists(p) else (None, False)


def load_full(c, k):
    """A song's whole spectrogram as (channels, mels, frames), whichever way it is stored."""
    p, tf = mel_file(c, k)
    q = np.load(p)
    return np.ascontiguousarray(np.moveaxis(q, 0, -1)) if tf else q


def song_q(s):
    return np.ascontiguousarray(np.moveaxis(s["q"], 0, -1)) if s["tf"] else np.asarray(s["q"])


def cmd_timemajor(args):
    """Rewrite each <key>_mel.npy as <key>_melT.npy, frames first. Training reads random 6-second crops: stored
    channels-first, a crop is ~450 small scattered reads; frames-first it is one contiguous read. Same bytes."""
    done = skipped = 0
    t0 = time.time()
    for c in args.caches:
        for p in sorted(glob.glob(os.path.join(c, "*_mel.npy"))):
            k = os.path.basename(p)[:-len("_mel.npy")]
            if not os.path.exists(os.path.join(c, k + ".json")) or time.time() - os.path.getmtime(p) < 120:
                skipped += 1                                # still being written (harvest running)
                continue
            q = np.load(p)
            tmp = os.path.join(c, k + "_melT.tmp.npy")
            np.save(tmp, np.ascontiguousarray(np.moveaxis(q, -1, 0)))
            back = np.load(tmp, mmap_mode="r")
            if back.shape != (q.shape[-1],) + q.shape[:-1] or not np.array_equal(back[:50], np.moveaxis(q[..., :50], -1, 0)):
                del back
                os.remove(tmp)
                raise RuntimeError("check failed for " + p)
            del back
            os.replace(tmp, os.path.join(c, k + "_melT.npy"))
            os.remove(p)
            done += 1
            if done % 200 == 0:
                print("  %d done (%.0fs)" % (done, time.time() - t0), flush=True)
    print("timemajor: %d converted, %d left for later (%.0fs)" % (done, skipped, time.time() - t0), flush=True)


def cmd_prep(args):
    keys = learn.song_keys(args.caches)
    for i, (c, k) in enumerate(keys):
        out = os.path.join(c, k + "_mel.npy")
        if mel_file(c, k)[0]:
            continue
        t = time.time()
        q = onsetnet.mel_frames(audio.load_stems(c, k))
        np.save(out, q)
        print("[%d/%d] %s %s (%.1fs)" % (i + 1, len(keys), k, q.shape, time.time() - t), flush=True)
    print("prep done", flush=True)


def mel_keys(caches):
    """Every song with a spectrogram and a chart: stem caches after `prep`, and compact-harvest folders
    (tools\\harvest.py), which keep only the spectrogram."""
    out = []
    for c in caches:
        for j in sorted(glob.glob(os.path.join(c, "*.json"))):
            k = os.path.splitext(os.path.basename(j))[0]
            if mel_file(c, k)[0] and (
                    os.path.exists(os.path.join(c, k + ".chart")) or os.path.exists(os.path.join(c, k + ".mid"))):
                out.append((c, k))
    return out


def load_songs(caches, min_notes=50):
    songs = []
    for c, k in mel_keys(caches):
        mp, tf = mel_file(c, k)
        with open(os.path.join(c, k + ".json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        try:
            ht = learn.human_times(c, k, meta)
        except Exception:                               # noqa: BLE001
            continue
        if len(ht) < min_notes:
            continue
        q = np.load(mp, mmap_mode="r")
        n = q.shape[0] if tf else q.shape[-1]
        y = np.zeros(n, np.float32)
        f = np.round(ht * onsetnet.FPS).astype(int)
        f = f[(f >= 1) & (f < n - 1)]
        y[f - 1] = np.maximum(y[f - 1], 0.5)
        y[f + 1] = np.maximum(y[f + 1], 0.5)
        y[f] = 1.0
        songs.append({"cache": c, "key": k, "q": q, "tf": tf, "n": n, "y": y, "human": np.sort(ht),
                      "name": meta.get("name", k)})
    return songs


def peak_times(prob, thr):
    from scipy.ndimage import maximum_filter1d
    peak = (prob >= maximum_filter1d(prob, 5)) & (prob >= thr)
    return np.where(peak)[0] / onsetnet.FPS


def note_f1(prob, human, thr):
    at = peak_times(prob, thr)
    tp = len(match(human, at))
    p, r = tp / max(1, len(at)), tp / max(1, len(human))
    return 2 * p * r / max(1e-9, p + r), len(at) / max(1, len(human))


def evaluate(net, songs, device):
    probs = [onsetnet.predict_q([net], song_q(s), device) for s in songs]
    best = None
    for thr in np.arange(0.15, 0.71, 0.05):
        res = [note_f1(p, s["human"], thr) for p, s in zip(probs, songs)]
        f = float(np.mean([r[0] for r in res]))
        if best is None or f > best[1]:
            best = (thr, f, float(np.median([r[1] for r in res])))
    return best


def cmd_train(args):
    import torch
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    songs = load_songs(args.caches)
    extra = load_songs(args.train_only) if args.train_only else []
    if args.train_only_frac < 1.0:               # learning curves: a fixed share of the train-only songs
        import zlib
        extra = [s for s in extra if zlib.crc32(s["key"].encode()) % 1000 < 1000 * args.train_only_frac]
    if extra:                                    # never train on a copy of a song that is scored
        from tools import fetch_charts as fc
        scored = {(fc.norm(a), fc.norm(t)) for a, _, t in (s["name"].partition(" - ") for s in songs)}
        before = len(extra)
        extra = [s for s in extra if (lambda a, t: (fc.norm(a), fc.norm(t)))(*s["name"].partition(" - ")[::2]) not in scored]
        if before != len(extra):
            print("dropped %d train-only songs that are also in the scored caches" % (before - len(extra)), flush=True)
    if args.fold >= 0:
        train = [s for s in songs if fold_of(s["key"]) != args.fold]
        test = [s for s in songs if fold_of(s["key"]) == args.fold]
    else:
        train, test = songs, []
    train = train + extra                        # compact-harvest songs: never scored, never picker-trained
    rng = np.random.RandomState(args.seed)
    test_eval = [test[i] for i in rng.permutation(len(test))[:args.eval_songs]]
    print("%d songs (+%d train-only): train %d, held out %d (scoring %d), arch %s" % (
        len(songs), len(extra), len(train), len(test), len(test_eval), args.arch), flush=True)
    lens = np.array([s["n"] for s in train], dtype=np.float64)
    w = lens / lens.sum()
    net = onsetnet.build_net(args.arch).to(device)
    floor = float(onsetnet.decode(np.zeros(1, np.uint8))[0])     # log-mel of silence
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * args.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    pos_w = torch.tensor(args.pos_weight, device=device)
    T = args.chunk
    import queue
    import threading
    batches, stop = queue.Queue(maxsize=16), threading.Event()

    def loader(seed):
        # builds batches ahead of the card; frames-first spectrograms make each crop one read
        r = np.random.RandomState(seed)
        while not stop.is_set():
            xb = np.zeros((args.batch, len(onsetnet.CHANNELS), onsetnet.N_MELS, T), np.uint8)
            yb = np.zeros((args.batch, T), np.float32)
            for b, si in enumerate(r.choice(len(train), args.batch, p=w)):
                s = train[si]
                a = r.randint(0, max(1, s["n"] - T))
                seg = np.moveaxis(s["q"][a:a + T], 0, -1) if s["tf"] else s["q"][..., a:a + T]
                xb[b, ..., :seg.shape[-1]] = seg
                yb[b, :seg.shape[-1]] = s["y"][a:a + T]
            while not stop.is_set():
                try:
                    batches.put((xb, yb), timeout=0.5)
                    break
                except queue.Full:
                    pass

    threads = [threading.Thread(target=loader, args=(args.seed * 1000 + i + 1,), daemon=True) for i in range(args.workers)]
    for th in threads:
        th.start()
    waited = 0.0
    for ep in range(args.epochs):
        net.train()
        t0, tot, waited = time.time(), 0.0, 0.0
        for step in range(args.steps):
            tw = time.time()
            xb, yb = batches.get()
            waited += time.time() - tw
            x = torch.as_tensor(xb, device=device).float() / onsetnet.Q_SCALE - onsetnet.Q_OFFSET
            if args.gain_aug or args.aug:                  # random loudness per example (log domain shift)
                x = x + torch.empty(args.batch, 1, 1, 1, device=device).uniform_(-1.0, 1.0)
            if args.aug:
                B, C, M, _ = x.shape
                # each instrument a little louder or quieter: separation levels vary from song to song
                x = x + torch.empty(B, C, 1, 1, device=device).uniform_(-0.5, 0.5)
                # now and then an instrument comes out (nearly) empty, as when the splitter misses it
                drop = (torch.rand(B, C, 1, 1, device=device) < 0.12)
                drop[:, 0] = False                                         # never the full mix
                x = torch.where(drop, torch.full_like(x, floor), x)
                # a short stretch of silence in every track (time mask) and a band mask
                for b in range(B):
                    if rng.rand() < 0.5:
                        a, L = rng.randint(0, T), rng.randint(4, 24)
                        x[b, :, :, a:a + L] = floor
                    if rng.rand() < 0.3:
                        a, L = rng.randint(0, M), rng.randint(2, 10)
                        x[b, :, a:a + L, :] = floor
                x = torch.clamp(x, min=floor)
            y = torch.as_tensor(yb, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logit = net(x)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pos_w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        msg = "epoch %d loss %.4f (%.0fs, %.0fs waiting for data)" % (ep + 1, tot / args.steps, time.time() - t0, waited)
        if test_eval and (ep + 1 in (1, args.epochs) or (ep + 1) % args.eval_every == 0):
            thr, f, dens = evaluate(net, test_eval, device)
            msg += " | held-out note F1 %.3f at threshold %.2f (density %.2fx)" % (f, thr, dens)
        print(msg, flush=True)
    stop.set()
    torch.save(onsetnet.state_with_arch(net, args.arch), args.out)
    print("saved", args.out, flush=True)


def cmd_eval(args):
    """Score networks on every held-out song of a fold (songs none of them trained on), side by side."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    songs = load_songs(args.caches)
    test = [s for s in songs if fold_of(s["key"]) == args.fold] if args.fold >= 0 else songs
    print("%d songs, %d in fold %d" % (len(songs), len(test), args.fold), flush=True)
    for p in args.nets:                          # "a.pt+b.pt" scores the average of several networks
        group = load_group(p, device)
        arch = "x%d" % len(group) if len(group) > 1 else group_arch(p)
        probs = [onsetnet.predict_q(group, song_q(s), device) for s in test]
        best = None
        for thr in np.arange(0.15, 0.71, 0.05):
            res = [note_f1(pr, s["human"], thr) for pr, s in zip(probs, test)]
            f = float(np.mean([r[0] for r in res]))
            if best is None or f > best[1]:
                best = (thr, f, float(np.median([r[1] for r in res])), [r[0] for r in res])
        print("%-60s %-6s F1 %.4f at %.2f (density %.2fx)" % (os.path.basename(p), arch, best[1], best[0], best[2]),
              flush=True)
        if args.per_song:
            np.save(p + ".fold%d_f1.npy" % args.fold, np.array(best[3]))


def load_group(spec, device):
    """'a.pt' or 'a.pt+b.pt' (an averaged ensemble) -> list of networks."""
    import torch
    return [onsetnet.net_from_state(torch.load(p, map_location="cpu")).to(device).eval() for p in spec.split("+")]


def group_arch(spec):
    import torch
    st = torch.load(spec.split("+")[0], map_location="cpu")
    return next((k for k, v in onsetnet.ARCHS.items() if json.dumps(v) == st.get("_arch")),
                "custom" if "_arch" in st else "small")


def cmd_feats(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = [load_group(p, device) for p in args.nets]       # one entry per fold network (or fold ensemble)
    keys = learn.song_keys(args.caches)
    for i, (c, k) in enumerate(keys):
        out = os.path.join(c, "%s_cnn_%s.npz" % (k, args.version))
        cand = os.path.join(c, "%s_cand_%s.npz" % (k, args.version))
        mp = mel_file(c, k)[0]
        if os.path.exists(out) or not os.path.exists(cand) or not mp:
            continue
        d = np.load(cand, allow_pickle=True)
        if "skip" in d.files:
            continue
        use = nets[fold_of(k)] if len(nets) == 2 else [n for g in nets for n in g]
        prob = onsetnet.predict_q(use, load_full(c, k), device)
        np.savez(out, Xc=onsetnet.candidate_features(d["t"], prob), prob=prob.astype(np.float16))
        if (i + 1) % 50 == 0:
            print("[%d/%d]" % (i + 1, len(keys)), flush=True)
    print("feats done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("caches", nargs="+")
    t = sub.add_parser("train")
    t.add_argument("caches", nargs="+")
    t.add_argument("--fold", type=int, default=0)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--steps", type=int, default=400)
    t.add_argument("--batch", type=int, default=24)
    t.add_argument("--chunk", type=int, default=512)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--pos-weight", type=float, default=3.0)
    t.add_argument("--gain-aug", action="store_true")
    t.add_argument("--aug", action="store_true", help="loudness, per-instrument gain, instrument dropout, masks")
    t.add_argument("--arch", default="small", choices=sorted(onsetnet.ARCHS))
    t.add_argument("--train-only", nargs="*", default=[], help="caches used for training only (compact harvest)")
    t.add_argument("--train-only-frac", type=float, default=1.0, help="use this share of the train-only songs")
    t.add_argument("--eval-songs", type=int, default=60)
    t.add_argument("--eval-every", type=int, default=4)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--workers", type=int, default=3, help="threads building batches ahead of the card")
    e = sub.add_parser("eval")
    e.add_argument("caches", nargs="+")
    e.add_argument("--nets", nargs="+", required=True)
    e.add_argument("--fold", type=int, default=0)
    e.add_argument("--per-song", action="store_true")
    m = sub.add_parser("timemajor")
    m.add_argument("caches", nargs="+")
    f = sub.add_parser("feats")
    f.add_argument("caches", nargs="+")
    f.add_argument("--nets", nargs="+", required=True)
    f.add_argument("--version", default="v4m")
    args = ap.parse_args()
    {"prep": cmd_prep, "train": cmd_train, "eval": cmd_eval, "feats": cmd_feats,
     "timemajor": cmd_timemajor}[args.cmd](args)


if __name__ == "__main__":
    main()
