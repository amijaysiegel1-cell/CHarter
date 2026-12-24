"""In-game background video for a chart: the song's album cover, animated in time with the music.

Clone Hero plays a song folder's video.webm (VP8) behind the highway, from the start of the song. The video made
here is the song's length, 1280x720 at 30 fps, with no sound:
  - the cover, blurred, filling the screen, slowly drifting and zooming, brightening on every beat;
  - the cover itself as a floating card on the left, pulsing on the beat, with a glow in its own colours;
  - a spectrum of the song on the right, in the cover's colours;
  - soft drifting lights.
The beats come from the chart's tempo map (so they match the notes), the brightness follows the song's loudness.
Frames are drawn with torch (on the graphics card when there is one) and encoded with ffmpeg.

    python -m qc.background ["<song folder>" ...] [--replace] [--workers 2]   (no folders: every Auto Chart)
"""

import math
import os
import re
import subprocess
import sys

import numpy as np

W, H, FPS = 1280, 720, 30
PX = 1.0                         # size of one 720p pixel
SR = 22050
BANDS = 22
BRAND = (np.array([124, 92, 255]) / 255.0, np.array([255, 94, 168]) / 255.0)
AUDIO_NAMES = ("song", "guitar", "rhythm", "bass", "keys", "vocals", "vocals_1", "vocals_2", "drums", "drums_1",
               "drums_2", "drums_3", "drums_4")
AUDIO_EXTS = (".ogg", ".opus", ".mp3", ".wav", ".flac", ".m4a")
VIDEO_NAMES = ("video.webm", "video.mp4", "video.avi", "video.mpeg", "video.mpg", "video.mkv")


def _ffmpeg():
    from .audio import find_ffmpeg
    return find_ffmpeg()


def has_video(folder):
    return next((n for n in VIDEO_NAMES if os.path.exists(os.path.join(folder, n))), None)


# ---------------------------------------------------------------- inputs

def load_cover(path, size=512):
    """The cover as a float array (size, size, 3) in 0-1, centre-cropped to a square."""
    out = subprocess.run([_ffmpeg(), "-v", "error", "-i", path, "-vf",
                          f"scale={size}:{size}:force_original_aspect_ratio=increase,crop={size}:{size}",
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(size, size, 3).astype(np.float32) / 255.0


def load_audio(folder):
    """The song's audio (every stem in the folder mixed), mono at SR."""
    mix = None
    for n in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(n.lower())
        if ext not in AUDIO_EXTS or stem not in AUDIO_NAMES:
            continue
        raw = subprocess.run([_ffmpeg(), "-v", "error", "-i", os.path.join(folder, n), "-ac", "1", "-ar", str(SR),
                              "-f", "f32le", "-"], capture_output=True).stdout
        x = np.frombuffer(raw, np.float32)
        if not len(x):
            continue
        if mix is None or len(x) > len(mix):
            mix = np.concatenate([mix, np.zeros(len(x) - len(mix), np.float32)]) if mix is not None else x.copy()
        mix[:len(x)] += x
    if mix is None:
        raise RuntimeError("no audio in the song folder")
    return mix


def beat_times(folder, until=3600.0):
    """[(seconds in the audio, strength)] for every beat: 1 on the first beat of a measure, 0.55 otherwise."""
    from . import chart
    delay = 0.0
    ini = os.path.join(folder, "song.ini")
    if os.path.exists(ini):
        m = re.search(r"^\s*delay\s*=\s*(-?[\d.]+)", open(ini, encoding="utf-8", errors="replace").read(), re.M | re.I)
        delay = float(m.group(1)) / 1000.0 if m else 0.0
    path = os.path.join(folder, "notes.chart")
    ts = []
    if os.path.exists(path):
        h = chart.read_chart(path)
        text = open(path, encoding="utf-8-sig", errors="replace").read()
        sync = re.search(r"\[SyncTrack\]\s*\{(.*?)\}", text, re.S)
        for m in re.finditer(r"^[ 	]*(\d+)[ 	]*=[ 	]*TS[ 	]+(\d+)(?:[ 	]+(\d+))?", sync.group(1) if sync else "", re.M):
            ts.append((int(m.group(1)), int(m.group(2)), 2 ** int(m.group(3) or 2)))
    elif os.path.exists(os.path.join(folder, "notes.mid")):
        h = chart.read_midi(os.path.join(folder, "notes.mid"))
    else:
        return []
    res = h["res"]
    ts = sorted(ts) or [(0, 4, 4)]
    if ts[0][0] > 0:
        ts.insert(0, (0, 4, 4))
    # walk the tempo map once instead of calling to_sec per beat
    tempos = h["tempos"] or [(0, 120.0)]
    if tempos[0][0] > 0:
        tempos = [(0, tempos[0][1])] + tempos
    offset = h["to_sec"](0)
    out, ti, t_sec, t_tick = [], 0, offset, 0
    k, tick, measure_start = 0, 0, 0
    beat_len = res * 4 // ts[0][2]
    num = ts[0][1]
    while t_sec - delay < until:
        while k + 1 < len(ts) and ts[k + 1][0] <= tick:
            k += 1
            num, beat_len, measure_start = ts[k][1], res * 4 // ts[k][2], ts[k][0]
        while ti + 1 < len(tempos) and tempos[ti + 1][0] <= tick:
            t_sec += (tempos[ti + 1][0] - t_tick) / res * 60.0 / tempos[ti][1]
            t_tick = tempos[ti + 1][0]
            ti += 1
        sec = t_sec + (tick - t_tick) / res * 60.0 / tempos[ti][1]
        out.append((sec - delay, 1.0 if ((tick - measure_start) // max(1, beat_len)) % max(1, num) == 0 else 0.55))
        tick += max(1, beat_len)
        if out[-1][0] > until:
            break
    return out


def features(audio, n_frames, beats):
    """Per video frame: beat pulse (0-1), loudness (0-1) and spectrum bands (n_frames, BANDS) in 0-1."""
    hop = SR / FPS
    t = np.arange(n_frames) / FPS
    pulse = np.zeros(n_frames, np.float32)
    if beats:
        bt = np.array([b[0] for b in beats]); bs = np.array([b[1] for b in beats])
        idx = np.searchsorted(bt, t, side="right") - 1
        ok = idx >= 0
        pulse[ok] = bs[idx[ok]] * np.exp(-(t[ok] - bt[idx[ok]]) / 0.17)
    # loudness
    n_fft = 2048
    pad = np.concatenate([np.zeros(n_fft // 2, np.float32), audio, np.zeros(n_fft, np.float32)])
    starts = (np.arange(n_frames) * hop).astype(np.int64)
    starts = np.minimum(starts, len(pad) - n_fft)
    frames = pad[starts[:, None] + np.arange(n_fft)[None, :]]
    rms = np.sqrt((frames ** 2).mean(1) + 1e-12)
    loud = np.zeros_like(rms)
    acc = 0.0
    for i, v in enumerate(rms):                      # smooth over about half a second
        acc += (v - acc) * 0.08
        loud[i] = acc
    loud = np.clip(loud / (np.percentile(loud, 95) + 1e-9), 0, 1).astype(np.float32)
    # spectrum: log-spaced bands from 50 Hz to 10 kHz, in dB, scaled to the song
    spec = np.abs(np.fft.rfft(frames * np.hanning(n_fft)[None, :].astype(np.float32), axis=1))
    freqs = np.fft.rfftfreq(n_fft, 1 / SR)
    edges = np.geomspace(50, 10000, BANDS + 1)
    bands = np.stack([spec[:, (freqs >= edges[i]) & (freqs < max(edges[i + 1], edges[i] + 12))].mean(1)
                      for i in range(BANDS)], 1)
    db = 20 * np.log10(bands + 1e-6)
    db -= np.percentile(db, 99, axis=0, keepdims=True)                  # each band against its own loud moments
    lvl = np.clip(1 + db / 30.0, 0, 1)
    out = np.zeros_like(lvl)
    cur = np.zeros(BANDS)
    for i in range(n_frames):                                           # jump up at once, fall back gently
        cur = np.maximum(lvl[i], cur * 0.86)
        out[i] = cur
    return pulse, loud, out.astype(np.float32)


def palette(img):
    """Two vivid colours of the cover (0-1 RGB), or the app's own colours for a grey cover."""
    small = img[::16, ::16].reshape(-1, 3)
    mx, mn = small.max(1), small.min(1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    keep = (s > 0.22) & (mx > 0.22)
    if keep.sum() < 6:
        return BRAND
    px, w = small[keep], (s[keep] ** 2) * mx[keep]
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    m, d = px.max(1), px.max(1) - px.min(1) + 1e-6
    hue = np.where(m == r, ((g - b) / d) % 6, np.where(m == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    bins = (hue * 12).astype(int) % 12
    weight = np.bincount(bins, w, 12)
    order = np.argsort(-weight)

    def vivid(i):
        c = (px[bins == i] * w[bins == i, None]).sum(0) / weight[i]
        return np.clip(c / max(c.max(), 1e-6) * 0.96, 0, 1)
    a = vivid(order[0])
    second = next((i for i in order[1:] if weight[i] > weight[order[0]] * 0.15 and
                   min(abs(i - order[0]), 12 - abs(i - order[0])) >= 2), None)
    return a, (vivid(second) if second is not None else a[[2, 0, 1]])


# ---------------------------------------------------------------- drawing

class Renderer:
    def __init__(self, cover, device):
        import torch
        import torch.nn.functional as F
        self.torch, self.F, self.dev = torch, F, device
        tex = torch.from_numpy(cover).permute(2, 0, 1)[None].to(device)               # 1,3,512,512
        self.card = tex
        blur = F.interpolate(tex, size=(20, 20), mode="area")
        blur = F.interpolate(blur, size=(384, 384), mode="bicubic", align_corners=False).clamp(0, 1)
        k = 41
        blur = F.avg_pool2d(F.pad(blur, (k // 2,) * 4, mode="reflect"), k, stride=1)
        self.bg = F.avg_pool2d(F.pad(blur, (k // 2,) * 4, mode="reflect"), k, stride=1)
        self.bright = float((cover @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean())
        a, b = palette(cover)
        self.ca = torch.tensor(a, dtype=torch.float32, device=device).view(3, 1, 1)
        self.cb = torch.tensor(b, dtype=torch.float32, device=device).view(3, 1, 1)
        ys, xs = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32) + 0.5,
                                torch.arange(W, device=device, dtype=torch.float32) + 0.5, indexing="ij")
        self.xs, self.ys = xs, ys
        r = torch.sqrt(((xs - W / 2) / (W * 0.62)) ** 2 + ((ys - H * 0.52) / (H * 0.78)) ** 2)
        self.vignette = (1 - 0.5 * r.clamp(0, 1.25) ** 2.2).clamp(0.3, 1)
        # the soft layers are drawn at half size (they are blurry anyway) on grids in full-size pixel units
        self.xl, self.yl = xs[::2, ::2].contiguous(), ys[::2, ::2].contiguous()
        self.vig_l = self.vignette[::2, ::2].contiguous()
        rng = np.random.default_rng(7)
        self.lights = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(26, 80) * PX, rng.uniform(0.04, 0.1),
                        rng.uniform(6, 16), rng.uniform(0, 6.28), int(rng.integers(2))) for _ in range(14)]

    def _box(self, lx, ly, hw, hh, r, dy=0.0):
        """Signed distance to a rounded rectangle centred at 0 (negative inside)."""
        torch = self.torch
        qx, qy = lx.abs() - (hw - r), (ly - dy).abs() - (hh - r)
        return (torch.sqrt(qx.clamp(min=0) ** 2 + qy.clamp(min=0) ** 2)
                + torch.minimum(torch.maximum(qx, qy), torch.zeros_like(qx)) - r)

    def frame(self, t, pulse, loud, bands):
        return self.frames(np.array([t]), np.array([pulse]), np.array([loud]), bands[None])[0]

    def frames(self, t, pulse, loud, bands):
        """A batch of frames at once (the GPU is far faster that way): arrays of times, beat pulses, loudness and
        spectrum rows in, uint8 (B, H, W, 3) out."""
        torch, F, dev = self.torch, self.F, self.dev
        B = len(t)
        col = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev).view(B, 1, 1)
        t_np = np.asarray(t, np.float64)
        tt, ld = col(t_np), col(loud)
        kick = col(pulse) * (0.35 + 0.65 * ld)
        tau = 2 * math.pi
        size = H * 0.42 * (1 + 0.03 * kick)                                        # the card, per frame
        ccx = W * 0.17
        ccy = H * 0.47 + 9 * PX * torch.sin(tt * tau / 5.5)
        rot = 0.035 * torch.sin(tt * tau / 9.0)
        c, s = torch.cos(rot), torch.sin(rot)
        rr = size * 0.06

        # ---- soft layer, half size: the blurred cover drifting, lights, the card's glow and shadow
        xs, ys = self.xl[None], self.yl[None]
        half = W * (1.18 + 0.05 * torch.sin(tt * tau / 47) + 0.025 * kick) / 2
        bx = W / 2 + W * 0.04 * torch.sin(tt * tau / 53)
        by = H / 2 + H * 0.05 * torch.cos(tt * tau / 41)
        r0 = 0.03 * torch.sin(tt * tau / 61)
        c0, s0 = torch.cos(r0), torch.sin(r0)
        u = ((xs - bx) * c0 + (ys - by) * s0) / half
        v = (-(xs - bx) * s0 + (ys - by) * c0) / half
        img = F.grid_sample(self.bg.expand(B, -1, -1, -1), torch.stack([u, v], -1), mode="bilinear",
                            padding_mode="reflection", align_corners=False)                # B,3,h,w
        grey = img.mean(1, keepdim=True)
        img = grey + (img - grey) * 1.3
        veil = min(0.55, max(0.3, 0.62 - 0.45 * self.bright))
        img = img * (veil + 0.16 * kick + 0.08 * ld)[:, None]
        for (x0, y0, rad, alpha, period, ph, which) in self.lights:
            x = col((x0 + PX * (14 * t_np + 30 * np.sin(t_np / period + ph))) % (W + 160 * PX) - 80 * PX)
            y = col((y0 - 9 * PX * t_np) % (H + 160 * PX) - 80 * PX)
            g = torch.exp(-(((xs - x) ** 2 + (ys - y) ** 2) / (2 * rad * rad)))
            img = img + (self.ca if which else self.cb)[None] * (g * (alpha * (0.6 + 0.8 * ld)))[:, None]
        glow = torch.exp(-(((xs - ccx) ** 2 + (ys - ccy) ** 2) / (2 * (size * 0.62) ** 2)))
        img = img + self.ca[None] * (glow * (0.16 + 0.3 * kick))[:, None]
        lx = (xs - ccx) * c + (ys - ccy) * s
        ly = -(xs - ccx) * s + (ys - ccy) * c
        shadow = torch.sigmoid(-self._box(lx, ly, size / 2, size / 2, rr, dy=size * 0.05) / (size * 0.05)) * 0.6
        img = img * ((1 - shadow) * self.vig_l[None])[:, None]
        img = F.interpolate(img, size=(H, W), mode="bilinear", align_corners=False)

        # ---- the card, full size, only around it (a box big enough for every frame of the batch)
        smax = H * 0.42 * 1.04
        m = smax * 0.62
        x0, x1 = max(0, int(ccx - m)), min(W, int(ccx + m) + 1)
        y0, y1 = max(0, int(H * 0.47 - 10 - m)), min(H, int(H * 0.47 + 10 + m) + 1)
        rx, ry = self.xs[None, y0:y1, x0:x1], self.ys[None, y0:y1, x0:x1]
        lx = (rx - ccx) * c + (ry - ccy) * s
        ly = -(rx - ccx) * s + (ry - ccy) * c
        d = self._box(lx, ly, size / 2, size / 2, rr)
        mask = (0.5 - d).clamp(0, 1)[:, None]
        card = F.grid_sample(self.card.expand(B, -1, -1, -1), torch.stack([lx / (size / 2), ly / (size / 2)], -1),
                             mode="bilinear", padding_mode="zeros", align_corners=False)
        vig = self.vignette[None, None, y0:y1, x0:x1]
        reg = img[:, :, y0:y1, x0:x1]
        reg = reg * (1 - mask) + card * (1.0 + 0.1 * kick)[:, None] * vig * mask
        reg = reg + (torch.exp(-(d ** 2) / 3.0) * 0.22 * (0.4 + kick))[:, None] * vig      # a thin bright rim
        img[:, :, y0:y1, x0:x1] = reg

        # ---- the song's spectrum on the right, with a faint reflection
        vx0, vw, base, vh = W * 0.83 - size / 2, size, H * 0.47 + size * 0.32, size * 0.72
        x0, x1 = max(0, int(W * 0.83 - smax / 2) - 1), min(W, int(W * 0.83 + smax / 2) + 2)
        y0, y1 = max(0, int(H * 0.47 - smax * 0.4 - 10)), min(H, int(H * 0.47 + smax * (0.32 + 0.33)) + 8)
        rx, ry = self.xs[None, y0:y1, x0:x1], self.ys[None, y0:y1, x0:x1]
        pitch = vw / BANDS
        bi = ((rx - vx0) / pitch).floor()
        inside = (bi >= 0) & (bi < BANDS) & ((rx - vx0 - bi * pitch) < pitch * 0.66)
        bt = torch.as_tensor(np.asarray(bands, np.float32), device=dev)                    # B,BANDS
        idx = bi.clamp(0, BANDS - 1).long()
        lv = torch.gather(bt, 1, idx.view(B, -1)).view(idx.shape)
        top = base - (6 * PX + lv * vh)
        up = inside & (ry >= top) & (ry <= base)
        down = inside & (ry > base + 4) & (ry < base + 4 + (base - top) * 0.45)
        mixc = ((base - ry) / vh).clamp(0, 1)[:, None]
        vig = self.vignette[None, None, y0:y1, x0:x1]
        colr = (self.cb[None] * (1 - mixc) + self.ca[None] * mixc) * vig
        fade = (1 - (ry - base - 4) / (vh * 0.45)).clamp(0, 1)[:, None]
        reg = img[:, :, y0:y1, x0:x1]
        reg = torch.where(up[:, None], reg * 0.15 + colr * 0.95, reg)
        reg = torch.where(down[:, None], reg * 0.8 + colr * 0.22 * fade, reg)
        img[:, :, y0:y1, x0:x1] = reg
        return (img.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()


def _set_quality(device):
    """Full size on the graphics card. The processor draws a quarter of the pixels at half the frame rate:
    about 8x faster, and it's a soft moving backdrop either way."""
    global W, H, FPS, PX
    W, H, FPS = (1280, 720, 30) if device != "cpu" else (640, 360, 15)
    PX = H / 720


def make_video(folder, replace=False, device=None, progress=None):
    """Writes video.webm (and background.jpg if there is none) into a chart folder. Returns the video's path,
    or None when the folder has no album cover or already has a video."""
    from .cover import has_cover
    art = has_cover(folder)
    if not art:
        return None
    if has_video(folder) and not replace:
        return None
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    _set_quality(device)
    cover = load_cover(os.path.join(folder, art))
    audio = load_audio(folder)
    n = int(math.ceil(len(audio) / SR * FPS)) + FPS // 2
    pulse, loud, bands = features(audio, n, beat_times(folder, until=n / FPS + 1))
    r = Renderer(cover, device)
    tmp = os.path.join(folder, "video.tmp.webm")
    cmd = [_ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libvpx", "-b:v", "1100k", "-crf", "22", "-deadline", "good", "-cpu-used", "5",
           "-threads", "8", "-auto-alt-ref", "0", "-an", "-f", "webm", tmp]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    still = None
    try:
        batch = 16 if device != "cpu" else 2
        with torch.no_grad():
            for i in range(0, n, batch):
                j = min(n, i + batch)
                fr = r.frames(np.arange(i, j) / FPS, pulse[i:j], loud[i:j], bands[i:j])
                if i <= int(n * 0.4) < j:
                    still = fr[int(n * 0.4) - i]
                enc.stdin.write(fr.tobytes())
                if progress and (i // batch) % 20 == 0:
                    progress(i / n)
        enc.stdin.close()
        err = enc.stderr.read().decode("utf-8", "replace")
        if enc.wait() != 0:
            raise RuntimeError("ffmpeg couldn't encode the video: " + err[-300:])
    except BaseException:
        enc.kill()
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    out = os.path.join(folder, "video.webm")
    os.replace(tmp, out)
    if still is not None and not any(os.path.exists(os.path.join(folder, "background" + e)) for e in (".jpg", ".png", ".jpeg")):
        subprocess.run([_ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-i", "-",
                        "-frames:v", "1", "-q:v", "3", os.path.join(folder, "background.jpg")], input=still.tobytes(), check=False)
    return out


def _one(job):
    import time
    folder, replace = job
    t0 = time.time()
    try:
        out = make_video(folder, replace=replace)
    except Exception as e:                                       # noqa: BLE001
        return "FAILED  %s: %s" % (os.path.basename(folder), e)
    if out:
        return "made    %s  (%.1f MB, %.0f s)" % (os.path.basename(folder), os.path.getsize(out) / 1e6, time.time() - t0)
    return "skipped %s (no album cover, or it already has a video)" % os.path.basename(folder)


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser(description="Make animated album-cover background videos for chart folders.")
    ap.add_argument("folders", nargs="*", help="song folders (default: every chart in Songs\Auto Charts)")
    ap.add_argument("--replace", action="store_true", help="remake videos that are already there")
    ap.add_argument("--workers", type=int, default=1, help="songs to make at once")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    folders = args.folders
    if not folders:
        from . import paths
        root = paths.auto_dir()
        folders = [os.path.join(root, n) for n in sorted(os.listdir(root))
                   if os.path.exists(os.path.join(root, n, "notes.chart"))]
    jobs = [(f, args.replace) for f in folders]
    print("%d song folder(s)" % len(jobs), flush=True)
    if args.workers <= 1:
        for j in jobs:
            print(_one(j), flush=True)
    else:
        with ProcessPoolExecutor(args.workers) as ex:
            for line in ex.map(_one, jobs):
                print(line, flush=True)


if __name__ == "__main__":
    sys.exit(main())
