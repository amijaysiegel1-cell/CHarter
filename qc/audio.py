"""Loading, separating and saving audio, plus reading tags and cover art."""

import base64
import glob
import hashlib
import os
import shutil
import subprocess

import numpy as np

SR_FULL = 44100      # Demucs and the exported song run at this rate
SR = 22050           # analysis rate
SPLIT_SEED = 1234   # Demucs's random time shift, fixed so the same song always splits the same way

GENERIC_NAMES = {"song", "guitar", "audio", "track", "mix", "rhythm", "full", "music"}

AUDIO_EXTS = {".mp3", ".ogg", ".opus", ".flac", ".wav", ".m4a", ".aac", ".wma", ".webm", ".mp4", ".aiff", ".aif", ".alac"}

_ffmpeg = None

# ---------------------------------------------------------------- stem cache files
# Separated instruments are cached so a song is split only once. Older caches hold <key>.npz (16-bit floats,
# about 75 MB a song); new ones hold <key>.stems.flac (lossless 16-bit, every instrument a channel, about half
# the size) plus <key>.stems.txt (channel names and the scale they were stored at).
STEM_FLAC = ".stems.flac"
STEM_INFO = ".stems.txt"


def stems_path(cache_dir, key):
    """The cached stems file for key, or None."""
    for ext in (STEM_FLAC, ".npz"):
        p = os.path.join(cache_dir, key + ext)
        if os.path.exists(p):
            return p
    return None


def has_stems(cache_dir, key):
    return stems_path(cache_dir, key) is not None


def save_stems(cache_dir, key, stems):
    """Write {name: mono float array at SR} as one lossless multichannel FLAC (+ its .stems.txt)."""
    import json
    import soundfile as sf
    os.makedirs(cache_dir, exist_ok=True)
    names = list(stems)
    n = max(len(v) for v in stems.values())
    data = np.zeros((n, len(names)), np.float32)
    for i, k in enumerate(names):
        v = np.asarray(stems[k], np.float32)
        data[:len(v), i] = v
    # every instrument scaled to full range on its own, so quiet ones keep their detail at 16 bits
    peak = np.abs(data).max(axis=0)
    gains = np.where(peak > 0, peak / 0.999, 1.0).astype(np.float64)
    tmp = os.path.join(cache_dir, key + ".tmp.flac")
    sf.write(tmp, data / gains[None, :].astype(np.float32), SR, subtype="PCM_16", format="FLAC")
    with open(os.path.join(cache_dir, key + STEM_INFO), "w", encoding="utf-8") as fh:
        json.dump({"names": names, "gains": [float(g) for g in gains], "sr": SR, "frames": int(n)}, fh)
    os.replace(tmp, os.path.join(cache_dir, key + STEM_FLAC))


def load_stems(cache_dir, key):
    """{name: mono float32 at SR} from either cache format, or None."""
    p = stems_path(cache_dir, key)
    if p is None:
        return None
    if p.endswith(".npz"):
        with np.load(p) as d:
            return {k: d[k].astype(np.float32) for k in d.files}
    import json
    import soundfile as sf
    with open(os.path.join(cache_dir, key + STEM_INFO), encoding="utf-8") as fh:
        info = json.load(fh)
    data, _ = sf.read(p, dtype="float32", always_2d=True)
    gains = info.get("gains") or [info.get("gain", 1.0)] * len(info["names"])
    return {k: np.ascontiguousarray(data[:, i] * np.float32(gains[i])) for i, k in enumerate(info["names"])}


def find_ffmpeg():
    global _ffmpeg
    if _ffmpeg:
        return _ffmpeg
    exe = shutil.which("ffmpeg")
    if not exe:
        try:                                         # the copy setup.bat installs with pip
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:                            # noqa: BLE001
            exe = None
    if not exe:
        base = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages")
        hits = sorted(glob.glob(os.path.join(base, "Gyan.FFmpeg*", "*", "bin", "ffmpeg.exe")))
        exe = hits[-1] if hits else None
    if not exe:
        raise RuntimeError("ffmpeg isn't installed. Run setup.bat again: it installs it")
    _ffmpeg = exe
    return exe


def load_audio(path, sr=SR_FULL, channels=2):
    """Decode any audio file to float32, shape (channels, samples)."""
    cmd = [find_ffmpeg(), "-v", "error", "-nostdin", "-i", path, "-vn",
           "-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(channels), "-ar", str(sr), "-"]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        print(res.stderr.decode("utf-8", "replace").strip()[-600:])
        raise RuntimeError("this file has no sound CHarter can read. It may be damaged, copy-protected or not a song")
    return np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, channels).T.copy()


def write_ogg(audio, path, sr=SR_FULL):
    """audio: (2, samples) float32 -> Ogg Vorbis file."""
    cmd = [find_ffmpeg(), "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(audio.shape[0]),
           "-i", "-", "-c:a", "libvorbis", "-q:a", "6", path]
    res = subprocess.run(cmd, input=np.ascontiguousarray(audio.T, dtype=np.float32).tobytes(), capture_output=True)
    if res.returncode != 0:
        raise RuntimeError("couldn't save the audio: " + res.stderr.decode("utf-8", "replace").strip()[-300:])


def to_mono_sr(x, sr_in=SR_FULL, sr_out=SR):
    import librosa
    mono = x.mean(axis=0) if x.ndim == 2 else x
    return librosa.resample(mono.astype(np.float32), orig_sr=sr_in, target_sr=sr_out, res_type="soxr_hq")


# ---------------------------------------------------------------- separation

_model = None


def _get_model(device):
    global _model
    if _model is None:
        from demucs.pretrained import get_model
        _model = get_model("htdemucs_6s")
        _model.eval()
    _model.to(device)
    return _model


class _Progress:
    """Stands in for demucs's tqdm while it separates, to report how much of the song is done."""
    def __init__(self, report, runs):
        self.report, self.runs, self.run = report, max(1, runs), 0

    def tqdm(self, chunks, **_):
        chunks = list(chunks)
        for i, c in enumerate(chunks):
            yield c                                  # demucs separates this chunk, then asks for the next
            self.report(0.95 * min(1.0, (self.run + (i + 1) / len(chunks)) / self.runs))   # the rest: tidying up
        self.run += 1


def separate(audio, device=None, cache_dir=None, cache_key=None, progress=None):
    """Split a (2, n) 44.1 kHz mix into stems. Returns {name: mono float32 at SR} plus 'mix'.
    progress(fraction), if given, hears how far the separation has got."""
    if cache_dir and cache_key:
        cached = load_stems(cache_dir, cache_key)
        if cached is not None:
            if progress:
                progress(1.0)
            return cached

    import torch
    from demucs.apply import apply_model
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _get_model(device)
    wav = torch.from_numpy(audio)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    import demucs.apply as dapply
    real_tqdm = dapply.tqdm
    if progress:
        dapply.tqdm = _Progress(progress, len(getattr(model, "models", [model])))
    # Demucs shifts the song by a random amount (up to half a second) before splitting it. A fixed seed
    # makes that shift the same every time, so the same song always gives the same stems and the same chart.
    import random
    rstate = random.getstate()
    random.seed(SPLIT_SEED)
    try:
        with torch.no_grad():
            out = apply_model(model, wav[None], device=device, shifts=1, split=True, overlap=0.25,
                              progress=bool(progress))[0]
    finally:
        random.setstate(rstate)
        dapply.tqdm = real_tqdm
    out = (out * std + mean).cpu().numpy()
    stems = {name: to_mono_sr(out[i]) for i, name in enumerate(model.sources)}
    stems["mix"] = to_mono_sr(audio)
    if device == "cuda":
        torch.cuda.empty_cache()

    if cache_dir and cache_key:
        save_stems(cache_dir, cache_key, stems)
    return stems


def file_key(path):
    st = os.stat(path)
    h = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")).hexdigest()
    return h[:16]


# ---------------------------------------------------------------- tags and art

def _title_first(folder, left, right):
    """Is a file named "left - right" really "Title - Artist"? Some downloaders name files that way.
    Tell by the neighbours: an artist repeats across a folder of songs, titles don't."""
    try:
        names = [os.path.splitext(n)[0] for n in os.listdir(folder) if os.path.splitext(n)[1].lower() in AUDIO_EXTS]
    except OSError:
        return False
    pairs = [[x.strip().lower() for x in n.split(" - ", 1)] for n in names if " - " in n]
    left_n = sum(1 for p in pairs if p[0] == left.lower())
    right_n = sum(1 for p in pairs if p[1] == right.lower())
    return right_n >= 2 and right_n > left_n


def read_tags(path):
    meta = {"title": "", "artist": "", "album": "", "genre": "", "year": ""}
    try:
        from mutagen import File as MFile
        f = MFile(path, easy=True)
        if f is not None and f.tags:
            def g(k):
                v = f.tags.get(k)
                return str(v[0]).strip() if v else ""
            meta.update(title=g("title"), artist=g("artist"), album=g("album"), genre=g("genre"),
                        year=(g("date") or g("year"))[:4])
    except Exception:
        pass
    stem = os.path.splitext(os.path.basename(path))[0]
    folder = os.path.dirname(os.path.abspath(path))
    if (not meta["title"] or not meta["artist"]) and stem.lower() in GENERIC_NAMES:
        # e.g. a Clone Hero / Rock Band song folder: take the names from song.ini or the folder
        ini = os.path.join(folder, "song.ini")
        if os.path.exists(ini):
            import re
            text = open(ini, encoding="utf-8", errors="replace").read()
            for key, field in (("name", "title"), ("artist", "artist"), ("album", "album"), ("genre", "genre"), ("year", "year")):
                m = re.search(r"^\s*" + key + r"\s*=\s*(.+?)\s*$", text, re.M | re.I)
                if m and not meta[field]:
                    meta[field] = m.group(1)
        if not meta["title"] or not meta["artist"]:
            stem = os.path.basename(folder)
            if stem.endswith(")") and " (" in stem:
                stem = stem[:stem.rfind(" (")]           # drop a trailing "(charter)"
    if not meta["title"] or not meta["artist"]:
        if " - " in stem:
            a, t = (x.strip() for x in stem.split(" - ", 1))
            swapped = _title_first(folder, a, t)
            if swapped:
                a, t = t, a
            # both names are a guess from the file name: chart_song checks their order online
            meta["guessed"] = not swapped and not meta["artist"] and not meta["title"]
            meta["artist"] = meta["artist"] or a
            meta["title"] = meta["title"] or t
        else:
            meta["title"] = meta["title"] or stem.strip()
            meta["artist"] = meta["artist"] or "Unknown Artist"
    return meta


def extract_art(path):
    """Returns (bytes, extension) of embedded cover art (or an album/cover/folder image beside it), or None."""
    art = _embedded_art(path)
    if art:
        return art
    folder = os.path.dirname(os.path.abspath(path))
    for name in ("album", "cover", "folder", "front"):
        for ext in (".png", ".jpg", ".jpeg"):
            p = os.path.join(folder, name + ext)
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    return fh.read(), (".png" if ext == ".png" else ".jpg")
    return None


def _embedded_art(path):
    try:
        from mutagen import File as MFile
        f = MFile(path)
    except Exception:
        return None
    if f is None:
        return None

    def ext_for(data, mime=""):
        if data[:8] == b"\x89PNG\r\n\x1a\n" or "png" in (mime or ""):
            return ".png"
        return ".jpg"

    try:
        pics = getattr(f, "pictures", None)          # FLAC
        if pics:
            return pics[0].data, ext_for(pics[0].data, pics[0].mime)
        tags = f.tags
        if tags is None:
            return None
        if hasattr(tags, "getall"):                    # ID3 (mp3)
            apic = tags.getall("APIC")
            if apic:
                return apic[0].data, ext_for(apic[0].data, apic[0].mime)
        if "covr" in tags:                             # MP4 / m4a
            data = bytes(tags["covr"][0])
            return data, ext_for(data)
        mbp = tags.get("metadata_block_picture")       # Ogg / Opus
        if mbp:
            from mutagen.flac import Picture
            pic = Picture(base64.b64decode(mbp[0]))
            return pic.data, ext_for(pic.data, pic.mime)
    except Exception:
        return None
    return None
