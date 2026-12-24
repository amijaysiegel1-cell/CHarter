"""Clone Hero customization: color profiles (notes, fret buttons, held notes, flames, Star Power), highways
(the fretboard the notes scroll on: still images and animated loops), song highways made from album covers,
and CHarter's song-list icon.

Everything goes where Clone Hero looks for it (Documents\\Clone Hero\\Custom, or a song's own folder):
    Custom\\Colors\\<name>.ini                    color profile; pick it in Clone Hero: Start on your profile > Color Profile
    Custom\\Highways\\<name>.png                  still highway, 512 x 1024 recommended
    Custom\\Video Highways\\<name>\\highway.webm   animated highway (VP8 .webm only)
    <song folder>\\highway.png                    this song's own highway (Settings > Gameplay > Song Highways)
    Custom\\Game Icons\\charter.png               song-list icon, used by song.ini `icon = charter`
Clone Hero reads custom content when it starts, so restart it after adding some.
Clone Hero (v1) has no way to swap the 3D models of notes or buttons; their colors are what can change.
"""

import base64
import configparser
import os
import re

import numpy as np

from . import paths

CH_DIR = paths.ch_dir()
CUSTOM_DIR = os.path.join(CH_DIR, "Custom")
COLORS_DIR = os.path.join(CUSTOM_DIR, "Colors")
HIGHWAYS_DIR = os.path.join(CUSTOM_DIR, "Highways")
VIDEO_HIGHWAYS_DIR = os.path.join(CUSTOM_DIR, "Video Highways")
ICONS_DIR = os.path.join(CUSTOM_DIR, "Game Icons")
BACKGROUNDS_DIR = os.path.join(CUSTOM_DIR, "Image Backgrounds")
ICON_NAME = "charter"
HIGHWAY_SIZE = (512, 1024)

# Clone Hero's default colors (the keys of its DefaultColors.ini). Used when the user's copy is missing.
DEFAULTS = {
    "guitar": {
        "striker_base_orange": "#FFFFFF", "striker_base_blue": "#FFFFFF", "striker_base_yellow": "#FFFFFF",
        "striker_base_red": "#FFFFFF", "striker_base_green": "#FFFFFF",
        "striker_head_light_open": "#FFCE86", "striker_head_light_orange": "#FFB300",
        "striker_head_light_blue": "#0089FF", "striker_head_light_yellow": "#FFFF00",
        "striker_head_light_red": "#FF0000", "striker_head_light_green": "#00FF00",
        "striker_head_cover_orange": "#FFB300", "striker_head_cover_blue": "#0089FF",
        "striker_head_cover_yellow": "#FFFF00", "striker_head_cover_red": "#FF0000",
        "striker_head_cover_green": "#00FF00",
        "striker_cover_orange": "#FFB300", "striker_cover_blue": "#0089FF", "striker_cover_yellow": "#FFFF00",
        "striker_cover_red": "#FF0000", "striker_cover_green": "#00FF00",
        "sustain_sp_active": "#00FFFF", "sustain_sp_phrase_active": "#00FFFF", "sustain_sp_phrase": "#00FFFF",
        "sustain_open": "#DB33F9", "sustain_orange": "#FFD23B", "sustain_blue": "#00C5FF",
        "sustain_yellow": "#FFFF00", "sustain_red": "#FF0000", "sustain_green": "#00FF00",
        "note_anim_sp_active": "#51FFFF", "note_anim_sp_phrase_active": "#FFFFFF", "note_anim_sp_phrase": "#51FFFF",
        "note_anim_open": "#FFFFFF", "note_anim_orange": "#FFBE28", "note_anim_blue": "#77D1FF",
        "note_anim_yellow": "#FFFF57", "note_anim_red": "#FF8B8B", "note_anim_green": "#00FF00",
        "note_sp_active": "#00FFFF", "note_sp_phrase_active": "#00FFFF", "note_sp_phrase": "#00FFFF",
        "note_open": "#BA00FF", "note_orange": "#FFB300", "note_blue": "#0089FF", "note_yellow": "#FFFF00",
        "note_red": "#FF0000", "note_green": "#00FF00",
    },
    "drums": {
        "drums_striker_base_green": "#FFFFFF", "drums_striker_base_blue": "#FFFFFF",
        "drums_striker_base_yellow": "#FFFFFF", "drums_striker_base_red": "#FFFFFF",
        "drums_striker_head_light_kick": "#FFCE86", "drums_striker_head_light_green": "#00FF00",
        "drums_striker_head_light_blue": "#0089FF", "drums_striker_head_light_yellow": "#FFFF00",
        "drums_striker_head_light_red": "#FF0000", "drums_striker_head_cover_green": "#00FF00",
        "drums_striker_head_cover_blue": "#0089FF", "drums_striker_head_cover_yellow": "#FFFF00",
        "drums_striker_head_cover_red": "#FF0000", "drums_striker_cover_green": "#00FF00",
        "drums_striker_cover_blue": "#0089FF", "drums_striker_cover_yellow": "#FFFF00",
        "drums_striker_cover_red": "#FF0000",
        "note_anim_kick_sp_active": "#00FFFF", "note_overlay_kick_sp_phrase": "#00D7D7",
        "note_anim_kick_sp_phrase_active": "#FFFFFF", "note_anim_kick_sp_phrase": "#FFFF00",
        "note_kick_sp_active": "#009178", "note_kick_sp_phrase_active": "#FFFFFF", "note_kick_sp_phrase": "#FF4600",
        "note_anim_kick": "#FFFF00", "note_kick": "#FF4600",
        "cym_anim_sp_active": "#7CFFD6", "cym_anim_sp_phrase_active": "#FFFFFF", "cym_anim_sp_phrase": "#7CFFD6",
        "cym_anim_blue": "#609EFF", "cym_anim_yellow": "#FFEF5B", "cym_anim_red": "#FF8B8B",
        "cym_anim_green": "#A5FF7B", "cym_sp_active": "#7CFFD6", "cym_sp_phrase_active": "#7CFFD6",
        "cym_sp_phrase": "#7CFFD6", "cym_blue": "#1D63FF", "cym_yellow": "#FFE531", "cym_red": "#FF4663",
        "cym_green": "#0CFF0C",
        "tom_anim_sp_active": "#51FFFF", "tom_anim_sp_phrase_active": "#FFFFFF", "tom_anim_sp_phrase": "#51FFFF",
        "tom_anim_blue": "#2685FF", "tom_anim_yellow": "#FFFF26", "tom_anim_red": "#FF2F2F",
        "tom_anim_green": "#19FF19", "tom_sp_active": "#00FFFF", "tom_sp_phrase_active": "#00FFFF",
        "tom_sp_phrase": "#00FFFF", "tom_blue": "#0089FF", "tom_yellow": "#FFFF00", "tom_red": "#FF0000",
        "tom_green": "#00FF00",
    },
    "other": {
        "leaderboard_third": "#75551D", "leaderboard_second": "#C5C5C5", "leaderboard_first": "#DABA37",
        "combo_sp_active_glow": "#FFFFFF", "combo_four_glow": "#E8B1FF", "combo_three_glow": "#F0FFF0",
        "combo_two_glow": "#FFFF00", "combo_sp_active": "#00CCCC", "combo_four": "#874E9E",
        "combo_three": "#00FF00", "combo_two": "#D55800", "combo_one": "#FFDD00",
        "striker_hold_spark_sp_active": "#FF1200", "striker_hold_spark": "#FF1200",
        "striker_hit_particles_sp_active": "#00FFFF", "striker_hit_particles": "#FF5000",
        "striker_hit_flame_sp_active": "#00FFFF", "striker_hit_flame": "#FFB76D",
        "striker_hit_flame_kick": "#FFB300", "striker_hit_flame_open": "#BA00FF",
        "sp_bar_arrow": "#7FFFFF", "sp_bar_elec": "#7F9999", "sp_bar_color": "#003333",
        "sp_gain_lightning_secondary": "#BFE5BF", "sp_gain_lightning": "#2FCCCC", "sp_act_animation": "#00C1E5",
        "sp_act_flash": "#0029BF", "general_sp_active": "#FFFFFF", "general_sp": "#00FFFF",
    },
}
SECTION_ORDER = ("sixfret", "drums", "other", "guitar")
HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _safe_name(name, default="CHarter"):
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", (name or "").strip()).strip(" .")
    return (name or default)[:60]


# ---------------------------------------------------------------- color profiles

def _read_ini(path):
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    cp.optionxform = str
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        cp.read_file(fh)
    return {s: dict(cp.items(s)) for s in cp.sections()}


def default_colors():
    """Clone Hero's own defaults: the user's DefaultColors.ini if there is one (it has every key of their
    Clone Hero version), else the copy above."""
    out = {s: dict(v) for s, v in DEFAULTS.items()}
    p = os.path.join(COLORS_DIR, "DefaultColors.ini")
    if os.path.exists(p):
        try:
            for s, kv in _read_ini(p).items():
                out.setdefault(s, {}).update({k: v.strip().upper() for k, v in kv.items()})
        except (OSError, configparser.Error):
            pass
    return out


def list_profiles():
    if not os.path.isdir(COLORS_DIR):
        return []
    return sorted(os.path.splitext(n)[0] for n in os.listdir(COLORS_DIR)
                  if n.lower().endswith(".ini") and n.lower() != "defaultcolors.ini")


def read_profile(name):
    base = default_colors()
    p = os.path.join(COLORS_DIR, _safe_name(name) + ".ini")
    if os.path.exists(p):
        for s, kv in _read_ini(p).items():
            base.setdefault(s, {}).update({k: v.strip().upper() for k, v in kv.items()})
    return base


def write_profile(name, colors):
    """colors: {section: {key: "#RRGGBB"}}; keys left out keep Clone Hero's defaults. Never touches
    DefaultColors.ini (Clone Hero's own file)."""
    name = _safe_name(name)
    if name.lower() == "defaultcolors":
        name = "DefaultColors (CHarter)"
    full = default_colors()
    for s, kv in (colors or {}).items():
        for k, v in (kv or {}).items():
            if isinstance(v, str) and HEX.match(v.strip()):
                full.setdefault(s, {})[k] = v.strip().upper()
    os.makedirs(COLORS_DIR, exist_ok=True)
    order = [s for s in SECTION_ORDER if s in full] + [s for s in full if s not in SECTION_ORDER]
    lines = []
    for s in order:
        lines.append("[%s]" % s)
        lines += ["%s = %s" % (k, v) for k, v in full[s].items()]
        lines.append("")
    path = os.path.join(COLORS_DIR, name + ".ini")
    with open(path, "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------- highways

def _decode_data(data):
    """A data: URL or plain base64 -> bytes."""
    if isinstance(data, str) and data.startswith("data:"):
        data = data.split(",", 1)[1]
    return base64.b64decode(data)


def list_highways():
    still = sorted(n for n in os.listdir(HIGHWAYS_DIR) if n.lower().endswith((".png", ".jpg", ".jpeg"))) \
        if os.path.isdir(HIGHWAYS_DIR) else []
    video = sorted(n for n in os.listdir(VIDEO_HIGHWAYS_DIR)
                   if os.path.isdir(os.path.join(VIDEO_HIGHWAYS_DIR, n))) if os.path.isdir(VIDEO_HIGHWAYS_DIR) else []
    return {"still": still, "video": video}


def save_highway(name, png_data):
    raw = _decode_data(png_data)
    if not raw.startswith(b"\x89PNG"):
        raise ValueError("not a PNG image")
    os.makedirs(HIGHWAYS_DIR, exist_ok=True)
    path = os.path.join(HIGHWAYS_DIR, _safe_name(name) + ".png")
    with open(path, "wb") as fh:
        fh.write(raw)
    return path


def save_video_highway(name, webm_data):
    raw = _decode_data(webm_data)
    if raw[:4] != b"\x1a\x45\xdf\xa3":
        raise ValueError("not a WebM video")
    d = os.path.join(VIDEO_HIGHWAYS_DIR, _safe_name(name))
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "highway.webm")
    with open(path, "wb") as fh:
        fh.write(raw)
    return path


def encode_video_highway(name, frames, fps=30):
    """Frames (JPEG/PNG data URLs, drawn in the page) -> Custom\Video Highways\<name>\highway.webm, VP8 as
    Clone Hero requires. Encoded by ffmpeg, so the timing is exact however fast the page drew them."""
    import subprocess
    from .audio import find_ffmpeg
    if not frames:
        raise ValueError("no frames")
    d = os.path.join(VIDEO_HIGHWAYS_DIR, _safe_name(name))
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, "highway.webm")
    data = b"".join(_decode_data(f) for f in frames)
    cmd = [find_ffmpeg(), "-y", "-v", "error", "-f", "image2pipe", "-framerate", str(int(fps)), "-i", "-",
           "-c:v", "libvpx", "-b:v", "5M", "-pix_fmt", "yuv420p", "-auto-alt-ref", "0", "-an", out + ".tmp.webm"]
    r = subprocess.run(cmd, input=data, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg couldn't make the video: " + r.stderr.decode(errors="replace")[-300:])
    os.replace(out + ".tmp.webm", out)
    return out


def save_background(name, data):
    raw = _decode_data(data)
    ext = ".png" if raw.startswith(b"\x89PNG") else ".jpg"
    os.makedirs(BACKGROUNDS_DIR, exist_ok=True)
    path = os.path.join(BACKGROUNDS_DIR, _safe_name(name) + ext)
    with open(path, "wb") as fh:
        fh.write(raw)
    return path


# ---------------------------------------------------------------- song highways from album covers

COVER_NAMES = ("album.jpg", "album.png", "album.jpeg")
STYLES = ("cover", "cover-lanes", "glass", "dark")


def write_png(path_or_none, rgb):
    """(h, w, 3|4) uint8 -> PNG bytes (written to path if given). No image library needed."""
    import struct
    import zlib
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w, c = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6 if c == 4 else 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 7)) + chunk(b"IEND", b""))
    if path_or_none:
        tmp = path_or_none + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(png)
        os.replace(tmp, path_or_none)
    return png


def _palette(img, k=3):
    """A few strong colors from an image (float 0-1, h x w x 3): the most common saturated ones."""
    small = img[::max(1, img.shape[0] // 48), ::max(1, img.shape[1] // 48)].reshape(-1, 3) * 255
    mx, mn = small.max(1), small.min(1)
    sat = (mx - mn) / np.maximum(mx, 1)
    keep = small[(sat > 0.25) & (mx > 60)]
    if len(keep) < 20:
        keep = small
    q = (keep // 32).astype(int)
    codes = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    out = []
    for c in np.bincount(codes).argsort()[::-1][:k]:
        if (codes == c).any():
            out.append(tuple(int(x) for x in keep[codes == c].mean(0)))
    return out or [(255, 154, 60)]


def _line(a, x0, x1, y0, y1, color, alpha):
    """Blend a solid rectangle into a float image (0-255)."""
    a[y0:y1, x0:x1] = a[y0:y1, x0:x1] * (1 - alpha) + np.asarray(color, np.float32) * alpha


def make_song_highway(cover_path, style="cover-lanes", darken=0.55, blur=6.0):
    """A 512 x 1024 highway image (uint8 RGB array) from an album cover."""
    from scipy.ndimage import gaussian_filter
    from .background import load_cover
    W, H = HIGHWAY_SIZE
    img = load_cover(cover_path, H)                              # (1024, 1024, 3), 0-1
    pal = _palette(img)
    x0 = (H - W) // 2
    hw = img[:, x0:x0 + W].copy()                                # the middle half of the cover
    if style == "glass":
        blur = max(blur, 14.0)
    if blur > 0:
        # blurred with mirrored copies above and below, so the top and bottom edges meet when Clone Hero repeats it
        tall = np.concatenate([hw[::-1], hw, hw[::-1]], axis=0)
        tall = gaussian_filter(tall, sigma=(blur, blur, 0), mode="nearest")
        hw = tall[H:2 * H]
    a = hw * 255.0
    dk = darken if style != "dark" else min(0.8, darken + 0.2)
    a *= (1.0 - dk)
    x = np.linspace(-1, 1, W)[None, :, None]
    a *= 1.0 - 0.35 * np.abs(x) ** 3                           # darker toward the edges: notes stand out
    if style in ("cover-lanes", "glass", "dark"):
        for i in range(1, 5):                                    # lane dividers
            xx = int(W * i / 5)
            _line(a, xx - 1, xx + 1, 0, H, (255, 255, 255), 0.15)
        for e0, e1 in ((0, 7), (W - 7, W)):                      # side rails in the cover's own color
            _line(a, e0, e1, 0, H, pal[0], 0.8)
        for yy in range(0, H, H // 4):                           # beat lines (the image repeats every 1024 px)
            _line(a, 0, W, yy, yy + 3, (255, 255, 255), 0.09)
    return np.clip(a, 0, 255).astype(np.uint8)


def song_highway(folder, style="cover-lanes", replace=False):
    """Write <folder>\highway.png from its album cover. Returns (status, path)."""
    out = os.path.join(folder, "highway.png")
    if os.path.exists(out) and not replace:
        return "had", out
    cover = next((os.path.join(folder, n) for n in COVER_NAMES if os.path.exists(os.path.join(folder, n))), None)
    if cover is None:
        return "no cover", None
    write_png(out, make_song_highway(cover, style))
    return "made", out


def highway_preview(cover_path, style="cover-lanes"):
    return "data:image/png;base64," + base64.b64encode(write_png(None, make_song_highway(cover_path, style))).decode()


# ---------------------------------------------------------------- song-list icon

def make_icon(size=256):
    """CHarter's icon: three note blocks on a dark rounded square (the app's own logo). RGBA uint8."""
    ss = 4                                                        # drawn 4x larger, then averaged: smooth edges
    n = size * ss
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / (n / 32.0)  # in the logo's 32-unit grid
    img = np.zeros((n, n, 4), np.float32)

    def rrect(x, y, w, h, r):
        dx = np.maximum(np.maximum(x + r - xx, xx - (x + w - r)), 0)
        dy = np.maximum(np.maximum(y + r - yy, yy - (y + h - r)), 0)
        return (dx * dx + dy * dy) <= r * r

    img[rrect(0, 0, 32, 32, 6)] = (42, 48, 53, 255)
    for x, y, col in ((5, 18, (53, 212, 111)), (13, 11, (255, 79, 99)), (21, 15, (255, 154, 60))):
        img[rrect(x, y, 7, 5, 1.2)] = col + (255,)
    img = img.reshape(size, ss, size, ss, 4).mean((1, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def install_icon():
    os.makedirs(ICONS_DIR, exist_ok=True)
    path = os.path.join(ICONS_DIR, ICON_NAME + ".png")
    write_png(path, make_icon())
    return path


def icon_installed():
    return os.path.exists(os.path.join(ICONS_DIR, ICON_NAME + ".png"))


def set_song_icon(folder, icon=ICON_NAME):
    """song.ini `icon = charter` (keeps every other line as it is). Returns True if the file changed."""
    p = os.path.join(folder, "song.ini")
    if not os.path.exists(p):
        return False
    raw = open(p, "rb").read()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig", errors="replace")
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.split("=", 1)[0].strip().lower() == "icon":
            if line.split("=", 1)[-1].strip() == icon:
                return False
            lines[i] = "icon = " + icon
            break
    else:
        at = next((i + 1 for i, line in enumerate(lines) if line.strip().lower() in ("[song]", "[song ]")), len(lines))
        lines.insert(at, "icon = " + icon)
    with open(p, "wb") as fh:                      # a normal write: the new modified time tells Clone Hero
        fh.write((b"\xef\xbb\xbf" if bom else b"") + (nl.join(lines) + nl).encode("utf-8"))
    return True


def status():
    return {"ch_dir": CH_DIR, "custom_dir": CUSTOM_DIR, "exists": os.path.isdir(CH_DIR),
            "profiles": list_profiles(), "highways": list_highways(), "icon": icon_installed(),
            "defaults": default_colors()}


__all__ = ["status", "default_colors", "list_profiles", "read_profile", "write_profile", "list_highways",
           "save_highway", "save_video_highway", "save_background", "song_highway", "make_song_highway",
           "highway_preview", "install_icon", "set_song_icon", "make_icon", "STYLES", "CUSTOM_DIR"]
