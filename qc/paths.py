"""Where Clone Hero keeps its files on this PC.

Clone Hero's folder is "Clone Hero" inside the Documents folder, which Windows may have moved (to OneDrive,
or another drive), so it's looked up rather than assumed. Its songs folder is the first folder listed under
[directories] in Clone Hero's settings.ini, or its own Songs folder when none is set.
Tests point CHARTER_CH_DIR and CHARTER_SONGS_DIR at scratch folders.
"""

import configparser
import os


def documents_dir():
    if os.name == "nt":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(1024)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:   # CSIDL_PERSONAL
                return buf.value
        except Exception:                            # noqa: BLE001
            pass
    return os.path.join(os.path.expanduser("~"), "Documents")


def ch_dir():
    return os.environ.get("CHARTER_CH_DIR") or os.path.join(documents_dir(), "Clone Hero")


def ch_song_dirs():
    """The song folders Clone Hero's settings.ini lists (they exist), in its order."""
    ini = os.path.join(ch_dir(), "settings.ini")
    if not os.path.exists(ini):
        return []
    cp = configparser.RawConfigParser(strict=False, interpolation=None)
    try:
        cp.read(ini, encoding="utf-8-sig")
    except (configparser.Error, UnicodeDecodeError):
        return []
    if not cp.has_section("directories"):
        return []
    keys = sorted((k for k in cp.options("directories") if k.startswith("path") and k[4:].isdigit()),
                  key=lambda k: int(k[4:]))
    out = []
    for k in keys:
        p = cp.get("directories", k).strip().strip('"')
        if p and os.path.isdir(p):
            out.append(os.path.normpath(p))
    return out


def songs_dir():
    env = os.environ.get("CHARTER_SONGS_DIR")
    if env:
        return env
    dirs = ch_song_dirs()
    return dirs[0] if dirs else os.path.join(ch_dir(), "Songs")


def auto_dir():
    return os.path.join(songs_dir(), "Auto Charts")
