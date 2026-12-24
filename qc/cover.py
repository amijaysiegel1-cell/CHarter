"""Album covers for charts: from the song file's own tags, or looked up online by artist and title.

The online lookup asks Deezer's public search, then Apple's iTunes Search if Deezer has nothing (neither needs
an account or key), picks the result whose artist and title match, and downloads its cover at about 500x500,
the size Clone Hero shows. Only the artist and title are sent.
"""

import json
import os
import re
import urllib.parse
import urllib.request

IMAGE_NAMES = ("album.png", "album.jpg", "album.jpeg")
UA = {"User-Agent": "QuickCharter/1.0"}
# versions of a song that aren't the original recording, unless the title asks for them
NOT_ORIGINAL = re.compile(r"instrumental|karaoke|originally performed|tribute|cover|remix|slowed|sped up|reverb|"
                          r"demo|live|acoustic|8-bit|lullaby|piano version|re-?recorded", re.I)


def norm(s):
    s = (s or "").lower().replace("&", "and")
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)           # (feat. x), [remastered]
    s = re.sub(r"\b(feat|ft|featuring)\b.*", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def has_cover(folder):
    return next((n for n in IMAGE_NAMES if os.path.exists(os.path.join(folder, n))), None)


def _score(r, artist, title):
    a, t = norm(artist), norm(title)
    ra, rt = norm(r.get("artistName")), norm(r.get("trackName"))
    if not ra or not rt:
        return -1
    s = 0
    if ra == a:
        s += 4
    elif a and (a in ra or ra in a):
        s += 2
    else:
        return -1                                        # another artist's song with the same name
    if rt == t:
        s += 4
    elif t and (rt.startswith(t) or t.startswith(rt)):
        s += 1
    else:
        return -1
    for field in ("trackName", "collectionName", "artistName"):
        if NOT_ORIGINAL.search(r.get(field) or "") and not NOT_ORIGINAL.search(title or ""):
            s -= 3
    if "single" in (r.get("collectionName") or "").lower():
        s -= 0.5                                         # prefer the album over the single
    return s


def _get_json(url, timeout):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as resp:
        return json.load(resp)


def _deezer(artist, title, timeout):
    q = 'artist:"%s" track:"%s"' % (artist, title) if artist else title
    d = _get_json("https://api.deezer.com/search?" + urllib.parse.urlencode({"q": q, "limit": 25}), timeout)
    return [{"artistName": (r.get("artist") or {}).get("name"), "trackName": r.get("title"),
             "collectionName": (r.get("album") or {}).get("title"), "album_id": (r.get("album") or {}).get("id"),
             "art": (r.get("album") or {}).get("cover_big") or (r.get("album") or {}).get("cover_xl")}
            for r in d.get("data") or []]


def _itunes(artist, title, timeout):
    term = ("%s %s" % (artist or "", title)).strip()
    d = _get_json("https://itunes.apple.com/search?" + urllib.parse.urlencode({"term": term, "entity": "song", "limit": 25}),
                  timeout)
    return [{**r, "art": re.sub(r"/\d+x\d+bb\.(jpg|png)$", "/512x512bb.jpg", r["artworkUrl100"])}
            for r in d.get("results") or [] if r.get("artworkUrl100")]


def find_cover_url(artist, title, timeout=15):
    """URL of the best-matching cover image, or None."""
    if not title:
        return None
    for source in (_deezer, _itunes):
        try:
            results = source(artist, title, timeout)
        except Exception:                                # noqa: BLE001  (that service is down: try the next)
            continue
        scored = [(_score(r, artist, title), i, r) for i, r in enumerate(results)]
        scored = [x for x in scored if x[0] >= 4 and x[2].get("art")]
        if scored:
            return max(scored, key=lambda x: (x[0], -x[1]))[2]["art"]
    return None


def names_swapped(artist, title, timeout=8):
    """Is this really a song called `artist` by `title`? For files named "Title - Artist". True only when the
    music services know the swapped names exactly and don't know the song the way it was given."""
    if not artist or not title:
        return False

    def known(a, t):
        for source in (_deezer, _itunes):
            try:
                if any(_score(r, a, t) >= 7 for r in source(a, t, timeout)):     # artist and title both exact
                    return True
            except Exception:                            # noqa: BLE001  (offline, or that service is down)
                continue
        return False

    return known(title, artist) and not known(artist, title)


def song_details(artist, title, timeout=8):
    """{"title", "artist", "album", "year", "genre"} of an exact match on Deezer or iTunes, or None."""
    if not artist or not title:
        return None

    def best(source):
        try:
            scored = [(_score(r, artist, title), -i, r) for i, r in enumerate(source(artist, title, timeout))]
        except Exception:                                # noqa: BLE001  (offline, or that service is down)
            return None
        scored = [x for x in scored if x[0] >= 7]        # artist and title both exact, the original recording
        return max(scored, key=lambda x: x[:2])[2] if scored else None

    r = best(_deezer)
    if r and r.get("album_id"):
        try:
            d = _get_json("https://api.deezer.com/album/%d" % r["album_id"], timeout)
            r["releaseDate"] = d.get("release_date")
            r["primaryGenreName"] = next((g["name"] for g in (d.get("genres") or {}).get("data") or []), "")
        except Exception:                                # noqa: BLE001
            pass
    r = r or best(_itunes)
    if not r:
        return None
    return {"title": r.get("trackName") or title, "artist": r.get("artistName") or artist,
            "album": re.sub(r"\s*- (Single|EP)$", "", r.get("collectionName") or ""),
            "year": (r.get("releaseDate") or "")[:4], "genre": r.get("primaryGenreName") or ""}


def fetch_cover(artist, title, timeout=20):
    """(bytes, ".jpg") of the cover found online, or None."""
    url = find_cover_url(artist, title, timeout)
    if not url:
        return None
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as resp:
        data = resp.read()
    if len(data) < 1000 or not (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"):
        return None
    return data, (".png" if data[:4] == b"\x89PNG" else ".jpg")


def save_cover(folder, data, ext):
    for n in IMAGE_NAMES:                                # only one album image per folder
        p = os.path.join(folder, n)
        if os.path.exists(p):
            os.remove(p)
    path = os.path.join(folder, "album" + ext)
    with open(path, "wb") as fh:
        fh.write(data)
    return path


def read_ini_names(folder):
    artist = title = ""
    p = os.path.join(folder, "song.ini")
    if os.path.exists(p):
        text = open(p, encoding="utf-8", errors="replace").read()
        m = re.search(r"^\s*name\s*=\s*(.+?)\s*$", text, re.M | re.I)
        title = m.group(1) if m else ""
        m = re.search(r"^\s*artist\s*=\s*(.+?)\s*$", text, re.M | re.I)
        artist = m.group(1) if m else ""
    if not title and " - " in os.path.basename(folder):
        artist, title = (x.strip() for x in os.path.basename(folder).split(" - ", 1))
    return artist, title


def cover_for_folder(folder, online=True, replace=False):
    """Give a chart folder an album image if it has none. Returns (status, path):
    status is "had" (already there), "tags" (from the song's audio files), "online", or "none"."""
    have = has_cover(folder)
    if have and not replace:
        return "had", os.path.join(folder, have)
    from . import audio
    for n in sorted(os.listdir(folder)):
        if os.path.splitext(n)[1].lower() in audio.AUDIO_EXTS:
            art = audio._embedded_art(os.path.join(folder, n))
            if art:
                return "tags", save_cover(folder, *art)
    if online:
        artist, title = read_ini_names(folder)
        found = fetch_cover(artist, title)
        if found:
            return "online", save_cover(folder, *found)
    return "none", None
