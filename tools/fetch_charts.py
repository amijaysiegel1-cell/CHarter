"""Developer tool: download human-made Clone Hero charts from Chorus Encore to train the note picker on.

    python tools\\fetch_charts.py <download_dir> [--max-songs 450] [--max-gb 6] [--exclude-cache DIR ...]

Picks a varied mix (hip-hop/rap/trap, rock and metal with guitar solos, official Harmonix/Neversoft
charts, pop, electronic) from random result pages, keeps only charts with an Expert guitar part, no
reported chart issues and a sensible length, and skips songs already in the training caches and every
chart of the songs used for testing (so test scores stay honest). Files are .sng packages (audio +
chart); nothing in them is run. A manifest.csv in download_dir lists what was downloaded.
"""

import argparse
import csv
import glob
import json
import os
import random
import re
import sys
import time
import urllib.request

SEARCH_URL = "https://api.enchor.us/search/advanced"
FILES_URL = "https://files.enchor.us"
HEADERS = {"Content-Type": "application/json", "User-Agent": "QuickCharter-trainer/0.1"}

# (label, search filters, how many to take)
MIX = [
    ("hip-hop", {"genre": "hip-hop"}, 90),
    ("hip hop", {"genre": "hip hop"}, 30),
    ("rap", {"genre": "rap"}, 50),
    ("trap", {"genre": "trap"}, 30),
    ("metal solos", {"genre": "metal", "hasSoloSections": True}, 70),
    ("rock solos", {"genre": "rock", "hasSoloSections": True}, 50),
    ("Harmonix", {"charter": "Harmonix"}, 50),
    ("Neversoft", {"charter": "Neversoft"}, 40),
    ("pop", {"genre": "pop"}, 25),
    ("electronic", {"genre": "electronic"}, 25),
]

# the songs Quick Charter is scored on (the library test set): never train on any chart of these
TEST_SONGS = [("creed", "my sacrifice"), ("creed", "one last breath"), ("creed", "with arms wide open"),
              ("deftones", "7 words"), ("deftones", "be quiet and drive"), ("deftones", "bored"),
              ("deftones", "change"), ("deftones", "hole in the earth"), ("deftones", "rx queen"),
              ("staind", "warm safe place"), ("uicideboy", "genesis"),
              # the rest of the human-charted songs in the library (a second, wider test set)
              ("avenged sevenfold", "shepherd of fire"), ("creed", "higher"), ("creed", "my own prison"),
              ("deftones", "adrenaline"), ("deftones", "around the fur"), ("deftones", "back to school"),
              ("deftones", "engine no 9"), ("deftones", "knife prty"), ("deftones", "mascara"),
              ("deftones", "needles and pins"), ("deftones", "passenger"), ("deftones", "riviere"),
              ("deftones", "rivi re"), ("deftones", "root"), ("staind", "so far away")]


def norm(s):
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", (s or "").lower())
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def search(page, per_page=100, **filters):
    body = {"per_page": per_page, "page": page, "instrument": "guitar", "difficulty": "expert", "drumType": None,
            "drumsReviewed": False, "sort": None, "source": "bridge", "minLength": None, "maxLength": None,
            "minIntensity": None, "maxIntensity": None, "minAverageNPS": None, "maxAverageNPS": None,
            "minMaxNPS": None, "maxMaxNPS": None, "modifiedAfter": None, "hash": None, "hasSoloSections": None,
            "hasForcedNotes": None, "hasOpenNotes": None, "hasTapNotes": None, "hasLyrics": None, "hasVocals": None,
            "hasRollLanes": None, "has2xKick": None, "hasIssues": None, "hasVideoBackground": None, "modchart": None}
    for f in ("name", "artist", "album", "genre", "year", "charter"):
        body[f] = {"value": filters.pop(f, ""), "exact": False, "exclude": False}
    body.update(filters)
    for attempt in range(4):
        try:
            req = urllib.request.Request(SEARCH_URL, data=json.dumps(body).encode(), headers=HEADERS)
            return json.load(urllib.request.urlopen(req, timeout=30))
        except Exception:                               # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def expert_guitar_notes(c):
    for n in (c.get("notesData") or {}).get("noteCounts") or []:
        if n.get("instrument") == "guitar" and n.get("difficulty") == "expert":
            return int(n.get("count") or 0)
    return 0


def usable(c):
    nd = c.get("notesData") or {}
    if not c.get("md5") or c.get("modchart") or nd.get("chartIssues") or c.get("folderIssues"):
        return False
    length = (c.get("song_length") or 0) / 1000.0
    return 90 <= length <= 480 and expert_guitar_notes(c) >= 150


def is_test_song(artist, name):
    a, n = norm(artist), norm(name)
    return any(ta in a and (n == tn or n.startswith(tn + " ")) for ta, tn in TEST_SONGS)


def known_songs(caches):
    out = set()
    for c in caches:
        for j in glob.glob(os.path.join(c, "*.json")):
            try:
                name = json.load(open(j, encoding="utf-8")).get("name", "")
            except Exception:                           # noqa: BLE001
                continue
            artist, _, title = name.partition(" - ")
            out.add((norm(artist), norm(title)))
    return out


def download(c, dest_dir):
    suffix = "_novideo" if c.get("hasVideoBackground") else ""
    url = "%s/%s%s.sng" % (FILES_URL, c["md5"], suffix)
    safe = re.sub(r'[\\/:*?"<>|]+', "_", "%s - %s (%s)" % (c.get("artist"), c.get("name"), c.get("charter")))[:150]
    dest = os.path.join(dest_dir, safe + ".sng")
    if os.path.exists(dest):
        return dest
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"]})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    with open(tmp, "rb") as fh:
        if fh.read(6) != b"SNGPKG":
            os.remove(tmp)
            raise ValueError("not a Clone Hero chart package")
    os.replace(tmp, dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dest")
    ap.add_argument("--max-songs", type=int, default=450)
    ap.add_argument("--max-gb", type=float, default=6.0, help="stop downloading past this many GB of .sng files")
    ap.add_argument("--exclude-cache", nargs="*", default=[], help="training caches whose songs to skip")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(args.dest, exist_ok=True)
    rng = random.Random(args.seed)
    seen = known_songs(args.exclude_cache)
    manifest = os.path.join(args.dest, "manifest.csv")
    done_md5 = set()
    per_group = {}
    if os.path.exists(manifest):
        with open(manifest, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                done_md5.add(row["md5"])
                per_group[row["group"]] = per_group.get(row["group"], 0) + 1
                seen.add((norm(row["artist"]), norm(row["name"])))
    new_file = not os.path.exists(manifest)
    mf = open(manifest, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(mf, fieldnames=["group", "artist", "name", "charter", "genre", "md5", "notes", "file", "mb"])
    if new_file:
        w.writeheader()
    total_bytes = sum(os.path.getsize(p) for p in glob.glob(os.path.join(args.dest, "*.sng")))
    count = len(done_md5)
    for label, filters, want in MIX:
        if count >= args.max_songs or total_bytes > args.max_gb * 1e9:
            break
        first = search(1, per_page=1, **dict(filters))
        pages = max(1, min(100, (first.get("found") or 0) // 100))
        order = list(range(1, pages + 1))
        rng.shuffle(order)
        took = per_group.get(label, 0)                 # resuming: count what this group already has
        if took >= want:
            print("== %s: %d already downloaded" % (label, took), flush=True)
            continue
        for page in order:
            if took >= want or count >= args.max_songs or total_bytes > args.max_gb * 1e9:
                break
            data = search(page, **dict(filters)).get("data") or []
            rng.shuffle(data)
            for c in data:
                if took >= want or count >= args.max_songs or total_bytes > args.max_gb * 1e9:
                    break
                key = (norm(c.get("artist")), norm(c.get("name")))
                if c.get("md5") in done_md5 or key in seen or not usable(c) or is_test_song(*key):
                    continue
                try:
                    path = download(c, args.dest)
                except Exception as e:                  # noqa: BLE001
                    print("  failed %s - %s: %s" % (c.get("artist"), c.get("name"), e), flush=True)
                    continue
                size = os.path.getsize(path)
                total_bytes += size
                seen.add(key)
                done_md5.add(c["md5"])
                took += 1
                count += 1
                w.writerow({"group": label, "artist": c.get("artist"), "name": c.get("name"), "charter": c.get("charter"),
                            "genre": c.get("genre"), "md5": c["md5"], "notes": expert_guitar_notes(c),
                            "file": os.path.basename(path), "mb": round(size / 1e6, 1)})
                mf.flush()
                print("[%d] %-11s %s - %s (%s) %.1f MB" % (count, label, c.get("artist"), c.get("name"), c.get("charter"),
                                                         size / 1e6), flush=True)
                time.sleep(0.3)
        print("== %s: %d downloaded" % (label, took), flush=True)
    mf.close()
    print("done: %d charts, %.2f GB" % (count, total_bytes / 1e9), flush=True)


if __name__ == "__main__":
    sys.exit(main())
