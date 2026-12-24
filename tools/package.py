"""Make a clean, GitHub-ready copy of CHarter: only the app, its installed models and docs.

    python tools\\package.py [OUT_DIR] [--git]

Copies an allowlist of files (never settings, logs, caches, training data, backups or old model versions)
into OUT_DIR (default: a "CHarter-github" folder next to this project). It then checks every copied file for
your home folder path, user name and git e-mail, and stops if it finds one. With --git it runs `git init` and
stages the files, but makes no commit: you choose the name and e-mail the commits are published under.
"""

import argparse
import fnmatch
import glob
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INCLUDE = [
    "README.md", "requirements.txt", "setup.bat", ".gitignore", ".gitattributes", "LICENSE",
    "CHarter.bat", "CHarter Studio.bat", "Check setup.bat", "quick_charter.py",
    "docs/*.md", "docs/img/*.png",
    "qc/*.py", "qc/picker_model.pkl", "qc/fret_model.pt", "qc/reduce_model.pkl",
    "studio/*.py", "studio/icon.ico", "studio/web/*.js", "studio/web/*.html", "studio/web/*.css",
    "tools/*.py",
]
EXCLUDE = [
    "tools/rename_credit.py",          # a one-off fix for one library
]
TEXT = (".py", ".js", ".html", ".css", ".md", ".txt", ".bat", ".gitignore", ".json")


def files():
    out = []
    for pat in INCLUDE:
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            rel = os.path.relpath(p, ROOT).replace("\\", "/")
            if os.path.isfile(p) and not any(fnmatch.fnmatch(rel, e) for e in EXCLUDE) and rel not in out:
                out.append(rel)
    return out


def markers():
    """Strings that would identify the person packaging it."""
    home = os.path.expanduser("~")
    out = {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}
    user = os.environ.get("USERNAME") or os.path.basename(home)
    if len(user) >= 3:
        out.add(user)
    try:
        mail = subprocess.run(["git", "config", "user.email"], capture_output=True, text=True).stdout.strip()
        if mail:
            out.add(mail)
    except OSError:
        pass
    return [m for m in out if m]


EMAIL = re.compile(rb"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I)
OK_EMAILS = (b"noreply@", b"example.com")


def scan(out_dir, rels):
    bad, mails = [], set()
    marks = [m.lower().encode() for m in markers()]
    for rel in rels:
        data = open(os.path.join(out_dir, rel), "rb").read()
        low = data.lower()
        for m in marks:
            if m in low:
                bad.append((rel, m.decode(errors="replace")))
        if rel.endswith(TEXT):
            for e in EMAIL.findall(data):
                if not any(o in e.lower() for o in OK_EMAILS):
                    mails.add((rel, e.decode(errors="replace")))
    return bad, sorted(mails)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=os.path.join(os.path.dirname(ROOT), "CHarter-github"))
    ap.add_argument("--zip", action="store_true", help="also make CHarter-<version>.zip next to OUT_DIR, for a release")
    ap.add_argument("--git", action="store_true", help="git init and stage the files (no commit)")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    if os.path.commonpath([out, ROOT]) == ROOT:
        sys.exit("OUT_DIR must be outside the project folder")
    if os.path.exists(out) and os.listdir(out):
        if not os.path.exists(os.path.join(out, "quick_charter.py")):
            sys.exit("%s exists and isn't an earlier CHarter package; pick another folder" % out)
        for name in os.listdir(out):                 # refresh an earlier package, keeping its git history
            if name != ".git":
                p = os.path.join(out, name)
                shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    rels = files()
    total = 0
    for rel in rels:
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, rel), dst)
        total += os.path.getsize(dst)
    bad, mails = scan(out, rels)
    for rel, e in mails:
        print("note: an e-mail address in %s: %s" % (rel, e))
    if bad:
        for rel, m in bad:
            print("PERSONAL INFO in %s: %s" % (rel, m))
        sys.exit("stopped: remove those from the project and run this again (the copy in %s is incomplete)" % out)
    print("%d files, %.1f MB -> %s" % (len(rels), total / 1e6, out))
    if "LICENSE" not in rels:
        print("note: no LICENSE file yet; add one before publishing")
    if args.zip:
        import zipfile
        sys.path.insert(0, ROOT)
        from qc import VERSION
        zp = os.path.join(os.path.dirname(out), "CHarter-%s.zip" % VERSION)
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in rels:
                z.write(os.path.join(out, rel), "CHarter/" + rel)
        print("zip: %s (%.1f MB)" % (zp, os.path.getsize(zp) / 1e6))
    if args.git:
        if not os.path.isdir(os.path.join(out, ".git")):
            subprocess.run(["git", "init", "-q", "-b", "main", out], check=True)
        subprocess.run(["git", "-C", out, "add", "-A"], check=True)
        print("git: initialised and staged (no commit made)")


if __name__ == "__main__":
    main()
