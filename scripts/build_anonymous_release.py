"""Build a double-blind copy of the repository as a zip.

Exports the tracked files at HEAD, removes author identity, compiles the anonymous paper,
and refuses to write the archive if any identifying string is left.

    .venv/bin/python scripts/build_anonymous_release.py --out build/anonymous_release.zip
"""
from __future__ import annotations

import argparse
import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELF = "scripts/build_anonymous_release.py"
SKIP_PREFIXES = ("scripts/archive/", ".gitignore", SELF)
TEXT_EXT = (".py", ".md", ".tex", ".bib", ".sty", ".json", ".toml", ".txt", ".ps1", "")
FORBIDDEN = [r"danny", r"\bwang930\b", r"thepeeps", r"calgary", r"/users/", r"@gmail", r"dannywang\.dev"]
REPLACEMENTS = [
    (r"https://github\.com/ThePeeps191/[\w.-]+", "https://anonymous.4open.science/r/ANONYMIZED"),
    (r"Copyright \(c\) (\d+) Danny Wang", r"Copyright (c) \1 Anonymous Author(s)"),
    # A commit hash or a UTC offset in a locked prediction file can identify the public repository.
    (r'("git_head_at_lock": )"[0-9a-f]{7,40}"', r'\1"withheld for review"'),
    (r'("(?:locked|recorded)_at": "[\dT:.-]{19})[^"]*"', r'\1"'),
]


def anonymize_text(path: str, s: str) -> str:
    if path == "paper/template.tex":
        # Keep only the anonymous branch of every toggle so the names are absent from the source.
        s = s.replace("\\anonymousfalse\n% \\anonymoustrue", "\\anonymoustrue")
        s = re.sub(r"(\\ifanonymous\n.*?)\\else\n.*?(\\fi)", r"\1\2", s, flags=re.S)
    for pat, rep in REPLACEMENTS:
        s = re.sub(pat, rep, s)
    return s


def scan(path: str, data: bytes) -> list[str]:
    blobs = [data]
    if path.endswith(".pdf"):
        for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, flags=re.S):
            try:
                blobs.append(zlib.decompress(m.group(1)))
            except zlib.error:
                pass
    text = b"\n".join(blobs).decode("latin-1").lower()
    return [f"{path}: {p}" for p in FORBIDDEN if re.search(p, text)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="build/anonymous_release.zip")
    ap.add_argument("--tectonic", default=shutil.which("tectonic") or "/opt/homebrew/bin/tectonic")
    args = ap.parse_args()

    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip():
        raise SystemExit("Tracked files have uncommitted changes. Commit first: the release is built from HEAD.")
    tar = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(tmp, filter="data")
        files = sorted(os.path.relpath(os.path.join(d, f), tmp) for d, _, fs in os.walk(tmp) for f in fs)
        for rel in files:
            full = os.path.join(tmp, rel)
            if rel.startswith(SKIP_PREFIXES):
                os.remove(full)
            elif os.path.splitext(rel)[1] in TEXT_EXT:
                with open(full, encoding="utf-8") as f:
                    s = f.read()
                with open(full, "w", encoding="utf-8") as f:
                    f.write(anonymize_text(rel, s))
        subprocess.run([args.tectonic, "template.tex"], cwd=os.path.join(tmp, "paper"), check=True, capture_output=True)

        files = sorted(os.path.relpath(os.path.join(d, f), tmp) for d, _, fs in os.walk(tmp) for f in fs)
        payload = {}
        for rel in files:
            with open(os.path.join(tmp, rel), "rb") as f:
                payload[rel] = f.read()
        leaks = [x for rel, data in payload.items() for x in scan(rel, data)]
        if leaks:
            raise SystemExit("Identity strings remain:\n  " + "\n  ".join(leaks))
        out = os.path.join(ROOT, args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for rel, data in payload.items():
                z.writestr(zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    print(f"Wrote {args.out}: {len(payload)} files, {os.path.getsize(out) / 1024:.0f} KiB, no identity strings found")


if __name__ == "__main__":
    main()
