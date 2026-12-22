#!/usr/bin/env python3
"""Download and unpack the twelve ASTRANet checkpoints into models/ and the Sentinel bundle.

    python tools/fetch_weights.py --url <URL of astranet_checkpoints.tar.gz>
    python tools/fetch_weights.py --file /path/to/astranet_checkpoints.tar.gz

The URL can also be provided as $ASTRANET_WEIGHTS_URL. Archives are verified against their MD5.
The novelty and conformal service bundle is a second release asset:

    python tools/fetch_weights.py --novelty-url <URL of novelty.joblib>   (or --novelty-file)
"""
import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MD5 = "5a39988b8022a1f622a19f022f75bbaa"
NAME = "astranet_checkpoints.tar.gz"
NOVELTY_MD5 = "6c6fe3ccaefcb0e1713f2552c3614583"
NOVELTY_NAME = "novelty.joblib"


def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("ASTRANET_WEIGHTS_URL"))
    ap.add_argument("--file")
    ap.add_argument("--novelty-url", default=os.environ.get("ASTRANET_NOVELTY_URL"))
    ap.add_argument("--novelty-file")
    ap.add_argument("--dest", default=str(REPO))
    ap.add_argument("--skip-md5", action="store_true")
    a = ap.parse_args()
    if a.novelty_url or a.novelty_file:
        out = Path(a.dest) / "models" / NOVELTY_NAME
        out.parent.mkdir(parents=True, exist_ok=True)
        if a.novelty_file:
            shutil.copy(a.novelty_file, out)
        else:
            print("downloading", a.novelty_url)
            urllib.request.urlretrieve(a.novelty_url, out)
        if not a.skip_md5 and md5(out) != NOVELTY_MD5:
            sys.exit(f"MD5 mismatch for {out}")
        print("novelty bundle at", out)
        if not (a.file or a.url):
            return
    src = a.file
    if src is None:
        if not a.url:
            sys.exit("give --url, --file or $ASTRANET_WEIGHTS_URL")
        src = str(Path(a.dest) / NAME)
        print("downloading", a.url)
        urllib.request.urlretrieve(a.url, src)
    got = md5(src)
    if not a.skip_md5 and got != MD5:
        sys.exit(f"MD5 mismatch: {got} (expected {MD5})")
    with tarfile.open(src) as t:
        root = Path(a.dest).resolve()
        for m in t.getmembers():
            if not (root / m.name).resolve().is_relative_to(root) or m.issym() or m.islnk():
                sys.exit(f"unsafe member {m.name}")
        t.extractall(root)
    n = len(list((root / "models").glob("*/seed*/checkpoint_*.pt")))
    print(f"{n} checkpoints under {root / 'models'}")


if __name__ == "__main__":
    main()
