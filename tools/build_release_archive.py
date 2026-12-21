#!/usr/bin/env python3
"""
Deterministic release archive builder (EDA-M05). Standard library + the `git` executable.

Builds a ZIP of exactly the files tracked at a commit, using the bytes stored in Git (never the
working tree), with the layout of earlier accepted archives:

  * single root folder `zeroapi_autoeda/`, members sorted by UTF-8 path bytes, no directory entries;
  * fixed timestamp 2026-01-01 00:00:00, ZIP_DEFLATED level 9, create_system 3 (Unix);
  * mode 0644, or 0755 for files Git records as executable.

The same commit always yields a byte-identical archive. Prints the archive SHA-256, size, member
count and canonical content-tree SHA-256 (tools/content_tree.py).

Usage: python tools/build_release_archive.py OUTPUT.zip [--commit HEAD] [--root zeroapi_autoeda]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import content_tree  # noqa: E402

FIXED_DATE = (2026, 1, 1, 0, 0, 0)


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, check=True).stdout


def build(output: Path, commit: str = "HEAD", root: str = "zeroapi_autoeda") -> dict:
    sha = _git("rev-parse", f"{commit}^{{commit}}").decode().strip()
    listing = _git("ls-tree", "-r", "-z", "--full-tree", sha).decode("utf-8").split("\0")
    entries: list[tuple[str, str, str]] = []  # (path, mode, blob)
    for item in filter(None, listing):
        meta, path = item.split("\t", 1)
        mode, kind, blob = meta.split()
        if kind != "blob" or mode == "120000":
            raise SystemExit(f"Unsupported tree entry (submodule or symlink): {path}")
        entries.append((path, mode, blob))
    entries.sort(key=lambda e: e[0].encode("utf-8"))
    files: list[tuple[str, bytes]] = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path, mode, blob in entries:
            data = _git("cat-file", "blob", blob)
            if content_tree.is_excluded(path):
                raise SystemExit(f"Tracked file is excluded by the content-tree contract: {path}")
            info = zipfile.ZipInfo(f"{root}/{path}", date_time=FIXED_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (0o100755 if mode == "100755" else 0o100644) << 16
            zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
            files.append((path, data))
    raw = output.read_bytes()
    return {"commit": sha, "archive": str(output), "archive_sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw), "files": len(files), "root": root,
            "content_tree_sha256": content_tree.content_tree_sha256(files)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("output", type=Path)
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--root", default="zeroapi_autoeda")
    args = ap.parse_args(argv)
    print(json.dumps(build(args.output, args.commit, args.root), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
