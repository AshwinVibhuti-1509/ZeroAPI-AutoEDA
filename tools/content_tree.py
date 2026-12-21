#!/usr/bin/env python3
"""
Portable canonical content-tree SHA-256 (EDA-082 / EDA-M05). Standard library only.

Canonical contract (unchanged since EDA-049)
--------------------------------------------
1. Collect every included regular file of the source tree with its repository-relative path in
   POSIX form (forward slashes, no leading "./", no archive root folder).
2. Sort by the UTF-8 *byte* representation of those paths (`sorted(key=lambda p: p.encode("utf-8"))`).
   This is case-sensitive ("B.txt" < "a.txt") and character-wise ("a.b" < "a/b"), and it never
   depends on `pathlib` ordering, which differs between Windows (case-insensitive, per-component)
   and POSIX hosts.
3. For each file feed `relative_path_utf8 + b"\\0" + raw_file_bytes + b"\\0"` into one SHA-256.

Inclusion and exclusion
-----------------------
Included: every regular file under the root. Excluded generated artefacts (never part of a source
release): directories `.git`, `.venv`, `venv`, `__pycache__`, `.pytest_cache`, `.mypy_cache`,
`.ruff_cache`, `.ipynb_checkpoints`, `*.egg-info` at any depth and `build`, `dist` at the top level;
files `*.pyc`, `*.pyo`, `.DS_Store`, `Thumbs.db`, `.coverage`. Symbolic links are rejected.
`--git-tracked` instead hashes exactly `git ls-files` (useful in a working checkout that holds
untracked local files such as exported reports).

Line endings
------------
Bytes are hashed exactly as stored; no newline normalisation is performed. A checkout that converts
LF to CRLF (e.g. `core.autocrlf=true`) produces a different hash by design. The repository ships a
`.gitattributes` with `* -text` so Git never rewrites line endings.

Archives
--------
`content_tree.py X.zip` hashes the archive members directly (nothing is extracted). Directory
entries are ignored, the same exclusions apply, and with `--archive-root auto` (default) a single
common top-level folder such as `zeroapi_autoeda/` is stripped, so the archive and its extracted
folder yield the same digest. Absolute paths, `..` components, backslashes and duplicate members are
rejected.

Usage
-----
    python tools/content_tree.py [PATH] [--git-tracked] [--archive-root auto|none|NAME]
                                 [--expect SHA256] [--list] [--json]
Exit status: 0 on success (and match, when --expect is given), 1 on mismatch, 2 on error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Iterable, Sequence
import zipfile

EXCLUDED_DIR_NAMES = frozenset({
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".ipynb_checkpoints",
})
EXCLUDED_TOP_LEVEL_DIRS = frozenset({"build", "dist"})
EXCLUDED_FILE_NAMES = frozenset({".DS_Store", "Thumbs.db", ".coverage"})
EXCLUDED_SUFFIXES = (".pyc", ".pyo")


class ContentTreeError(Exception):
    """Raised for unsafe paths, symlinks, duplicates or unreadable inputs."""


def is_excluded(relpath: str) -> bool:
    parts = relpath.split("/")
    dirs, name = parts[:-1], parts[-1]
    if dirs and dirs[0] in EXCLUDED_TOP_LEVEL_DIRS:
        return True
    for d in dirs:
        if d in EXCLUDED_DIR_NAMES or d.endswith(".egg-info"):
            return True
    return name in EXCLUDED_FILE_NAMES or name.endswith(EXCLUDED_SUFFIXES)


def _validate_relpath(relpath: str) -> str:
    if not relpath or relpath.startswith("/") or "\\" in relpath or (len(relpath) > 1 and relpath[1] == ":"):
        raise ContentTreeError(f"Unsafe or non-POSIX relative path: {relpath!r}")
    parts = relpath.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ContentTreeError(f"Unsafe path component in: {relpath!r}")
    return relpath


def canonical_sort(relpaths: Iterable[str]) -> list[str]:
    """Sort repository-relative POSIX paths by their UTF-8 byte representation."""
    return sorted(relpaths, key=lambda p: p.encode("utf-8"))


def content_tree_sha256(entries: Sequence[tuple[str, bytes]]) -> str:
    """Hash `(relpath, raw_bytes)` pairs under the canonical contract (sorting is applied here)."""
    seen: set[str] = set()
    for rel, _ in entries:
        _validate_relpath(rel)
        if rel in seen:
            raise ContentTreeError(f"Duplicate path: {rel!r}")
        seen.add(rel)
    h = hashlib.sha256()
    for rel, data in sorted(entries, key=lambda e: e[0].encode("utf-8")):
        h.update(rel.encode("utf-8") + b"\0" + data + b"\0")
    return h.hexdigest()


def collect_directory(root: Path, *, git_tracked: bool = False) -> list[tuple[str, bytes]]:
    root = root.resolve()
    if not root.is_dir():
        raise ContentTreeError(f"Not a directory: {root}")
    if git_tracked:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=False
        )
        if proc.returncode != 0:
            raise ContentTreeError(f"git ls-files failed: {proc.stderr.decode(errors='replace').strip()}")
        rels = [r for r in proc.stdout.decode("utf-8").split("\0") if r]
    else:
        rels = []
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            rel_dir = Path(dirpath).relative_to(root).as_posix()
            rel_dir = "" if rel_dir == "." else rel_dir
            kept = []
            for d in dirnames:
                rel_d = f"{rel_dir}/{d}" if rel_dir else d
                if Path(dirpath, d).is_symlink():
                    raise ContentTreeError(f"Symbolic link directories are not supported: {rel_d}")
                if is_excluded(f"{rel_d}/_"):
                    continue
                kept.append(d)
            dirnames[:] = kept
            for f in filenames:
                rel_f = f"{rel_dir}/{f}" if rel_dir else f
                if not is_excluded(rel_f):
                    rels.append(rel_f)
    entries: list[tuple[str, bytes]] = []
    for rel in rels:
        p = root.joinpath(*rel.split("/"))
        if p.is_symlink():
            raise ContentTreeError(f"Symbolic links are not supported: {rel}")
        if not p.is_file():
            raise ContentTreeError(f"Listed path is not a regular file: {rel}")
        entries.append((_validate_relpath(rel), p.read_bytes()))
    return entries


def collect_zip(path: Path, *, archive_root: str = "auto") -> tuple[list[tuple[str, bytes]], str | None]:
    with zipfile.ZipFile(path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        names = [i.filename for i in infos]
        for n in names:
            _validate_relpath(n)
        stripped_root: str | None
        if archive_root == "none":
            stripped_root = None
        elif archive_root == "auto":
            tops = {n.split("/", 1)[0] for n in names}
            stripped_root = (
                next(iter(tops)) if len(tops) == 1 and all("/" in n for n in names) else None
            )
        else:
            stripped_root = archive_root.strip("/")
            if not all(n.startswith(stripped_root + "/") for n in names):
                raise ContentTreeError(f"Not every member lies under archive root {stripped_root!r}.")
        entries: list[tuple[str, bytes]] = []
        for info in infos:
            rel = info.filename[len(stripped_root) + 1:] if stripped_root else info.filename
            if is_excluded(rel):
                continue
            entries.append((rel, zf.read(info)))
    return entries, stripped_root


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Canonical ZeroAPI AutoEDA content-tree SHA-256.")
    ap.add_argument("path", nargs="?", default=".", help="Source directory or .zip archive (default: .)")
    ap.add_argument("--git-tracked", action="store_true", help="Hash exactly `git ls-files` (directories only).")
    ap.add_argument("--archive-root", default="auto", help="auto | none | explicit root folder name")
    ap.add_argument("--expect", help="Expected SHA-256; exit 1 on mismatch.")
    ap.add_argument("--list", action="store_true", help="Print the canonical file order.")
    ap.add_argument("--json", action="store_true", help="Emit a JSON summary.")
    args = ap.parse_args(argv)
    target = Path(args.path)
    try:
        root_info: str | None = None
        if target.is_file() and zipfile.is_zipfile(target):
            entries, root_info = collect_zip(target, archive_root=args.archive_root)
            source = "zip"
        else:
            entries = collect_directory(target, git_tracked=args.git_tracked)
            source = "git-tracked" if args.git_tracked else "directory"
        digest = content_tree_sha256(entries)
    except (ContentTreeError, OSError, zipfile.BadZipFile, UnicodeDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    ordered = canonical_sort(rel for rel, _ in entries)
    match = None if args.expect is None else (digest == args.expect.strip().lower())
    if args.json:
        print(json.dumps({
            "source": source, "path": str(target), "archive_root_stripped": root_info,
            "files": len(entries), "content_tree_sha256": digest, "expected": args.expect, "match": match,
            **({"order": ordered} if args.list else {}),
        }, indent=2))
    else:
        if args.list:
            for rel in ordered:
                print(rel)
        print(f"files={len(entries)} content_tree_sha256={digest}")
        if match is not None:
            print("MATCH" if match else f"MISMATCH (expected {args.expect})")
    return 0 if match in (None, True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
