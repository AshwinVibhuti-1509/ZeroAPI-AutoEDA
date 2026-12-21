"""
EDA-082 regression tests for the portable canonical content-tree hashing utility
(`tools/content_tree.py`, standard library only).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("content_tree", REPO_ROOT / "tools" / "content_tree.py")
ct = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ct)  # type: ignore[union-attr]

BASELINE_ARCHIVE = REPO_ROOT.parents[1] / "ZeroAPI-AutoEDA-EDA-M04-R2.zip"
BASELINE_CONTENT_TREE = "85aa2b1c774ab93706c3f188db638bffd9b2e10efd6036dcb83837f71e8e0688"


def _reference(entries):
    """Independent re-statement of the contract used to cross-check the tool."""
    h = hashlib.sha256()
    for rel, data in sorted(entries, key=lambda e: e[0].encode("utf-8")):
        h.update(rel.encode("utf-8") + b"\0" + data + b"\0")
    return h.hexdigest()


def _write_tree(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        p = root.joinpath(*rel.split("/"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def _write_zip(path: Path, files: dict[str, bytes], root: str | None = "zeroapi_autoeda") -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        if root:
            zf.writestr(f"{root}/", b"")
        for rel, data in files.items():
            zf.writestr(f"{root}/{rel}" if root else rel, data)


SAMPLE = {
    "README.md": b"# readme\n",
    "src/a.py": b"x = 1\n",
    "src/B.py": b"y = 2\n",
    "src/a-b.txt": b"dash\n",
    "src/a.b": b"dot\n",
    "src/a/b": b"nested\n",
    "docs/\u00e9t\u00e9.md": "non-ascii \u00e9\n".encode("utf-8"),
}


class TestCanonicalOrdering:
    def test_byte_order_is_case_sensitive(self):
        assert ct.canonical_sort(["a.txt", "B.txt"]) == ["B.txt", "a.txt"]

    def test_byte_order_is_character_wise_not_component_wise(self):
        # '-' (0x2D) < '.' (0x2E) < '/' (0x2F); pathlib per-component ordering would differ.
        assert ct.canonical_sort(["a/b", "a.b", "a-b"]) == ["a-b", "a.b", "a/b"]

    def test_non_ascii_sorted_by_utf8_bytes(self):
        assert ct.canonical_sort(["\u00e9.md", "z.md", "Z.md"]) == ["Z.md", "z.md", "\u00e9.md"]

    def test_hash_matches_independent_reference_and_is_order_independent(self):
        entries = list(SAMPLE.items())
        assert ct.content_tree_sha256(entries) == _reference(entries)
        assert ct.content_tree_sha256(list(reversed(entries))) == _reference(entries)

    def test_empty_tree_is_sha256_of_nothing(self):
        assert ct.content_tree_sha256([]) == hashlib.sha256(b"").hexdigest()

    def test_crlf_changes_hash(self):
        lf = [("a.py", b"x = 1\ny = 2\n")]
        crlf = [("a.py", b"x = 1\r\ny = 2\r\n")]
        assert ct.content_tree_sha256(lf) != ct.content_tree_sha256(crlf)

    def test_path_is_part_of_hash(self):
        assert ct.content_tree_sha256([("a.py", b"1")]) != ct.content_tree_sha256([("b.py", b"1")])

    def test_separator_prevents_boundary_ambiguity(self):
        assert ct.content_tree_sha256([("ab", b"c")]) != ct.content_tree_sha256([("a", b"bc")])


class TestUnsafePaths:
    @pytest.mark.parametrize("bad", ["/abs.py", "../up.py", "a/../b.py", "a\\b.py", "./a.py", "a//b.py", ""])
    def test_unsafe_relpaths_rejected(self, bad):
        with pytest.raises(ct.ContentTreeError):
            ct.content_tree_sha256([(bad, b"x")])

    def test_duplicate_paths_rejected(self):
        with pytest.raises(ct.ContentTreeError):
            ct.content_tree_sha256([("a.py", b"1"), ("a.py", b"2")])

    def test_zip_with_traversal_member_rejected(self, tmp_path):
        z = tmp_path / "evil.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("root/ok.py", b"1")
            zf.writestr("root/../escape.py", b"2")
        with pytest.raises(ct.ContentTreeError):
            ct.collect_zip(z)

    def test_zip_with_absolute_member_rejected(self, tmp_path):
        z = tmp_path / "abs.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("/etc/passwd", b"x")
        with pytest.raises(ct.ContentTreeError):
            ct.collect_zip(z)


class TestExclusions:
    @pytest.mark.parametrize("rel", [
        ".git/config", ".venv/pyvenv.cfg", "venv/x", "src/__pycache__/a.cpython-312.pyc",
        ".pytest_cache/v", "x.egg-info/PKG-INFO", "build/lib/a.py", "dist/a.whl",
        "src/a.pyc", "src/a.pyo", ".DS_Store", "docs/Thumbs.db", ".coverage",
    ])
    def test_generated_artifacts_excluded(self, rel):
        assert ct.is_excluded(rel)

    @pytest.mark.parametrize("rel", ["src/build/x.py", "docs/dist.md", "app.py", ".gitattributes", "src/venvutil.py"])
    def test_source_files_included(self, rel):
        assert not ct.is_excluded(rel)

    def test_directory_walk_skips_excluded_content(self, tmp_path):
        _write_tree(tmp_path, SAMPLE)
        _write_tree(tmp_path, {
            "src/__pycache__/a.cpython-312.pyc": b"\x00", ".pytest_cache/v/x": b"1",
            ".venv/pyvenv.cfg": b"home", "src/a.pyc": b"\x00", "build/x": b"1",
        })
        entries = ct.collect_directory(tmp_path)
        assert sorted(r for r, _ in entries) == sorted(SAMPLE)
        assert ct.content_tree_sha256(entries) == _reference(list(SAMPLE.items()))


class TestDirectoryArchiveEquivalence:
    def test_dir_equals_zip_with_root_stripping(self, tmp_path):
        d = tmp_path / "zeroapi_autoeda"
        _write_tree(d, SAMPLE)
        z = tmp_path / "rel.zip"
        _write_zip(z, SAMPLE)
        dir_hash = ct.content_tree_sha256(ct.collect_directory(d))
        zip_entries, root = ct.collect_zip(z)
        assert root == "zeroapi_autoeda"
        assert ct.content_tree_sha256(zip_entries) == dir_hash

    def test_explicit_root_and_none(self, tmp_path):
        z = tmp_path / "rel.zip"
        _write_zip(z, SAMPLE)
        e1, r1 = ct.collect_zip(z, archive_root="zeroapi_autoeda")
        assert r1 == "zeroapi_autoeda"
        e2, r2 = ct.collect_zip(z, archive_root="none")
        assert r2 is None
        assert ct.content_tree_sha256(e1) != ct.content_tree_sha256(e2)
        with pytest.raises(ct.ContentTreeError):
            ct.collect_zip(z, archive_root="other_root")

    def test_rootless_zip_not_stripped(self, tmp_path):
        z = tmp_path / "flat.zip"
        _write_zip(z, SAMPLE, root=None)
        entries, root = ct.collect_zip(z)
        assert root is None
        assert ct.content_tree_sha256(entries) == _reference(list(SAMPLE.items()))

    def test_excluded_members_in_zip_ignored(self, tmp_path):
        z = tmp_path / "rel.zip"
        _write_zip(z, {**SAMPLE, "src/__pycache__/a.pyc": b"\x00"})
        entries, _ = ct.collect_zip(z)
        assert ct.content_tree_sha256(entries) == _reference(list(SAMPLE.items()))


class TestCommandLine:
    def test_cli_json_and_expect(self, tmp_path, capsys):
        _write_tree(tmp_path, SAMPLE)
        expected = _reference(list(SAMPLE.items()))
        assert ct.main([str(tmp_path), "--json", "--expect", expected]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["content_tree_sha256"] == expected
        assert out["files"] == len(SAMPLE)
        assert out["match"] is True

    def test_cli_mismatch_exit_1(self, tmp_path, capsys):
        _write_tree(tmp_path, SAMPLE)
        assert ct.main([str(tmp_path), "--expect", "0" * 64]) == 1
        assert "MISMATCH" in capsys.readouterr().out

    def test_cli_error_exit_2(self, tmp_path, capsys):
        assert ct.main([str(tmp_path / "missing")]) == 2

    def test_cli_list_prints_canonical_order(self, tmp_path, capsys):
        _write_tree(tmp_path, SAMPLE)
        ct.main([str(tmp_path), "--list"])
        lines = capsys.readouterr().out.splitlines()
        assert lines[:-1] == ct.canonical_sort(SAMPLE)


@pytest.mark.skipif(not BASELINE_ARCHIVE.is_file(), reason="accepted M04-R2 archive not present beside the workspace")
def test_reproduces_accepted_baseline_fingerprint():
    entries, root = ct.collect_zip(BASELINE_ARCHIVE)
    assert root == "zeroapi_autoeda"
    assert len(entries) == 80
    assert ct.content_tree_sha256(entries) == BASELINE_CONTENT_TREE
