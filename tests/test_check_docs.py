"""Tests for the docs consistency checker."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_docs", ROOT / "scripts" / "check_docs.py")
assert SPEC is not None and SPEC.loader is not None
check_docs = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = check_docs
SPEC.loader.exec_module(check_docs)


def test_gitignored_runtime_dirs_are_allowed():
    prefixes = check_docs.gitignored_directory_prefixes(ROOT)
    assert "data/" in prefixes
    assert check_docs.is_gitignored_runtime_path("data/", prefixes)
    assert check_docs.is_gitignored_runtime_path("data/celeba/img.jpg", prefixes)


def test_missing_repository_paths_are_still_rejected():
    prefixes = check_docs.gitignored_directory_prefixes(ROOT)
    assert not check_docs.is_gitignored_runtime_path("docs/does_not_exist.md", prefixes)
    assert not check_docs.is_gitignored_runtime_path("scripts/data/missing.py", prefixes)


def test_repository_docs_pass_check():
    assert check_docs.main() == 0
