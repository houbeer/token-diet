"""The preserved winning artifact is intact and matches the competition's packaging rules."""
from __future__ import annotations

import hashlib
import zipfile

import pytest
import yaml

from token_diet import WINNING_CONFIG

from .helpers import WINNING_DIR

ZIP = WINNING_DIR / "archive" / "HAICK_Transformers_final_A_AdaptiveProjector.zip"
WINNING_SHA256 = "ca3a558ef717a1f48fabd0eca9979a2f124181860590697e339cb25ae1048731"
FILES = ["METHOD.md", "config.yaml", "manifest.yaml", "solution.py"]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_archive_hash():
    assert _sha(ZIP.read_bytes()) == WINNING_SHA256


def test_sha256sums_file():
    for line in (WINNING_DIR / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert _sha((WINNING_DIR / name).read_bytes()) == digest, name


def test_extracted_files_are_byte_identical_to_archive():
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        assert sorted(z.namelist()) == FILES  # required files at the root, nothing else
        for name in FILES:
            assert z.read(name) == (WINNING_DIR / name).read_bytes(), name


def test_manifest_and_config():
    man = yaml.safe_load((WINNING_DIR / "manifest.yaml").read_text())
    assert man["team"] == "Transformers" and man["method_type"] == "heuristic"
    assert man["uses_weights"] is False and set(man["stages"]) == {"projector", "kv_cache"}
    cfg = yaml.safe_load((WINNING_DIR / "config.yaml").read_text())
    assert cfg == WINNING_CONFIG | {"llm_layer": 3, "llm_keep": 1.0, "llm_block": 16, "llm_queries": 8,
                                    "evict_mode": "v2", "rich_llm_keep": 1.0, "photo_llm_keep": 1.0,
                                    "multi_llm_keep": 1.0}


def test_method_description_length():
    words = len((WINNING_DIR / "METHOD.md").read_text().split())
    assert 150 <= words <= 400


def test_solution_imports_only_packages_of_the_official_environment():
    """The official environment offers torch, transformers, numpy, scipy and haick (no installs)."""
    src = (WINNING_DIR / "solution.py").read_text()
    lines = [ln.strip() for ln in src.splitlines()]
    imports = {ln.split()[1].split(".")[0] for ln in lines if ln.startswith(("import ", "from "))}
    assert imports <= {"math", "torch", "haick", "transformers", "numpy", "scipy"}


def _ast_without_docstring(path) -> str:
    import ast

    tree = ast.parse(path.read_text())
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant):
        tree.body = tree.body[1:]
    return ast.dump(tree)


@pytest.mark.skipif(not (WINNING_DIR.parent / "history").exists(),
                    reason="history folder not present (public export without history)")
def test_final_day_packages_share_the_winning_code():
    """Claims in docs/winning_solution.md: B is byte-identical; R8_2 / R8_8 differ only in the docstring."""
    hist = WINNING_DIR.parent / "history"
    win = WINNING_DIR / "solution.py"
    assert (hist / "158_final_b_uniform/solution.py").read_bytes() == win.read_bytes()
    for name in ("155_r8_2_smalltilesafe", "156_r8_8_cleanlate14"):
        other = hist / name / "solution.py"
        assert other.read_bytes() != win.read_bytes()
        assert _ast_without_docstring(other) == _ast_without_docstring(win)
