"""C1: README benchmark numbers come only from results/benchmarks.json."""
import hashlib
import json
import os
import re

from bdn04wb.bench import BEGIN, END, HEAD_BEGIN, HEAD_END, OUT, README, render_headline, render_readme_block
from bdn04wb.link import PRESETS_PATH


def _load():
    with open(OUT, encoding="utf-8") as fh:
        b = json.load(fh)
    with open(README, encoding="utf-8") as fh:
        text = fh.read()
    return b, text


def test_readme_block_matches_benchmarks_json():
    b, text = _load()
    start = text.index(BEGIN)
    end = text.index(END) + len(END)
    assert text[start:end] == render_readme_block(b)


def test_readme_headline_matches_benchmarks_json():
    b, text = _load()
    start = text.index(HEAD_BEGIN)
    end = text.index(HEAD_END) + len(HEAD_END)
    assert text[start:end] == render_headline(b)
    assert start < text.index(BEGIN)


def test_benchmarks_match_current_presets():
    b, _ = _load()
    with open(PRESETS_PATH, "rb") as fh:
        assert b["meta"]["presets_sha256"] == hashlib.sha256(fh.read()).hexdigest()


def test_web_engine_section_present_and_consistent():
    b, _ = _load()
    w = b.get("web_engine")
    assert w is not None, "run `cd web && npm run bench`"
    assert w["seed0_errors_match_python"] is True
    for pid, row in w["seed0_errors"].items():
        assert row == {k: v["errors"] for k, v in b["presets"][pid]["seed0"].items()}


def test_no_db_or_percent_figures_outside_generated_block():
    _, text = _load()
    outside = text.split(HEAD_BEGIN)[0] + text.split(HEAD_END, 1)[1].split(BEGIN)[0] + text.split(END, 1)[1]
    assert not re.search(r"-?\d+(\.\d+)?\s?dB\b", outside)
    for word in ("clinical-grade", "FDA", "outperforms", "state-of-the-art", "beats NLMS"):
        assert word not in outside


def test_ui_has_no_hardcoded_metrics():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "web", "index.html"), encoding="utf-8") as fh:
        html = fh.read()
    assert not re.search(r"-?\d+(\.\d+)?\s?dB\b", html)
