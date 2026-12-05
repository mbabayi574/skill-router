"""Top-one regressions against the frozen public skill inventory, offline."""
from __future__ import annotations

import gzip
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import index_match


@pytest.fixture
def public_index(tmp_path, monkeypatch):
    frozen = ROOT / "scripts" / "eval" / "fixtures" / "skill_index.json.gz"
    index = tmp_path / "index.json"
    index.write_bytes(gzip.decompress(frozen.read_bytes()))
    monkeypatch.setattr(index_match, "_preferences", lambda: {})
    return str(index)


@pytest.mark.parametrize(("prompt", "expected"), [
    ("Wire up the Stripe billing portal so customers can cancel their plan", "stripe-integration"),
    ("Call Gemini with structured output from our node backend", "gemini-api-integration"),
    ("Build a Three.js product viewer for the homepage", "3d-web-experience"),
    ("Write a Cloudflare Worker to cache our API responses", "cloudflare-workers-expert"),
    ("Improve LCP on our landing page", "web-performance-optimization"),
    ("Write a stronger headline and CTA for the landing page", "copywriting"),
])
def test_specialist_beats_shared_context(public_index, prompt, expected):
    ranked = index_match.rank(prompt, index_path=public_index)
    assert ranked and ranked[0].name == expected, [(m.name, m.score) for m in ranked]


def test_abbreviation_expansion_requires_whole_word():
    assert "vitals" in index_match.phrase_tokens("Improve LCP on the homepage")
    assert "vitals" not in index_match.phrase_tokens("Review the sqlcp adapter")


def test_typo_remains_retrievable_but_is_weaker_than_exact_match(tmp_path, monkeypatch):
    index = tmp_path / "index.json"
    index.write_text('{"entries": [{"name": "cloudflare-workers-expert"}]}')
    monkeypatch.setattr(index_match, "_preferences", lambda: {})
    monkeypatch.setattr(index_match, "FUZZY", True)

    exact, = index_match.rank("Cloudflare", index_path=str(index))
    typo, = index_match.rank("Cloudfalre", index_path=str(index))
    assert typo.name == exact.name
    assert typo.score < exact.score
    assert typo.strong_hits == 0 < exact.strong_hits
