"""Unit tests for HybridRoyaltyMatcher safety guardrails and retrieval."""

from src.matcher import HybridRoyaltyMatcher


SAMPLE_CATALOG = [
    {
        "recording_id": "rec-1",
        "title": "Blinding Lights",
        "artist": "The Weeknd",
        "aliases": ["The Wkend", "Abel Tesfaye"],
        "isrc": "USUG11904206",
    },
    {
        "recording_id": "rec-2",
        "title": "Shape of You",
        "artist": "Ed Sheeran",
        "aliases": ["Edward Sheeran"],
        "isrc": "GBAHS1600463",
    },
]


def test_typo_and_missing_isrc_matches_correctly():
    matcher = HybridRoyaltyMatcher(SAMPLE_CATALOG)
    res = matcher.match("Blinding Lites", "The Wkend", "")
    assert res["best_match"] is not None
    assert res["best_match"]["recording_id"] == "rec-1"
    assert res["decision"] in {"Auto-match", "Human review"}


def test_conflicting_isrc_blocks_auto_match():
    matcher = HybridRoyaltyMatcher(SAMPLE_CATALOG)
    res = matcher.match("Blinding Lights", "The Weeknd", "XXZZ99999999")
    assert res["decision"] != "Auto-match"
    assert "Conflicting ISRC" in res["reason"]
