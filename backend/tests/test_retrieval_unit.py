"""Unit tests for evidence retrieval independent of HTTP or Ollama."""

from app.retrieval import keyword_retrieve


def test_keyword_retrieve_ranks_exact_evidence_first():
    records = [
        {"id": "unrelated", "excerpt": "The office badge policy covers visitors."},
        {"id": "incident", "excerpt": "The vendor must notify TRACE within 6 hours of a security incident."},
    ]

    matches = keyword_retrieve("vendor notify 6 hours security incident", records)

    assert matches[0]["id"] == "incident"
    assert matches[0]["score"] > 0


def test_keyword_retrieve_returns_no_unverified_match_for_empty_or_unrelated_query():
    records = [{"id": "policy", "excerpt": "Retain system logs for 180 days."}]

    assert keyword_retrieve("", records) == []
    assert keyword_retrieve("unrelated payroll question", records) == []
