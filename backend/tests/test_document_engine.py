from pathlib import Path

from app.core.document_engine import (
    _absolute_deadline,
    _deadline,
    classify_document,
    extract_document,
    extract_entities,
    extract_provisions,
    make_chunks,
    segment_document,
)

SAMPLES = Path(__file__).resolve().parents[2] / "samples" / "test-pack"


def test_relative_deadline_parsing():
    assert _deadline("notify the customer within twenty-four (24) hours") == (
        "within twenty-four (24) hours", 24, "hour"
    )
    assert _deadline("complete the review within five (5) business days") == (
        "within five (5) business days", 5, "day"
    )


def test_absolute_deadline_parsing():
    assert _absolute_deadline("Submit the notice by 30 June 2026.") == "2026-06-30"
    assert _absolute_deadline("Complete the task no later than 2026-06-30.") == "2026-06-30"


def test_sample_contract_is_structured_and_provisions_are_extracted():
    path = SAMPLES / "01-master-services-agreement.md"
    text, pages = extract_document(path.read_bytes(), path.name)
    clauses = segment_document(text)
    provisions = extract_provisions(clauses)
    assert pages == 1
    assert classify_document(path.name, text) == "MASTER_SERVICES_AGREEMENT"
    assert len(clauses) >= 10
    assert any(p["deadline_value"] == 24 and p["deadline_unit"] == "hour" for p in provisions)
    assert any(p["modality"] == "OBLIGATION" for p in provisions)


def test_chunks_keep_valid_source_offsets():
    text = "First paragraph.\n\nSecond paragraph with more detail.\n\nThird paragraph."
    chunks = make_chunks(text, max_chars=30, overlap=5)
    assert chunks
    for chunk in chunks:
        assert 0 <= chunk["start"] < chunk["end"] <= len(text)
        assert text[chunk["start"]:chunk["end"]] == chunk["content"]


def test_entity_extraction_deduplicates_case_variants():
    entities = extract_entities("The Customer contacted the customer. The Vendor contacted the vendor.")
    lowered = [entity.casefold() for entity in entities]
    assert len(lowered) == len(set(lowered))
