"""Pure unit tests for the dependency-light document ingestion helpers."""

from app.ingestion import chunk_text, extract_obligation_candidates
from app.api.documents import _document_type, _safe_filename
from app.models.document import DocumentType


def test_chunk_text_empty_input_is_safe():
    assert chunk_text("") == []


def test_chunk_text_preserves_order_and_page_metadata():
    text = "[Page 1]\n" + ("A" * 20) + "\n[Page 2]\n" + ("B" * 20)

    chunks = chunk_text(text, max_chars=25)

    assert chunks
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert "A" in "".join(chunk["content"] for chunk in chunks)
    assert "B" in "".join(chunk["content"] for chunk in chunks)
    assert chunks[0]["page_number"] == 1


def test_obligation_extraction_marks_deadline_and_requires_review():
    candidates = extract_obligation_candidates(
        "The vendor must notify TRACE within 6 hours of a security incident."
    )

    assert len(candidates) == 1
    assert candidates[0]["deadline_text"] == "within 6 hours"
    assert candidates[0]["requires_review"] is True
    assert candidates[0]["confidence"] < 1


def test_filename_is_path_safe_and_document_type_is_classified():
    assert _safe_filename("../../secret\u0000policy.pdf") == "secret_policy.pdf"
    assert _document_type("CERT-In_Directions.pdf") == DocumentType.REGULATION
    assert _document_type("vendor_security_policy.docx") == DocumentType.SECURITY_POLICY
