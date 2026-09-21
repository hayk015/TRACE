"""Small, dependency-light document extraction pipeline for the hackathon.

The production connector can feed the same functions once the company server
integration is enabled. The extractor preserves page boundaries when possible.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def extract_text(file_path: str) -> str:
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            import fitz  # PyMuPDF

            document = fitz.open(path)
            pages = [f"[Page {index + 1}]\n{page.get_text()}" for index, page in enumerate(document)]
            return "\n\n".join(pages).strip()
        except Exception:
            return ""
    if suffix == ".docx":
        try:
            from docx import Document as DocxDocument

            document = DocxDocument(path)
            return "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()).strip()
        except Exception:
            return ""
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return ""


def chunk_text(text: str, max_chars: int = 1200) -> list[dict[str, Any]]:
    if not text:
        return []
    chunks: list[dict[str, Any]] = []
    for index in range(0, len(text), max_chars):
        content = text[index:index + max_chars].strip()
        if not content:
            continue
        page_match = re.search(r"\[Page\s+(\d+)\]", content)
        chunks.append({
            "content": content,
            "chunk_index": len(chunks),
            "page_number": int(page_match.group(1)) if page_match else None,
            "start_char": index,
            "end_char": index + len(content),
            "section_id": None,
        })
    return chunks


def extract_obligation_candidates(text: str) -> list[dict[str, Any]]:
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    candidates: list[dict[str, Any]] = []
    keywords = ("shall", "must", "required", "within", "retain", "notify", "report", "maintain", "ensure")
    for sentence in sentences:
        clean = re.sub(r"\s+", " ", sentence).strip()
        if len(clean) < 20 or not any(keyword in clean.lower() for keyword in keywords):
            continue
        deadline_match = re.search(r"within\s+(\d+(?:\.\d+)?)\s*(hours|hour|days|day)", clean, re.I)
        deadline_days = None
        deadline_text = None
        if deadline_match:
            unit = deadline_match.group(2).lower()
            value = float(deadline_match.group(1))
            deadline_days = round(value / 24) if "hour" in unit else round(value)
            deadline_text = deadline_match.group(0)
        candidates.append({
            "actor": "Organization / responsible party",
            "action": clean,
            "object_description": clean,
            "recipient": None,
            "trigger_event": "When the stated condition occurs",
            "condition_text": None,
            "deadline_text": deadline_text,
            "deadline_days": deadline_days,
            "source_text": clean,
            "source_page": int(re.search(r"\[Page\s+(\d+)\]", clean).group(1)) if re.search(r"\[Page\s+(\d+)\]", clean) else None,
            "source_section": "Extracted obligation candidate",
            "confidence": 0.78,
            "requires_review": True,
            "review_reason": "Heuristic extraction; confirm actor, condition, and legal applicability.",
        })
        if len(candidates) >= 25:
            break
    return candidates
