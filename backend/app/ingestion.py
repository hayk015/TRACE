"""Small, dependency-light document extraction pipeline for the hackathon.

The production connector can feed the same functions once the company server
integration is enabled. The extractor preserves page boundaries when possible.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Any


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._ignored_depth = 0

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._ignored_depth += 1
        elif tag in {"p", "br", "div", "li", "h1", "h2", "h3", "tr"} and not self._ignored_depth:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._ignored_depth and data.strip():
            self.parts.append(data.strip())


def extract_text(source: str | Path | bytes, filename: str | None = None) -> str:
    path = Path(source) if not isinstance(source, bytes) else None
    suffix = Path(filename or path.name if path else filename or "").suffix.lower()
    content = source if isinstance(source, bytes) else path.read_bytes()
    if suffix == ".pdf":
        try:
            import fitz  # PyMuPDF

            document = fitz.open(stream=content, filetype="pdf")
            pages = [f"[Page {index + 1}]\n{page.get_text()}" for index, page in enumerate(document)]
            text = "\n\n".join(pages).strip()
            if not text:
                raise ValueError("PDF contains no extractable text")
            return text
        except Exception as exc:
            raise RuntimeError(f"PDF text extraction failed: {exc}") from exc
    if suffix == ".docx":
        try:
            from docx import Document as DocxDocument

            document = DocxDocument(BytesIO(content))
            text = "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()).strip()
            if not text:
                raise ValueError("DOCX contains no extractable text")
            return text
        except Exception as exc:
            raise RuntimeError(f"DOCX text extraction failed: {exc}") from exc
    text = content.decode("utf-8", errors="replace").strip()
    if suffix in {".html", ".htm"}:
        parser = _HTMLTextExtractor()
        parser.feed(text)
        text = " ".join(parser.parts).strip()
    if not text:
        raise ValueError("Document contains no extractable text")
    return text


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
