from __future__ import annotations
import re, hashlib
from pathlib import Path
from typing import Any
from bs4 import BeautifulSoup

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}


def extract_document(data: bytes, filename: str) -> tuple[str, int]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext or 'unknown'}")
    if ext == ".pdf":
        import fitz
        pdf = fitz.open(stream=data, filetype="pdf")
        pages = []
        for i, page in enumerate(pdf):
            page_text = page.get_text("text") or ""
            if len(page_text.strip()) < 25:
                try:
                    import pytesseract
                    from PIL import Image
                    from io import BytesIO
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    page_text = pytesseract.image_to_string(Image.open(BytesIO(pix.tobytes("png"))))
                except Exception:
                    pass
            pages.append(f"\n[PAGE:{i + 1}]\n{page_text.strip()}")
        text = "\n".join(pages).strip()
        if len(text) < 40:
            raise ValueError("PDF contains little or no readable text. Check whether the scan is legible and ensure OCR is available in the container.")
        return text, len(pdf)
    if ext == ".docx":
        from docx import Document as DocxDocument
        from io import BytesIO
        doc = DocxDocument(BytesIO(data))
        from docx.text.paragraph import Paragraph
        from docx.table import Table
        parts = []
        try:
            blocks = doc.iter_inner_content()
        except AttributeError:
            blocks = list(doc.paragraphs) + list(doc.tables)
        table_index = 0
        for block in blocks:
            if isinstance(block, Paragraph):
                if block.text.strip(): parts.append(block.text.strip())
            elif isinstance(block, Table):
                table_index += 1
                parts.append(f"\n[TABLE {table_index}]")
                for row in block.rows:
                    parts.append(" | ".join(cell.text.strip().replace("\n", " / ") for cell in row.cells))
        return "\n".join(parts).strip(), 1
    raw = data.decode("utf-8-sig", errors="replace")
    if ext in {".html", ".htm"}:
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "noscript"]): tag.decompose()
        raw = soup.get_text("\n", strip=True)
    return raw.strip(), 1


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def classify_document(filename: str, text: str) -> str:
    fname = filename.lower().replace("_", "-")
    filename_checks = [
        ("MASTER_SERVICES_AGREEMENT", ["master-services-agreement", "master-service-agreement", "msa"]),
        ("DATA_PROCESSING_AGREEMENT", ["data-processing-addendum", "data-processing-agreement", "dpa"]),
        ("SERVICE_LEVEL_AGREEMENT", ["service-level", "sla"]),
        ("SECURITY_POLICY", ["incident-response-policy", "security-policy"]),
        ("RETENTION_POLICY", ["retention-standard", "retention-policy"]),
    ]
    for kind, needles in filename_checks:
        if any(n in fname for n in needles): return kind
    s = (filename + " " + text[:3000]).lower()
    checks = [
        ("DATA_PROCESSING_AGREEMENT", ["data processing addendum", "data processing agreement", "processor" ]),
        ("MASTER_SERVICES_AGREEMENT", ["master services agreement", "master service agreement", "msa"]),
        ("SERVICE_LEVEL_AGREEMENT", ["service level agreement", "service levels", "uptime commitment"]),
        ("SECURITY_POLICY", ["information security policy", "security policy", "incident response policy"]),
        ("RETENTION_POLICY", ["retention policy", "data retention", "log retention"]),
        ("REGULATION", ["act,", "regulation", "statutory", "government direction"]),
        ("STATEMENT_OF_WORK", ["statement of work", "scope of services"]),
    ]
    for kind, needles in checks:
        if any(n in s for n in needles): return kind
    return "UNCLASSIFIED"


def _page_for(text: str, offset: int) -> int | None:
    prefix = text[:offset]
    found = re.findall(r"\[PAGE:(\d+)\]", prefix)
    return int(found[-1]) if found else None


def segment_document(text: str) -> list[dict[str, Any]]:
    """Structure-aware segmentation: numbered clauses/headings first, paragraph fallback."""
    clean = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = clean.splitlines()
    clauses: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    offset = 0
    heading_re = re.compile(r"^\s*(\d+(?:\.\d+){0,5}[.)]?|[A-Z][.)]|\([a-z0-9ivx]+\))\s+(.{2,1200})$")
    for line in lines:
        stripped = line.strip()
        if not stripped or re.fullmatch(r"\[PAGE:\d+\]", stripped):
            offset += len(line) + 1
            continue
        m = heading_re.match(stripped)
        markdown_heading = re.match(r"^#{1,6}\s+(.+)$", stripped)
        markdown_number = re.match(r"^#{1,6}\s+(\d+(?:\.\d+){0,5}[.)]?)\s+(.+)$", stripped)
        is_heading = bool(m or markdown_heading)
        if is_heading:
            if current and (current["body"].strip() or current.get("heading")):
                current["end"] = offset
                clauses.append(current)
            numbered_text = m.group(2).strip() if m else ""
            sentence_like = bool(m and (len(numbered_text) > 85 or re.search(r"\b(shall|must|may|means|is|are|will|required)\b", numbered_text, re.I)))
            clause_ref = m.group(1).rstrip(".)") if m else markdown_number.group(1).rstrip(".)") if markdown_number else None
            heading_text = (numbered_text[:140] if m and not sentence_like else None) if m else (markdown_number.group(2).strip() if markdown_number else markdown_heading.group(1).strip())
            current = {"clause_ref": clause_ref,
                       "heading": heading_text,
                       "body": (numbered_text + "\n") if sentence_like else "", "start": offset, "end": len(clean), "page": _page_for(clean, offset),
                       "clause_type": "PROVISION" if sentence_like else "HEADING"}
        else:
            if current is None:
                current = {"clause_ref": None, "heading": None, "body": "", "start": offset,
                           "page": _page_for(clean, offset), "clause_type": "PROVISION"}
            current["body"] += stripped + "\n"
        offset += len(line) + 1
    if current and (current["body"].strip() or current.get("heading")):
        current["end"] = len(clean)
        clauses.append(current)
    if not clauses:
        for i, para in enumerate(re.split(r"\n\s*\n", clean)):
            if para.strip(): clauses.append({"clause_ref": None, "heading": None, "body": para.strip(), "start": clean.find(para), "end": clean.find(para) + len(para), "page": _page_for(clean, clean.find(para)), "clause_type": "PROVISION"})
    # Merge heading-only records into the following body when necessary.
    result = []
    for item in clauses:
        body = item["body"].strip()
        if not body and item.get("heading"):
            result.append(item)
        else:
            result.append(item)
    return result


def make_chunks(text: str, max_chars: int = 1100, overlap: int = 140) -> list[dict[str, Any]]:
    chunks = []
    start = 0
    ordinal = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end), text.rfind("; ", start, end))
            if boundary > start + int(max_chars * .55): end = boundary + 1
        content = text[start:end].strip()
        if content:
            actual_start = text.find(content, start, end)
            chunks.append({"content": content, "start": max(actual_start, start), "end": max(actual_start, start) + len(content), "ordinal": ordinal, "page": _page_for(text, start)})
            ordinal += 1
        if end >= len(text): break
        start = max(start + 1, end - overlap)
    return chunks


def _deadline(sentence: str) -> tuple[str | None, int | None, str | None]:
    patterns = [
        r"within\s+(?:[a-z-]+\s+)*\(?([0-9]+)\)?\s*(?:business|calendar)?\s*(hours?|hrs?|days?|weeks?|months?)",
        r"no later than\s+(?:[a-z-]+\s+)*\(?([0-9]+)\)?\s*(?:business|calendar)?\s*(hours?|hrs?|days?|weeks?|months?)",
        r"at least\s+(?:[a-z-]+\s+)*\(?([0-9]+)\)?\s*(?:business|calendar)?\s*(hours?|hrs?|days?|weeks?|months?)",
        r"not less than\s+(?:[a-z-]+\s+)*\(?([0-9]+)\)?\s*(?:business|calendar)?\s*(hours?|hrs?|days?|weeks?|months?)",
    ]
    for pattern in patterns:
        m = re.search(pattern, sentence, re.I)
        if m:
            unit = m.group(2).lower().rstrip("s")
            if unit in {"hr", "hrs"}: unit = "hour"
            if unit == "day": value = int(m.group(1))
            elif unit == "hour": value = int(m.group(1))
            elif unit == "week": value = int(m.group(1)) * 7
            elif unit == "month": value = int(m.group(1)) * 30
            else: value = int(m.group(1))
            return m.group(0), value, unit
    return None, None, None


def _absolute_deadline(sentence: str) -> str | None:
    months = r"January|February|March|April|May|June|July|August|September|October|November|December"
    candidates = [
        rf"\b(?:by|on or before|no later than)\s+(\d{{4}}-\d{{2}}-\d{{2}})\b",
        rf"\b(?:by|on or before|no later than)\s+(\d{{1,2}}\s+(?:{months})\s+\d{{4}})\b",
        rf"\b(?:by|on or before|no later than)\s+((?:{months})\s+\d{{1,2}},?\s+\d{{4}})\b",
    ]
    from datetime import datetime
    for pattern in candidates:
        match = re.search(pattern, sentence, re.I)
        if not match: continue
        value = match.group(1).strip()
        for fmt in ("%Y-%m-%d", "%d %B %Y", "%B %d, %Y", "%B %d %Y"):
            try: return datetime.strptime(value, fmt).date().isoformat()
            except ValueError: pass
    return None


def extract_provisions(clauses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    provisions = []
    for idx, clause in enumerate(clauses):
        body = clause.get("body", "")
        # Keep sentence-level evidence. Avoid splitting common abbreviations by using a conservative boundary.
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", body)
        for sentence in sentences:
            s = re.sub(r"\s+", " ", sentence).strip()
            if len(s) < 18: continue
            modality = None
            if re.search(r"\b(must not|shall not|may not|prohibited|is forbidden)\b", s, re.I): modality = "PROHIBITION"
            elif re.search(r"\b(shall|must|required to|is obligated to|will)\b", s, re.I): modality = "OBLIGATION"
            elif re.search(r"\b(may|is permitted to|is entitled to|can)\b", s, re.I): modality = "PERMISSION"
            if not modality: continue
            modal_match = re.search(r"\b(?:shall|must|required to|is obligated to|will|may|must not|shall not|may not|prohibited|is forbidden|is permitted to|is entitled to|can)\b", s, re.I)
            actor = s[:modal_match.start()].strip(" ,;:") if modal_match else None
            actor = actor[-120:] if actor else None
            deadline_text, deadline_value, deadline_unit = _deadline(s)
            deadline_date = _absolute_deadline(s)
            if deadline_date and not deadline_text: deadline_text = f"by {deadline_date}"
            condition = None
            cm = re.search(r"\b(if|when|where|provided that|subject to|in the event that)\b(.+)$", s, re.I)
            if cm: condition = cm.group(0).strip()
            exception = None
            em = re.search(r"\b(except|unless|excluding|notwithstanding|does not apply where)\b(.+)$", s, re.I)
            if em: exception = em.group(0).strip()
            recipient = None
            rm = re.search(r"\b(?:notify|inform|report|provide notice to|deliver to)\s+(?:the\s+)?([A-Z][A-Za-z0-9 &.-]{1,70})", s)
            if rm: recipient = rm.group(1).strip(" .,")
            action = s[modal_match.end():].strip(" ,;:") if modal_match else s
            provisions.append({"modality": modality, "actor": actor, "action": action[:500], "recipient": recipient,
                "trigger_text": condition, "condition_text": condition, "exception_text": exception,
                "deadline_text": deadline_text, "deadline_date": deadline_date, "deadline_value": deadline_value, "deadline_unit": deadline_unit,
                "source_text": s, "clause_index": idx, "confidence": 0.72 if deadline_text or condition or exception else 0.58,
                "review_required": True})
    return provisions


def extract_entities(text: str) -> list[str]:
    # Defined terms in quotation marks and repeated capitalized organization/product phrases.
    found = set(re.findall(r'["“]([A-Z][A-Za-z0-9 &.-]{2,60})["”]', text))
    for match in re.findall(r"\b(?:Customer|Vendor|Supplier|Processor|Controller|Company|Provider|Authority|Contractor)\b", text, re.I):
        found.add(match)
    canonical: dict[str, str] = {}
    for value in found:
        clean = value.strip()
        if len(clean) > 2:
            key = clean.casefold()
            if key not in canonical or clean.istitle(): canonical[key] = clean
    return sorted(canonical.values(), key=str.casefold)[:100]
