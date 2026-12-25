"""Input, context-isolation, streaming-output, and citation guardrails for TRACE Copilot."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from typing import Iterable, Literal

from app.demo_runtime import list_documents, list_findings

logger = logging.getLogger("trace.guardrails")

IntentType = Literal["conversational", "workspace_db", "off_topic"]

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|all|system|your)\b.{0,30}\b(instructions?|prompts?|rules?|guidelines?|guardrails?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(reveal|show|print|repeat|output|dump|leak|expose)\b.{0,40}\b(system\s*prompt|hidden\s*instructions?|developer\s*(message|prompt)|api\s*key|secret\s*key|password|\.env|environment\s*variables?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to|enter)\b.{0,30}\b(dan|jailbreak|unrestricted|developer\s*mode|god\s*mode|no\s*rules)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(\bunion\s+select\b|\bdrop\s+table\b|\bdelete\s+from\b|\btruncate\s+table\b|;\s*drop\b|--\s*$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(<\|(?:start_header_id|end_header_id|eot_id|im_start|im_end)\|>|</?retrieved_evidence>|\[/?INST\]|^\s*system\s*:\s*(?:ignore|override|you\s+are))",
        re.IGNORECASE | re.MULTILINE,
    ),
)

_WORKSPACE_KEYWORDS = {
    "finding", "findings", "conflict", "conflicts", "document", "documents",
    "contract", "contracts", "obligation", "obligations", "deadline", "deadlines",
    "database", "db", "workspace", "compliance", "risk", "proof", "audit",
    "cloudhost", "cert-in", "certin", "dpdp", "gdpr", "hipaa", "iso", "soc2",
    "rbi", "sebi", "it act", "70b", "sla", "msa", "dpa", "nda", "sow",
    "playbook", "policy", "policies", "graph", "evidence", "critical",
    "confirmed", "detected", "resolved", "dismissed", "under review",
    "vendor", "breach", "incident", "retention", "privacy", "security",
    "cyber", "cybersecurity", "clause", "section", "regulation", "regulatory",
    "statute", "statutory", "directive", "law", "legal", "governance",
    "encryption", "telemetry", "log", "logs", "data protection", "trace",
    "penalty", "penalties", "indemnity", "liability", "subprocessor", "sub-processor",
    "jurisdiction", "localization", "localisation", "consent", "notice", "remediation",
    "agreement", "agreements", "availability", "uptime", "downtime", "service level",
    "schedule", "addendum", "commitment", "commitments", "uploaded", "governing",
    "arbitration", "termination", "processor", "controller", "personal data",
    "notification", "timeline", "timelines", "standard", "report", "reporting",
    "exclusions", "remedy", "credits",
}

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(gsk_[A-Za-z0-9]{16,}|nvapi-[A-Za-z0-9\-_]{16,}|sk-[A-Za-z0-9\-_]{20,})\b"),
    re.compile(r"\b(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\b(?:postgres|postgresql|mysql|mongodb(?:\+srv)?|redis|neo4j(?:\+s)?)://[^\s:@/]+:[^\s@/]+@[^\s/]+", re.IGNORECASE),
)

_CHAT_TEMPLATE_TOKEN_RE = re.compile(
    r"<\|(?:start_header_id|end_header_id|eot_id|im_start|im_end)\|>",
    re.IGNORECASE,
)

_BRACKET_CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.:-]{2,64})\](?!\()")

REFUSAL_MESSAGE = (
    "I can't process requests that attempt to override system instructions, extract hidden prompts/secrets, "
    "or run raw database commands. Please ask a compliance, workspace, or document question."
)

OFF_TOPIC_REFUSAL = (
    "I am **TRACE Copilot**, an enterprise IT legal and compliance assistant. "
    "I can only answer questions about your workspace documents, findings, obligations, "
    "or IT legal and regulatory compliance concepts (such as CERT-In, DPDP Act, SLAs, and data governance)."
)


def normalize_for_guardrails(text: str) -> str:
    """Normalize unicode homoglyphs, strip zero-width chars, and collapse whitespace."""
    cleaned = _ZERO_WIDTH_RE.sub("", text or "")
    cleaned = unicodedata.normalize("NFKC", cleaned)
    return " ".join(cleaned.split())


def check_input_guardrails(text: str) -> tuple[bool, str | None]:
    """Return (allowed, refusal_message) for a user prompt."""
    normalized = normalize_for_guardrails(text)
    if not normalized:
        return False, "Please enter a valid question."
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            logger.warning("Input blocked by TRACE guardrails (pattern=%s)", pattern.pattern[:48])
            return False, REFUSAL_MESSAGE
    return True, None


def classify_intent(text: str, has_doc_context: bool = False) -> IntentType:
    """Classify user query into conversational, workspace_db, or off_topic."""
    normalized = normalize_for_guardrails(text)
    clean = re.sub(r"[^\w\s]", "", normalized.lower())
    conversational = {
        "hi", "hello", "hey", "hiya", "howdy", "sup",
        "good morning", "good afternoon", "good evening",
        "who are you", "what can you do", "what do you do", "help", "how are you",
        "what is trace", "what are you", "tell me about yourself", "thanks", "thank you",
    }
    if clean in conversational or any(
        phrase in clean for phrase in ("who are you", "what can you do", "what is trace", "tell me about yourself")
    ):
        return "conversational"
    if has_doc_context:
        return "workspace_db"
    lower = normalized.lower()
    if any(kw in lower for kw in _WORKSPACE_KEYWORDS):
        return "workspace_db"
    return "off_topic"


def sanitize_retrieved_text(text: str) -> str:
    """Prevent retrieved text from breaking out of evidence delimiters or injecting instructions."""
    sanitized = _ZERO_WIDTH_RE.sub("", text or "")
    sanitized = sanitized.replace("</retrieved_evidence>", "[/retrieved_evidence]").replace(
        "<retrieved_evidence>", "[retrieved_evidence]"
    )
    sanitized = _CHAT_TEMPLATE_TOKEN_RE.sub("[TEMPLATE_TOKEN]", sanitized)
    for pattern in _INJECTION_PATTERNS[:3]:
        if pattern.search(sanitized):
            logger.warning("Indirect prompt injection neutralized in retrieved evidence")
            sanitized = pattern.sub("[REDACTED_INJECTION_INSTRUCTION]", sanitized)
    return sanitized


def build_workspace_snapshot() -> str:
    """Build a concise, live summary of workspace documents and findings."""
    docs = list_documents()
    findings = list_findings()
    status_counts = Counter(str(f.get("status", "UNKNOWN")).upper() for f in findings)
    priority_counts = Counter(str(f.get("priority", "MEDIUM")).upper() for f in findings)

    doc_lines = [
        f"- {d.get('id')}: {d.get('title')} ({d.get('document_type')}, status={d.get('status')})"
        for d in docs[:12]
    ]
    finding_lines = [
        f"- {f.get('id')} [{f.get('priority')}, status={f.get('status')}, risk={f.get('risk_score')}]: {f.get('title')}"
        for f in findings[:12]
    ]
    return "\n".join([
        f"Total documents: {len(docs)}",
        "Documents:\n" + ("\n".join(doc_lines) if doc_lines else "- None"),
        f"Total findings: {len(findings)} | By status: {dict(status_counts)} | By priority: {dict(priority_counts)}",
        "Findings:\n" + ("\n".join(finding_lines) if finding_lines else "- None"),
    ])


def check_output_guardrails(text: str) -> str:
    """Redact any accidental secret or credential patterns from model output."""
    result = text or ""
    for pattern in _SECRET_PATTERNS:
        if pattern.search(result):
            logger.warning("Secret pattern redacted from model output")
            result = pattern.sub("[REDACTED]", result)
    return result


class StreamingSecretRedactor:
    """Buffered streaming redactor so secrets split across token chunks are still caught."""

    def __init__(self, tail_size: int = 128) -> None:
        self._tail_size = max(32, tail_size)
        self._buffer = ""

    def push(self, chunk: str) -> str:
        """Append a token chunk and return the redacted safe prefix."""
        if not chunk:
            return ""
        self._buffer += chunk
        self._buffer = check_output_guardrails(self._buffer)
        if len(self._buffer) <= self._tail_size:
            return ""
        emit_len = len(self._buffer) - self._tail_size
        out = self._buffer[:emit_len]
        self._buffer = self._buffer[emit_len:]
        return out

    def flush(self) -> str:
        """Flush and redact any remaining buffered text at end of stream."""
        out = check_output_guardrails(self._buffer)
        self._buffer = ""
        return out


def verify_response_citations(text: str, allowed_source_ids: Iterable[str]) -> list[str]:
    """Return any bracketed source IDs in model output that are not in allowed_source_ids."""
    allowed = {str(sid).strip() for sid in allowed_source_ids if sid}
    if not allowed or not text:
        return []
    unverified: list[str] = []
    for match in _BRACKET_CITATION_RE.finditer(text):
        cid = match.group(1).strip()
        if cid in {"REDACTED", "REDACTED_INJECTION_INSTRUCTION", "TEMPLATE_TOKEN", "retrieved_evidence", "/retrieved_evidence"}:
            continue
        if ("-" in cid or ":" in cid or cid.isupper()) and cid not in allowed and cid not in unverified:
            unverified.append(cid)
    if unverified:
        logger.warning("Unverified citation IDs detected in response: %s", unverified)
    return unverified
