# TRACE test document pack

These five documents are intentionally fictional and are supplied solely to test document ingestion, clause extraction, cross-document linking, deadline comparison and retrieval. They are not legal advice, real contracts, or statements of applicable law.

## Suggested test sequence

1. Upload all five documents together.
2. Open each document and inspect extracted clauses and provisions.
3. Open Findings. The system should identify candidate mismatches for human review, particularly the 24-hour vs 8-hour security incident notice and 90-day vs 180-day log retention terms.
4. Open Knowledge Graph and inspect document-to-clause/provision relationships and shared-topic links.
5. Ask TRACE Copilot:
   - What are the incident notification time limits in the uploaded documents?
   - Compare the security incident notification clauses.
   - Which documents specify log retention periods?
   - What are the availability commitments in the uploaded service agreements?
   - What conditions and exceptions apply to log deletion?

The expected outcome is retrieval of the actual source passages with document-level citations. A detected difference is a candidate inconsistency, not a confirmed legal conflict. Applicability, parties, triggers, exceptions, precedence and document versions require review.
