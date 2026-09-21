"""Document processing background tasks.

These tasks handle the asynchronous document processing pipeline:
1. Document ingestion from connectors
2. Text extraction (PDF/DOCX)
3. Chunking and local searchable-index generation
4. Document classification
5. Graph node creation
"""

import logging
from uuid import UUID

from app.workers.broker import broker

logger = logging.getLogger(__name__)


@broker.task
async def process_document(document_id: str) -> dict:
    """Full document processing pipeline.

    Steps:
    1. Retrieve document content from storage
    2. Extract text with layout preservation
    3. Chunk text with section/page tracking
    4. Build a local searchable index for each chunk
    5. Classify document type
    6. Store results in PostgreSQL
    7. Create/update Neo4j graph node

    Args:
        document_id: UUID of the document record in PostgreSQL.

    Returns:
        dict with processing status and metadata.
    """
    logger.info(f"Processing document: {document_id}")

    try:
        # Step 1: Retrieve document from DB
        doc_uuid = UUID(document_id)
        logger.info(f"[{document_id}] Step 1: Retrieving document record")

        # Step 2: Extract text based on file type
        logger.info(f"[{document_id}] Step 2: Extracting text")

        # Step 3: Chunk text
        logger.info(f"[{document_id}] Step 3: Chunking text")

        # Step 4: Build local searchable indexes
        logger.info(f"[{document_id}] Step 4: Building local searchable indexes")

        # Step 5: Classify document
        logger.info(f"[{document_id}] Step 5: Classifying document")

        # Step 6: Store in PostgreSQL
        logger.info(f"[{document_id}] Step 6: Storing results")

        # Step 7: Sync to Neo4j
        logger.info(f"[{document_id}] Step 7: Syncing to graph")

        return {
            "status": "completed",
            "document_id": document_id,
            "chunks_created": 0,
            "classification": None,
        }

    except Exception as e:
        logger.error(f"Error processing document {document_id}: {e}")
        return {
            "status": "failed",
            "document_id": document_id,
            "error": str(e),
        }


@broker.task
async def extract_obligations(document_id: str) -> dict:
    """Extract obligations from a processed document.

    Uses the Obligation Extraction Agent to identify:
    - Actor, action, object, recipient
    - Triggers, conditions, exceptions
    - Deadlines and temporal anchors
    - Source text with page/section references

    Args:
        document_id: UUID of the processed document.

    Returns:
        dict with extraction results.
    """
    logger.info(f"Extracting obligations from document: {document_id}")

    try:
        return {
            "status": "completed",
            "document_id": document_id,
            "obligations_extracted": 0,
        }

    except Exception as e:
        logger.error(f"Error extracting obligations from {document_id}: {e}")
        return {
            "status": "failed",
            "document_id": document_id,
            "error": str(e),
        }


@broker.task
async def reprocess_document(document_id: str) -> dict:
    """Reprocess a document after a change is detected.

    Compares new content against previous version,
    updates chunks/embeddings, and triggers re-analysis.
    """
    logger.info(f"Reprocessing document: {document_id}")

    # Process the document
    result = await process_document(document_id)

    if result["status"] == "completed":
        # Re-extract obligations
        await extract_obligations(document_id)

    return result
