from pydantic import BaseModel, ConfigDict
from typing import Optional, Any, List
from uuid import UUID
from datetime import date, datetime
from app.models.document import DocumentType, DocumentStatus, DocumentProcessingStatus

class DocumentBase(BaseModel):
    title: str
    filename: str
    document_type: DocumentType
    status: DocumentStatus = DocumentStatus.ACTIVE
    processing_status: DocumentProcessingStatus = DocumentProcessingStatus.READY
    parties: Optional[List[str]] = None
    jurisdictions: Optional[List[str]] = None
    effective_date: Optional[date] = None
    expiry_date: Optional[date] = None
    source_connector: Optional[str] = None
    critical_systems_affected: Optional[List[str]] = None
    data_categories: Optional[List[str]] = None
    metadata_json: Optional[dict[str, Any]] = None

class DocumentCreate(DocumentBase):
    file_path: str
    file_hash: str
    company_id: Optional[UUID] = None

class DocumentResponse(DocumentBase):
    id: UUID
    file_path: str
    file_hash: str
    company_id: Optional[UUID] = None
    created_at: datetime
    updated_at: datetime
    
    model_config = ConfigDict(from_attributes=True)

class DocumentListResponse(BaseModel):
    items: List[DocumentResponse]
    total: int

class DocumentVersionResponse(BaseModel):
    id: UUID
    document_id: UUID
    version_number: int
    file_hash: str
    file_path: str
    changes_summary: Optional[str] = None
    created_at: datetime
    
    model_config = ConfigDict(from_attributes=True)

class DocumentChunkResponse(BaseModel):
    id: int
    document_id: UUID
    content: str
    page_number: Optional[int] = None
    section_id: Optional[str] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    chunk_index: int
    
    model_config = ConfigDict(from_attributes=True)

class DocumentClassification(BaseModel):
    type: DocumentType
    parties: List[str]
    jurisdictions: List[str]
    effective_date: Optional[date] = None
    status: DocumentStatus
    critical_systems: Optional[List[str]] = None
    data_categories: Optional[List[str]] = None
