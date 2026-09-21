from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy import String, Text, ForeignKey, JSON, Enum as SQLEnum, BigInteger
from app.models.base import Base, UUIDMixin, TimestampMixin
import enum
from datetime import date, datetime
import uuid
from typing import Any

class DocumentType(str, enum.Enum):
    # Technology Contracts
    MSA = "MSA"
    SOW = "SOW"
    NDA = "NDA"
    SLA = "SLA"
    DPA = "DPA"
    VENDOR_AGREEMENT = "VENDOR_AGREEMENT"
    CUSTOMER_AGREEMENT = "CUSTOMER_AGREEMENT"
    
    # IT & Security Policies
    PRIVACY_POLICY = "PRIVACY_POLICY"
    SECURITY_POLICY = "SECURITY_POLICY"
    DATA_RETENTION_POLICY = "DATA_RETENTION_POLICY"
    INCIDENT_RESPONSE_POLICY = "INCIDENT_RESPONSE_POLICY"
    ACCESS_CONTROL_POLICY = "ACCESS_CONTROL_POLICY"
    VENDOR_SECURITY_POLICY = "VENDOR_SECURITY_POLICY"
    ACCEPTABLE_USE_POLICY = "ACCEPTABLE_USE_POLICY"
    
    # Operational IT Documents
    INCIDENT_REPORT = "INCIDENT_REPORT"
    DATA_PROCESSING_RECORD = "DATA_PROCESSING_RECORD"
    SECURITY_PROCEDURE = "SECURITY_PROCEDURE"
    COMPLIANCE_PROCEDURE = "COMPLIANCE_PROCEDURE"
    
    # Generic / Other
    REGULATION = "REGULATION"
    OTHER = "OTHER"

class DocumentStatus(str, enum.Enum):
    ACTIVE = "ACTIVE"
    DRAFT = "DRAFT"
    EXPIRED = "EXPIRED"
    SUPERSEDED = "SUPERSEDED"
    ARCHIVED = "ARCHIVED"

class DocumentProcessingStatus(str, enum.Enum):
    UPLOADED = "UPLOADED"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"

class Document(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "documents"

    title: Mapped[str] = mapped_column(String(255))
    filename: Mapped[str] = mapped_column(String(255))
    file_path: Mapped[str] = mapped_column(Text)
    file_hash: Mapped[str] = mapped_column(String(64))
    
    document_type: Mapped[DocumentType] = mapped_column(SQLEnum(DocumentType))
    status: Mapped[DocumentStatus] = mapped_column(SQLEnum(DocumentStatus), default=DocumentStatus.ACTIVE)
    processing_status: Mapped[DocumentProcessingStatus] = mapped_column(
        SQLEnum(DocumentProcessingStatus), default=DocumentProcessingStatus.READY
    )
    
    parties: Mapped[list[str] | None] = mapped_column(JSON)
    jurisdictions: Mapped[list[str] | None] = mapped_column(JSON)
    
    effective_date: Mapped[date | None]
    expiry_date: Mapped[date | None]
    
    source_connector: Mapped[str | None] = mapped_column(String(255))
    company_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("companies.id"))
    
    # IT-specific metadata: critical systems, data categories, cloud environment
    critical_systems_affected: Mapped[list[str] | None] = mapped_column(JSON)
    data_categories: Mapped[list[str] | None] = mapped_column(JSON)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    company = relationship("Company", back_populates="documents")
    versions = relationship("DocumentVersion", back_populates="document", cascade="all, delete-orphan")
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")
    clauses = relationship("Clause", back_populates="document", cascade="all, delete-orphan")
    obligations = relationship("Obligation", back_populates="document")


class DocumentVersion(Base, UUIDMixin):
    __tablename__ = "document_versions"

    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id"))
    version_number: Mapped[int]
    file_hash: Mapped[str] = mapped_column(String(64))
    file_path: Mapped[str] = mapped_column(Text)
    changes_summary: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

    document = relationship("Document", back_populates="versions")

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id"))
    content: Mapped[str] = mapped_column(Text)
    
    page_number: Mapped[int | None]
    section_id: Mapped[str | None] = mapped_column(String(255))
    clause_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("clauses.id"))
    
    start_char: Mapped[int | None]
    end_char: Mapped[int | None]
    chunk_index: Mapped[int]
    
    embedding: Mapped[list[float] | None] = mapped_column(JSON)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

    document = relationship("Document", back_populates="chunks")
    clause = relationship("Clause", back_populates="chunks")

class Clause(Base, UUIDMixin):
    __tablename__ = "clauses"

    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id"))
    clause_number: Mapped[str | None] = mapped_column(String(50))
    title: Mapped[str | None] = mapped_column(String(255))
    content: Mapped[str] = mapped_column(Text)
    
    page_number: Mapped[int | None]
    section_id: Mapped[str | None] = mapped_column(String(255))
    
    parent_clause_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("clauses.id"))
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)

    document = relationship("Document", back_populates="clauses")
    chunks = relationship("DocumentChunk", back_populates="clause")
    sub_clauses = relationship("Clause", backref="parent_clause", remote_side="Clause.id")
    obligations = relationship("Obligation", back_populates="clause")
