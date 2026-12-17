from datetime import datetime, date
from sqlalchemy import String, Text, DateTime, Date, Integer, Float, Boolean, ForeignKey, JSON, UniqueConstraint, Index
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.core.db import Base
import uuid

class User(Base):
    __tablename__ = "trace_users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(255))
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(40), default="ADMIN")
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

class Document(Base):
    __tablename__ = "trace_documents"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename: Mapped[str] = mapped_column(String(255))
    title: Mapped[str] = mapped_column(String(500))
    document_type: Mapped[str] = mapped_column(String(80), default="UNCLASSIFIED")
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    file_path: Mapped[str] = mapped_column(Text)
    source_text: Mapped[str] = mapped_column(Text)
    page_count: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(40), default="PROCESSING")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    clauses = relationship("Clause", back_populates="document", cascade="all, delete-orphan")
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")
    obligations = relationship("Obligation", back_populates="document", cascade="all, delete-orphan")

class Clause(Base):
    __tablename__ = "trace_clauses"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    document_id: Mapped[str] = mapped_column(ForeignKey("trace_documents.id", ondelete="CASCADE"), index=True)
    clause_ref: Mapped[str | None] = mapped_column(String(100), nullable=True)
    heading: Mapped[str | None] = mapped_column(String(500), nullable=True)
    body: Mapped[str] = mapped_column(Text)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ordinal: Mapped[int] = mapped_column(Integer, default=0)
    clause_type: Mapped[str] = mapped_column(String(50), default="PROVISION")
    parent_clause_id: Mapped[str | None] = mapped_column(ForeignKey("trace_clauses.id", ondelete="SET NULL"), nullable=True)
    start_char: Mapped[int] = mapped_column(Integer, default=0)
    end_char: Mapped[int] = mapped_column(Integer, default=0)
    document = relationship("Document", back_populates="clauses")

class Chunk(Base):
    __tablename__ = "trace_chunks"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    document_id: Mapped[str] = mapped_column(ForeignKey("trace_documents.id", ondelete="CASCADE"), index=True)
    clause_id: Mapped[str | None] = mapped_column(ForeignKey("trace_clauses.id", ondelete="SET NULL"), nullable=True)
    content: Mapped[str] = mapped_column(Text)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    start_char: Mapped[int] = mapped_column(Integer, default=0)
    end_char: Mapped[int] = mapped_column(Integer, default=0)
    ordinal: Mapped[int] = mapped_column(Integer, default=0)
    document = relationship("Document", back_populates="chunks")

class Obligation(Base):
    __tablename__ = "trace_obligations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    document_id: Mapped[str] = mapped_column(ForeignKey("trace_documents.id", ondelete="CASCADE"), index=True)
    clause_id: Mapped[str | None] = mapped_column(ForeignKey("trace_clauses.id", ondelete="SET NULL"), nullable=True)
    modality: Mapped[str] = mapped_column(String(30))
    actor: Mapped[str | None] = mapped_column(String(255), nullable=True)
    action: Mapped[str] = mapped_column(Text)
    recipient: Mapped[str | None] = mapped_column(String(255), nullable=True)
    trigger_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    condition_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    exception_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    deadline_text: Mapped[str | None] = mapped_column(String(255), nullable=True)
    deadline_date: Mapped[str | None] = mapped_column(String(20), nullable=True)
    deadline_value: Mapped[int | None] = mapped_column(Integer, nullable=True)
    deadline_unit: Mapped[str | None] = mapped_column(String(30), nullable=True)
    source_text: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    review_required: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    document = relationship("Document", back_populates="obligations")

class Finding(Base):
    __tablename__ = "trace_findings"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    finding_type: Mapped[str] = mapped_column(String(50))
    severity: Mapped[str] = mapped_column(String(30), default="REVIEW")
    title: Mapped[str] = mapped_column(String(500))
    description: Mapped[str] = mapped_column(Text)
    document_ids: Mapped[list] = mapped_column(JSON, default=list)
    evidence: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(30), default="OPEN")
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

class GraphEdge(Base):
    __tablename__ = "trace_graph_edges"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    source_id: Mapped[str] = mapped_column(String(255), index=True)
    source_type: Mapped[str] = mapped_column(String(60))
    target_id: Mapped[str] = mapped_column(String(255), index=True)
    target_type: Mapped[str] = mapped_column(String(60))
    relation: Mapped[str] = mapped_column(String(80))
    provenance: Mapped[str] = mapped_column(Text, default="EXTRACTED")
    confidence: Mapped[float] = mapped_column(Float, default=0.8)
    review_status: Mapped[str] = mapped_column(String(30), default="UNVERIFIED")
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    __table_args__ = (UniqueConstraint("source_id", "target_id", "relation", name="uq_trace_graph_edge"),)

class ChatMessage(Base):
    __tablename__ = "trace_chat_messages"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text)
    citations: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

Index("ix_trace_chunks_document_ordinal", Chunk.document_id, Chunk.ordinal)
