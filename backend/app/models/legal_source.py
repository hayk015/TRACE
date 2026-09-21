from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy import String, Text, ForeignKey, Enum as SQLEnum, Float
from app.models.base import Base, UUIDMixin, TimestampMixin
import enum
from datetime import date
import uuid

class SourceType(str, enum.Enum):
    ACT = "ACT"
    REGULATION = "REGULATION"
    RULE = "RULE"
    NOTIFICATION = "NOTIFICATION"
    CIRCULAR = "CIRCULAR"
    ORDER = "ORDER"
    DIRECTIVE = "DIRECTIVE"
    GUIDANCE = "GUIDANCE"
    COURT_DECISION = "COURT_DECISION"
    STANDARD = "STANDARD"

class LegalSourceStatus(str, enum.Enum):
    ACTIVE = "ACTIVE"
    AMENDED = "AMENDED"
    REPEALED = "REPEALED"
    DRAFT = "DRAFT"

class LegalSource(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "legal_sources"

    authority: Mapped[str] = mapped_column(String(255))
    jurisdiction: Mapped[str] = mapped_column(String(255))
    source_type: Mapped[SourceType] = mapped_column(SQLEnum(SourceType))
    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    
    publication_date: Mapped[date | None]
    effective_date: Mapped[date | None]
    version: Mapped[str | None] = mapped_column(String(50))
    status: Mapped[LegalSourceStatus] = mapped_column(SQLEnum(LegalSourceStatus), default=LegalSourceStatus.ACTIVE)
    
    url: Mapped[str | None] = mapped_column(Text)
    reference_number: Mapped[str | None] = mapped_column(String(255))
    provenance: Mapped[str | None] = mapped_column(Text)

    documents = relationship("LegalDocument", back_populates="legal_source", cascade="all, delete-orphan")
    requirements = relationship("LegalRequirement", back_populates="legal_source", cascade="all, delete-orphan")


class LegalDocument(Base, UUIDMixin):
    __tablename__ = "legal_documents"

    legal_source_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("legal_sources.id"))
    title: Mapped[str] = mapped_column(Text)
    content_path: Mapped[str] = mapped_column(Text)
    file_hash: Mapped[str] = mapped_column(String(64))
    
    legal_source = relationship("LegalSource", back_populates="documents")
    requirements = relationship("LegalRequirement", back_populates="legal_document")


class LegalRequirement(Base, UUIDMixin):
    __tablename__ = "legal_requirements"

    legal_source_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("legal_sources.id"))
    legal_document_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("legal_documents.id"))
    
    requirement_text: Mapped[str] = mapped_column(Text)
    requirement_type: Mapped[str | None] = mapped_column(String(100))
    
    actor: Mapped[str | None] = mapped_column(String(255))
    action: Mapped[str | None] = mapped_column(Text)
    condition: Mapped[str | None] = mapped_column(Text)
    
    jurisdiction: Mapped[str | None] = mapped_column(String(255))
    penalty_info: Mapped[str | None] = mapped_column(Text)
    
    source_page: Mapped[int | None]
    source_section: Mapped[str | None] = mapped_column(String(255))
    confidence: Mapped[float] = mapped_column(Float)

    legal_source = relationship("LegalSource", back_populates="requirements")
    legal_document = relationship("LegalDocument", back_populates="requirements")
