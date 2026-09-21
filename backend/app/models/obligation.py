from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy import String, Text, ForeignKey, Enum as SQLEnum, Float, Boolean, Integer
from app.models.base import Base, UUIDMixin, TimestampMixin
import enum
from datetime import date
import uuid

class TemporalAnchor(str, enum.Enum):
    EVENT_DATE = "EVENT_DATE"
    PUBLICATION_DATE = "PUBLICATION_DATE"
    EFFECTIVE_DATE = "EFFECTIVE_DATE"
    SIGNING_DATE = "SIGNING_DATE"
    TERMINATION_DATE = "TERMINATION_DATE"
    RENEWAL_DATE = "RENEWAL_DATE"
    DISCOVERY_DATE = "DISCOVERY_DATE"
    NOTIFICATION_DATE = "NOTIFICATION_DATE"

class ObligationStatus(str, enum.Enum):
    EXTRACTED = "EXTRACTED"
    NORMALIZED = "NORMALIZED"
    VERIFIED = "VERIFIED"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"

class Obligation(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "obligations"

    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id"))
    clause_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("clauses.id"))
    
    actor: Mapped[str] = mapped_column(String(255))
    action: Mapped[str] = mapped_column(Text)
    object_description: Mapped[str | None] = mapped_column(Text)
    recipient: Mapped[str | None] = mapped_column(String(255))
    
    trigger_event: Mapped[str | None] = mapped_column(Text)
    condition_text: Mapped[str | None] = mapped_column(Text)
    
    deadline_text: Mapped[str | None] = mapped_column(Text)
    deadline_days: Mapped[int | None] = mapped_column(Integer)
    temporal_anchor: Mapped[TemporalAnchor | None] = mapped_column(SQLEnum(TemporalAnchor))
    
    exception_text: Mapped[str | None] = mapped_column(Text)
    jurisdiction: Mapped[str | None] = mapped_column(String(255))
    
    source_text: Mapped[str] = mapped_column(Text)
    source_page: Mapped[int | None]
    source_section: Mapped[str | None] = mapped_column(String(255))
    
    confidence: Mapped[float] = mapped_column(Float)
    requires_review: Mapped[bool] = mapped_column(Boolean, default=False)
    review_reason: Mapped[str | None] = mapped_column(Text)
    status: Mapped[ObligationStatus] = mapped_column(SQLEnum(ObligationStatus), default=ObligationStatus.EXTRACTED)
    
    normalized_action: Mapped[str | None] = mapped_column(Text)
    company_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("companies.id"))

    document = relationship("Document", back_populates="obligations")
    clause = relationship("Clause", back_populates="obligations")
    conditions = relationship("ObligationCondition", back_populates="obligation", cascade="all, delete-orphan")
    exceptions = relationship("ObligationException", back_populates="obligation", cascade="all, delete-orphan")
    deadlines = relationship("Deadline", back_populates="obligation", cascade="all, delete-orphan")


class ConditionType(str, enum.Enum):
    PREREQUISITE = "PREREQUISITE"
    TRIGGER = "TRIGGER"
    EXCEPTION = "EXCEPTION"
    TEMPORAL = "TEMPORAL"

class ObligationCondition(Base, UUIDMixin):
    __tablename__ = "obligation_conditions"

    obligation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("obligations.id"))
    condition_type: Mapped[ConditionType] = mapped_column(SQLEnum(ConditionType))
    description: Mapped[str] = mapped_column(Text)
    is_met: Mapped[bool | None] = mapped_column(Boolean)

    obligation = relationship("Obligation", back_populates="conditions")

class ObligationException(Base, UUIDMixin):
    __tablename__ = "obligation_exceptions"

    obligation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("obligations.id"))
    exception_text: Mapped[str] = mapped_column(Text)
    applies: Mapped[bool | None] = mapped_column(Boolean)
    source_text: Mapped[str | None] = mapped_column(Text)
    source_page: Mapped[int | None]

    obligation = relationship("Obligation", back_populates="exceptions")


class DeadlineType(str, enum.Enum):
    ABSOLUTE = "ABSOLUTE"
    RELATIVE = "RELATIVE"

class OffsetDirection(str, enum.Enum):
    BEFORE = "BEFORE"
    AFTER = "AFTER"

class DeadlineStatus(str, enum.Enum):
    PENDING = "PENDING"
    APPROACHING = "APPROACHING"
    OVERDUE = "OVERDUE"
    MET = "MET"
    WAIVED = "WAIVED"

class Deadline(Base, UUIDMixin):
    __tablename__ = "deadlines"

    obligation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("obligations.id"))
    deadline_type: Mapped[DeadlineType] = mapped_column(SQLEnum(DeadlineType))
    
    absolute_date: Mapped[date | None]
    trigger_event: Mapped[str | None] = mapped_column(Text)
    offset_days: Mapped[int | None]
    offset_direction: Mapped[OffsetDirection | None] = mapped_column(SQLEnum(OffsetDirection))
    business_days: Mapped[bool] = mapped_column(Boolean, default=False)
    
    calculated_date: Mapped[date | None]
    status: Mapped[DeadlineStatus] = mapped_column(SQLEnum(DeadlineStatus), default=DeadlineStatus.PENDING)

    obligation = relationship("Obligation", back_populates="deadlines")
