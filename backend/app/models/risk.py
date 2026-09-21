from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy import String, Text, ForeignKey, Enum as SQLEnum, Float
from app.models.base import Base, UUIDMixin, TimestampMixin
import enum
import uuid

class RiskLevel(str, enum.Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

class RiskAssessment(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "risk_assessments"

    finding_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("findings.id"), unique=True)
    
    # Overall Composite Score (0–100)
    overall_score: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[RiskLevel] = mapped_column(SQLEnum(RiskLevel))
    
    # 11 IT Risk Dimensions (0–100)
    cybersecurity_impact: Mapped[float] = mapped_column(Float, default=0.0)
    data_privacy_impact: Mapped[float] = mapped_column(Float, default=0.0)
    legal_impact: Mapped[float] = mapped_column(Float, default=0.0)
    financial_exposure: Mapped[float] = mapped_column(Float, default=0.0)
    operational_impact: Mapped[float] = mapped_column(Float, default=0.0)
    contractual_impact: Mapped[float] = mapped_column(Float, default=0.0)
    deadline_urgency: Mapped[float] = mapped_column(Float, default=0.0)
    affected_systems_score: Mapped[float] = mapped_column(Float, default=0.0)
    affected_customers_score: Mapped[float] = mapped_column(Float, default=0.0)
    document_scope_score: Mapped[float] = mapped_column(Float, default=0.0)
    evidence_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    
    explanation: Mapped[str] = mapped_column(Text)

    finding = relationship("Finding", back_populates="risk_assessment")
    factors = relationship("RiskFactor", back_populates="risk_assessment", cascade="all, delete-orphan")


class RiskFactor(Base, UUIDMixin):
    __tablename__ = "risk_factors"

    risk_assessment_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("risk_assessments.id"))
    factor_name: Mapped[str] = mapped_column(String(255))
    factor_value: Mapped[float] = mapped_column(Float)
    weight: Mapped[float] = mapped_column(Float)
    description: Mapped[str | None] = mapped_column(Text)

    risk_assessment = relationship("RiskAssessment", back_populates="factors")
