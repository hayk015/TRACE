from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy import String, Text, ForeignKey, Enum as SQLEnum, Float, Integer, JSON
from app.models.base import Base, UUIDMixin, TimestampMixin
import enum
from datetime import datetime
import uuid
from typing import Any

class FindingType(str, enum.Enum):
    CONFLICT = "CONFLICT"
    GAP = "GAP"
    RISK = "RISK"
    INCONSISTENCY = "INCONSISTENCY"
    AMBIGUITY = "AMBIGUITY"

class FindingStatus(str, enum.Enum):
    DETECTED = "DETECTED"
    UNDER_REVIEW = "UNDER_REVIEW"
    CONFIRMED = "CONFIRMED"
    RESOLVED = "RESOLVED"
    DISMISSED = "DISMISSED"

class FindingPriority(str, enum.Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

class LegalDomain(str, enum.Enum):
    CYBERSECURITY = "CYBERSECURITY"
    DATA_PROTECTION = "DATA_PROTECTION"
    TECH_CONTRACTS = "TECH_CONTRACTS"
    VENDOR_COMPLIANCE = "VENDOR_COMPLIANCE"
    IT_POLICIES = "IT_POLICIES"
    REGULATORY_CHANGES = "REGULATORY_CHANGES"

class Finding(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "findings"

    finding_type: Mapped[FindingType] = mapped_column(SQLEnum(FindingType))
    title: Mapped[str] = mapped_column(String(255))
    description: Mapped[str] = mapped_column(Text)
    status: Mapped[FindingStatus] = mapped_column(SQLEnum(FindingStatus), default=FindingStatus.DETECTED)
    
    # IT Specialization fields
    legal_domain: Mapped[LegalDomain | None] = mapped_column(SQLEnum(LegalDomain))
    applicable_it_requirement: Mapped[str | None] = mapped_column(Text)
    
    # Quantitative Scores
    conflict_confidence: Mapped[float | None] = mapped_column(Float) # Deterministic 4-signal composite %
    risk_score: Mapped[float | None] = mapped_column(Float) # 11-dimension IT Risk composite
    priority: Mapped[FindingPriority] = mapped_column(SQLEnum(FindingPriority))
    priority_reason: Mapped[str | None] = mapped_column(Text)
    
    # Scope metrics
    affected_document_count: Mapped[int] = mapped_column(Integer, default=0)
    affected_systems: Mapped[list[str] | None] = mapped_column(JSON)
    affected_customers_count: Mapped[int] = mapped_column(Integer, default=0)
    
    company_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("companies.id"))
    resolved_at: Mapped[datetime | None]

    conflict = relationship("Conflict", back_populates="finding", uselist=False, cascade="all, delete-orphan")
    evidence = relationship("Evidence", back_populates="finding", cascade="all, delete-orphan")
    reasoning_traces = relationship("ReasoningTrace", back_populates="finding", cascade="all, delete-orphan")
    verification_results = relationship("VerificationResult", back_populates="finding", cascade="all, delete-orphan")
    authority_mechanism = relationship("AuthorityMechanism", back_populates="finding", uselist=False, cascade="all, delete-orphan")
    actions = relationship("Action", back_populates="finding", cascade="all, delete-orphan")
    risk_assessment = relationship("RiskAssessment", back_populates="finding", uselist=False, cascade="all, delete-orphan")


class Conflict(Base, UUIDMixin):
    __tablename__ = "conflicts"

    finding_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("findings.id"), unique=True)
    
    document_a_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("documents.id"))
    clause_a_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("clauses.id"))
    
    document_b_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("documents.id"))
    clause_b_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("clauses.id"))
    
    obligation_a_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("obligations.id"))
    obligation_b_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("obligations.id"))
    
    # 4 Signals of Conflict Confidence (%)
    evidence_strength: Mapped[float] = mapped_column(Float) # 0-100
    applicability_confidence: Mapped[float] = mapped_column(Float) # 0-100
    semantic_incompatibility: Mapped[float] = mapped_column(Float) # 0-100
    verification_confidence: Mapped[float] = mapped_column(Float) # 0-100
    
    conflict_type: Mapped[str] = mapped_column(String(255)) # e.g. CONTRACT_VS_REGULATION, CONTRACT_VS_POLICY
    source_text_a: Mapped[str | None] = mapped_column(Text)
    source_text_b: Mapped[str | None] = mapped_column(Text)

    finding = relationship("Finding", back_populates="conflict")


class AuthorityMechanism(Base, UUIDMixin):
    """Authority & Legal Action Mapping for IT Compliance."""
    __tablename__ = "authority_mechanisms"

    finding_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("findings.id"), unique=True)
    authority_name: Mapped[str] = mapped_column(String(255)) # e.g., CERT-In, DPBI, RBI
    jurisdiction: Mapped[str] = mapped_column(String(100), default="India")
    reporting_channel: Mapped[str | None] = mapped_column(String(255)) # incident@cert-in.org.in
    statutory_deadline_hours: Mapped[float | None] = mapped_column(Float) # 6.0 for CERT-In
    dispute_forum: Mapped[str | None] = mapped_column(String(255)) # Arbitration / Commercial Court
    procedural_rules: Mapped[str | None] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)

    finding = relationship("Finding", back_populates="authority_mechanism")


class EvidenceType(str, enum.Enum):
    DOCUMENT_TEXT = "DOCUMENT_TEXT"
    OBLIGATION = "OBLIGATION"
    LEGAL_REQUIREMENT = "LEGAL_REQUIREMENT"
    GRAPH_RELATIONSHIP = "GRAPH_RELATIONSHIP"
    RULE_EVALUATION = "RULE_EVALUATION"

class Evidence(Base, UUIDMixin):
    __tablename__ = "evidence"

    finding_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("findings.id"))
    evidence_type: Mapped[EvidenceType] = mapped_column(SQLEnum(EvidenceType))
    content: Mapped[str] = mapped_column(Text)
    
    source_document_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("documents.id"))
    source_page: Mapped[int | None]
    source_section: Mapped[str | None] = mapped_column(String(255))
    confidence: Mapped[float] = mapped_column(Float)

    finding = relationship("Finding", back_populates="evidence")


class StepType(str, enum.Enum):
    OBSERVATION = "OBSERVATION"
    INFERENCE = "INFERENCE"
    RULE_APPLICATION = "RULE_APPLICATION"
    VERIFICATION = "VERIFICATION"
    CONCLUSION = "CONCLUSION"

class ReasoningTrace(Base, UUIDMixin):
    __tablename__ = "reasoning_traces"

    finding_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("findings.id"))
    step_number: Mapped[int]
    step_type: Mapped[StepType] = mapped_column(SQLEnum(StepType))
    description: Mapped[str] = mapped_column(Text)
    
    input_data: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    output_data: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    agent_name: Mapped[str] = mapped_column(String(255))

    finding = relationship("Finding", back_populates="reasoning_traces")


class VerificationResultType(str, enum.Enum):
    SUPPORTED = "SUPPORTED"
    REFUTED = "REFUTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    REQUIRES_REVIEW = "REQUIRES_REVIEW"

class VerificationResult(Base, UUIDMixin):
    __tablename__ = "verification_results"

    finding_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("findings.id"))
    verification_type: Mapped[str] = mapped_column(String(255))
    claim: Mapped[str] = mapped_column(Text)
    
    result: Mapped[VerificationResultType] = mapped_column(SQLEnum(VerificationResultType))
    checks: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    confidence: Mapped[float] = mapped_column(Float)

    finding = relationship("Finding", back_populates="verification_results")


class ActionType(str, enum.Enum):
    REVIEW_CONTRACT_CLAUSE = "REVIEW_CONTRACT_CLAUSE"
    REVIEW_SECURITY_CONTROL = "REVIEW_SECURITY_CONTROL"
    UPDATE_COMPANY_POLICY = "UPDATE_COMPANY_POLICY"
    AMEND_AGREEMENT = "AMEND_AGREEMENT"
    UPDATE_VENDOR_REQUIREMENT = "UPDATE_VENDOR_REQUIREMENT"
    IMPLEMENT_TECHNICAL_CONTROL = "IMPLEMENT_TECHNICAL_CONTROL"
    CHANGE_DATA_HANDLING = "CHANGE_DATA_HANDLING"
    INITIATE_INCIDENT_PROCEDURE = "INITIATE_INCIDENT_PROCEDURE"
    ESCALATE_COMPLIANCE = "ESCALATE_COMPLIANCE"
    ESCALATE_LEGAL = "ESCALATE_LEGAL"
    MONITOR_REGULATORY_CHANGE = "MONITOR_REGULATORY_CHANGE"

class ActionStatus(str, enum.Enum):
    SUGGESTED = "SUGGESTED"
    ACCEPTED = "ACCEPTED"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"

class Action(Base, UUIDMixin, TimestampMixin):
    __tablename__ = "actions"

    finding_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("findings.id"))
    action_type: Mapped[ActionType] = mapped_column(SQLEnum(ActionType))
    description: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    
    affected_documents: Mapped[list[str] | None] = mapped_column(JSON)
    potential_consequences: Mapped[str | None] = mapped_column(Text)
    dependencies: Mapped[str | None] = mapped_column(Text)
    required_approval: Mapped[str | None] = mapped_column(String(255))
    
    status: Mapped[ActionStatus] = mapped_column(SQLEnum(ActionStatus), default=ActionStatus.SUGGESTED)

    finding = relationship("Finding", back_populates="actions")
