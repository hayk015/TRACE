from pydantic import BaseModel, ConfigDict
from typing import Optional, List, Any
from uuid import UUID
from datetime import datetime
from app.models.finding import FindingType, FindingStatus, FindingPriority, LegalDomain, ActionType
from app.schemas.risk import RiskAssessmentResponse

class ConflictDetail(BaseModel):
    id: UUID
    document_a_id: Optional[UUID] = None
    document_b_id: Optional[UUID] = None
    obligation_a_id: Optional[UUID] = None
    obligation_b_id: Optional[UUID] = None
    
    # 4 Signals of Conflict Confidence
    evidence_strength: float
    applicability_confidence: float
    semantic_incompatibility: float
    verification_confidence: float
    
    conflict_type: str
    source_text_a: Optional[str] = None
    source_text_b: Optional[str] = None
    
    model_config = ConfigDict(from_attributes=True)

class AuthorityMechanismDetail(BaseModel):
    id: UUID
    authority_name: str
    jurisdiction: str
    reporting_channel: Optional[str] = None
    statutory_deadline_hours: Optional[float] = None
    dispute_forum: Optional[str] = None
    procedural_rules: Optional[str] = None
    notes: Optional[str] = None
    
    model_config = ConfigDict(from_attributes=True)

class EvidenceItem(BaseModel):
    id: UUID
    evidence_type: str
    content: str
    source_document_id: Optional[UUID] = None
    source_page: Optional[int] = None
    source_section: Optional[str] = None
    confidence: float
    
    model_config = ConfigDict(from_attributes=True)

class ReasoningStep(BaseModel):
    id: UUID
    step_number: int
    step_type: str
    description: str
    input_data: Optional[dict[str, Any]] = None
    output_data: Optional[dict[str, Any]] = None
    agent_name: str
    
    model_config = ConfigDict(from_attributes=True)

class VerificationDetail(BaseModel):
    id: UUID
    verification_type: str
    claim: str
    result: str
    checks: Optional[List[dict[str, Any]]] = None
    confidence: float
    
    model_config = ConfigDict(from_attributes=True)

class ActionItem(BaseModel):
    id: UUID
    action_type: ActionType
    description: str
    reason: str
    affected_documents: Optional[List[str]] = None
    potential_consequences: Optional[str] = None
    dependencies: Optional[str] = None
    required_approval: Optional[str] = None
    status: str
    
    model_config = ConfigDict(from_attributes=True)

class FindingResponse(BaseModel):
    id: UUID
    reference: Optional[str] = None
    finding_type: FindingType
    title: str
    description: str
    status: FindingStatus
    legal_domain: Optional[LegalDomain] = None
    applicable_it_requirement: Optional[str] = None
    
    conflict_confidence: Optional[float] = None
    risk_score: Optional[float] = None
    priority: FindingPriority
    priority_reason: Optional[str] = None
    
    affected_document_count: int
    affected_systems: Optional[List[str]] = None
    affected_customers_count: int = 0
    created_at: datetime
    resolved_at: Optional[datetime] = None
    
    model_config = ConfigDict(from_attributes=True)

class ProofBundle(FindingResponse):
    """The 9-Stage Audit-Ready Proof Bundle for TRACE Findings."""
    # 1. Conclusion (Finding title & description)
    # 2. Evidence
    evidence: List[EvidenceItem] = []
    # 3. Applicable IT Requirement (Finding.applicable_it_requirement)
    # 4. Reasoning Traces
    reasoning_traces: List[ReasoningStep] = []
    # 5. Verification Checks
    verification_results: List[VerificationDetail] = []
    # 6. Conflict Confidence Breakdown
    conflict: Optional[ConflictDetail] = None
    # 7. IT Risk Score Breakdown (11 dimensions)
    risk_assessment: Optional[RiskAssessmentResponse] = None
    # 8. Relevant Authority & Mechanism
    authority_mechanism: Optional[AuthorityMechanismDetail] = None
    # 9. Possible IT Actions
    actions: List[ActionItem] = []

class FindingListResponse(BaseModel):
    items: List[FindingResponse]
    total: int
