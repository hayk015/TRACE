from pydantic import BaseModel, ConfigDict
from typing import Optional, List
from uuid import UUID
from datetime import datetime
from app.models.risk import RiskLevel

class RiskFactorResponse(BaseModel):
    id: UUID
    factor_name: str
    factor_value: float
    weight: float
    description: Optional[str] = None
    
    model_config = ConfigDict(from_attributes=True)

class RiskAssessmentResponse(BaseModel):
    id: UUID
    finding_id: UUID
    overall_score: float
    risk_level: RiskLevel
    
    # 11 IT Risk Dimensions
    cybersecurity_impact: float
    data_privacy_impact: float
    legal_impact: float
    financial_exposure: float
    operational_impact: float
    contractual_impact: float
    deadline_urgency: float
    affected_systems_score: float
    affected_customers_score: float
    document_scope_score: float
    evidence_confidence: float
    
    explanation: str
    factors: List[RiskFactorResponse] = []
    created_at: datetime
    
    model_config = ConfigDict(from_attributes=True)

class DashboardKPIs(BaseModel):
    total_documents: int
    total_obligations: int
    total_conflicts: int
    high_risk_count: int
    regulatory_changes_count: int = 0
    affected_contracts_count: int = 0

class DashboardResponse(BaseModel):
    kpis: DashboardKPIs
    recent_findings: List[dict] # Generic dictionary or FindingResponse to prevent circular import
    risk_distribution: dict[str, int]
    conflict_overview: dict[str, int]
    compliance_areas: dict[str, int] = {} # e.g. Cybersecurity, Data Protection, Contracts, Vendor Compliance, IT Policies, Regulatory Changes
