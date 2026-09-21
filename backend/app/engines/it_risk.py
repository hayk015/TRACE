"""IT Risk Engine.

Evaluates multi-dimensional risk scores tailored specifically for technology companies:
1. Cybersecurity Impact (Weight: 0.15)
2. Data / Privacy Impact (Weight: 0.15)
3. Legal Impact (Weight: 0.12)
4. Financial Exposure (Weight: 0.12)
5. Operational Impact (Weight: 0.10)
6. Contractual Impact (Weight: 0.10)
7. Deadline Urgency (Weight: 0.08)
8. Affected Systems Score (Weight: 0.06)
9. Affected Customers Score (Weight: 0.04)
10. Document Scope Score (Weight: 0.04)
11. Evidence Confidence (Weight: 0.04)
"""

from typing import Dict, Any, List
from pydantic import BaseModel, Field
from app.models.risk import RiskLevel

class ITRiskDimensions(BaseModel):
    cybersecurity_impact: float = Field(default=0.0, ge=0.0, le=100.0)
    data_privacy_impact: float = Field(default=0.0, ge=0.0, le=100.0)
    legal_impact: float = Field(default=0.0, ge=0.0, le=100.0)
    financial_exposure: float = Field(default=0.0, ge=0.0, le=100.0)
    operational_impact: float = Field(default=0.0, ge=0.0, le=100.0)
    contractual_impact: float = Field(default=0.0, ge=0.0, le=100.0)
    deadline_urgency: float = Field(default=0.0, ge=0.0, le=100.0)
    affected_systems_score: float = Field(default=0.0, ge=0.0, le=100.0)
    affected_customers_score: float = Field(default=0.0, ge=0.0, le=100.0)
    document_scope_score: float = Field(default=0.0, ge=0.0, le=100.0)
    evidence_confidence: float = Field(default=0.0, ge=0.0, le=100.0)

class ITRiskResult(BaseModel):
    overall_score: float
    risk_level: RiskLevel
    dimensions: ITRiskDimensions
    dimension_breakdown: Dict[str, float]
    explanation: str

class ITRiskEngine:
    WEIGHTS = {
        "cybersecurity_impact": 0.15,
        "data_privacy_impact": 0.15,
        "legal_impact": 0.12,
        "financial_exposure": 0.12,
        "operational_impact": 0.10,
        "contractual_impact": 0.10,
        "deadline_urgency": 0.08,
        "affected_systems_score": 0.06,
        "affected_customers_score": 0.04,
        "document_scope_score": 0.04,
        "evidence_confidence": 0.04,
    }

    @classmethod
    def calculate_risk(cls, dims: ITRiskDimensions) -> ITRiskResult:
        """Calculate weighted composite IT risk score (0-100)."""
        breakdown = {}
        total_score = 0.0

        for dim_name, weight in cls.WEIGHTS.items():
            val = getattr(dims, dim_name)
            weighted = val * weight
            breakdown[dim_name] = round(val, 1)
            total_score += weighted

        overall = round(total_score, 1)

        # Categorize
        if overall >= 80.0:
            level = RiskLevel.CRITICAL
        elif overall >= 65.0:
            level = RiskLevel.HIGH
        elif overall >= 40.0:
            level = RiskLevel.MEDIUM
        else:
            level = RiskLevel.LOW

        # Generate explainable summary
        high_factors = [
            k.replace("_", " ").title() for k, v in breakdown.items() if v >= 75.0
        ]
        explanation = (
            f"Overall Risk Score: {overall}/100 ({level.value}). "
            f"Primary risk drivers: {', '.join(high_factors) if high_factors else 'Balanced moderate risk'}."
        )

        return ITRiskResult(
            overall_score=overall,
            risk_level=level,
            dimensions=dims,
            dimension_breakdown=breakdown,
            explanation=explanation
        )

it_risk_engine = ITRiskEngine()
