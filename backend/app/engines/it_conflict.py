"""IT Conflict Engine.

Implements deterministic Conflict Confidence (%) calculation and IT conflict archetypes:
1. CONTRACT <-> POLICY
2. CONTRACT <-> REGULATION
3. POLICY <-> REGULATION
4. CONTRACT <-> CONTRACT
5. POLICY <-> POLICY
6. VENDOR <-> COMPANY REQUIREMENT
7. CUSTOMER REQUIREMENT <-> COMPANY POLICY
"""

from typing import Dict, Any
from pydantic import BaseModel, Field

class ConflictSignals(BaseModel):
    evidence_strength: float = Field(ge=0.0, le=100.0, description="Direct textual match & excerpt specificity")
    applicability_confidence: float = Field(ge=0.0, le=100.0, description="Company profile & jurisdictional alignment")
    semantic_incompatibility: float = Field(ge=0.0, le=100.0, description="Logical contradiction degree")
    verification_confidence: float = Field(ge=0.0, le=100.0, description="Deterministic verification pass rate")

class ITConflictResult(BaseModel):
    conflict_type: str
    conflict_confidence: float
    signals: ConflictSignals
    explanation: str

class ITConflictEngine:
    # Configurable deterministic weights
    WEIGHT_EVIDENCE = 0.30
    WEIGHT_APPLICABILITY = 0.25
    WEIGHT_SEMANTIC = 0.25
    WEIGHT_VERIFICATION = 0.20

    @classmethod
    def calculate_conflict_confidence(cls, signals: ConflictSignals) -> float:
        """Calculate composite conflict confidence percentage (0-100)."""
        score = (
            cls.WEIGHT_EVIDENCE * signals.evidence_strength +
            cls.WEIGHT_APPLICABILITY * signals.applicability_confidence +
            cls.WEIGHT_SEMANTIC * signals.semantic_incompatibility +
            cls.WEIGHT_VERIFICATION * signals.verification_confidence
        )
        return round(score, 1)

    @classmethod
    def evaluate_conflict(
        cls,
        doc_a_type: str,
        doc_b_type: str,
        obligation_a_text: str,
        obligation_b_text: str,
        signals: ConflictSignals
    ) -> ITConflictResult:
        confidence = cls.calculate_conflict_confidence(signals)
        
        # Categorize IT conflict archetype
        is_reg_a = "REGULATION" in doc_a_type
        is_reg_b = "REGULATION" in doc_b_type
        is_pol_a = "POLICY" in doc_a_type
        is_pol_b = "POLICY" in doc_b_type
        is_contract_a = not is_reg_a and not is_pol_a
        is_contract_b = not is_reg_b and not is_pol_b

        if (is_contract_a and is_pol_b) or (is_pol_a and is_contract_b):
            archetype = "CONTRACT_VS_POLICY"
        elif (is_contract_a and is_reg_b) or (is_reg_a and is_contract_b):
            archetype = "CONTRACT_VS_REGULATION"
        elif (is_pol_a and is_reg_b) or (is_reg_a and is_pol_b):
            archetype = "POLICY_VS_REGULATION"
        elif is_contract_a and is_contract_b:
            archetype = "CONTRACT_VS_CONTRACT"
        elif is_pol_a and is_pol_b:
            archetype = "POLICY_VS_POLICY"
        else:
            archetype = "IT_REQUIREMENT_INCONSISTENCY"

        explanation = (
            f"Detected {archetype} with {confidence}% confidence. "
            f"Signals: Evidence={signals.evidence_strength}%, "
            f"Applicability={signals.applicability_confidence}%, "
            f"Semantic Incompatibility={signals.semantic_incompatibility}%, "
            f"Verification={signals.verification_confidence}%."
        )

        return ITConflictResult(
            conflict_type=archetype,
            conflict_confidence=confidence,
            signals=signals,
            explanation=explanation
        )

conflict_engine = ITConflictEngine()
