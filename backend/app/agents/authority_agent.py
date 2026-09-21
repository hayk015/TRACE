"""Authority & Legal Action Agent.

Resolves legal authorities, statutory enforcement mechanisms, and procedural pathways
tailored specifically to IT companies (e.g., CERT-In, DPBI, RBI, Commercial Arbitration).
Generates actionable IT remediation proposals labeled as possible actions.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from app.models.finding import LegalDomain, ActionType

class AuthorityGuidance(BaseModel):
    authority_name: str
    jurisdiction: str
    reporting_channel: Optional[str]
    statutory_deadline_hours: Optional[float]
    dispute_forum: Optional[str]
    procedural_rules: str
    suggested_actions: List[Dict[str, Any]]

class AuthorityLegalActionAgent:
    @classmethod
    def resolve_pathway(
        cls,
        legal_domain: LegalDomain,
        issue_title: str,
        jurisdiction: str = "India",
        contract_dispute_clause: Optional[str] = None
    ) -> AuthorityGuidance:
        """Map the IT issue to regulatory authorities and procedural pathways."""

        if legal_domain == LegalDomain.CYBERSECURITY:
            return AuthorityGuidance(
                authority_name="Indian Computer Emergency Response Team (CERT-In)",
                jurisdiction="India",
                reporting_channel="incident@cert-in.org.in / https://www.cert-in.org.in",
                statutory_deadline_hours=6.0,
                dispute_forum="Commercial Arbitration / High Court of Delhi" if contract_dispute_clause is None else contract_dispute_clause,
                procedural_rules=(
                    "1. Classify incident under CERT-In Directions Annexure-I (20 categories).\n"
                    "2. Submit initial incident report within 6 hours of discovery.\n"
                    "3. Maintain and preserve 180-day system logs within Indian jurisdiction.\n"
                    "4. Submit Root Cause Analysis (RCA) and remediation plan within 14 days."
                ),
                suggested_actions=[
                    {
                        "action_type": ActionType.AMEND_AGREEMENT.value,
                        "description": "Amend Vendor Agreement Section 9.3 to mandate 2-hour vendor breach notification.",
                        "reason": "Ensure company can satisfy CERT-In's mandatory 6-hour statutory reporting requirement.",
                        "potential_consequences": "Vendor negotiation required; failure leaves company vulnerable to statutory penalties under Section 70B(7) IT Act.",
                        "required_approval": "VP Legal / General Counsel"
                    },
                    {
                        "action_type": ActionType.INITIATE_INCIDENT_PROCEDURE.value,
                        "description": "Align internal Incident Response Playbook to statutory 6-hour external reporting clock.",
                        "reason": "Bridge the gap between 2-hour internal triage and external disclosure window.",
                        "potential_consequences": "Requires operational drill with security engineering team.",
                        "required_approval": "Chief Information Security Officer (CISO)"
                    },
                    {
                        "action_type": ActionType.IMPLEMENT_TECHNICAL_CONTROL.value,
                        "description": "Deploy automated webhook monitor on vendor status APIs for real-time breach telemetry.",
                        "reason": "Eliminate dependency on manual vendor notification emails.",
                        "potential_consequences": "Minor engineering overhead (2 sprints).",
                        "required_approval": "Director of Engineering"
                    }
                ]
            )

        elif legal_domain == LegalDomain.DATA_PROTECTION:
            return AuthorityGuidance(
                authority_name="Data Protection Board of India (DPBI)",
                jurisdiction="India",
                reporting_channel="DPBI Online Adjudication Portal (digital-by-design)",
                statutory_deadline_hours=72.0,
                dispute_forum="Appellate Tribunal (TDSAT) / High Court",
                procedural_rules=(
                    "1. Determine Data Fiduciary / Significant Data Fiduciary obligations under DPDP Act 2023.\n"
                    "2. Notify Data Protection Board of India (DPBI) and affected Data Principals without unreasonable delay.\n"
                    "3. Document nature of personal data breach, likely consequences, and mitigative measures taken.\n"
                    "4. Preserve audit trails and Data Protection Officer (DPO) inquiry records."
                ),
                suggested_actions=[
                    {
                        "action_type": ActionType.UPDATE_COMPANY_POLICY.value,
                        "description": "Update Data Privacy and Protection Policy to mandate notice to DPBI and Data Principals.",
                        "reason": "Align with Section 8(6) of the Digital Personal Data Protection Act, 2023.",
                        "potential_consequences": "Requires mandatory compliance training for customer support and dev teams.",
                        "required_approval": "Chief Privacy Officer (CPO)"
                    },
                    {
                        "action_type": ActionType.CHANGE_DATA_HANDLING.value,
                        "description": "Implement automated data erasure upon purpose fulfillment across backup clusters.",
                        "reason": "Comply with Section 8(7) DPDP Act data minimization requirements.",
                        "potential_consequences": "Storage script modifications; ensure archival compliance.",
                        "required_approval": "VP Infrastructure"
                    }
                ]
            )

        elif legal_domain == LegalDomain.TECH_CONTRACTS:
            return AuthorityGuidance(
                authority_name="Arbitral Tribunal / Commercial Court",
                jurisdiction=jurisdiction,
                reporting_channel="Formal Legal Notice under Arbitration and Conciliation Act, 1996",
                statutory_deadline_hours=None,
                dispute_forum=contract_dispute_clause or "Sole Arbitrator, New Delhi",
                procedural_rules=(
                    "1. Issue formal contractual notice of breach within 30-day cure period.\n"
                    "2. Invoke mediation / executive escalation procedure specified in contract.\n"
                    "3. Initiate fast-track arbitration under Section 29B if damages dispute persists."
                ),
                suggested_actions=[
                    {
                        "action_type": ActionType.REVIEW_CONTRACT_CLAUSE.value,
                        "description": "Review upstream vendor SLA commitments vs downstream customer SLA guarantees.",
                        "reason": "Mitigate risk of liquidated damages caused by upstream cloud vendor downtime.",
                        "potential_consequences": "May require buying higher tier enterprise support from vendor.",
                        "required_approval": "Head of Commercial Contracts"
                    }
                ]
            )

        else:
            return AuthorityGuidance(
                authority_name="Appropriate Regulatory Authority",
                jurisdiction=jurisdiction,
                reporting_channel="Regulatory Compliance Portal",
                statutory_deadline_hours=None,
                dispute_forum="Designated Court / Tribunal",
                procedural_rules="Adhere to standard corporate and statutory compliance escalation procedures.",
                suggested_actions=[
                    {
                        "action_type": ActionType.MONITOR_REGULATORY_CHANGE.value,
                        "description": "Monitor official gazette and regulator circulars for pending enforcement dates.",
                        "reason": "Prepare transition roadmaps before statutory mandate becomes active.",
                        "potential_consequences": "Ongoing monitoring required.",
                        "required_approval": "Compliance Manager"
                    }
                ]
            )

authority_agent = AuthorityLegalActionAgent()
