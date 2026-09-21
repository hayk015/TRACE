"""India IT Legal Knowledge Base.

Contains authoritative technology statutes, rules, and regulatory directions
relevant to IT, software, and technology companies operating in India:
1. Digital Personal Data Protection Act, 2023 (DPDP Act)
2. CERT-In Cyber Security Directions (April 28, 2022)
3. Information Technology Act, 2000 & SPDI Rules 2011
4. RBI Master Direction on IT Governance & Cybersecurity
"""

from typing import List, Dict, Any
from datetime import date
from pydantic import BaseModel

class ITStatuteRequirement(BaseModel):
    section: str
    title: str
    requirement_text: str
    actor: str
    deadline_hours: float | None = None
    deadline_days: int | None = None
    penalty_summary: str | None = None
    applicability_conditions: List[str]
    authority_name: str

class ITLegalSource(BaseModel):
    source_id: str
    title: str
    authority: str
    jurisdiction: str = "India"
    publication_date: date
    effective_date: date
    status: str = "ACTIVE"
    summary: str
    requirements: List[ITStatuteRequirement]

# 1. CERT-In Cyber Security Directions 2022
CERT_IN_DIRECTIONS = ITLegalSource(
    source_id="INDIA-CERTIN-2022-01",
    title="Directions under sub-section (6) of section 70B of the Information Technology Act, 2000 Relating to Information Security Practices, Procedure, Prevention, Detection, Response and Reporting of Cyber Incidents",
    authority="Indian Computer Emergency Response Team (CERT-In)",
    publication_date=date(2022, 4, 28),
    effective_date=date(2022, 6, 28),
    summary="Mandates mandatory 6-hour cybersecurity incident reporting window, 180-day system log preservation, and NTP clock synchronization.",
    requirements=[
        ITStatuteRequirement(
            section="Section 5(1) / Rule 12(1)(a)",
            title="Mandatory 6-Hour Cyber Incident Reporting",
            requirement_text="Any service provider, intermediary, data centre, body corporate and Government organisation shall mandatorily report cyber incidents to CERT-In within 6 (six) hours of noticing or being brought to notice such incidents.",
            actor="All IT Service Providers, Intermediaries, and Bodies Corporate",
            deadline_hours=6.0,
            penalty_summary="Imprisonment up to one year or fine up to one lakh rupees under Section 70B(7) of IT Act, 2000.",
            applicability_conditions=["System operating in India", "Entity provides IT/cloud services", "Incident matches any of the 20 Annexure-I categories"],
            authority_name="CERT-In"
        ),
        ITStatuteRequirement(
            section="Section 5(2) / Rule 12(1)(b)",
            title="180-Day Mandatory System Log Retention",
            requirement_text="All service providers, intermediaries, data centres, body corporate and Government organisations shall mandatorily enable logs of all their ICT systems and maintain them securely for a rolling period of 180 days within the Indian jurisdiction.",
            actor="All Bodies Corporate operating ICT systems",
            deadline_days=180,
            penalty_summary="Prosecution under Section 70B(7) IT Act.",
            applicability_conditions=["ICT systems deployed or accessed in Indian territory"],
            authority_name="CERT-In"
        )
    ]
)

# 2. Digital Personal Data Protection Act, 2023
DPDP_ACT_2023 = ITLegalSource(
    source_id="INDIA-DPDP-ACT-2023",
    title="The Digital Personal Data Protection Act, 2023 (Act No. 22 of 2023)",
    authority="Ministry of Electronics and Information Technology (MeitY) / Data Protection Board of India",
    publication_date=date(2023, 8, 11),
    effective_date=date(2024, 1, 1), # Phased rules
    summary="Regulates the processing of digital personal data within India and cross-border transfers.",
    requirements=[
        ITStatuteRequirement(
            section="Section 8(6)",
            title="Breach Notification to Board and Principals",
            requirement_text="In the event of a personal data breach, the Data Fiduciary shall give the Data Protection Board of India and each affected Data Principal, intimation of such breach in such form and manner as may be prescribed without unreasonable delay.",
            actor="Data Fiduciary",
            deadline_hours=72.0,
            penalty_summary="Penalties up to ₹250 Crore under Schedule (Item 1) for failure to take reasonable security safeguards.",
            applicability_conditions=["Processes digital personal data", "Entity determines purpose and means of processing"],
            authority_name="Data Protection Board of India (DPBI)"
        ),
        ITStatuteRequirement(
            section="Section 8(7)",
            title="Data Erasure Upon Purpose Fulfillment",
            requirement_text="A Data Fiduciary must erase personal data upon the Data Principal withdrawing consent or as soon as it is reasonable to assume that the specified purpose is no longer being served.",
            actor="Data Fiduciary",
            penalty_summary="Penalty up to ₹50 Crore under Schedule (Item 2).",
            applicability_conditions=["Personal data stored after completion of service"],
            authority_name="Data Protection Board of India (DPBI)"
        )
    ]
)

# 3. Information Technology (SPDI) Rules, 2011
SPDI_RULES_2011 = ITLegalSource(
    source_id="INDIA-IT-SPDI-2011",
    title="Information Technology (Reasonable Security Practices and Procedures and Sensitive Personal Data or Information) Rules, 2011",
    authority="MeitY",
    publication_date=date(2011, 4, 11),
    effective_date=date(2011, 4, 11),
    summary="Mandates reasonable security practices and procedures (e.g. ISO/IEC 27001 standard) for sensitive personal data.",
    requirements=[
        ITStatuteRequirement(
            section="Rule 8",
            title="Reasonable Security Practices",
            requirement_text="A body corporate shall be considered to have complied with reasonable security practices if they implement security practices and have a comprehensively documented information security programme containing managerial, technical, operational and physical security controls (such as ISO/IEC 27001).",
            actor="Body Corporate",
            penalty_summary="Liability for damages under Section 43A of the IT Act.",
            applicability_conditions=["Possesses, deals or handles sensitive personal data or information (SPDI)"],
            authority_name="Adjudicating Officer under IT Act"
        )
    ]
)

INDIA_IT_LEGAL_SOURCES = [
    CERT_IN_DIRECTIONS,
    DPDP_ACT_2023,
    SPDI_RULES_2011
]
