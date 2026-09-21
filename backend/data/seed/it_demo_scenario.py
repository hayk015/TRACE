"""IT Demo Scenario Seed Script for TRACE.

Generates the realistic IT company dataset and the controlled intentional conflict:
CloudHost Vendor Agreement (72h notice) vs Incident Response Plan (2h internal) vs CERT-In (6h statutory).
Produces the complete 9-stage Proof Bundle.
"""

import uuid
from datetime import datetime, date, timezone
from typing import Dict, Any, List

def get_it_demo_company() -> Dict[str, Any]:
    return {
        "id": "c1a2b3c4-d5e6-7f8a-9b0c-1d2e3f4a5b6c",
        "name": "CloudNova Technologies Pvt Ltd",
        "description": "Enterprise B2B Cloud and FinTech SaaS Provider",
        "jurisdictions": ["India", "USA", "EU"],
        "it_services": ["SaaS Application Hosting", "Managed Cloud Infrastructure", "FinTech API Platform"],
        "software_products": ["NovaCloud Core Engine", "NovaPay Gateway"],
        "cloud_services": ["AWS ap-south-1 (Mumbai)", "AWS ap-south-2 (Hyderabad)"],
        "data_processed": ["Corporate Financials", "System Telemetry", "Customer PII"],
        "personal_data_handled": True,
        "special_category_data": ["Financial Transactions", "Biometric Authentication Hashes"],
        "customer_locations": ["India", "United States", "Germany", "United Kingdom"],
        "vendor_locations": ["India", "United States", "Ireland"],
        "industries_served": ["Banking & Financial Services", "E-Commerce Enterprise", "Healthcare Logistics"],
        "critical_systems": ["prod-db-cluster-01", "auth-token-service", "payments-webhook-receiver"],
        "regulatory_registrations": ["CERT-In Incident Reporting Entity", "Data Fiduciary (DPDP Act)", "RBI IT Framework Compliant"],
        "data_fiduciary_classification": "Significant Data Fiduciary"
    }

def get_it_demo_documents() -> List[Dict[str, Any]]:
    return [
        {
            "id": "DOC-MSA-01",
            "title": "Enterprise Master Service Agreement — Apex Global",
            "filename": "Enterprise_MSA_ApexGlobal.pdf",
            "document_type": "MSA",
            "parties": ["CloudNova Technologies", "Apex Global Corp"],
            "effective_date": "2025-01-15",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-MSA-02",
            "title": "FinTech Banking Services Agreement — BharatPay",
            "filename": "FinTech_MSA_BharatPay.pdf",
            "document_type": "MSA",
            "parties": ["CloudNova Technologies", "BharatPay Financial Services"],
            "effective_date": "2024-11-01",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-VENDOR-01",
            "title": "Cloud Infrastructure Vendor Agreement — CloudHost Corp",
            "filename": "CloudHost_Infrastructure_Vendor_Agreement.pdf",
            "document_type": "VENDOR_AGREEMENT",
            "parties": ["CloudNova Technologies", "CloudHost Global Infrastructure Inc"],
            "effective_date": "2024-06-01",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-VENDOR-02",
            "title": "Identity & Auth SaaS Agreement — AuthGuard Inc",
            "filename": "AuthGuard_SaaS_Vendor_Agreement.pdf",
            "document_type": "VENDOR_AGREEMENT",
            "parties": ["CloudNova Technologies", "AuthGuard Inc"],
            "effective_date": "2025-02-10",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-SLA-01",
            "title": "High Availability Service Level Agreement (99.99%)",
            "filename": "SLA_99.99_HighAvailability.pdf",
            "document_type": "SLA",
            "parties": ["CloudNova Technologies", "Apex Global Corp"],
            "effective_date": "2025-01-15",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-DPA-01",
            "title": "Customer Data Processing Addendum (EU GDPR & DPDP)",
            "filename": "EU_Customer_DPA.pdf",
            "document_type": "DPA",
            "parties": ["CloudNova Technologies", "Apex Global Corp"],
            "effective_date": "2025-01-15",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-POL-01",
            "title": "Corporate Information Security Policy v4.2",
            "filename": "Information_Security_Policy_v4.pdf",
            "document_type": "SECURITY_POLICY",
            "effective_date": "2024-08-01",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-POL-02",
            "title": "Enterprise Data Privacy & Protection Policy",
            "filename": "Data_Privacy_and_Protection_Policy.pdf",
            "document_type": "PRIVACY_POLICY",
            "effective_date": "2024-09-15",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-POL-03",
            "title": "Data Retention, Archival & Disposal Policy",
            "filename": "Data_Retention_and_Disposal_Policy.pdf",
            "document_type": "DATA_RETENTION_POLICY",
            "effective_date": "2024-07-01",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-POL-04",
            "title": "Cyber Security Incident Response Plan & Playbook",
            "filename": "Cyber_Security_Incident_Response_Plan.pdf",
            "document_type": "INCIDENT_RESPONSE_POLICY",
            "effective_date": "2024-10-01",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-REG-01",
            "title": "CERT-In Cyber Security Directions (April 28, 2022)",
            "filename": "CERT-In_Directions_2022.pdf",
            "document_type": "REGULATION",
            "effective_date": "2022-06-28",
            "status": "ACTIVE"
        },
        {
            "id": "DOC-REG-02",
            "title": "Digital Personal Data Protection Act, 2023",
            "filename": "DPDP_Act_2023_Official_Gazette.pdf",
            "document_type": "REGULATION",
            "effective_date": "2023-08-11",
            "status": "ACTIVE"
        }
    ]

def get_it_demo_proof_bundle() -> Dict[str, Any]:
    """The controlled intentional conflict proof bundle (FIND-1024)."""
    return {
        # 1. CONCLUSION
        "id": "FIND-1024",
        "finding_type": "CONFLICT",
        "title": "Critical Breach Notification Mismatch between CloudHost Vendor Agreement and CERT-In Mandate",
        "description": (
            "Cloud Infrastructure Vendor Agreement allows 72 hours for security breach notification, "
            "directly contradicting CERT-In's mandatory 6-hour statutory reporting window and the internal "
            "2-hour Incident Response triage requirement. A breach on vendor infrastructure holding production "
            "databases will cause unavoidable statutory non-compliance."
        ),
        "status": "DETECTED",
        "legal_domain": "CYBERSECURITY",
        "applicable_it_requirement": "CERT-In Cyber Security Directions 2022, Section 5(1) / Rule 12(1)(a)",
        "priority": "CRITICAL",
        "priority_reason": "Statutory 6-hour reporting window vs 72-hour vendor notice exposes company to prosecution under Sec 70B(7) IT Act.",
        "affected_document_count": 3,
        "affected_systems": ["prod-db-cluster-01", "payments-webhook-receiver"],
        "affected_customers_count": 14,
        "created_at": datetime.now(timezone.utc).isoformat(),

        # 2. EVIDENCE
        "evidence": [
            {
                "id": str(uuid.uuid4()),
                "evidence_type": "DOCUMENT_TEXT",
                "content": "CloudHost Agreement Section 9.3: 'In the event of a confirmed Security Incident affecting Customer Virtual Instances or Data, Vendor shall use commercially reasonable efforts to notify Customer within seventy-two (72) hours of confirmed discovery.'",
                "source_page": 27,
                "source_section": "Clause 9.3 (Incident Notification)",
                "confidence": 0.96
            },
            {
                "id": str(uuid.uuid4()),
                "evidence_type": "DOCUMENT_TEXT",
                "content": "Incident Response Plan Section 4.1: 'Any Tier-1 security anomaly impacting production systems must be escalated to the Incident Commander within two (2) hours of detection.'",
                "source_page": 14,
                "source_section": "Section 4.1 (Internal Escalation SLAs)",
                "confidence": 0.94
            },
            {
                "id": str(uuid.uuid4()),
                "evidence_type": "LEGAL_REQUIREMENT",
                "content": "CERT-In Directions Section 5(1): 'Any service provider, intermediary, data centre, body corporate shall mandatorily report cyber incidents to CERT-In within 6 (six) hours of noticing or being brought to notice such incidents.'",
                "source_page": 3,
                "source_section": "Direction 5(1) - Annexure I Category 3",
                "confidence": 0.99
            }
        ],

        # 3. REASONING TRACES
        "reasoning_traces": [
            {
                "id": str(uuid.uuid4()),
                "step_number": 1,
                "step_type": "OBSERVATION",
                "description": "CloudHost Corporation hosts 'prod-db-cluster-01', which processes customer financial records and PII in AWS ap-south-1.",
                "agent_name": "ITDocumentAgent"
            },
            {
                "id": str(uuid.uuid4()),
                "step_number": 2,
                "step_type": "INFERENCE",
                "description": "A security incident on CloudHost's underlying hypervisor constitutes a 'security incident affecting Customer Data' under both contract and law.",
                "agent_name": "ITLegalReasoningAgent"
            },
            {
                "id": str(uuid.uuid4()),
                "step_number": 3,
                "step_type": "RULE_APPLICATION",
                "description": "Evaluated mathematical timelines: Vendor notice (72h) > Statutory reporting window (6h). If vendor takes >6 hours to inform CloudNova, statutory breach is guaranteed.",
                "agent_name": "RuleEngine"
            },
            {
                "id": str(uuid.uuid4()),
                "step_number": 4,
                "step_type": "CONCLUSION",
                "description": "Confirmed direct, non-derogable conflict between contractual vendor timeline and mandatory Indian technology regulation.",
                "agent_name": "VerificationAgent"
            }
        ],

        # 4. VERIFICATION CHECKS
        "verification_results": [
            {
                "id": str(uuid.uuid4()),
                "verification_type": "TEXTUAL_EXISTENCE",
                "claim": "Does CloudHost Vendor Agreement specify a 72-hour notification timeframe?",
                "result": "SUPPORTED",
                "confidence": 0.98
            },
            {
                "id": str(uuid.uuid4()),
                "verification_type": "TEMPORAL_VALIDITY",
                "claim": "Are the CERT-In Directions active and in force for Indian entities?",
                "result": "SUPPORTED",
                "confidence": 1.00
            },
            {
                "id": str(uuid.uuid4()),
                "verification_type": "APPLICABILITY_CHECK",
                "claim": "Does CloudNova operate IT infrastructure and store data subject to Indian jurisdiction?",
                "result": "SUPPORTED",
                "confidence": 0.98
            },
            {
                "id": str(uuid.uuid4()),
                "verification_type": "SEMANTIC_CONTRADICTION",
                "claim": "Are a 72-hour notification obligation and a 6-hour reporting mandate mutually incompatible?",
                "result": "SUPPORTED",
                "confidence": 0.95
            }
        ],

        # 5. CONFLICT CONFIDENCE (%) BREAKDOWN
        "conflict_confidence": 94.0,
        "conflict": {
            "id": str(uuid.uuid4()),
            "conflict_type": "CONTRACT_VS_REGULATION",
            "evidence_strength": 96.0,
            "applicability_confidence": 98.0,
            "semantic_incompatibility": 90.0,
            "verification_confidence": 92.0,
            "source_text_a": "CloudHost Section 9.3: ...notify Customer within seventy-two (72) hours of confirmed discovery.",
            "source_text_b": "CERT-In Direction 5(1): ...mandatorily report cyber incidents to CERT-In within 6 (six) hours."
        },

        # 6. IT RISK SCORE BREAKDOWN (11 Dimensions)
        "risk_score": 88.0,
        "risk_assessment": {
            "id": str(uuid.uuid4()),
            "overall_score": 88.0,
            "risk_level": "CRITICAL",
            "cybersecurity_impact": 95.0,
            "data_privacy_impact": 85.0,
            "legal_impact": 92.0,
            "financial_exposure": 80.0,
            "operational_impact": 85.0,
            "contractual_impact": 85.0,
            "deadline_urgency": 95.0,
            "affected_systems_score": 90.0,
            "affected_customers_score": 80.0,
            "document_scope_score": 75.0,
            "evidence_confidence": 95.0,
            "explanation": "Critical risk driven by imminent statutory deadline (6 hours), high cybersecurity exposure on production database, and severe regulatory sanctions under Section 70B(7) IT Act."
        },

        # 7. RELEVANT AUTHORITY / MECHANISM
        "authority_mechanism": {
            "id": str(uuid.uuid4()),
            "authority_name": "Indian Computer Emergency Response Team (CERT-In)",
            "jurisdiction": "India",
            "reporting_channel": "incident@cert-in.org.in / CERT-In Incident Portal",
            "statutory_deadline_hours": 6.0,
            "dispute_forum": "Fast-Track Commercial Arbitration, New Delhi",
            "procedural_rules": "1. Initial report within 6 hours. 2. 180-day log preservation. 3. Root Cause Analysis within 14 days.",
            "notes": "Failure to comply attracts criminal prosecution under Section 70B(7) of IT Act, 2000."
        },

        # 8. POSSIBLE IT ACTIONS
        "actions": [
            {
                "id": str(uuid.uuid4()),
                "action_type": "AMEND_AGREEMENT",
                "description": "Execute Amendment to CloudHost Vendor Agreement Clause 9.3 reducing breach notice to 2 hours.",
                "reason": "Allows CloudNova 4 hours of internal response time before the 6-hour CERT-In deadline expires.",
                "affected_documents": ["CloudHost_Infrastructure_Vendor_Agreement.pdf"],
                "potential_consequences": "Vendor negotiations; potential increase in enterprise support tier fees.",
                "status": "SUGGESTED"
            },
            {
                "id": str(uuid.uuid4()),
                "action_type": "IMPLEMENT_TECHNICAL_CONTROL",
                "description": "Implement automated webhook integration with CloudHost Security Health API.",
                "reason": "Eliminate human latency in receiving breach telemetry.",
                "affected_documents": ["Cyber_Security_Incident_Response_Plan.pdf"],
                "potential_consequences": "Requires 2 developer sprints.",
                "status": "SUGGESTED"
            },
            {
                "id": str(uuid.uuid4()),
                "action_type": "UPDATE_COMPANY_POLICY",
                "description": "Update Incident Response Playbook to establish dedicated 6-hour CERT-In dispatch drill.",
                "reason": "Ensure security operations team has automated reporting templates ready.",
                "affected_documents": ["Cyber_Security_Incident_Response_Plan.pdf"],
                "potential_consequences": "Mandatory bi-annual tabletop exercise for SecOps.",
                "status": "SUGGESTED"
            }
        ]
    }
