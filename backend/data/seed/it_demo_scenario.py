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


def get_it_demo_document_details() -> Dict[str, Dict[str, Any]]:
    """Returns full text, chunks, and extracted obligations for all 12 benchmark documents."""
    return {
        "DOC-VENDOR-01": {
            "title": "Cloud Infrastructure Vendor Agreement — CloudHost Corp",
            "filename": "CloudHost_Infrastructure_Vendor_Agreement.pdf",
            "document_type": "VENDOR_AGREEMENT",
            "text": (
                "CLOUD INFRASTRUCTURE VENDOR MASTER AGREEMENT\n\n"
                "[Page 1]\n"
                "This Cloud Infrastructure Services Agreement is entered into by and between CloudHost Global Infrastructure Inc. ('Vendor') "
                "and CloudNova Technologies Pvt Ltd ('Customer'). Vendor provides managed compute instances, managed database clusters, "
                "and network peering services hosting Customer's production database cluster (prod-db-cluster-01) and webhook gateways in AWS ap-south-1.\n\n"
                "[Page 12]\n"
                "SECTION 4: SERVICE LEVEL AVAILABILITY AND PERFORMANCE COMMITMENTS\n"
                "Clause 4.1: Vendor shall use commercially reasonable efforts to ensure the Cloud Services maintain an Monthly Availability Target of 99.9% uptime.\n"
                "Clause 4.2: Planned maintenance windows shall not exceed four (4) hours per calendar quarter and will be scheduled during off-peak weekend hours with 5 days advance notice.\n\n"
                "[Page 27]\n"
                "SECTION 9: INFORMATION SECURITY, DATA INCIDENTS AND BREACH NOTIFICATIONS\n"
                "Clause 9.1: Vendor shall implement and maintain reasonable technical and organizational measures designed to protect Customer Data against unauthorized access, destruction, or alteration.\n"
                "Clause 9.3: In the event of a confirmed Security Incident affecting Customer Virtual Instances or Data, Vendor shall use commercially reasonable efforts to notify Customer within seventy-two (72) hours of confirmed discovery.\n"
                "Clause 9.4: Vendor shall preserve system telemetry and incident logs for a minimum of ninety (90) days following any identified security anomaly.\n\n"
                "[Page 34]\n"
                "SECTION 14: LIMITATION OF LIABILITY AND INDEMNIFICATION\n"
                "Clause 14.4: In no event shall either party's cumulative aggregate liability arising out of or related to this Agreement exceed the total fees paid by Customer to Vendor in the twelve (12) months preceding the incident giving rise to liability."
            ),
            "obligations": [
                {
                    "actor": "CloudHost Global Infrastructure Inc",
                    "action": "Notify Customer within seventy-two (72) hours of confirmed discovery of a security incident affecting customer data",
                    "object_description": "Confirmed security incident notification",
                    "recipient": "CloudNova Technologies Pvt Ltd",
                    "trigger_event": "Confirmed discovery of security incident",
                    "condition_text": "Affecting Customer Virtual Instances or Data",
                    "deadline_text": "within 72 hours",
                    "deadline_days": 3,
                    "source_text": "Clause 9.3: In the event of a confirmed Security Incident affecting Customer Virtual Instances or Data, Vendor shall use commercially reasonable efforts to notify Customer within seventy-two (72) hours of confirmed discovery.",
                    "source_page": 27,
                    "source_section": "Clause 9.3 (Incident Notification)",
                    "confidence": 0.96,
                },
                {
                    "actor": "CloudHost Global Infrastructure Inc",
                    "action": "Maintain an Monthly Availability Target of 99.9% uptime for cloud services",
                    "object_description": "Cloud services monthly availability commitment",
                    "recipient": "CloudNova Technologies Pvt Ltd",
                    "trigger_event": "Monthly operational cycle",
                    "condition_text": "Excluding planned maintenance",
                    "deadline_text": "monthly 99.9%",
                    "deadline_days": None,
                    "source_text": "Clause 4.1: Vendor shall use commercially reasonable efforts to ensure the Cloud Services maintain an Monthly Availability Target of 99.9% uptime.",
                    "source_page": 12,
                    "source_section": "Clause 4.1 (Service Level Availability)",
                    "confidence": 0.92,
                },
                {
                    "actor": "CloudHost Global Infrastructure Inc",
                    "action": "Preserve system telemetry and incident logs for a minimum of ninety (90) days",
                    "object_description": "System telemetry and incident log retention",
                    "recipient": "Customer audit team",
                    "trigger_event": "Following any identified security anomaly",
                    "condition_text": "Identified security anomaly",
                    "deadline_text": "90 days",
                    "deadline_days": 90,
                    "source_text": "Clause 9.4: Vendor shall preserve system telemetry and incident logs for a minimum of ninety (90) days following any identified security anomaly.",
                    "source_page": 27,
                    "source_section": "Clause 9.4 (Log Retention)",
                    "confidence": 0.94,
                }
            ]
        },
        "DOC-POL-04": {
            "title": "Cyber Security Incident Response Plan & Playbook",
            "filename": "Cyber_Security_Incident_Response_Plan.pdf",
            "document_type": "INCIDENT_RESPONSE_POLICY",
            "text": (
                "CLOUDNAVA CYBER SECURITY INCIDENT RESPONSE PLAYBOOK v3.5\n\n"
                "[Page 1]\n"
                "1. PURPOSE AND SCOPE\n"
                "This document establishes mandatory operational protocols for identifying, containing, mitigating, and reporting cyber security incidents across all CloudNova infrastructure, cloud VPCs (AWS ap-south-1, AWS ap-south-2), and customer-facing software products.\n\n"
                "[Page 8]\n"
                "3. INCIDENT SEVERITY CLASSIFICATION\n"
                "Tier-1 (Critical): Confirmed unauthorized access to customer production databases (prod-db-cluster-01), ransomware activity, active data exfiltration, or complete platform outage.\n"
                "Tier-2 (High): Compromised internal credentials, critical unpatched zero-day vulnerability in public endpoint, or DDOS attack requiring traffic mitigation.\n"
                "Tier-3 (Moderate): Single endpoint malware without privilege escalation, non-exploited scanning.\n\n"
                "[Page 14]\n"
                "4. INTERNAL ESCALATION AND TRIAGE SLAS\n"
                "Section 4.1: Any Tier-1 security anomaly impacting production systems must be escalated to the Incident Commander within two (2) hours of detection.\n"
                "Section 4.2: The Security Operations Center (SecOps) shall assemble the Emergency Incident Response Team (EIRT) within 30 minutes of Tier-1 escalation.\n\n"
                "[Page 21]\n"
                "5. STATUTORY AND REGULATORY REPORTING REQUIREMENTS\n"
                "Section 5.1: The Legal & Compliance Officer shall maintain direct communication with the Incident Commander throughout active containment.\n"
                "Section 5.2: In accordance with CERT-In directions, any qualifying cyber incident impacting Indian operations or customer personal data must be reported to CERT-In (incident@cert-in.org.in) within six (6) hours of noticing or being brought to notice.\n"
                "Section 5.3: In accordance with the DPDP Act 2023, notice of personal data breach must be provided to the Data Protection Board of India (DPBI) and affected Data Principals without unreasonable delay.\n\n"
                "[Page 29]\n"
                "7. POST-INCIDENT REMEDIATION AND FORENSICS\n"
                "Section 7.3: A formal Root Cause Analysis (RCA) and forensic remediation report must be completed and delivered to the Executive Leadership Team within fourteen (14) calendar days of incident closure."
            ),
            "obligations": [
                {
                    "actor": "Security Operations Center (SecOps) / Engineering Team",
                    "action": "Escalate any Tier-1 security anomaly impacting production systems to the Incident Commander within two (2) hours",
                    "object_description": "Internal Tier-1 security escalation",
                    "recipient": "Incident Commander",
                    "trigger_event": "Detection of Tier-1 security anomaly",
                    "condition_text": "Impacting production systems",
                    "deadline_text": "within 2 hours",
                    "deadline_days": 0,
                    "source_text": "Section 4.1: Any Tier-1 security anomaly impacting production systems must be escalated to the Incident Commander within two (2) hours of detection.",
                    "source_page": 14,
                    "source_section": "Section 4.1 (Internal Escalation SLAs)",
                    "confidence": 0.98,
                },
                {
                    "actor": "Legal & Compliance Officer",
                    "action": "Mandatorily report qualifying cyber security incidents to CERT-In within six (6) hours of noticing or being brought to notice",
                    "object_description": "CERT-In mandatory statutory report",
                    "recipient": "CERT-In (incident@cert-in.org.in)",
                    "trigger_event": "Noticing or being brought to notice qualifying incident",
                    "condition_text": "Impacting Indian operations or customer personal data",
                    "deadline_text": "within 6 hours",
                    "deadline_days": 0,
                    "source_text": "Section 5.2: In accordance with CERT-In directions, any qualifying cyber incident impacting Indian operations or customer personal data must be reported to CERT-In (incident@cert-in.org.in) within six (6) hours of noticing or being brought to notice.",
                    "source_page": 21,
                    "source_section": "Section 5.2 (Statutory Reporting)",
                    "confidence": 0.99,
                },
                {
                    "actor": "Incident Commander and SecOps Team",
                    "action": "Complete and deliver formal Root Cause Analysis (RCA) report within fourteen (14) days",
                    "object_description": "Post-incident forensic RCA report",
                    "recipient": "Executive Leadership Team",
                    "trigger_event": "Incident closure",
                    "condition_text": "Following any Tier-1 or Tier-2 incident",
                    "deadline_text": "within 14 days",
                    "deadline_days": 14,
                    "source_text": "Section 7.3: A formal Root Cause Analysis (RCA) and forensic remediation report must be completed and delivered to the Executive Leadership Team within fourteen (14) calendar days of incident closure.",
                    "source_page": 29,
                    "source_section": "Section 7.3 (Post-Incident Remediation)",
                    "confidence": 0.95,
                }
            ]
        },
        "DOC-POL-03": {
            "title": "Data Retention, Archival & Disposal Policy",
            "filename": "Data_Retention_and_Disposal_Policy.pdf",
            "document_type": "DATA_RETENTION_POLICY",
            "text": (
                "CLOUDNAVA ENTERPRISE DATA RETENTION, ARCHIVAL AND DISPOSAL POLICY\n\n"
                "[Page 1]\n"
                "1. POLICY OBJECTIVE\n"
                "Defines legal, regulatory, and contractual data retention schedules, log preservation rules, and cryptographically secure media disposal standards for CloudNova Technologies Pvt Ltd.\n\n"
                "[Page 5]\n"
                "3. SYSTEM AUDIT LOG AND TELEMETRY RETENTION\n"
                "Section 3.1: All ICT system logs, including authentication attempts, API transaction trails, firewall connection records, and database access logs across production infrastructure, must be maintained securely for a rolling period of 180 days within the Indian jurisdiction, in compliance with CERT-In Cyber Security Directions 2022.\n"
                "Section 3.2: Staging, testing, and development environments are subject to standard log archival policies. [COMPLIANCE GAP: Current staging VPC ap-south-1 retains logs for only 30 days due to storage quota limitations; remediation required].\n\n"
                "[Page 11]\n"
                "4. BACKUP SCHEDULES AND ARCHIVAL HORIZONS\n"
                "Section 4.1: Production database snapshots shall be created daily and retained for thirty (30) days in immutable warm storage.\n"
                "Section 4.2: Financial records, corporate tax filings, and audited invoices must be retained in cold archive for seven (7) years in accordance with the Companies Act 2013 and GST statutory regulations.\n\n"
                "[Page 18]\n"
                "5. CUSTOMER DATA ERASURE AND PURPOSE FULFILLMENT\n"
                "Section 5.1: Upon termination of enterprise customer contracts or receipt of valid consent withdrawal under DPDP Act 2023 Section 8(7), CloudNova shall permanently purge customer personal data within thirty (30) days, utilizing NIST SP 800-88 cryptographic erasure standards."
            ),
            "obligations": [
                {
                    "actor": "CloudNova Infrastructure & SecOps Teams",
                    "action": "Maintain all ICT system logs securely for a rolling period of 180 days within the Indian jurisdiction",
                    "object_description": "180-day ICT system log retention",
                    "recipient": "CERT-In / Regulatory Auditors",
                    "trigger_event": "Ongoing system operation",
                    "condition_text": "Production and corporate ICT systems",
                    "deadline_text": "180 days rolling",
                    "deadline_days": 180,
                    "source_text": "Section 3.1: All ICT system logs... must be maintained securely for a rolling period of 180 days within the Indian jurisdiction, in compliance with CERT-In Cyber Security Directions 2022.",
                    "source_page": 5,
                    "source_section": "Section 3.1 (System Audit Log Retention)",
                    "confidence": 0.99,
                },
                {
                    "actor": "CloudNova Engineering",
                    "action": "Permanently purge customer personal data within thirty (30) days of contract termination or consent withdrawal",
                    "object_description": "Customer personal data erasure",
                    "recipient": "Data Principals / Customers",
                    "trigger_event": "Contract termination or consent withdrawal",
                    "condition_text": "Under DPDP Act 2023 Section 8(7)",
                    "deadline_text": "within 30 days",
                    "deadline_days": 30,
                    "source_text": "Section 5.1: Upon termination of enterprise customer contracts or receipt of valid consent withdrawal under DPDP Act 2023 Section 8(7), CloudNova shall permanently purge customer personal data within thirty (30) days.",
                    "source_page": 18,
                    "source_section": "Section 5.1 (Data Erasure)",
                    "confidence": 0.96,
                }
            ]
        },
        "DOC-POL-01": {
            "title": "Corporate Information Security Policy v4.2",
            "filename": "Information_Security_Policy_v4.pdf",
            "document_type": "SECURITY_POLICY",
            "text": (
                "CLOUDNAVA CORPORATE INFORMATION SECURITY POLICY v4.2\n\n"
                "[Page 1]\n"
                "1. GOVERNANCE AND FRAMEWORK ALIGNMENT\n"
                "This policy defines mandatory baseline security controls aligned with ISO/IEC 27001:2022 standards and IT Act (SPDI Rules) 2011 Rule 8.\n\n"
                "[Page 7]\n"
                "2. ACCESS CONTROL AND CREDENTIAL SECURITY\n"
                "Section 2.1: Multi-Factor Authentication (MFA) is strictly mandatory for all administrative access to production systems, cloud consoles (AWS, CloudHost), VPNs, and source code repositories.\n"
                "Section 2.4: Privileged access credentials must be rotated at least every ninety (90) days; default root account usage is prohibited.\n\n"
                "[Page 12]\n"
                "3. CRYPTOGRAPHIC SAFEGUARDS AND DATA PROTECTION\n"
                "Section 3.4: All data at rest across production databases, S3 object stores, and block storage volumes must be encrypted using AES-256.\n"
                "Section 3.5: All data in transit across public networks and between internal microservices must enforce TLS 1.3 encryption with modern cipher suites.\n\n"
                "[Page 19]\n"
                "5. VULNERABILITY MANAGEMENT AND AUDIT\n"
                "Section 5.2: Bi-weekly automated vulnerability scanning is required across all public IP ranges. Third-party external penetration tests must be conducted annually."
            ),
            "obligations": [
                {
                    "actor": "All System Administrators & Engineers",
                    "action": "Enforce Multi-Factor Authentication (MFA) on all production, cloud, and VPN access",
                    "object_description": "MFA credential enforcement",
                    "recipient": "CloudNova Security Officer",
                    "trigger_event": "System login and authentication",
                    "condition_text": "All administrative access",
                    "deadline_text": "immediate / mandatory",
                    "deadline_days": 0,
                    "source_text": "Section 2.1: Multi-Factor Authentication (MFA) is strictly mandatory for all administrative access to production systems, cloud consoles (AWS, CloudHost), VPNs, and source code repositories.",
                    "source_page": 7,
                    "source_section": "Section 2.1 (Access Control)",
                    "confidence": 0.98,
                },
                {
                    "actor": "CloudNova Engineering",
                    "action": "Encrypt all data at rest using AES-256 and data in transit using TLS 1.3",
                    "object_description": "Cryptographic encryption controls",
                    "recipient": "Customer Data Protection",
                    "trigger_event": "Data storage and network transfer",
                    "condition_text": "Production environments",
                    "deadline_text": "continuous",
                    "deadline_days": None,
                    "source_text": "Section 3.4: All data at rest... must be encrypted using AES-256. Section 3.5: All data in transit... must enforce TLS 1.3 encryption.",
                    "source_page": 12,
                    "source_section": "Section 3.4-3.5 (Cryptographic Safeguards)",
                    "confidence": 0.99,
                }
            ]
        },
        "DOC-POL-02": {
            "title": "Enterprise Data Privacy & Protection Policy",
            "filename": "Data_Privacy_and_Protection_Policy.pdf",
            "document_type": "PRIVACY_POLICY",
            "text": (
                "CLOUDNAVA ENTERPRISE DATA PRIVACY & PROTECTION POLICY\n\n"
                "[Page 1]\n"
                "1. DATA FIDUCIARY RESPONSIBILITIES UNDER DPDP ACT 2023\n"
                "CloudNova Technologies Pvt Ltd acts as a Data Fiduciary and Significant Data Fiduciary under the Digital Personal Data Protection Act, 2023.\n\n"
                "[Page 6]\n"
                "3. CONSENT AND NOTICE MECHANISMS\n"
                "Section 3.1: Personal data shall only be processed for specified, clear, and lawful purposes for which the Data Principal has given unambiguous consent.\n"
                "Section 3.4: Data Principals possess the statutory right to withdraw consent at any time; upon receipt of withdrawal, processing must cease within 48 hours.\n\n"
                "[Page 14]\n"
                "5. CROSS-BORDER DATA TRANSFERS\n"
                "Section 5.1: Personal data processed in India shall not be transferred to restricted foreign jurisdictions as notified by the Central Government under Section 16 of the DPDP Act 2023.\n"
                "Section 5.2: All cross-border cloud infrastructure peering arrangements must be documented with explicit technical safeguards."
            ),
            "obligations": [
                {
                    "actor": "CloudNova Data Protection Team",
                    "action": "Cease personal data processing within 48 hours of consent withdrawal by a Data Principal",
                    "object_description": "Consent withdrawal processing cessation",
                    "recipient": "Data Principals",
                    "trigger_event": "Receipt of consent withdrawal",
                    "condition_text": "Under DPDP Act 2023",
                    "deadline_text": "within 48 hours",
                    "deadline_days": 2,
                    "source_text": "Section 3.4: Data Principals possess the statutory right to withdraw consent at any time; upon receipt of withdrawal, processing must cease within 48 hours.",
                    "source_page": 6,
                    "source_section": "Section 3.4 (Consent Withdrawal)",
                    "confidence": 0.95,
                }
            ]
        },
        "DOC-REG-01": {
            "title": "CERT-In Cyber Security Directions (April 28, 2022)",
            "filename": "CERT-In_Directions_2022.pdf",
            "document_type": "REGULATION",
            "text": (
                "MINISTRY OF ELECTRONICS AND INFORMATION TECHNOLOGY (MeitY)\n"
                "INDIAN COMPUTER EMERGENCY RESPONSE TEAM (CERT-In)\n"
                "DIRECTIONS UNDER SECTION 70B(6) OF THE INFORMATION TECHNOLOGY ACT, 2000\n\n"
                "[Page 1]\n"
                "Directions relating to information security practices, procedures, prevention, detection, response and reporting of cyber incidents.\n\n"
                "[Page 3]\n"
                "DIRECTION 5(1): MANDATORY CYBER INCIDENT REPORTING WITHIN 6 HOURS\n"
                "Any service provider, intermediary, data centre, body corporate and Government organisation shall mandatorily report cyber incidents to CERT-In within 6 (six) hours of noticing or being brought to notice such incidents.\n"
                "Incidents subject to mandatory reporting include: unauthorized access to IT systems/data, ransomware, compromise of critical systems, denial of service, identity theft, and data breaches.\n\n"
                "[Page 4]\n"
                "DIRECTION 5(2): 180-DAY MANDATORY LOG RETENTION\n"
                "All service providers, intermediaries, data centres, and bodies corporate shall mandatorily enable logs of all their ICT systems and maintain them securely for a rolling period of 180 days within the Indian jurisdiction.\n\n"
                "[Page 6]\n"
                "SANCTIONS AND CRIMINAL PROSECUTION\n"
                "Under Section 70B(7) of the IT Act, 2000, any service provider, intermediary, data centre or body corporate who fails to comply with these directions shall be punishable with imprisonment for a term which may extend to one year or with fine up to one lakh rupees, or with both."
            ),
            "obligations": [
                {
                    "actor": "All Service Providers, Intermediaries, Data Centres, and Bodies Corporate",
                    "action": "Report cyber incidents to CERT-In within 6 hours of noticing or being brought to notice",
                    "object_description": "Mandatory 6-hour cyber incident reporting",
                    "recipient": "CERT-In",
                    "trigger_event": "Noticing or being brought to notice cyber incident",
                    "condition_text": "Any incident matching Annexure-I categories",
                    "deadline_text": "within 6 hours",
                    "deadline_days": 0,
                    "source_text": "Direction 5(1): Any service provider... shall mandatorily report cyber incidents to CERT-In within 6 (six) hours of noticing or being brought to notice such incidents.",
                    "source_page": 3,
                    "source_section": "Direction 5(1) (6-Hour Incident Reporting)",
                    "confidence": 1.0,
                },
                {
                    "actor": "All Bodies Corporate operating ICT systems",
                    "action": "Enable and maintain ICT system logs securely for a rolling period of 180 days within Indian jurisdiction",
                    "object_description": "180-day ICT system log preservation",
                    "recipient": "Indian regulatory authorities",
                    "trigger_event": "ICT operations",
                    "condition_text": "ICT systems in Indian territory",
                    "deadline_text": "180 days rolling",
                    "deadline_days": 180,
                    "source_text": "Direction 5(2): All service providers... shall mandatorily enable logs of all their ICT systems and maintain them securely for a rolling period of 180 days within the Indian jurisdiction.",
                    "source_page": 4,
                    "source_section": "Direction 5(2) (180-Day Log Retention)",
                    "confidence": 1.0,
                }
            ]
        },
        "DOC-REG-02": {
            "title": "Digital Personal Data Protection Act, 2023",
            "filename": "DPDP_Act_2023_Official_Gazette.pdf",
            "document_type": "REGULATION",
            "text": (
                "THE GAZETTE OF INDIA EXTRAORDINARY — MINISTRY OF LAW AND JUSTICE\n"
                "THE DIGITAL PERSONAL DATA PROTECTION ACT, 2023 (ACT NO. 22 OF 2023)\n\n"
                "[Page 5]\n"
                "SECTION 8: GENERAL OBLIGATIONS OF DATA FIDUCIARY\n"
                "Sub-section (5): A Data Fiduciary shall protect personal data in its possession or under its control by taking reasonable security safeguards to prevent personal data breach.\n"
                "Sub-section (6): In the event of a personal data breach, the Data Fiduciary shall give the Data Protection Board of India and each affected Data Principal, intimation of such breach in such form and manner as may be prescribed without unreasonable delay.\n"
                "Sub-section (7): A Data Fiduciary must erase personal data upon the Data Principal withdrawing consent or as soon as it is reasonable to assume that the specified purpose is no longer being served.\n\n"
                "[Page 18]\n"
                "THE SCHEDULE: PENALTIES\n"
                "Item 1: Breach in observing the obligation to take reasonable security safeguards to prevent personal data breach under sub-section (5) of Section 8 — Penalty up to Two Hundred and Fifty Crore Rupees (₹250 Crore).\n"
                "Item 2: Breach in observing the obligation to give intimation of personal data breach under sub-section (6) of Section 8 — Penalty up to Two Hundred Crore Rupees (₹200 Crore)."
            ),
            "obligations": [
                {
                    "actor": "Data Fiduciary",
                    "action": "Intimate personal data breach to Data Protection Board of India and affected Data Principals without unreasonable delay",
                    "object_description": "Personal data breach intimation",
                    "recipient": "DPBI and affected Data Principals",
                    "trigger_event": "Personal data breach",
                    "condition_text": "Under DPDP Act 2023 Section 8(6)",
                    "deadline_text": "without unreasonable delay",
                    "deadline_days": None,
                    "source_text": "Section 8(6): In the event of a personal data breach, the Data Fiduciary shall give the Data Protection Board of India and each affected Data Principal, intimation of such breach... without unreasonable delay.",
                    "source_page": 5,
                    "source_section": "Section 8(6) (Breach Intimation)",
                    "confidence": 1.0,
                },
                {
                    "actor": "Data Fiduciary",
                    "action": "Erase personal data upon consent withdrawal or fulfillment of specified purpose",
                    "object_description": "Data erasure obligation",
                    "recipient": "Data Principals",
                    "trigger_event": "Consent withdrawal or purpose fulfillment",
                    "condition_text": "Under DPDP Act 2023 Section 8(7)",
                    "deadline_text": "as soon as reasonable",
                    "deadline_days": None,
                    "source_text": "Section 8(7): A Data Fiduciary must erase personal data upon the Data Principal withdrawing consent or as soon as it is reasonable to assume that the specified purpose is no longer being served.",
                    "source_page": 5,
                    "source_section": "Section 8(7) (Data Erasure)",
                    "confidence": 1.0,
                }
            ]
        },
        "DOC-SLA-01": {
            "title": "High Availability Service Level Agreement (99.99%)",
            "filename": "SLA_99.99_HighAvailability.pdf",
            "document_type": "SLA",
            "text": (
                "SERVICE LEVEL AGREEMENT — HIGH AVAILABILITY SCHEDULE (99.99%)\n\n"
                "[Page 1]\n"
                "This High Availability Service Level Agreement is executed between CloudNova Technologies Pvt Ltd ('Provider') and Apex Global Corp ('Customer').\n\n"
                "[Page 3]\n"
                "SECTION 2: AVAILABILITY COMMITMENT\n"
                "Section 2.1: Provider commits to maintaining an uptime of ninety-nine point nine-nine percent (99.99%) for all customer production APIs and hosted database services in each calendar month.\n"
                "[CONFLICT NOTE: Upstream cloud infrastructure vendor CloudHost only commits to 99.9% uptime under DOC-VENDOR-01 Clause 4.1, creating an irreconcilable 0.09% availability deficit].\n\n"
                "[Page 6]\n"
                "SECTION 3: INCIDENT RESPONSE TIMES\n"
                "Section 3.1: Severity 1 (Critical): Initial response within fifteen (15) minutes; hourly technical briefings until resolution.\n"
                "Section 3.2: Severity 2 (Major): Initial response within two (2) hours.\n\n"
                "[Page 8]\n"
                "SECTION 4: SERVICE CREDIT PENALTIES\n"
                "Section 4.1: If monthly uptime drops below 99.99% but remains above 99.5%, Provider shall issue a 10% credit of the monthly subscription fee. If uptime drops below 99.5%, Provider shall issue a 25% service credit."
            ),
            "obligations": [
                {
                    "actor": "CloudNova Technologies Pvt Ltd",
                    "action": "Maintain 99.99% monthly service uptime for customer production APIs and database services",
                    "object_description": "99.99% high availability commitment",
                    "recipient": "Apex Global Corp",
                    "trigger_event": "Monthly operational window",
                    "condition_text": "Production API and database services",
                    "deadline_text": "99.99% monthly",
                    "deadline_days": None,
                    "source_text": "Section 2.1: Provider commits to maintaining an uptime of ninety-nine point nine-nine percent (99.99%) for all customer production APIs and hosted database services in each calendar month.",
                    "source_page": 3,
                    "source_section": "Section 2.1 (Availability Commitment)",
                    "confidence": 0.98,
                },
                {
                    "actor": "CloudNova Support Team",
                    "action": "Provide initial response to Severity 1 critical incidents within fifteen (15) minutes",
                    "object_description": "Severity 1 incident initial response SLA",
                    "recipient": "Apex Global Corp",
                    "trigger_event": "Severity 1 incident logging",
                    "condition_text": "Critical production outage",
                    "deadline_text": "within 15 minutes",
                    "deadline_days": 0,
                    "source_text": "Section 3.1: Severity 1 (Critical): Initial response within fifteen (15) minutes; hourly technical briefings until resolution.",
                    "source_page": 6,
                    "source_section": "Section 3.1 (Response Times)",
                    "confidence": 0.95,
                }
            ]
        },
        "DOC-DPA-01": {
            "title": "Customer Data Processing Addendum (EU GDPR & DPDP)",
            "filename": "EU_Customer_DPA.pdf",
            "document_type": "DPA",
            "text": (
                "DATA PROCESSING ADDENDUM (EU GDPR & INDIA DPDP)\n\n"
                "[Page 1]\n"
                "Between CloudNova Technologies Pvt Ltd ('Data Processor') and Apex Global Corp ('Data Controller').\n\n"
                "[Page 4]\n"
                "CLAUSE 4: SUB-PROCESSOR OBLIGATIONS\n"
                "Clause 4.1: Processor shall not engage any third-party sub-processor without prior written authorization of Controller.\n"
                "Clause 4.2: Processor shall provide Controller at least thirty (30) days advance notice before engaging any new sub-processor.\n\n"
                "[Page 9]\n"
                "CLAUSE 8: SECURITY INCIDENTS AND BREACH NOTIFICATION\n"
                "Clause 8.1: In the event of a confirmed personal data breach, Processor shall notify Controller without undue delay, and in any event within forty-eight (48) hours of confirmed discovery."
            ),
            "obligations": [
                {
                    "actor": "CloudNova Technologies Pvt Ltd",
                    "action": "Notify Controller of personal data breach within forty-eight (48) hours of discovery",
                    "object_description": "Data breach notification to Controller",
                    "recipient": "Apex Global Corp",
                    "trigger_event": "Confirmed personal data breach",
                    "condition_text": "Affecting controller personal data",
                    "deadline_text": "within 48 hours",
                    "deadline_days": 2,
                    "source_text": "Clause 8.1: In the event of a confirmed personal data breach, Processor shall notify Controller without undue delay, and in any event within forty-eight (48) hours.",
                    "source_page": 9,
                    "source_section": "Clause 8.1 (Breach Notification)",
                    "confidence": 0.96,
                }
            ]
        },
        "DOC-MSA-01": {
            "title": "Enterprise Master Service Agreement — Apex Global",
            "filename": "Enterprise_MSA_ApexGlobal.pdf",
            "document_type": "MSA",
            "text": (
                "ENTERPRISE MASTER SERVICE AGREEMENT\n\n"
                "[Page 1]\n"
                "Between CloudNova Technologies Pvt Ltd and Apex Global Corp.\n\n"
                "[Page 8]\n"
                "CLAUSE 8: CONFIDENTIALITY\n"
                "Clause 8.2: Confidentiality obligations shall survive termination of this Agreement for five (5) years.\n\n"
                "[Page 15]\n"
                "CLAUSE 11: LIMITATION OF LIABILITY\n"
                "Clause 11.3: Total cumulative liability shall not exceed two times (2x) the annual fees paid by Customer."
            ),
            "obligations": [
                {
                    "actor": "Both Parties",
                    "action": "Maintain confidentiality of proprietary information for five (5) years post-termination",
                    "object_description": "Confidentiality survival obligation",
                    "recipient": "Disclosing Party",
                    "trigger_event": "Agreement termination",
                    "condition_text": "Confidential information disclosed",
                    "deadline_text": "5 years post-termination",
                    "deadline_days": 1825,
                    "source_text": "Clause 8.2: Confidentiality obligations shall survive termination of this Agreement for five (5) years.",
                    "source_page": 8,
                    "source_section": "Clause 8.2 (Confidentiality)",
                    "confidence": 0.94,
                }
            ]
        },
        "DOC-MSA-02": {
            "title": "FinTech Banking Services Agreement — BharatPay",
            "filename": "FinTech_MSA_BharatPay.pdf",
            "document_type": "MSA",
            "text": (
                "FINTECH BANKING SERVICES AGREEMENT\n\n"
                "[Page 1]\n"
                "Between CloudNova Technologies Pvt Ltd and BharatPay Financial Services Pvt Ltd.\n\n"
                "[Page 7]\n"
                "CLAUSE 5: PAYMENT SECURITY AND REGULATORY COMPLIANCE\n"
                "Clause 5.2: Provider shall maintain full PCI-DSS Level 1 certification and adhere to RBI IT Governance directions.\n\n"
                "[Page 12]\n"
                "CLAUSE 7: AUDIT AND INSPECTION RIGHTS\n"
                "Clause 7.4: BharatPay and RBI statutory inspectors shall have the right to inspect technical logs and security architecture upon five (5) business days written notice."
            ),
            "obligations": [
                {
                    "actor": "CloudNova Technologies Pvt Ltd",
                    "action": "Maintain PCI-DSS Level 1 certification and comply with RBI IT Governance directions",
                    "object_description": "PCI-DSS and RBI compliance",
                    "recipient": "BharatPay / RBI",
                    "trigger_event": "Ongoing banking services",
                    "condition_text": "Financial transaction processing",
                    "deadline_text": "continuous",
                    "deadline_days": None,
                    "source_text": "Clause 5.2: Provider shall maintain full PCI-DSS Level 1 certification and adhere to RBI IT Governance directions.",
                    "source_page": 7,
                    "source_section": "Clause 5.2 (Payment Security)",
                    "confidence": 0.98,
                }
            ]
        },
        "DOC-VENDOR-02": {
            "title": "Identity & Auth SaaS Agreement — AuthGuard Inc",
            "filename": "AuthGuard_SaaS_Vendor_Agreement.pdf",
            "document_type": "VENDOR_AGREEMENT",
            "text": (
                "SAAS SUBSCRIPTION AGREEMENT — IDENTITY & AUTH SERVICES\n\n"
                "[Page 1]\n"
                "Between CloudNova Technologies Pvt Ltd and AuthGuard Inc (providing auth-token-service).\n\n"
                "[Page 5]\n"
                "SECTION 5: SERVICE COMMITMENTS AND AVAILABILITY\n"
                "Section 5.3: AuthGuard guarantees 99.95% monthly availability for authentication token endpoints.\n\n"
                "[Page 9]\n"
                "SECTION 6: SECURITY BREACH NOTIFICATIONS\n"
                "Section 6.1: In the event of a security breach involving AuthGuard authentication credentials or tokens, AuthGuard shall notify CloudNova within twenty-four (24) hours of confirmation."
            ),
            "obligations": [
                {
                    "actor": "AuthGuard Inc",
                    "action": "Notify CloudNova within twenty-four (24) hours of a confirmed security breach involving credentials or tokens",
                    "object_description": "Auth security breach notification",
                    "recipient": "CloudNova Technologies Pvt Ltd",
                    "trigger_event": "Confirmed security breach",
                    "condition_text": "Involving authentication credentials or tokens",
                    "deadline_text": "within 24 hours",
                    "deadline_days": 1,
                    "source_text": "Section 6.1: AuthGuard shall notify CloudNova within twenty-four (24) hours of confirmation.",
                    "source_page": 9,
                    "source_section": "Section 6.1 (Breach Notifications)",
                    "confidence": 0.96,
                }
            ]
        }
    }

