// Knowledge Base and Grounded Compliance Retrieval Engine for TRACE
export interface DemoObligation {
  actor: string;
  action: string;
  object_description: string;
  recipient: string;
  trigger_event: string;
  condition_text: string;
  deadline_text: string;
  deadline_days: number | null;
  source_text: string;
  source_page: number;
  source_section: string;
  confidence: number;
}

export interface DemoDocumentDetail {
  id: string;
  title: string;
  filename: string;
  document_type: string;
  parties?: string[];
  effective_date?: string;
  status: string;
  text: string;
  obligations: DemoObligation[];
}

export const DEMO_DOCUMENTS_CATALOG: DemoDocumentDetail[] = [
  {
    id: "DOC-VENDOR-01",
    title: "Cloud Infrastructure Vendor Agreement — CloudHost Corp",
    filename: "CloudHost_Infrastructure_Vendor_Agreement.pdf",
    document_type: "VENDOR_AGREEMENT",
    parties: ["CloudNova Technologies", "CloudHost Global Infrastructure Inc"],
    effective_date: "2024-06-01",
    status: "ACTIVE",
    text: `CLOUD INFRASTRUCTURE VENDOR MASTER AGREEMENT

[Page 1]
This Cloud Infrastructure Services Agreement is entered into by and between CloudHost Global Infrastructure Inc. ('Vendor') and CloudNova Technologies Pvt Ltd ('Customer'). Vendor provides managed compute instances, managed database clusters, and network peering services hosting Customer's production database cluster (prod-db-cluster-01) and webhook gateways in AWS ap-south-1.

[Page 12]
SECTION 4: SERVICE LEVEL AVAILABILITY AND PERFORMANCE COMMITMENTS
Clause 4.1: Vendor shall use commercially reasonable efforts to ensure the Cloud Services maintain an Monthly Availability Target of 99.9% uptime.
Clause 4.2: Planned maintenance windows shall not exceed four (4) hours per calendar quarter and will be scheduled during off-peak weekend hours with 5 days advance notice.

[Page 27]
SECTION 9: INFORMATION SECURITY, DATA INCIDENTS AND BREACH NOTIFICATIONS
Clause 9.1: Vendor shall implement and maintain reasonable technical and organizational measures designed to protect Customer Data against unauthorized access, destruction, or alteration.
Clause 9.3: In the event of a confirmed Security Incident affecting Customer Virtual Instances or Data, Vendor shall use commercially reasonable efforts to notify Customer within seventy-two (72) hours of confirmed discovery.
Clause 9.4: Vendor shall preserve system telemetry and incident logs for a minimum of ninety (90) days following any identified security anomaly.

[Page 34]
SECTION 14: LIMITATION OF LIABILITY AND INDEMNIFICATION
Clause 14.4: In no event shall either party's cumulative aggregate liability arising out of or related to this Agreement exceed the total fees paid by Customer to Vendor in the twelve (12) months preceding the incident giving rise to liability.`,
    obligations: [
      {
        actor: "CloudHost Global Infrastructure Inc",
        action: "Notify Customer within seventy-two (72) hours of confirmed discovery of a security incident affecting customer data",
        object_description: "Confirmed security incident notification",
        recipient: "CloudNova Technologies Pvt Ltd",
        trigger_event: "Confirmed discovery of security incident",
        condition_text: "Affecting Customer Virtual Instances or Data",
        deadline_text: "within 72 hours",
        deadline_days: 3,
        source_text: "Clause 9.3: In the event of a confirmed Security Incident affecting Customer Virtual Instances or Data, Vendor shall use commercially reasonable efforts to notify Customer within seventy-two (72) hours of confirmed discovery.",
        source_page: 27,
        source_section: "Clause 9.3 (Incident Notification)",
        confidence: 0.96,
      },
      {
        actor: "CloudHost Global Infrastructure Inc",
        action: "Maintain an Monthly Availability Target of 99.9% uptime for cloud services",
        object_description: "Cloud services monthly availability commitment",
        recipient: "CloudNova Technologies Pvt Ltd",
        trigger_event: "Monthly operational cycle",
        condition_text: "Excluding planned maintenance",
        deadline_text: "monthly 99.9%",
        deadline_days: null,
        source_text: "Clause 4.1: Vendor shall use commercially reasonable efforts to ensure the Cloud Services maintain an Monthly Availability Target of 99.9% uptime.",
        source_page: 12,
        source_section: "Clause 4.1 (Service Level Availability)",
        confidence: 0.92,
      },
      {
        actor: "CloudHost Global Infrastructure Inc",
        action: "Preserve system telemetry and incident logs for a minimum of ninety (90) days",
        object_description: "System telemetry and incident log retention",
        recipient: "Customer audit team",
        trigger_event: "Following any identified security anomaly",
        condition_text: "Identified security anomaly",
        deadline_text: "90 days",
        deadline_days: 90,
        source_text: "Clause 9.4: Vendor shall preserve system telemetry and incident logs for a minimum of ninety (90) days following any identified security anomaly.",
        source_page: 27,
        source_section: "Clause 9.4 (Log Retention)",
        confidence: 0.94,
      }
    ],
  },
  {
    id: "DOC-POL-04",
    title: "Cyber Security Incident Response Plan & Playbook",
    filename: "Cyber_Security_Incident_Response_Plan.pdf",
    document_type: "INCIDENT_RESPONSE_POLICY",
    effective_date: "2024-10-01",
    status: "ACTIVE",
    text: `CLOUDNAVA CYBER SECURITY INCIDENT RESPONSE PLAYBOOK v3.5

[Page 1]
1. PURPOSE AND SCOPE
This document establishes mandatory operational protocols for identifying, containing, mitigating, and reporting cyber security incidents across all CloudNova infrastructure, cloud VPCs (AWS ap-south-1, AWS ap-south-2), and customer-facing software products.

[Page 8]
3. INCIDENT SEVERITY CLASSIFICATION
Tier-1 (Critical): Confirmed unauthorized access to customer production databases (prod-db-cluster-01), ransomware activity, active data exfiltration, or complete platform outage.
Tier-2 (High): Compromised internal credentials, critical unpatched zero-day vulnerability in public endpoint, or DDOS attack requiring traffic mitigation.
Tier-3 (Moderate): Single endpoint malware without privilege escalation, non-exploited scanning.

[Page 14]
4. INTERNAL ESCALATION AND TRIAGE SLAS
Section 4.1: Any Tier-1 security anomaly impacting production systems must be escalated to the Incident Commander within two (2) hours of detection.
Section 4.2: The Security Operations Center (SecOps) shall assemble the Emergency Incident Response Team (EIRT) within 30 minutes of Tier-1 escalation.

[Page 21]
5. STATUTORY AND REGULATORY REPORTING REQUIREMENTS
Section 5.1: The Legal & Compliance Officer shall maintain direct communication with the Incident Commander throughout active containment.
Section 5.2: In accordance with CERT-In directions, any qualifying cyber incident impacting Indian operations or customer personal data must be reported to CERT-In (incident@cert-in.org.in) within six (6) hours of noticing or being brought to notice.
Section 5.3: In accordance with the DPDP Act 2023, notice of personal data breach must be provided to the Data Protection Board of India (DPBI) and affected Data Principals without unreasonable delay.

[Page 29]
7. POST-INCIDENT REMEDIATION AND FORENSICS
Section 7.3: A formal Root Cause Analysis (RCA) and forensic remediation report must be completed and delivered to the Executive Leadership Team within fourteen (14) calendar days of incident closure.`,
    obligations: [
      {
        actor: "Security Operations Center (SecOps) / Engineering Team",
        action: "Escalate any Tier-1 security anomaly impacting production systems to the Incident Commander within two (2) hours",
        object_description: "Internal Tier-1 security escalation",
        recipient: "Incident Commander",
        trigger_event: "Detection of Tier-1 security anomaly",
        condition_text: "Impacting production systems",
        deadline_text: "within 2 hours",
        deadline_days: 0,
        source_text: "Section 4.1: Any Tier-1 security anomaly impacting production systems must be escalated to the Incident Commander within two (2) hours of detection.",
        source_page: 14,
        source_section: "Section 4.1 (Internal Escalation SLAs)",
        confidence: 0.98,
      },
      {
        actor: "Legal & Compliance Officer",
        action: "Mandatorily report qualifying cyber security incidents to CERT-In within six (6) hours of noticing or being brought to notice",
        object_description: "CERT-In mandatory statutory report",
        recipient: "CERT-In (incident@cert-in.org.in)",
        trigger_event: "Noticing or being brought to notice qualifying incident",
        condition_text: "Impacting Indian operations or customer personal data",
        deadline_text: "within 6 hours",
        deadline_days: 0,
        source_text: "Section 5.2: In accordance with CERT-In directions, any qualifying cyber incident impacting Indian operations or customer personal data must be reported to CERT-In (incident@cert-in.org.in) within six (6) hours of noticing or being brought to notice.",
        source_page: 21,
        source_section: "Section 5.2 (Statutory Reporting)",
        confidence: 0.99,
      },
      {
        actor: "Incident Commander and SecOps Team",
        action: "Complete and deliver formal Root Cause Analysis (RCA) report within fourteen (14) days",
        object_description: "Post-incident forensic RCA report",
        recipient: "Executive Leadership Team",
        trigger_event: "Incident closure",
        condition_text: "Following any Tier-1 or Tier-2 incident",
        deadline_text: "within 14 days",
        deadline_days: 14,
        source_text: "Section 7.3: A formal Root Cause Analysis (RCA) and forensic remediation report must be completed and delivered to the Executive Leadership Team within fourteen (14) calendar days of incident closure.",
        source_page: 29,
        source_section: "Section 7.3 (Post-Incident Remediation)",
        confidence: 0.95,
      }
    ]
  },
  {
    id: "DOC-POL-03",
    title: "Data Retention, Archival & Disposal Policy",
    filename: "Data_Retention_and_Disposal_Policy.pdf",
    document_type: "DATA_RETENTION_POLICY",
    effective_date: "2024-07-01",
    status: "ACTIVE",
    text: `CLOUDNAVA ENTERPRISE DATA RETENTION, ARCHIVAL AND DISPOSAL POLICY

[Page 1]
1. POLICY OBJECTIVE
Defines legal, regulatory, and contractual data retention schedules, log preservation rules, and cryptographically secure media disposal standards for CloudNova Technologies Pvt Ltd.

[Page 5]
3. SYSTEM AUDIT LOG AND TELEMETRY RETENTION
Section 3.1: All ICT system logs, including authentication attempts, API transaction trails, firewall connection records, and database access logs across production infrastructure, must be maintained securely for a rolling period of 180 days within the Indian jurisdiction, in compliance with CERT-In Cyber Security Directions 2022.
Section 3.2: Staging, testing, and development environments are subject to standard log archival policies. [COMPLIANCE GAP: Current staging VPC ap-south-1 retains logs for only 30 days due to storage quota limitations; remediation required].

[Page 11]
4. BACKUP SCHEDULES AND ARCHIVAL HORIZONS
Section 4.1: Production database snapshots shall be created daily and retained for thirty (30) days in immutable warm storage.
Section 4.2: Financial records, corporate tax filings, and audited invoices must be retained in cold archive for seven (7) years in accordance with the Companies Act 2013 and GST statutory regulations.

[Page 18]
5. CUSTOMER DATA ERASURE AND PURPOSE FULFILLMENT
Section 5.1: Upon termination of enterprise customer contracts or receipt of valid consent withdrawal under DPDP Act 2023 Section 8(7), CloudNova shall permanently purge customer personal data within thirty (30) days, utilizing NIST SP 800-88 cryptographic erasure standards.`,
    obligations: [
      {
        actor: "CloudNova Infrastructure & SecOps Teams",
        action: "Maintain all ICT system logs securely for a rolling period of 180 days within the Indian jurisdiction",
        object_description: "180-day ICT system log retention",
        recipient: "CERT-In / Regulatory Auditors",
        trigger_event: "Ongoing system operation",
        condition_text: "Production and corporate ICT systems",
        deadline_text: "180 days rolling",
        deadline_days: 180,
        source_text: "Section 3.1: All ICT system logs... must be maintained securely for a rolling period of 180 days within the Indian jurisdiction, in compliance with CERT-In Cyber Security Directions 2022.",
        source_page: 5,
        source_section: "Section 3.1 (System Audit Log Retention)",
        confidence: 0.99,
      },
      {
        actor: "CloudNova Engineering",
        action: "Permanently purge customer personal data within thirty (30) days of contract termination or consent withdrawal",
        object_description: "Customer personal data erasure",
        recipient: "Data Principals / Customers",
        trigger_event: "Contract termination or consent withdrawal",
        condition_text: "Under DPDP Act 2023 Section 8(7)",
        deadline_text: "within 30 days",
        deadline_days: 30,
        source_text: "Section 5.1: Upon termination of enterprise customer contracts or receipt of valid consent withdrawal under DPDP Act 2023 Section 8(7), CloudNova shall permanently purge customer personal data within thirty (30) days.",
        source_page: 18,
        source_section: "Section 5.1 (Data Erasure)",
        confidence: 0.96,
      }
    ]
  },
  {
    id: "DOC-POL-01",
    title: "Corporate Information Security Policy v4.2",
    filename: "Information_Security_Policy_v4.pdf",
    document_type: "SECURITY_POLICY",
    effective_date: "2024-08-01",
    status: "ACTIVE",
    text: `CLOUDNAVA CORPORATE INFORMATION SECURITY POLICY v4.2

[Page 1]
1. GOVERNANCE AND FRAMEWORK ALIGNMENT
This policy defines mandatory baseline security controls aligned with ISO/IEC 27001:2022 standards and IT Act (SPDI Rules) 2011 Rule 8.

[Page 7]
2. ACCESS CONTROL AND CREDENTIAL SECURITY
Section 2.1: Multi-Factor Authentication (MFA) is strictly mandatory for all administrative access to production systems, cloud consoles (AWS, CloudHost), VPNs, and source code repositories.
Section 2.4: Privileged access credentials must be rotated at least every ninety (90) days; default root account usage is prohibited.

[Page 12]
3. CRYPTOGRAPHIC SAFEGUARDS AND DATA PROTECTION
Section 3.4: All data at rest across production databases, S3 object stores, and block storage volumes must be encrypted using AES-256.
Section 3.5: All data in transit across public networks and between internal microservices must enforce TLS 1.3 encryption with modern cipher suites.

[Page 19]
5. VULNERABILITY MANAGEMENT AND AUDIT
Section 5.2: Bi-weekly automated vulnerability scanning is required across all public IP ranges. Third-party external penetration tests must be conducted annually.`,
    obligations: [
      {
        actor: "All System Administrators & Engineers",
        action: "Enforce Multi-Factor Authentication (MFA) on all production, cloud, and VPN access",
        object_description: "MFA credential enforcement",
        recipient: "CloudNova Security Officer",
        trigger_event: "System login and authentication",
        condition_text: "All administrative access",
        deadline_text: "immediate / mandatory",
        deadline_days: 0,
        source_text: "Section 2.1: Multi-Factor Authentication (MFA) is strictly mandatory for all administrative access to production systems, cloud consoles (AWS, CloudHost), VPNs, and source code repositories.",
        source_page: 7,
        source_section: "Section 2.1 (Access Control)",
        confidence: 0.98,
      },
      {
        actor: "CloudNova Engineering",
        action: "Encrypt all data at rest using AES-256 and data in transit using TLS 1.3",
        object_description: "Cryptographic encryption controls",
        recipient: "Customer Data Protection",
        trigger_event: "Data storage and network transfer",
        condition_text: "Production environments",
        deadline_text: "continuous",
        deadline_days: null,
        source_text: "Section 3.4: All data at rest... must be encrypted using AES-256. Section 3.5: All data in transit... must enforce TLS 1.3 encryption.",
        source_page: 12,
        source_section: "Section 3.4-3.5 (Cryptographic Safeguards)",
        confidence: 0.99,
      }
    ]
  },
  {
    id: "DOC-POL-02",
    title: "Enterprise Data Privacy & Protection Policy",
    filename: "Data_Privacy_and_Protection_Policy.pdf",
    document_type: "PRIVACY_POLICY",
    effective_date: "2024-09-15",
    status: "ACTIVE",
    text: `CLOUDNAVA ENTERPRISE DATA PRIVACY & PROTECTION POLICY

[Page 1]
1. DATA FIDUCIARY RESPONSIBILITIES UNDER DPDP ACT 2023
CloudNova Technologies Pvt Ltd acts as a Data Fiduciary and Significant Data Fiduciary under the Digital Personal Data Protection Act, 2023.

[Page 6]
3. CONSENT AND NOTICE MECHANISMS
Section 3.1: Personal data shall only be processed for specified, clear, and lawful purposes for which the Data Principal has given unambiguous consent.
Section 3.4: Data Principals possess the statutory right to withdraw consent at any time; upon receipt of withdrawal, processing must cease within 48 hours.

[Page 14]
5. CROSS-BORDER DATA TRANSFERS
Section 5.1: Personal data processed in India shall not be transferred to restricted foreign jurisdictions as notified by the Central Government under Section 16 of the DPDP Act 2023.
Section 5.2: All cross-border cloud infrastructure peering arrangements must be documented with explicit technical safeguards.`,
    obligations: [
      {
        actor: "CloudNova Data Protection Team",
        action: "Cease personal data processing within 48 hours of consent withdrawal by a Data Principal",
        object_description: "Consent withdrawal processing cessation",
        recipient: "Data Principals",
        trigger_event: "Receipt of consent withdrawal",
        condition_text: "Under DPDP Act 2023",
        deadline_text: "within 48 hours",
        deadline_days: 2,
        source_text: "Section 3.4: Data Principals possess the statutory right to withdraw consent at any time; upon receipt of withdrawal, processing must cease within 48 hours.",
        source_page: 6,
        source_section: "Section 3.4 (Consent Withdrawal)",
        confidence: 0.95,
      }
    ]
  },
  {
    id: "DOC-REG-01",
    title: "CERT-In Cyber Security Directions (April 28, 2022)",
    filename: "CERT-In_Directions_2022.pdf",
    document_type: "REGULATION",
    effective_date: "2022-06-28",
    status: "ACTIVE",
    text: `MINISTRY OF ELECTRONICS AND INFORMATION TECHNOLOGY (MeitY)
INDIAN COMPUTER EMERGENCY RESPONSE TEAM (CERT-In)
DIRECTIONS UNDER SECTION 70B(6) OF THE INFORMATION TECHNOLOGY ACT, 2000

[Page 1]
Directions relating to information security practices, procedures, prevention, detection, response and reporting of cyber incidents.

[Page 3]
DIRECTION 5(1): MANDATORY CYBER INCIDENT REPORTING WITHIN 6 HOURS
Any service provider, intermediary, data centre, body corporate and Government organisation shall mandatorily report cyber incidents to CERT-In within 6 (six) hours of noticing or being brought to notice such incidents.
Incidents subject to mandatory reporting include: unauthorized access to IT systems/data, ransomware, compromise of critical systems, denial of service, identity theft, and data breaches.

[Page 4]
DIRECTION 5(2): 180-DAY MANDATORY LOG RETENTION
All service providers, intermediaries, data centres, and bodies corporate shall mandatorily enable logs of all their ICT systems and maintain them securely for a rolling period of 180 days within the Indian jurisdiction.

[Page 6]
SANCTIONS AND CRIMINAL PROSECUTION
Under Section 70B(7) of the IT Act, 2000, any service provider, intermediary, data centre or body corporate who fails to comply with these directions shall be punishable with imprisonment for a term which may extend to one year or with fine up to one lakh rupees, or with both.`,
    obligations: [
      {
        actor: "All Service Providers, Intermediaries, Data Centres, and Bodies Corporate",
        action: "Report cyber incidents to CERT-In within 6 hours of noticing or being brought to notice",
        object_description: "Mandatory 6-hour cyber incident reporting",
        recipient: "CERT-In",
        trigger_event: "Noticing or being brought to notice cyber incident",
        condition_text: "Any incident matching Annexure-I categories",
        deadline_text: "within 6 hours",
        deadline_days: 0,
        source_text: "Direction 5(1): Any service provider... shall mandatorily report cyber incidents to CERT-In within 6 (six) hours of noticing or being brought to notice such incidents.",
        source_page: 3,
        source_section: "Direction 5(1) (6-Hour Incident Reporting)",
        confidence: 1.0,
      },
      {
        actor: "All Bodies Corporate operating ICT systems",
        action: "Enable and maintain ICT system logs securely for a rolling period of 180 days within Indian jurisdiction",
        object_description: "180-day ICT system log preservation",
        recipient: "Indian regulatory authorities",
        trigger_event: "ICT operations",
        condition_text: "ICT systems in Indian territory",
        deadline_text: "180 days rolling",
        deadline_days: 180,
        source_text: "Direction 5(2): All service providers... shall mandatorily enable logs of all their ICT systems and maintain them securely for a rolling period of 180 days within the Indian jurisdiction.",
        source_page: 4,
        source_section: "Direction 5(2) (180-Day Log Retention)",
        confidence: 1.0,
      }
    ]
  },
  {
    id: "DOC-REG-02",
    title: "Digital Personal Data Protection Act, 2023",
    filename: "DPDP_Act_2023_Official_Gazette.pdf",
    document_type: "REGULATION",
    effective_date: "2023-08-11",
    status: "ACTIVE",
    text: `THE GAZETTE OF INDIA EXTRAORDINARY — MINISTRY OF LAW AND JUSTICE
THE DIGITAL PERSONAL DATA PROTECTION ACT, 2023 (ACT NO. 22 OF 2023)

[Page 5]
SECTION 8: GENERAL OBLIGATIONS OF DATA FIDUCIARY
Sub-section (5): A Data Fiduciary shall protect personal data in its possession or under its control by taking reasonable security safeguards to prevent personal data breach.
Sub-section (6): In the event of a personal data breach, the Data Fiduciary shall give the Data Protection Board of India and each affected Data Principal, intimation of such breach in such form and manner as may be prescribed without unreasonable delay.
Sub-section (7): A Data Fiduciary must erase personal data upon the Data Principal withdrawing consent or as soon as it is reasonable to assume that the specified purpose is no longer being served.

[Page 18]
THE SCHEDULE: PENALTIES
Item 1: Breach in observing the obligation to take reasonable security safeguards to prevent personal data breach under sub-section (5) of Section 8 — Penalty up to Two Hundred and Fifty Crore Rupees (₹250 Crore).
Item 2: Breach in observing the obligation to give intimation of personal data breach under sub-section (6) of Section 8 — Penalty up to Two Hundred Crore Rupees (₹200 Crore).`,
    obligations: [
      {
        actor: "Data Fiduciary",
        action: "Intimate personal data breach to Data Protection Board of India and affected Data Principals without unreasonable delay",
        object_description: "Personal data breach intimation",
        recipient: "DPBI and affected Data Principals",
        trigger_event: "Personal data breach",
        condition_text: "Under DPDP Act 2023 Section 8(6)",
        deadline_text: "without unreasonable delay",
        deadline_days: null,
        source_text: "Section 8(6): In the event of a personal data breach, the Data Fiduciary shall give the Data Protection Board of India and each affected Data Principal, intimation of such breach... without unreasonable delay.",
        source_page: 5,
        source_section: "Section 8(6) (Breach Intimation)",
        confidence: 1.0,
      },
      {
        actor: "Data Fiduciary",
        action: "Erase personal data upon consent withdrawal or fulfillment of specified purpose",
        object_description: "Data erasure obligation",
        recipient: "Data Principals",
        trigger_event: "Consent withdrawal or purpose fulfillment",
        condition_text: "Under DPDP Act 2023 Section 8(7)",
        deadline_text: "as soon as reasonable",
        deadline_days: null,
        source_text: "Section 8(7): A Data Fiduciary must erase personal data upon the Data Principal withdrawing consent or as soon as it is reasonable to assume that the specified purpose is no longer being served.",
        source_page: 5,
        source_section: "Section 8(7) (Data Erasure)",
        confidence: 1.0,
      }
    ]
  },
  {
    id: "DOC-SLA-01",
    title: "High Availability Service Level Agreement (99.99%)",
    filename: "SLA_99.99_HighAvailability.pdf",
    document_type: "SLA",
    parties: ["CloudNova Technologies", "Apex Global Corp"],
    effective_date: "2025-01-15",
    status: "ACTIVE",
    text: `SERVICE LEVEL AGREEMENT — HIGH AVAILABILITY SCHEDULE (99.99%)

[Page 1]
This High Availability Service Level Agreement is executed between CloudNova Technologies Pvt Ltd ('Provider') and Apex Global Corp ('Customer').

[Page 3]
SECTION 2: AVAILABILITY COMMITMENT
Section 2.1: Provider commits to maintaining an uptime of ninety-nine point nine-nine percent (99.99%) for all customer production APIs and hosted database services in each calendar month.
[CONFLICT NOTE: Upstream cloud infrastructure vendor CloudHost only commits to 99.9% uptime under DOC-VENDOR-01 Clause 4.1, creating an irreconcilable 0.09% availability deficit].

[Page 6]
SECTION 3: INCIDENT RESPONSE TIMES
Section 3.1: Severity 1 (Critical): Initial response within fifteen (15) minutes; hourly technical briefings until resolution.
Section 3.2: Severity 2 (Major): Initial response within two (2) hours.

[Page 8]
SECTION 4: SERVICE CREDIT PENALTIES
Section 4.1: If monthly uptime drops below 99.99% but remains above 99.5%, Provider shall issue a 10% credit of the monthly subscription fee. If uptime drops below 99.5%, Provider shall issue a 25% service credit.`,
    obligations: [
      {
        actor: "CloudNova Technologies Pvt Ltd",
        action: "Maintain 99.99% monthly service uptime for customer production APIs and database services",
        object_description: "99.99% high availability commitment",
        recipient: "Apex Global Corp",
        trigger_event: "Monthly operational window",
        condition_text: "Production API and database services",
        deadline_text: "99.99% monthly",
        deadline_days: null,
        source_text: "Section 2.1: Provider commits to maintaining an uptime of ninety-nine point nine-nine percent (99.99%) for all customer production APIs and hosted database services in each calendar month.",
        source_page: 3,
        source_section: "Section 2.1 (Availability Commitment)",
        confidence: 0.98,
      },
      {
        actor: "CloudNova Support Team",
        action: "Provide initial response to Severity 1 critical incidents within fifteen (15) minutes",
        object_description: "Severity 1 incident initial response SLA",
        recipient: "Apex Global Corp",
        trigger_event: "Severity 1 incident logging",
        condition_text: "Critical production outage",
        deadline_text: "within 15 minutes",
        deadline_days: 0,
        source_text: "Section 3.1: Severity 1 (Critical): Initial response within fifteen (15) minutes; hourly technical briefings until resolution.",
        source_page: 6,
        source_section: "Section 3.1 (Response Times)",
        confidence: 0.95,
      }
    ]
  },
  {
    id: "DOC-DPA-01",
    title: "Customer Data Processing Addendum (EU GDPR & DPDP)",
    filename: "EU_Customer_DPA.pdf",
    document_type: "DPA",
    parties: ["CloudNova Technologies", "Apex Global Corp"],
    effective_date: "2025-01-15",
    status: "ACTIVE",
    text: `DATA PROCESSING ADDENDUM (EU GDPR & INDIA DPDP)

[Page 1]
Between CloudNova Technologies Pvt Ltd ('Data Processor') and Apex Global Corp ('Data Controller').

[Page 4]
CLAUSE 4: SUB-PROCESSOR OBLIGATIONS
Clause 4.1: Processor shall not engage any third-party sub-processor without prior written authorization of Controller.
Clause 4.2: Processor shall provide Controller at least thirty (30) days advance notice before engaging any new sub-processor.

[Page 9]
CLAUSE 8: SECURITY INCIDENTS AND BREACH NOTIFICATION
Clause 8.1: In the event of a confirmed personal data breach, Processor shall notify Controller without undue delay, and in any event within forty-eight (48) hours of confirmed discovery.`,
    obligations: [
      {
        actor: "CloudNova Technologies Pvt Ltd",
        action: "Notify Controller of personal data breach within forty-eight (48) hours of discovery",
        object_description: "Data breach notification to Controller",
        recipient: "Apex Global Corp",
        trigger_event: "Confirmed personal data breach",
        condition_text: "Affecting controller personal data",
        deadline_text: "within 48 hours",
        deadline_days: 2,
        source_text: "Clause 8.1: In the event of a confirmed personal data breach, Processor shall notify Controller without undue delay, and in any event within forty-eight (48) hours.",
        source_page: 9,
        source_section: "Clause 8.1 (Breach Notification)",
        confidence: 0.96,
      }
    ]
  },
  {
    id: "DOC-MSA-01",
    title: "Enterprise Master Service Agreement — Apex Global",
    filename: "Enterprise_MSA_ApexGlobal.pdf",
    document_type: "MSA",
    parties: ["CloudNova Technologies", "Apex Global Corp"],
    effective_date: "2025-01-15",
    status: "ACTIVE",
    text: `ENTERPRISE MASTER SERVICE AGREEMENT

[Page 1]
Between CloudNova Technologies Pvt Ltd and Apex Global Corp.

[Page 8]
CLAUSE 8: CONFIDENTIALITY
Clause 8.2: Confidentiality obligations shall survive termination of this Agreement for five (5) years.

[Page 15]
CLAUSE 11: LIMITATION OF LIABILITY
Clause 11.3: Total cumulative liability shall not exceed two times (2x) the annual fees paid by Customer.`,
    obligations: [
      {
        actor: "Both Parties",
        action: "Maintain confidentiality of proprietary information for five (5) years post-termination",
        object_description: "Confidentiality survival obligation",
        recipient: "Disclosing Party",
        trigger_event: "Agreement termination",
        condition_text: "Confidential information disclosed",
        deadline_text: "5 years post-termination",
        deadline_days: 1825,
        source_text: "Clause 8.2: Confidentiality obligations shall survive termination of this Agreement for five (5) years.",
        source_page: 8,
        source_section: "Clause 8.2 (Confidentiality)",
        confidence: 0.94,
      }
    ]
  },
  {
    id: "DOC-MSA-02",
    title: "FinTech Banking Services Agreement — BharatPay",
    filename: "FinTech_MSA_BharatPay.pdf",
    document_type: "MSA",
    parties: ["CloudNova Technologies", "BharatPay Financial Services"],
    effective_date: "2024-11-01",
    status: "ACTIVE",
    text: `FINTECH BANKING SERVICES AGREEMENT

[Page 1]
Between CloudNova Technologies Pvt Ltd and BharatPay Financial Services Pvt Ltd.

[Page 7]
CLAUSE 5: PAYMENT SECURITY AND REGULATORY COMPLIANCE
Clause 5.2: Provider shall maintain full PCI-DSS Level 1 certification and adhere to RBI IT Governance directions.

[Page 12]
CLAUSE 7: AUDIT AND INSPECTION RIGHTS
Clause 7.4: BharatPay and RBI statutory inspectors shall have the right to inspect technical logs and security architecture upon five (5) business days written notice.`,
    obligations: [
      {
        actor: "CloudNova Technologies Pvt Ltd",
        action: "Maintain PCI-DSS Level 1 certification and comply with RBI IT Governance directions",
        object_description: "PCI-DSS and RBI compliance",
        recipient: "BharatPay / RBI",
        trigger_event: "Ongoing banking services",
        condition_text: "Financial transaction processing",
        deadline_text: "continuous",
        deadline_days: null,
        source_text: "Clause 5.2: Provider shall maintain full PCI-DSS Level 1 certification and adhere to RBI IT Governance directions.",
        source_page: 7,
        source_section: "Clause 5.2 (Payment Security)",
        confidence: 0.98,
      }
    ]
  },
  {
    id: "DOC-VENDOR-02",
    title: "Identity & Auth SaaS Agreement — AuthGuard Inc",
    filename: "AuthGuard_SaaS_Vendor_Agreement.pdf",
    document_type: "VENDOR_AGREEMENT",
    parties: ["CloudNova Technologies", "AuthGuard Inc"],
    effective_date: "2025-02-10",
    status: "ACTIVE",
    text: `SAAS SUBSCRIPTION AGREEMENT — IDENTITY & AUTH SERVICES

[Page 1]
Between CloudNova Technologies Pvt Ltd and AuthGuard Inc (providing auth-token-service).

[Page 5]
SECTION 5: SERVICE COMMITMENTS AND AVAILABILITY
Section 5.3: AuthGuard guarantees 99.95% monthly availability for authentication token endpoints.

[Page 9]
SECTION 6: SECURITY BREACH NOTIFICATIONS
Section 6.1: In the event of a security breach involving AuthGuard authentication credentials or tokens, AuthGuard shall notify CloudNova within twenty-four (24) hours of confirmation.`,
    obligations: [
      {
        actor: "AuthGuard Inc",
        action: "Notify CloudNova within twenty-four (24) hours of a confirmed security breach involving credentials or tokens",
        object_description: "Auth security breach notification",
        recipient: "CloudNova Technologies Pvt Ltd",
        trigger_event: "Confirmed security breach",
        condition_text: "Involving authentication credentials or tokens",
        deadline_text: "within 24 hours",
        deadline_days: 1,
        source_text: "Section 6.1: AuthGuard shall notify CloudNova within twenty-four (24) hours of confirmation.",
        source_page: 9,
        source_section: "Section 6.1 (Breach Notifications)",
        confidence: 0.96,
      }
    ]
  }
];

export interface RetrievedEvidence {
  docId: string;
  docTitle: string;
  docFilename: string;
  sourceSection: string;
  sourcePage?: number;
  text: string;
  kind: "clause" | "obligation" | "policy_section" | "regulation";
}

/**
 * Searches the catalog for relevant sections and obligations based on user query and attached document.
 */
export function searchKnowledgeBase(
  query: string,
  attachedDocId?: string | null
): { targetDocs: DemoDocumentDetail[]; evidence: RetrievedEvidence[] } {
  const queryLower = (query || "").toLowerCase();
  const queryWords = queryLower
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length > 2);

  // 1. Identify Target Documents
  let targetDocs: DemoDocumentDetail[] = [];
  if (attachedDocId) {
    const found = DEMO_DOCUMENTS_CATALOG.find(
      (d) => d.id === attachedDocId || d.filename === attachedDocId || d.title.toLowerCase().includes(attachedDocId.toLowerCase())
    );
    if (found) targetDocs = [found];
  }

  // If no document explicitly attached or found, find mentioned documents in the query
  if (targetDocs.length === 0) {
    const mentioned = DEMO_DOCUMENTS_CATALOG.filter((doc) => {
      const titleLower = doc.title.toLowerCase();
      const fnLower = doc.filename.toLowerCase();
      const idLower = doc.id.toLowerCase();
      return (
        queryLower.includes(idLower) ||
        (queryWords.length > 0 && queryWords.some((w) => fnLower.includes(w) || titleLower.includes(w)))
      );
    });
    if (mentioned.length > 0) {
      targetDocs = mentioned;
    } else {
      // Default to full catalog
      targetDocs = DEMO_DOCUMENTS_CATALOG;
    }
  }

  const evidence: RetrievedEvidence[] = [];

  for (const doc of targetDocs) {
    // Check obligations
    for (const ob of doc.obligations) {
      let score = 0;
      const obText = `${ob.action} ${ob.condition_text} ${ob.source_section} ${ob.source_text} ${ob.actor}`.toLowerCase();
      for (const w of queryWords) {
        if (obText.includes(w)) score++;
      }
      if (score > 0 || targetDocs.length === 1) {
        evidence.push({
          docId: doc.id,
          docTitle: doc.title,
          docFilename: doc.filename,
          sourceSection: ob.source_section,
          sourcePage: ob.source_page,
          text: ob.source_text || ob.action,
          kind: "obligation",
        });
      }
    }

    // Check textual clauses/paragraphs
    const paragraphs = doc.text.split("\n\n").filter((p) => p.trim().length > 30);
    for (const p of paragraphs) {
      const pLower = p.toLowerCase();
      let score = 0;
      for (const w of queryWords) {
        if (pLower.includes(w)) score++;
      }
      if (score > 0 || (targetDocs.length === 1 && paragraphs.length <= 6)) {
        let section = "General Clause";
        const lines = p.split("\n");
        if (lines[0].includes("SECTION") || lines[0].includes("DIRECTION") || lines[0].includes("CLAUSE") || lines[0].includes("[")) {
          section = lines[0].replace(/\[|\]/g, "").trim();
        }
        evidence.push({
          docId: doc.id,
          docTitle: doc.title,
          docFilename: doc.filename,
          sourceSection: section,
          text: p.trim(),
          kind: doc.document_type.includes("POLICY")
            ? "policy_section"
            : doc.document_type === "REGULATION"
            ? "regulation"
            : "clause",
        });
      }
    }
  }

  return { targetDocs, evidence: evidence.slice(0, 8) };
}

/**
 * Synthesizes a contextual, grounded answer when running without an LLM API key.
 */
export function synthesizeLocalAnswer(
  query: string,
  targetDocs: DemoDocumentDetail[],
  evidence: RetrievedEvidence[]
): {
  answer: string;
  citations: Array<{ source_id: string; doc: string; clause: string; excerpt: string; verified: boolean }>;
  confidence: number;
  riskScore: number;
  statutoryAuthority?: string;
  suggestedActions: string[];
} {
  const queryLower = query.toLowerCase();

  // If a single attached document was queried
  if (targetDocs.length === 1) {
    const doc = targetDocs[0];
    const docObligations = doc.obligations;
    const bullets: string[] = [];

    // Summary header
    bullets.push(`### Analysis of **${doc.title}** (${doc.filename})\n`);
    bullets.push(`**Document Classification**: \`${doc.document_type}\` | **Status**: \`${doc.status}\``);

    if (doc.parties && doc.parties.length > 0) {
      bullets.push(`**Governing Parties**: ${doc.parties.join(" ↔ ")}`);
    }

    bullets.push(`\n#### Key Findings & Extracted Provisions:`);

    if (evidence.length > 0) {
      const uniqueEvidence = evidence.slice(0, 4);
      uniqueEvidence.forEach((ev, idx) => {
        bullets.push(
          `${idx + 1}. **${ev.sourceSection}**:\n   > "${ev.text.replace(/\n/g, " ").slice(0, 280)}..."`
        );
      });
    } else {
      // Default to key text chunks from the document
      const lines = doc.text.split("\n").filter((l) => l.trim().startsWith("Section") || l.trim().startsWith("Clause") || l.trim().startsWith("DIRECTION"));
      lines.slice(0, 4).forEach((l, idx) => {
        bullets.push(`${idx + 1}. **${l.trim()}**`);
      });
    }

    if (docObligations.length > 0) {
      bullets.push(`\n#### Verified Contractual & Statutory Obligations:`);
      docObligations.slice(0, 3).forEach((ob) => {
        bullets.push(
          `- **${ob.actor}**: ${ob.action} (${ob.deadline_text ? `*Deadline: ${ob.deadline_text}*` : "*Ongoing*"})`
        );
      });
    }

    // Specific guidance by doc type
    let actions: string[] = [];
    let authority = "Enterprise Policy Framework";
    let risk = 45.0;

    if (doc.id === "DOC-POL-03") {
      authority = "CERT-In Directions & Companies Act 2013";
      risk = 68.0;
      actions = [
        "Audit staging VPC ap-south-1 to increase retention from 30 days to 180 days",
        "Verify cryptographic media erasure certificates match NIST SP 800-88 standard",
      ];
    } else if (doc.id === "DOC-POL-01") {
      authority = "ISO/IEC 27001:2022 & IT Act SPDI Rules";
      risk = 55.0;
      actions = [
        "Enforce hardware token MFA across all AWS & CloudHost administrative consoles",
        "Schedule bi-weekly automated perimeter vulnerability scans",
      ];
    } else if (doc.id === "DOC-POL-04") {
      authority = "CERT-In Cyber Security Directions 2022";
      risk = 82.0;
      actions = [
        "Conduct quarterly dry-run simulation for Tier-1 2-hour internal escalation",
        "Pre-authorize CERT-In breach reporting format templates for SecOps",
      ];
    } else if (doc.id === "DOC-REG-01") {
      authority = "CERT-In Directions 2022 (Section 70B IT Act)";
      risk = 90.0;
      actions = [
        "Ensure all system clocks are NTP-synchronized with NIC/NPL",
        "Verify all external cloud contracts align breach reporting to <= 6 hours",
      ];
    } else if (doc.id === "DOC-REG-02") {
      authority = "Digital Personal Data Protection Act, 2023 (MeitY)";
      risk = 85.0;
      actions = [
        "Implement Data Principal consent withdrawal automation within 48 hours",
        "Deploy reasonable security safeguards under DPDP Section 8(5) to avoid ₹250 Cr statutory liability",
      ];
    } else if (doc.id === "DOC-SLA-01") {
      authority = "High Availability SLA Standard";
      risk = 74.0;
      actions = [
        "Resolve 0.09% availability deficit between CloudHost (99.9%) and Apex Global commitment (99.99%)",
        "Deploy redundant multi-region failover across AWS ap-south-1 and ap-south-2",
      ];
    } else if (doc.id === "DOC-MSA-02") {
      authority = "RBI IT Governance & Cyber Security Framework";
      risk = 78.0;
      actions = [
        "Maintain current PCI-DSS Level 1 compliance certificate",
        "Establish 5-day SLA playbook for RBI regulatory auditor on-site inspections",
      ];
    } else {
      actions = [
        "Review clause dependencies against corporate policies",
        "Schedule annual compliance re-assessment",
      ];
    }

    const citations = (evidence.length > 0 ? evidence : [
      { docId: doc.id, docTitle: doc.title, docFilename: doc.filename, sourceSection: "General Terms", text: doc.text.slice(0, 180), kind: "clause" as const }
    ]).slice(0, 3).map((ev, i) => ({
      source_id: `${ev.docId}-SEC-${i + 1}`,
      doc: ev.docFilename,
      clause: ev.sourceSection,
      excerpt: ev.text.slice(0, 200),
      verified: true,
    }));

    return {
      answer: bullets.join("\n"),
      citations,
      confidence: 0.95,
      riskScore: risk,
      statutoryAuthority: authority,
      suggestedActions: actions,
    };
  }

  // Cross-document / conflict queries
  if (queryLower.includes("conflict") || queryLower.includes("sla") || queryLower.includes("breach") || queryLower.includes("cert-in") || queryLower.includes("cloudhost")) {
    return {
      answer: `### Cross-Document Conflict Analysis: CloudHost SLA vs. Statutory Framework

1. **Contractual Timeline (CloudHost Vendor Agreement Clause 9.3)**:
   - CloudHost commitments specify a **72-hour** notification window for security incidents affecting Customer Virtual Instances or Data.

2. **Statutory Mandate (CERT-In Directions 2022, Direction 5(1))**:
   - CERT-In mandatorily requires cyber incidents to be reported within **6 hours** of noticing or being brought to notice.
   - Non-compliance triggers statutory penalties and criminal prosecution under **Section 70B(7) of the IT Act, 2000**.

3. **Risk Exposure & Conflict Determination**:
   - Mathematical timeline deficit: Vendor notification time (72h) exceeds statutory window (6h) by 66 hours.
   - If CloudHost delays disclosure beyond 6 hours, CloudNova automatically incurs non-derogable regulatory liability.

4. **Recommended Remediation**:
   - Issue Contract Amendment to CloudHost Agreement Clause 9.3 reducing notice requirement to <= 2 hours.
   - Deploy automated webhook telemetry to ingest CloudHost health incidents in real-time.`,
      citations: [
        {
          source_id: "DOC-VENDOR-01-SEC-9.3",
          doc: "CloudHost_Infrastructure_Vendor_Agreement.pdf",
          clause: "Clause 9.3 (Incident Notification)",
          excerpt: "Vendor shall notify Customer within seventy-two (72) hours of confirmed discovery.",
          verified: true,
        },
        {
          source_id: "DOC-REG-01-DIR-5.1",
          doc: "CERT-In_Directions_2022.pdf",
          clause: "Direction 5(1) (6-Hour Incident Reporting)",
          excerpt: "Mandatorily report cyber incidents to CERT-In within 6 (six) hours.",
          verified: true,
        },
      ],
      confidence: 0.94,
      riskScore: 88.0,
      statutoryAuthority: "CERT-In Cyber Security Directions (Section 70B IT Act)",
      suggestedActions: [
        "Execute Amendment to CloudHost Vendor Agreement Clause 9.3",
        "Update Incident Response Playbook for 6-hour CERT-In dispatch drill",
      ],
    };
  }

  // General workspace summary
  return {
    answer: `### TRACE Enterprise Compliance Knowledge Base Summary

Matched **${targetDocs.length}** relevant policies and contracts for your query:

${targetDocs.slice(0, 5).map((d) => `- **${d.title}** (\`${d.document_type}\`): ${d.obligations.length} verified obligations`).join("\n")}

**Key Findings:**
${evidence.slice(0, 3).map((e, idx) => `${idx + 1}. **${e.docTitle}** [${e.sourceSection}]: "${e.text.slice(0, 220)}..."`).join("\n")}

*Select any specific document from the dropdown above to inspect in-depth clauses, statutory alignment, and audit trails.*`,
    citations: evidence.slice(0, 3).map((ev, i) => ({
      source_id: `${ev.docId}-SEC-${i + 1}`,
      doc: ev.docFilename,
      clause: ev.sourceSection,
      excerpt: ev.text.slice(0, 200),
      verified: true,
    })),
    confidence: 0.91,
    riskScore: 62.0,
    statutoryAuthority: "TRACE Multi-Framework Verification",
    suggestedActions: ["Attach a specific document to narrow analysis", "Review extracted obligations"],
  };
}
