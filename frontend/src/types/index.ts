export type DocumentType =
  | 'MSA'
  | 'SOW'
  | 'NDA'
  | 'SLA'
  | 'DPA'
  | 'VENDOR_AGREEMENT'
  | 'CUSTOMER_AGREEMENT'
  | 'PRIVACY_POLICY'
  | 'SECURITY_POLICY'
  | 'DATA_RETENTION_POLICY'
  | 'INCIDENT_RESPONSE_POLICY'
  | 'ACCESS_CONTROL_POLICY'
  | 'VENDOR_SECURITY_POLICY'
  | 'ACCEPTABLE_USE_POLICY'
  | 'INCIDENT_REPORT'
  | 'DATA_PROCESSING_RECORD'
  | 'SECURITY_PROCEDURE'
  | 'COMPLIANCE_PROCEDURE'
  | 'REGULATION'
  | 'OTHER';

export type DocumentStatus = 'ACTIVE' | 'DRAFT' | 'EXPIRED' | 'SUPERSEDED' | 'ARCHIVED';

export type FindingType = 'CONFLICT' | 'GAP' | 'RISK' | 'INCONSISTENCY' | 'AMBIGUITY';
export type FindingStatus = 'DETECTED' | 'UNDER_REVIEW' | 'CONFIRMED' | 'RESOLVED' | 'DISMISSED';
export type FindingPriority = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW';

export type LegalDomain = 
  | 'CYBERSECURITY' 
  | 'DATA_PROTECTION' 
  | 'TECH_CONTRACTS' 
  | 'VENDOR_COMPLIANCE' 
  | 'IT_POLICIES' 
  | 'REGULATORY_CHANGES';

export type RiskLevel = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW';

export type ActionType = 
  | 'REVIEW_CONTRACT_CLAUSE'
  | 'REVIEW_SECURITY_CONTROL'
  | 'UPDATE_COMPANY_POLICY'
  | 'AMEND_AGREEMENT'
  | 'UPDATE_VENDOR_REQUIREMENT'
  | 'IMPLEMENT_TECHNICAL_CONTROL'
  | 'CHANGE_DATA_HANDLING'
  | 'INITIATE_INCIDENT_PROCEDURE'
  | 'ESCALATE_COMPLIANCE'
  | 'ESCALATE_LEGAL'
  | 'MONITOR_REGULATORY_CHANGE';

export interface AuthorityMechanism {
  id: string;
  authority_name: string;
  jurisdiction: string;
  reporting_channel?: string;
  statutory_deadline_hours?: number;
  dispute_forum?: string;
  procedural_rules?: string;
  notes?: string;
}

export interface ConflictDetail {
  id: string;
  conflict_type: string;
  evidence_strength: number;
  applicability_confidence: number;
  semantic_incompatibility: number;
  verification_confidence: number;
  source_text_a?: string;
  source_text_b?: string;
}

export interface EvidenceItem {
  id: string;
  evidence_type: string;
  content: string;
  source_document_id?: string;
  source_page?: number;
  source_section?: string;
  confidence: number;
}

export interface ReasoningStep {
  id: string;
  step_number: number;
  step_type: string;
  description: string;
  agent_name: string;
  input_data?: Record<string, any>;
  output_data?: Record<string, any>;
}

export interface VerificationDetail {
  id: string;
  verification_type: string;
  claim: string;
  result: string;
  confidence: number;
}

export interface ActionItem {
  id: string;
  action_type: ActionType;
  description: string;
  reason: string;
  affected_documents?: string[];
  potential_consequences?: string;
  status: string;
}

export interface RiskAssessment {
  id: string;
  overall_score: number;
  risk_level: RiskLevel;
  cybersecurity_impact: number;
  data_privacy_impact: number;
  legal_impact: number;
  financial_exposure: number;
  operational_impact: number;
  contractual_impact: number;
  deadline_urgency: number;
  affected_systems_score: number;
  affected_customers_score: number;
  document_scope_score: number;
  evidence_confidence: number;
  explanation: string;
}

export interface ProofBundle {
  id: string;
  finding_type: FindingType;
  title: string;
  description: string;
  status: FindingStatus;
  legal_domain?: LegalDomain;
  applicable_it_requirement?: string;
  conflict_confidence?: number;
  risk_score?: number;
  priority: FindingPriority;
  priority_reason?: string;
  affected_document_count: number;
  affected_systems?: string[];
  affected_customers_count?: number;
  created_at: string;
  evidence: EvidenceItem[];
  reasoning_traces: ReasoningStep[];
  verification_results: VerificationDetail[];
  conflict?: ConflictDetail;
  risk_assessment?: RiskAssessment;
  authority_mechanism?: AuthorityMechanism;
  actions: ActionItem[];
}

export interface DashboardKPIs {
  total_documents: number;
  total_obligations: number;
  total_conflicts: number;
  high_risk_count: number;
  overall_compliance_score: number;
  regulatory_changes_count: number;
  affected_contracts_count: number;
}

export interface Citation {
  source_id: string;
  doc: string;
  section: string;
  page?: number;
  excerpt?: string;
  kind?: string;
  verified?: boolean;
}

export interface GraphReference {
  id: string;
  label: string;
  type: string;
  details?: string;
  relation_count?: number;
}

export interface ChatMessage {
  id: number;
  role: 'user' | 'assistant';
  content: string;
  citations?: Citation[];
  reasoning_summary?: string;
  suggested_actions?: string[];
  graph_context_used?: boolean;
  graph_source?: string;
  graph_references?: GraphReference[];
}

export interface User {
  id: string;
  email: string;
  full_name?: string;
  role?: string;
  company_id?: string;
  is_active?: boolean;
}

export interface Document {
  id: string;
  title: string;
  filename: string;
  document_type: DocumentType;
  status: DocumentStatus;
  processing_status?: 'UPLOADED' | 'PROCESSING' | 'READY' | 'FAILED';
  reference?: string;
  source_connector?: string;
  metadata_json?: Record<string, any>;
  effective_date?: string;
  parties?: string[];
  jurisdictions?: string[];
  file_path?: string;
  created_at?: string;
  updated_at?: string;
}

export interface Finding {
  id: string;
  reference?: string;
  finding_type: FindingType;
  title: string;
  description?: string;
  status: FindingStatus;
  legal_domain?: LegalDomain;
  applicable_it_requirement?: string;
  conflict_confidence?: number;
  risk_score?: number;
  priority: FindingPriority;
  priority_reason?: string;
  affected_document_count?: number;
  affected_documents?: number;
  affected_systems?: string[];
  affected_customers_count?: number;
  created_at?: string;
  resolved_at?: string;
}

export interface DashboardData {
  kpis: DashboardKPIs;
  compliance_areas?: Record<string, number>;
  risk_distribution?: Record<string, number>;
  conflict_overview?: Record<string, number>;
  priority_findings?: Finding[];
  recent_activity?: ActivityEvent[];
  updated_at?: string;
}

export interface RiskDistribution {
  level: string;
  count: number;
}

export interface ConflictOverview {
  category: string;
  count: number;
}

export interface ActivityEvent {
  id: number | string;
  event_type: string;
  title: string;
  description: string;
  timestamp: string;
  severity: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW' | 'INFO' | 'SUCCESS';
}

export interface CopilotResponse {
  response: string;
  reasoning_summary?: string;
  conflict_confidence?: number;
  risk_score?: number;
  authority?: string;
  citations?: Citation[];
  suggested_actions?: string[];
  graph_context_used?: boolean;
  graph_source?: string;
  graph_references?: GraphReference[];
  provider?: string;
}

export interface GraphNode {
  id: string;
  label: string;
  type: 'document' | 'regulation' | 'obligation' | 'vendor' | 'system' | 'finding' | string;
  details?: string;
  reference?: string;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  label: string;
}

export interface GraphResponse {
  nodes: GraphNode[];
  edges: GraphEdge[];
  updated_at: string;
  source: string;
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  page?: number;
  limit?: number;
}
