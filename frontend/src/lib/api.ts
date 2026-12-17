const API = process.env.NEXT_PUBLIC_API_URL || '/api/v1'

export interface UserProfile {
  id: string
  email: string
  full_name: string
  role: string
}

export interface LoginResponse {
  access_token: string
  token_type: string
  user: UserProfile
}

export interface DashboardOverview {
  kpis: {
    total_documents: number
    total_provisions: number
    open_findings: number
    review_required: number
    total_deadlines: number
  }
  recent_documents: Array<{
    id: string
    title: string
    filename: string
    status: string
    created_at: string
  }>
  recent_findings: Array<{
    id: string
    title: string
    severity: string
    status: string
    finding_type: string
  }>
}

export interface DocumentListItem {
  id: string
  filename: string
  title: string
  document_type: string
  status: string
  page_count: number
  created_at: string
  clause_count: number
  provision_count: number
}

export interface DocumentListResponse {
  items: DocumentListItem[]
  total: number
}

export interface DocumentClause {
  id: string
  reference: string | null
  heading: string | null
  text: string
  page: number | null
  type: string
  parent_clause_id: string | null
}

export interface DocumentProvision {
  id: string
  modality: string
  actor: string | null
  action: string
  recipient: string | null
  trigger: string | null
  condition: string | null
  exception: string | null
  deadline: string | null
  deadline_date: string | null
  source_text: string
  confidence: number
  review_required: boolean
}

export interface DocumentDetail {
  id: string
  filename: string
  title: string
  document_type: string
  status: string
  source_text: string
  page_count: number
  clauses: DocumentClause[]
  provisions: DocumentProvision[]
}

export interface UploadDocumentResult {
  id: string
  filename: string
  title: string
  status: string
  duplicate: boolean
  document_type?: string
  pages?: number
  clauses?: number
  chunks?: number
  provisions?: number
  entities?: number
  graph_synced?: boolean
}

export interface UploadResponse {
  processed: number
  duplicates: number
  documents: UploadDocumentResult[]
  errors: Array<{ filename: string; error: string }>
}

export interface FindingEvidence {
  document_id: string
  document: string
  text: string
  deadline: string
}

export interface Finding {
  id: string
  title: string
  description: string
  severity: string
  status: string
  finding_type: string
  document_ids: string[]
  evidence: FindingEvidence[]
  confidence: number
  created_at: string
}

export interface FindingsResponse {
  items: Finding[]
  total: number
}

export interface Deadline {
  id: string
  document_id: string
  document: string
  filename: string
  section: string
  actor: string | null
  action: string
  deadline: string
  deadline_date: string | null
  source_text: string
  confidence: number
  review_required: boolean
}

export interface DeadlinesResponse {
  items: Deadline[]
  total: number
}

export interface GraphNode {
  id: string
  label: string
  type: string
  status?: string
}

export interface GraphEdge {
  source: string
  target: string
  label: string
  confidence?: number
  review_status?: string
}

export interface GraphResponse {
  nodes: GraphNode[]
  edges: GraphEdge[]
  storage: string
}

export interface CopilotCitation {
  source_id: string
  document: string
  filename: string
  section: string
  page: number | null
  excerpt: string
  kind: string
}

export interface CopilotMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations: CopilotCitation[]
  created_at: string
}

export interface CopilotHistoryResponse {
  items: CopilotMessage[]
}

export interface CopilotResponse {
  response: string
  citations: CopilotCitation[]
  provider: string
  evidence_count: number
  graph_context_used: boolean
  limitations: string[]
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = typeof window !== 'undefined' ? localStorage.getItem('trace_token') : null
  const headers = new Headers(init.headers)
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (!(init.body instanceof FormData) && init.body && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
  const res = await fetch(`${API}${path}`, { ...init, headers, cache: 'no-store' })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`)
  return data as T
}
export const api = {
  request,
  login: (email: string, password: string) => request<LoginResponse>('/auth/login', { method: 'POST', body: JSON.stringify({ email, password }) }),
  me: () => request<UserProfile>('/auth/me'),
  dashboard: () => request<DashboardOverview>('/dashboard/overview'),
  documents: () => request<DocumentListResponse>('/documents'),
  document: (id: string) => request<DocumentDetail>(`/documents/${id}`),
  upload: (files: File[]) => { const form = new FormData(); files.forEach(f => form.append('files', f)); return request<UploadResponse>('/documents/upload', { method: 'POST', body: form }) },
  removeDocument: (id: string) => request<{ deleted: boolean; id: string }>(`/documents/${id}`, { method: 'DELETE' }),
  findings: () => request<FindingsResponse>('/findings'),
  deadlines: () => request<DeadlinesResponse>('/deadlines'),
  updateFinding: (id: string, status: string) => request<{ id: string; status: string }>(`/findings/${id}?status=${encodeURIComponent(status)}`, { method: 'PATCH' }),
  graph: () => request<GraphResponse>('/graph'),
  ask: (message: string, document_id?: string) => request<CopilotResponse>('/copilot/message', { method: 'POST', body: JSON.stringify({ message, document_id }) }),
  history: () => request<CopilotHistoryResponse>('/copilot/history'),
  status: () => request<{ database: string; graph: string; llm: string; external_ai_enabled: boolean }>('/system/status'),
}
