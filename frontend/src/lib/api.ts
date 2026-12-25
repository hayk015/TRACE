import type {
  ActionItem,
  AuthorityMechanism,
  ConflictDetail,
  EvidenceItem,
  ProofBundle as BackendProofBundle,
  ReasoningStep,
  RiskAssessment,
  VerificationDetail,
} from '@/types'

const API = process.env.NEXT_PUBLIC_API_URL || '/api/v1'

export interface UserProfile {
  id?: string
  uid?: string
  email: string
  full_name: string
  role: string
}

export interface DashboardOverview {
  kpis: {
    total_documents: number
    total_obligations: number
    total_conflicts: number
    high_risk_count: number
    overall_compliance_score: number
    pending_deadlines: number
  }
  risk_distribution: Record<string, number>
  compliance_areas: Record<string, number>
  conflict_overview: Array<{
    month: string
    conflicts: number
    resolved: number
  }>
  recent_activity: Array<{
    id: string
    type: string
    title: string
    description: string
    timestamp: string
    severity?: string
  }>
  priority_findings: Array<{
    id: string
    title: string
    description?: string
    finding_type: string
    status: string
    priority: string
    risk_score?: number
    conflict_confidence?: number
    legal_domain?: string
    affected_document_count?: number
    created_at?: string
  }>
}

export interface DocumentListItem {
  id: string
  filename: string
  title: string
  document_type: string
  status: string
  processing_status?: string
  page_count: number
  created_at: string
  updated_at?: string
  clause_count: number
  provision_count: number
  parties?: string[]
  jurisdictions?: string[]
  effective_date?: string | null
  expiry_date?: string | null
  critical_systems_affected?: string[]
  data_categories?: string[]
  file_hash?: string
  metadata_json?: Record<string, unknown> | null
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
  review_reason?: string | null
  status?: string
  jurisdiction?: string | null
}

export interface DocumentDetail {
  id: string
  filename: string
  title: string
  document_type: string
  status: string
  processing_status?: string
  source_text: string
  page_count: number
  created_at?: string
  updated_at?: string
  file_hash?: string
  parties?: string[]
  jurisdictions?: string[]
  effective_date?: string | null
  expiry_date?: string | null
  critical_systems_affected?: string[]
  data_categories?: string[]
  metadata_json?: Record<string, unknown> | null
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
  clause_id?: string
  section?: string
  page?: number | null
  deadline?: string
  confidence?: number
}

export interface Finding {
  id: string
  title: string
  description: string
  severity: string
  priority: string
  status: string
  finding_type: string
  legal_domain?: string
  applicable_it_requirement?: string
  document_ids: string[]
  affected_document_count?: number
  affected_systems?: string[]
  affected_customers_count?: number
  evidence: FindingEvidence[]
  confidence: number
  risk_score?: number
  conflict_confidence?: number
  priority_reason?: string
  created_at: string
}

export interface FindingsResponse {
  items: Finding[]
  total: number
}

export type ProofBundle = BackendProofBundle & {
  severity: string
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
  status?: string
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
  details?: string
}

export interface GraphEdge {
  id?: string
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
  source?: string
  neo4j?: {
    status: string
    connected: boolean
    message?: string
  }
}

export interface CopilotCitation {
  source_id?: string
  document_id?: string
  document: string
  filename?: string
  section?: string
  page?: number | null
  excerpt: string
  kind?: string
  relevance_score?: number
}

export interface CopilotMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  citations: CopilotCitation[]
  reasoning_summary?: string
  suggested_actions?: string[]
  provider?: string
  created_at: string
}

export interface CopilotHistoryResponse {
  items: CopilotMessage[]
}

export interface CopilotResponse {
  response: string
  citations: CopilotCitation[]
  reasoning_summary?: string
  conflict_confidence?: number
  risk_score?: number
  authority?: string
  suggested_actions?: string[]
  provider: string
  evidence_count?: number
  graph_context_used: boolean
  graph_source?: string
  limitations?: string[]
}

export type { ActionItem, AuthorityMechanism, ConflictDetail, EvidenceItem, ReasoningStep, RiskAssessment, VerificationDetail }

async function getAuthHeader(): Promise<string | null> {
  if (typeof window === 'undefined') return null
  try {
    const { auth, isFirebaseConfigured } = await import('@/lib/firebase')
    if (isFirebaseConfigured && auth.currentUser) {
      return `Bearer ${await auth.currentUser.getIdToken()}`
    }
  } catch {
    // Fallback to demo JWT
  }
  if (process.env.NEXT_PUBLIC_DEMO_MODE !== 'false') {
    const token = sessionStorage.getItem('trace_token')
    if (token) return `Bearer ${token}`
  }
  return null
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  const authHeader = await getAuthHeader()
  if (authHeader && !headers.has('Authorization')) {
    headers.set('Authorization', authHeader)
  }
  const isFormData = typeof FormData !== 'undefined' && init.body instanceof FormData
  const isUrlEncoded = typeof URLSearchParams !== 'undefined' && init.body instanceof URLSearchParams
  if (!isFormData && !isUrlEncoded && init.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  const res = await fetch(`${API}${path}`, { ...init, headers, cache: 'no-store' })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`)
  }
  return data as T
}

function mapDocumentItem(raw: Record<string, any>): DocumentListItem {
  const meta = (raw.metadata_json || {}) as Record<string, any>
  return {
    id: String(raw.id),
    filename: String(raw.filename || ''),
    title: String(raw.title || raw.filename || 'Untitled document'),
    document_type: String(raw.document_type || 'OTHER'),
    status: String(raw.status || 'ACTIVE'),
    processing_status: String(raw.processing_status || 'READY'),
    page_count: Number(raw.page_count ?? meta.page_count ?? 1),
    created_at: String(raw.created_at || new Date().toISOString()),
    updated_at: raw.updated_at ? String(raw.updated_at) : undefined,
    clause_count: Number(raw.clause_count ?? meta.chunks_created ?? 0),
    provision_count: Number(raw.provision_count ?? meta.obligations_extracted ?? 0),
    parties: Array.isArray(raw.parties) ? raw.parties : undefined,
    jurisdictions: Array.isArray(raw.jurisdictions) ? raw.jurisdictions : undefined,
    effective_date: raw.effective_date ?? null,
    expiry_date: raw.expiry_date ?? null,
    critical_systems_affected: Array.isArray(raw.critical_systems_affected) ? raw.critical_systems_affected : undefined,
    data_categories: Array.isArray(raw.data_categories) ? raw.data_categories : undefined,
    file_hash: raw.file_hash ? String(raw.file_hash) : undefined,
    metadata_json: meta,
  }
}

function mapFindingItem(raw: Record<string, any>): Finding {
  const priority = String(raw.priority || raw.severity || 'MEDIUM').toUpperCase()
  const rawEvidence = Array.isArray(raw.evidence) ? raw.evidence : []
  const docIds = new Set<string>(Array.isArray(raw.document_ids) ? raw.document_ids.map(String) : [])
  const evidence: FindingEvidence[] = rawEvidence.map((item: Record<string, any>) => {
    if (item.source_document_id) docIds.add(String(item.source_document_id))
    if (item.document_id) docIds.add(String(item.document_id))
    return {
      document_id: String(item.source_document_id || item.document_id || ''),
      document: String(item.document || item.evidence_type || 'Source record'),
      text: String(item.content || item.text || ''),
      clause_id: item.clause_id ? String(item.clause_id) : undefined,
      section: item.source_section || item.section || undefined,
      page: item.source_page ?? item.page ?? null,
      deadline: item.deadline ? String(item.deadline) : undefined,
      confidence: typeof item.confidence === 'number' ? item.confidence : undefined,
    }
  })

  const rawConfidence = raw.conflict_confidence ?? raw.confidence ?? 0.85
  const normalizedConfidence = rawConfidence <= 1 ? Math.round(rawConfidence * 100) : Math.round(rawConfidence)

  return {
    id: String(raw.id),
    title: String(raw.title || 'Compliance finding'),
    description: String(raw.description || ''),
    severity: priority,
    priority,
    status: String(raw.status || 'DETECTED'),
    finding_type: String(raw.finding_type || 'CONFLICT'),
    legal_domain: raw.legal_domain ? String(raw.legal_domain) : undefined,
    applicable_it_requirement: raw.applicable_it_requirement ? String(raw.applicable_it_requirement) : undefined,
    document_ids: Array.from(docIds),
    affected_document_count: Number(raw.affected_document_count ?? docIds.size),
    affected_systems: Array.isArray(raw.affected_systems) ? raw.affected_systems : undefined,
    affected_customers_count: typeof raw.affected_customers_count === 'number' ? raw.affected_customers_count : undefined,
    evidence,
    confidence: normalizedConfidence,
    risk_score: typeof raw.risk_score === 'number' ? raw.risk_score : undefined,
    conflict_confidence: typeof raw.conflict_confidence === 'number' ? raw.conflict_confidence : undefined,
    priority_reason: raw.priority_reason ? String(raw.priority_reason) : undefined,
    created_at: String(raw.created_at || new Date().toISOString()),
  }
}

export const api = {
  request,

  me: () => request<UserProfile>('/auth/me'),

  dashboard: () => request<DashboardOverview>('/dashboard/overview'),

  resetDemo: () => request<{ status: string }>('/dashboard/demo/reset', { method: 'POST' }),

  documents: async (): Promise<DocumentListResponse> => {
    const res = await request<{ items: Record<string, any>[]; total: number }>('/documents?limit=100')
    return {
      items: (res.items || []).map(mapDocumentItem),
      total: res.total ?? (res.items || []).length,
    }
  },

  document: async (id: string): Promise<DocumentDetail> => {
    const [doc, chunks, obligations] = await Promise.all([
      request<Record<string, any>>(`/documents/${id}`),
      request<Record<string, any>[]>(`/documents/${id}/chunks`).catch(() => []),
      request<Record<string, any>[]>(`/documents/${id}/obligations`).catch(() => []),
    ])
    const base = mapDocumentItem(doc)
    const clauses: DocumentClause[] = (Array.isArray(chunks) ? chunks : []).map((chunk, idx) => ({
      id: String(chunk.id ?? `chunk-${idx}`),
      reference: chunk.section_id ? String(chunk.section_id) : `Section ${idx + 1}`,
      heading: chunk.section_id ? String(chunk.section_id) : null,
      text: String(chunk.content || ''),
      page: typeof chunk.page_number === 'number' ? chunk.page_number : null,
      type: 'CHUNK',
      parent_clause_id: null,
    }))
    const provisions: DocumentProvision[] = (Array.isArray(obligations) ? obligations : []).map((ob, idx) => {
      const firstDeadline = Array.isArray(ob.deadlines) && ob.deadlines.length > 0 ? ob.deadlines[0] : null
      return {
        id: String(ob.id ?? `ob-${idx}`),
        modality: ob.requires_review ? 'REVIEW' : 'MUST',
        actor: ob.actor ? String(ob.actor) : null,
        action: String(ob.action || ''),
        recipient: ob.recipient ? String(ob.recipient) : null,
        trigger: ob.trigger_event ? String(ob.trigger_event) : null,
        condition: ob.condition_text ? String(ob.condition_text) : null,
        exception: ob.exception_text ? String(ob.exception_text) : null,
        deadline: ob.deadline_text ? String(ob.deadline_text) : null,
        deadline_date: firstDeadline?.calculated_date || firstDeadline?.absolute_date || null,
        source_text: String(ob.source_text || ''),
        confidence: typeof ob.confidence === 'number' ? ob.confidence : 0.85,
        review_required: Boolean(ob.requires_review),
        review_reason: ob.review_reason ? String(ob.review_reason) : null,
        status: ob.status ? String(ob.status) : undefined,
        jurisdiction: ob.jurisdiction ? String(ob.jurisdiction) : null,
      }
    })
    const sourceText = clauses.map(c => c.text).filter(Boolean).join('\n\n')
    return {
      ...base,
      source_text: String(doc.source_text || sourceText),
      clauses,
      provisions,
    }
  },

  upload: async (files: File[]): Promise<UploadResponse> => {
    const documents: UploadDocumentResult[] = []
    const errors: Array<{ filename: string; error: string }> = []

    const { auth, isFirebaseConfigured, uploadDocumentToStorage } = await import('@/lib/firebase')
    const useFirebase = isFirebaseConfigured && Boolean(auth.currentUser)

    for (const file of files) {
      try {
        if (file.size > 25 * 1024 * 1024) {
          throw new Error('Documents must be smaller than 25 MB.')
        }
        let uploaded: Record<string, any>
        if (useFirebase && auth.currentUser) {
          const filename = file.name.replace(/[^A-Za-z0-9._ -]/g, '_').slice(0, 180) || 'uploaded-document'
          const storagePath = `documents/${auth.currentUser.uid}/${crypto.randomUUID()}/${filename}`
          const ext = filename.slice(filename.lastIndexOf('.')).toLowerCase()
          const contentType = file.type || ({
            '.pdf': 'application/pdf',
            '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            '.txt': 'text/plain',
            '.md': 'text/markdown',
            '.html': 'text/html',
          } as Record<string, string>)[ext] || 'application/octet-stream'
          await uploadDocumentToStorage(file, storagePath, contentType)
          uploaded = await request<Record<string, any>>('/documents/upload/storage', {
            method: 'POST',
            body: JSON.stringify({ storage_path: storagePath, filename, content_type: contentType }),
          })
        } else {
          const form = new FormData()
          form.append('file', file)
          uploaded = await request<Record<string, any>>('/documents/upload', {
            method: 'POST',
            body: form,
          })
        }
        documents.push({
          id: String(uploaded.id),
          filename: String(uploaded.filename || file.name),
          title: String(uploaded.title || file.name),
          status: String(uploaded.processing_status || uploaded.status || 'READY'),
          duplicate: false,
          document_type: String(uploaded.document_type || 'OTHER'),
        })
      } catch (err: unknown) {
        errors.push({
          filename: file.name,
          error: err instanceof Error ? err.message : 'Upload failed',
        })
      }
    }

    return {
      processed: documents.length,
      duplicates: 0,
      documents,
      errors,
    }
  },

  findings: async (): Promise<FindingsResponse> => {
    const res = await request<{ items: Record<string, any>[]; total: number }>('/findings?limit=100')
    return {
      items: (res.items || []).map(mapFindingItem),
      total: res.total ?? (res.items || []).length,
    }
  },

  finding: async (id: string): Promise<ProofBundle> => {
    const res = await request<BackendProofBundle>(`/findings/${id}`)
    return {
      ...res,
      severity: String(res.priority || 'MEDIUM').toUpperCase(),
    }
  },

  updateFinding: (id: string, status: string) =>
    request<{ id: string; status: string }>(`/findings/${id}/status?status=${encodeURIComponent(status)}`, {
      method: 'PATCH',
    }),

  deadlines: async (): Promise<DeadlinesResponse> => {
    const docsRes = await api.documents()
    const obLists = await Promise.all(
      docsRes.items.map(async (doc) => {
        const obligations = await request<Record<string, any>[]>(`/documents/${doc.id}/obligations`).catch(() => [])
        return { doc, obligations: Array.isArray(obligations) ? obligations : [] }
      }),
    )

    const items: Deadline[] = []
    for (const { doc, obligations } of obLists) {
      for (const ob of obligations) {
        const firstDeadline = Array.isArray(ob.deadlines) && ob.deadlines.length > 0 ? ob.deadlines[0] : null
        const calculatedDate = firstDeadline?.calculated_date || firstDeadline?.absolute_date || null
        items.push({
          id: String(ob.id),
          document_id: doc.id,
          document: doc.title,
          filename: doc.filename,
          section: String(ob.source_section || 'General'),
          actor: ob.actor ? String(ob.actor) : null,
          action: String(ob.action || ''),
          deadline: String(ob.deadline_text || (ob.deadline_days ? `${ob.deadline_days} days` : 'Ongoing')),
          deadline_date: calculatedDate ? String(calculatedDate) : null,
          source_text: String(ob.source_text || ''),
          confidence: typeof ob.confidence === 'number' ? ob.confidence : 0.85,
          review_required: Boolean(ob.requires_review),
          status: ob.status ? String(ob.status) : undefined,
        })
      }
    }

    return { items, total: items.length }
  },

  graph: async (params: { findingId?: string; documentId?: string } = {}): Promise<GraphResponse> => {
    const query = new URLSearchParams()
    if (params.findingId) query.set('finding_id', params.findingId)
    if (params.documentId) query.set('document_id', params.documentId)
    const res = await request<Record<string, any>>(`/graph${query.toString() ? `?${query.toString()}` : ''}`)
    return {
      nodes: Array.isArray(res.nodes) ? res.nodes : [],
      edges: Array.isArray(res.edges) ? res.edges : [],
      storage: String(res.source || res.storage || 'TRACE workspace'),
      source: res.source ? String(res.source) : undefined,
      neo4j: res.neo4j,
    }
  },

  ask: (message: string, context?: Record<string, unknown>) =>
    request<CopilotResponse>('/copilot/message', {
      method: 'POST',
      body: JSON.stringify({ message, context }),
    }),

  history: async (): Promise<CopilotHistoryResponse> => {
    const res = await request<CopilotHistoryResponse | CopilotMessage[]>('/copilot/history').catch(() => [])
    if (Array.isArray(res)) return { items: res }
    return { items: Array.isArray(res?.items) ? res.items : [] }
  },

  copilotStatus: () => request<Record<string, any>>('/copilot/status'),

  firebaseStatus: () => request<{ firebase_connected: boolean; features: Record<string, boolean> }>('/firebase/status'),
}
