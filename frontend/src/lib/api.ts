import {
  User, Document, Finding, DashboardData, RiskDistribution, ConflictOverview,
  ActivityEvent, CopilotResponse, PaginatedResponse, ProofBundle, GraphResponse,
} from '@/types';

export interface CopilotStreamEvent {
  type: 'status' | 'token' | 'citations' | 'metadata' | 'done';
  message?: string;
  content?: string;
  citations?: CopilotResponse['citations'];
  conflict_confidence?: number;
  risk_score?: number;
  authority?: string;
  suggested_actions?: string[];
  graph_context_used?: CopilotResponse['graph_context_used'];
  graph_source?: CopilotResponse['graph_source'];
  graph_references?: CopilotResponse['graph_references'];
  provider?: string;
}

class ApiClient {
  private baseUrl: string;

  constructor() {
    this.baseUrl = process.env.NEXT_PUBLIC_API_URL || '/api/v1';
  }

  private async getHeaders(includeJson = true): Promise<HeadersInit> {
    const headers: HeadersInit = includeJson ? { 'Content-Type': 'application/json' } : {};
    if (typeof window !== 'undefined') {
      try {
        const { auth, isFirebaseConfigured } = await import('@/lib/firebase')
        if (isFirebaseConfigured && auth.currentUser) {
          headers['Authorization'] = `Bearer ${await auth.currentUser.getIdToken()}`
        } else if (process.env.NEXT_PUBLIC_DEMO_MODE !== 'false') {
          const token = localStorage.getItem('trace_token')
          if (token) headers['Authorization'] = `Bearer ${token}`
        }
      } catch {
        if (process.env.NEXT_PUBLIC_DEMO_MODE !== 'false') {
          const token = localStorage.getItem('trace_token')
          if (token) headers['Authorization'] = `Bearer ${token}`
        }
      }
    }
    return headers;
  }

  private async request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
    const isFormData = typeof FormData !== 'undefined' && options.body instanceof FormData;
    const isEncodedForm = typeof URLSearchParams !== 'undefined' && options.body instanceof URLSearchParams;
    const response = await fetch(`${this.baseUrl}${endpoint}`, {
      ...options,
      headers: { ...await this.getHeaders(!isFormData && !isEncodedForm), ...(options.headers || {}) },
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || `TRACE API request failed (${response.status})`);
    }
    return response.json() as Promise<T>;
  }

  async login(credentials: any): Promise<{ user: User; token: string }> {
    const body = new URLSearchParams({ username: credentials.email || credentials.username, password: credentials.password });
    return this.request('/auth/login', { method: 'POST', body });
  }

  async register(data: any): Promise<{ user: User; token: string }> {
    return this.request('/auth/register', { method: 'POST', body: JSON.stringify(data) });
  }

  async getMe(): Promise<User> { return this.request<User>('/auth/me'); }

  async getDocuments(skip = 0, limit = 50): Promise<PaginatedResponse<Document>> {
    return this.request(`/documents?skip=${skip}&limit=${limit}`);
  }

  async getDocument(id: string): Promise<Document> { return this.request(`/documents/${id}`); }

  async uploadDocument(file: File): Promise<Document> {
    if (file.size > 25 * 1024 * 1024) {
      throw new Error('Documents must be smaller than 25 MB.');
    }
    const { auth, isFirebaseConfigured, uploadDocumentToStorage } = await import('@/lib/firebase');
    const user = auth.currentUser;
    if (!isFirebaseConfigured || !user) {
      throw new Error('Sign in with Firebase before uploading a document.');
    }
    const filename = file.name.replace(/[^A-Za-z0-9._ -]/g, '_').slice(0, 180) || 'uploaded-document';
    const storagePath = `documents/${user.uid}/${crypto.randomUUID()}/${filename}`;
    const contentType = file.type || ({
      '.pdf': 'application/pdf',
      '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
      '.txt': 'text/plain',
      '.md': 'text/markdown',
      '.html': 'text/html',
    } as Record<string, string>)[filename.slice(filename.lastIndexOf('.')).toLowerCase()] || 'application/octet-stream';
    await uploadDocumentToStorage(file, storagePath, contentType);
    return this.request('/documents/upload/storage', {
      method: 'POST',
      body: JSON.stringify({ storage_path: storagePath, filename, content_type: contentType }),
    });
  }

  async getFindings(skip = 0, limit = 50): Promise<PaginatedResponse<Finding>> {
    return this.request(`/findings?skip=${skip}&limit=${limit}`);
  }

  async getFinding(id: string): Promise<ProofBundle> { return this.request(`/findings/${id}`); }

  async updateFindingStatus(id: string, status: string): Promise<Finding> {
    return this.request(`/findings/${id}/status?status=${status}`, { method: 'PATCH' });
  }

  async getDashboardOverview(): Promise<DashboardData> { return this.request('/dashboard/overview'); }
  async getDashboardKPIs(): Promise<DashboardData['kpis']> { return this.request('/dashboard/kpis'); }
  async getRiskDistribution(): Promise<RiskDistribution[]> { return this.request('/dashboard/risk-distribution'); }
  async getConflictOverview(): Promise<ConflictOverview[]> { return this.request('/dashboard/conflict-overview'); }
  async getRecentActivity(): Promise<ActivityEvent[]> { return this.request('/dashboard/recent-activity'); }
  async getPriorityFindings(): Promise<Finding[]> { return this.request('/dashboard/priority-findings'); }

  async getGraph(params: { findingId?: string; documentId?: string } = {}): Promise<GraphResponse> {
    const query = new URLSearchParams();
    if (params.findingId) query.set('finding_id', params.findingId);
    if (params.documentId) query.set('document_id', params.documentId);
    return this.request(`/graph${query.toString() ? `?${query.toString()}` : ''}`);
  }

  async sendCopilotMessage(message: string, context?: any): Promise<CopilotResponse> {
    return this.request('/copilot/message', { method: 'POST', body: JSON.stringify({ message, context }) });
  }

  async streamCopilotMessage(message: string, onEvent: (event: CopilotStreamEvent) => void, context?: any): Promise<void> {
    const response = await fetch(`${this.baseUrl}/copilot/stream`, {
      method: 'POST',
      headers: await this.getHeaders(),
      body: JSON.stringify({ message, context }),
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || `TRACE Copilot stream failed (${response.status})`);
    }
    if (!response.body) throw new Error('TRACE Copilot stream returned no body');

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    const consume = (chunk: string) => {
      buffer = (buffer + chunk).replace(/\r\n/g, '\n');
      let boundary = buffer.indexOf('\n\n');
      while (boundary >= 0) {
        const rawEvent = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const data = rawEvent
          .split('\n')
          .filter((line) => line.startsWith('data:'))
          .map((line) => line.slice(5).trim())
          .join('\n');
        if (data) {
          try { onEvent(JSON.parse(data) as CopilotStreamEvent); } catch { /* Ignore incomplete SSE frames. */ }
        }
        boundary = buffer.indexOf('\n\n');
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      consume(decoder.decode(value, { stream: true }));
    }
    consume(decoder.decode());
  }

  async resetDemoWorkspace(): Promise<{ status: string }> {
    return this.request('/dashboard/demo/reset', { method: 'POST' });
  }

  // Firebase Integration Endpoints
  async getFirebaseStatus(): Promise<{ firebase_connected: boolean; features: Record<string, boolean> }> {
    return this.request('/firebase/status');
  }

  async syncFirebaseAuth(idToken: string, fullName?: string, role: string = 'ANALYST') {
    return this.request('/firebase/auth/sync', {
      method: 'POST',
      body: JSON.stringify({ id_token: idToken, full_name: fullName, role }),
    });
  }

  async syncNeo4jGraphToFirebase(snapshotId?: string, reportId?: string) {
    return this.request('/firebase/graph/sync', {
      method: 'POST',
      body: JSON.stringify({ snapshot_id: snapshotId, report_id: reportId }),
    });
  }

  async getLatestGraphFromFirebase(): Promise<GraphResponse> {
    return this.request('/firebase/graph/latest');
  }

  async savePolicyReportToFirebase(report: any) {
    return this.request('/firebase/reports', {
      method: 'POST',
      body: JSON.stringify(report),
    });
  }

  async getPolicyReportsFromFirebase(limit: number = 50) {
    return this.request(`/firebase/reports?limit=${limit}`);
  }
}

export const api = new ApiClient();
