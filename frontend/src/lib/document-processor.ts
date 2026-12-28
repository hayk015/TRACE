import crypto from "node:crypto";
import zlib from "node:zlib";

export interface RuntimeChunk {
  id: string;
  chunk_index: number;
  content: string;
  page_number: number | null;
  start_char: number;
  end_char: number;
  section_id: string | null;
}

export interface RuntimeObligation {
  id: string;
  actor: string | null;
  action: string;
  object_description: string;
  recipient: string | null;
  trigger_event: string | null;
  condition_text: string | null;
  exception_text: string | null;
  deadline_text: string | null;
  deadline_days: number | null;
  source_text: string;
  source_page: number | null;
  source_section: string | null;
  confidence: number;
  requires_review: boolean;
  review_reason: string | null;
  status: string;
}

export interface RuntimeDocumentRecord {
  id: string;
  reference: string;
  title: string;
  filename: string;
  document_type: string;
  status: string;
  processing_status: string;
  source_connector: string;
  file_hash: string;
  page_count: number;
  clause_count: number;
  provision_count: number;
  created_at: string;
  updated_at: string;
  source_text: string;
  chunks: RuntimeChunk[];
  obligations: RuntimeObligation[];
  metadata_json: Record<string, unknown>;
}

export interface RuntimeFindingRecord {
  id: string;
  reference: string;
  finding_type: string;
  title: string;
  description: string;
  priority: string;
  severity: string;
  risk_score: number;
  legal_domain: string;
  applicable_it_requirement: string;
  status: string;
  conflict_confidence: number;
  priority_reason: string;
  affected_document_count: number;
  affected_systems: string[];
  affected_customers_count: number;
  document_ids: string[];
  evidence: Array<{
    document_id: string;
    document: string;
    text: string;
    section?: string;
    page?: number | null;
    confidence?: number;
  }>;
  created_at: string;
}

interface RuntimeStoreState {
  documents: Map<string, RuntimeDocumentRecord>;
  findings: Map<string, RuntimeFindingRecord>;
}

const globalForTrace = globalThis as typeof globalThis & {
  __traceRuntimeStore?: RuntimeStoreState;
};

function getStore(): RuntimeStoreState {
  if (!globalForTrace.__traceRuntimeStore) {
    globalForTrace.__traceRuntimeStore = {
      documents: new Map(),
      findings: new Map(),
    };
  }
  return globalForTrace.__traceRuntimeStore;
}

export function safeFilename(filename: string | null | undefined): string {
  const base = (filename || "uploaded-document").split(/[\\/]/).pop() || "uploaded-document";
  return base.replace(/[^A-Za-z0-9._ -]/g, "_").slice(0, 180) || "uploaded-document";
}

export function inferDocumentType(filename: string): string {
  const lower = filename.toLowerCase();
  if (
    ["regulation", "cert", "trai", "dpdp", "circular", "gazette"].some((w) => lower.includes(w)) ||
    /(^|[_ -])act([_. -]|$)/.test(lower)
  ) {
    return "REGULATION";
  }
  if (["policy", "playbook", "security"].some((w) => lower.includes(w))) {
    return "SECURITY_POLICY";
  }
  if (["vendor", "supplier"].some((w) => lower.includes(w))) {
    return "VENDOR_AGREEMENT";
  }
  return "OTHER";
}

function decodeXmlEntities(input: string): string {
  return input
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&nbsp;/g, " ");
}

function extractTextFromHtml(html: string): string {
  return decodeXmlEntities(
    html
      .replace(/<script[\s\S]*?<\/script>/gi, " ")
      .replace(/<style[\s\S]*?<\/style>/gi, " ")
      .replace(/<\/(p|div|li|h[1-6]|tr|br)>/gi, "\n")
      .replace(/<br\s*\/?>/gi, "\n")
      .replace(/<[^>]+>/g, " ")
  )
    .replace(/[ \t]+/g, " ")
    .replace(/\n\s*\n+/g, "\n\n")
    .trim();
}

function extractDocxXml(buffer: Buffer): string | null {
  // Scan ZIP local file headers (PK\x03\x04) for word/document.xml
  let offset = 0;
  while (offset + 30 <= buffer.length) {
    if (buffer.readUInt32LE(offset) !== 0x04034b50) {
      const nextSig = buffer.indexOf(Buffer.from([0x50, 0x4b, 0x03, 0x04]), offset + 1);
      if (nextSig === -1) break;
      offset = nextSig;
      continue;
    }

    const compressionMethod = buffer.readUInt16LE(offset + 8);
    const compressedSize = buffer.readUInt32LE(offset + 18);
    const fileNameLength = buffer.readUInt16LE(offset + 26);
    const extraFieldLength = buffer.readUInt16LE(offset + 28);
    const nameStart = offset + 30;
    const dataStart = nameStart + fileNameLength + extraFieldLength;
    if (dataStart > buffer.length) break;

    const entryName = buffer.subarray(nameStart, nameStart + fileNameLength).toString("utf8");
    const dataEnd = compressedSize > 0 ? Math.min(dataStart + compressedSize, buffer.length) : buffer.length;

    if (entryName === "word/document.xml") {
      const slice = buffer.subarray(dataStart, dataEnd);
      try {
        const xmlBuf = compressionMethod === 8 ? zlib.inflateRawSync(slice) : slice;
        return xmlBuf.toString("utf8");
      } catch {
        return null;
      }
    }

    offset = compressedSize > 0 ? dataEnd : dataStart + 1;
  }
  return null;
}

function extractTextFromPdfBuffer(buffer: Buffer): string {
  const raw = buffer.toString("latin1");
  const chunks: string[] = [];

  const extractPdfStringOps = (source: string) => {
    const btMatches = source.matchAll(/BT([\s\S]*?)ET/g);
    for (const match of btMatches) {
      const block = match[1];
      const strMatches = block.matchAll(/\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj|\[([^\]]*)\]\s*TJ/g);
      for (const sm of strMatches) {
        if (sm[1]) {
          chunks.push(
            sm[1]
              .replace(/\\n/g, "\n")
              .replace(/\\r/g, " ")
              .replace(/\\t/g, " ")
              .replace(/\\([()\\])/g, "$1")
          );
        } else if (sm[2]) {
          const inner = [...sm[2].matchAll(/\(([^()\\]*(?:\\.[^()\\]*)*)\)/g)]
            .map((m) => m[1].replace(/\\([()\\])/g, "$1"))
            .join("");
          if (inner) chunks.push(inner);
        }
      }
    }
  };

  // 1. Check uncompressed content streams
  extractPdfStringOps(raw);

  // 2. Check FlateDecode streams
  const streamMatches = raw.matchAll(/stream\r?\n([\s\S]*?)\r?\nendstream/g);
  for (const sm of streamMatches) {
    const streamStart = (sm.index ?? 0) + sm[0].indexOf(sm[1]);
    const streamBuf = buffer.subarray(streamStart, streamStart + sm[1].length);
    try {
      const inflated = zlib.inflateSync(streamBuf).toString("latin1");
      extractPdfStringOps(inflated);
    } catch {
      // Not a zlib stream or uses predictor/other encoding; skip
    }
  }

  const combined = chunks.join(" ").replace(/\s+/g, " ").trim();
  if (combined.length >= 20) return combined;

  // Fallback: extract printable text runs if PDF uses custom encoding
  const asciiRuns = raw.match(/[A-Za-z0-9 ,.;:()'"/-]{24,}/g) || [];
  const filtered = asciiRuns.filter(
    (line) => !/^(obj|endobj|stream|endstream|xref|trailer|startxref|FlateDecode|Type|Font|Filter)/.test(line.trim())
  );
  return filtered.slice(0, 80).join("\n").trim();
}

export function extractTextFromBuffer(buffer: Buffer, filename: string): string {
  const lower = filename.toLowerCase();
  const ext = lower.includes(".") ? lower.slice(lower.lastIndexOf(".")) : "";

  if (ext === ".docx") {
    const xml = extractDocxXml(buffer);
    if (xml) {
      const text = decodeXmlEntities(
        xml
          .replace(/<\/w:p>/g, "\n")
          .replace(/<w:tab\/>/g, " ")
          .replace(/<[^>]+>/g, "")
      )
        .replace(/[ \t]+/g, " ")
        .replace(/\n\s*\n+/g, "\n\n")
        .trim();
      if (text) return text;
    }
    return `Uploaded DOCX document: ${filename} (${buffer.length} bytes).`;
  }

  if (ext === ".pdf") {
    const text = extractTextFromPdfBuffer(buffer);
    if (text) return text;
    return `Uploaded PDF document: ${filename} (${buffer.length} bytes). Text extraction yielded no plain-text streams; ready for analyst review.`;
  }

  const decoded = buffer.toString("utf-8").trim();
  if (ext === ".html" || ext === ".htm") {
    const text = extractTextFromHtml(decoded);
    if (text) return text;
  }

  if (!decoded) {
    throw new Error("Document contains no extractable text");
  }
  return decoded;
}

export function chunkText(text: string, maxChars = 1200): RuntimeChunk[] {
  if (!text.trim()) return [];
  const chunks: RuntimeChunk[] = [];
  for (let i = 0; i < text.length; i += maxChars) {
    const content = text.slice(i, i + maxChars).trim();
    if (!content) continue;
    const pageMatch = content.match(/\[Page\s+(\d+)\]/i);
    chunks.push({
      id: `chunk-${chunks.length}`,
      chunk_index: chunks.length,
      content,
      page_number: pageMatch ? Number(pageMatch[1]) : 1,
      start_char: i,
      end_char: i + content.length,
      section_id: `Section ${chunks.length + 1}`,
    });
  }
  return chunks;
}

export function extractObligationCandidates(text: string): RuntimeObligation[] {
  if (!text.trim()) return [];
  const sentences = text.split(/(?<=[.!?])\s+|\n+/);
  const keywords = ["shall", "must", "required", "within", "retain", "notify", "report", "maintain", "ensure"];
  const obligations: RuntimeObligation[] = [];

  for (const sentence of sentences) {
    const clean = sentence.replace(/\s+/g, " ").trim();
    if (clean.length < 20 || !keywords.some((kw) => clean.toLowerCase().includes(kw))) {
      continue;
    }
    const deadlineMatch = clean.match(/within\s+(\d+(?:\.\d+)?)\s*(hours|hour|days|day)/i);
    let deadlineDays: number | null = null;
    let deadlineText: string | null = null;
    if (deadlineMatch) {
      const value = Number(deadlineMatch[1]);
      const unit = deadlineMatch[2].toLowerCase();
      deadlineDays = unit.includes("hour") ? Math.round(value / 24) : Math.round(value);
      deadlineText = deadlineMatch[0];
    }

    obligations.push({
      id: crypto.randomUUID(),
      actor: "Organization / responsible party",
      action: clean,
      object_description: clean,
      recipient: null,
      trigger_event: "When the stated condition occurs",
      condition_text: null,
      exception_text: null,
      deadline_text: deadlineText,
      deadline_days: deadlineDays,
      source_text: clean,
      source_page: 1,
      source_section: "Extracted clause",
      confidence: deadlineText ? 0.78 : 0.65,
      requires_review: true,
      review_reason: "Extracted by TRACE ingestion rules; verify against source clause.",
      status: "REQUIRES_REVIEW",
    });
  }

  return obligations;
}

export function processAndStoreDocument(
  rawFilename: string,
  buffer: Buffer,
  contentType?: string | null,
  sourceConnector = "MANUAL_UPLOAD"
): RuntimeDocumentRecord {
  const filename = safeFilename(rawFilename);
  const text = extractTextFromBuffer(buffer, filename);
  const chunks = chunkText(text);
  const obligations = extractObligationCandidates(text);
  const digest = crypto.createHash("sha256").update(buffer).digest("hex");
  const id = crypto.randomUUID();
  const now = new Date().toISOString();
  const title = (filename.includes(".") ? filename.slice(0, filename.lastIndexOf(".")) : filename).replace(/_/g, " ");
  const pageCount = Math.max(1, new Set(chunks.map((c) => c.page_number).filter(Boolean)).size);

  const record: RuntimeDocumentRecord = {
    id,
    reference: id,
    title,
    filename,
    document_type: inferDocumentType(filename),
    status: "ACTIVE",
    processing_status: "READY",
    source_connector: sourceConnector,
    file_hash: digest,
    page_count: pageCount,
    clause_count: chunks.length,
    provision_count: obligations.length,
    created_at: now,
    updated_at: now,
    source_text: text,
    chunks,
    obligations,
    metadata_json: {
      source_type: sourceConnector,
      processing_stage: "ready",
      content_type: contentType || "application/octet-stream",
      chunks_created: chunks.length,
      obligations_extracted: obligations.length,
      page_count: pageCount,
    },
  };

  const store = getStore();
  store.documents.set(id, record);

  if (text || obligations.length > 0) {
    const combinedLower = `${filename} ${text}`.toLowerCase();
    const relevant = ["incident", "breach", "security", "notify", "personal data", "retention", "hours"].some((w) =>
      combinedLower.includes(w)
    );
    const priority = relevant ? "HIGH" : "MEDIUM";
    const riskScore = relevant ? 71.0 : 52.0;
    const confidence = relevant ? 82.0 : 68.0;
    const findingId = crypto.randomUUID();
    const excerpt = text.replace(/\s+/g, " ").trim().slice(0, 420) || `TRACE analyzed ${filename}.`;

    store.findings.set(findingId, {
      id: findingId,
      reference: findingId,
      finding_type: relevant ? "CONFLICT" : "GAP",
      title: `Review required: ${title}`,
      description: `TRACE extracted ${obligations.length} obligation(s) from ${filename} and created an evidence-backed review item.`,
      priority,
      severity: priority,
      risk_score: riskScore,
      legal_domain: relevant ? "CYBERSECURITY" : "DATA_PROTECTION",
      applicable_it_requirement: "CERT-In Cyber Security Directions 2022 / DPDP Act 2023",
      status: "DETECTED",
      conflict_confidence: confidence,
      priority_reason: "Generated from source evidence and deterministic review rules.",
      affected_document_count: 1,
      affected_systems: ["uploaded-document-scope"],
      affected_customers_count: 0,
      document_ids: [id],
      evidence: [
        {
          document_id: id,
          document: filename,
          text: excerpt,
          section: "Extracted source text",
          page: 1,
          confidence: confidence / 100,
        },
      ],
      created_at: now,
    });
  }

  return record;
}

export function listUploadedDocuments(): RuntimeDocumentRecord[] {
  return Array.from(getStore().documents.values()).sort((a, b) => b.created_at.localeCompare(a.created_at));
}

export function getUploadedDocument(id: string): RuntimeDocumentRecord | undefined {
  return getStore().documents.get(id);
}

export function listUploadedFindings(): RuntimeFindingRecord[] {
  return Array.from(getStore().findings.values()).sort((a, b) => b.created_at.localeCompare(a.created_at));
}

export function getUploadedFinding(id: string): RuntimeFindingRecord | undefined {
  return getStore().findings.get(id);
}

export function updateUploadedFindingStatus(id: string, status: string): RuntimeFindingRecord | undefined {
  const finding = getStore().findings.get(id);
  if (finding) {
    finding.status = status;
  }
  return finding;
}

export function resetUploadedStore(): void {
  const store = getStore();
  store.documents.clear();
  store.findings.clear();
}
