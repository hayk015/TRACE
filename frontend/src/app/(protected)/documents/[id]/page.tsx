'use client'

import { useCallback, useEffect, useState } from 'react'
import Link from 'next/link'
import { useParams } from 'next/navigation'
import { ArrowLeft } from 'lucide-react'
import { api, type DocumentDetail, type Finding } from '@/lib/api'
import { EmptyState, ErrorState, PageHeader, SeverityBadge, Skeleton, StatusBadge, Tabs } from '@/components/ui/shared'
import { formatComplianceDate, humanize } from '@/lib/utils'

function processingLabel(status: string) {
  const normalized = status.toUpperCase()
  if (normalized === 'PROCESSED' || normalized === 'READY') return 'Ready'
  if (normalized === 'PROCESSING') return 'Processing'
  if (normalized === 'FAILED') return 'Failed'
  return status
}

export default function DocumentDetailPage() {
  const { id } = useParams<{ id: string }>()
  const [document, setDocument] = useState<DocumentDetail | null>(null)
  const [findings, setFindings] = useState<Finding[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [activeTab, setActiveTab] = useState('summary')

  const load = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const [docRes, findingsRes] = await Promise.all([
        api.document(id),
        api.findings().catch(() => ({ items: [], total: 0 })),
      ])
      setDocument(docRes)
      setFindings(findingsRes.items)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load document')
    } finally {
      setLoading(false)
    }
  }, [id])

  useEffect(() => { void load() }, [load])

  const loadedId = document?.id
  useEffect(() => {
    const anchor = window.location.hash.slice(1)
    if (!loadedId || !anchor) return
    const target = window.document.getElementById(anchor)
    if (!target) return
    if (target instanceof HTMLDetailsElement) target.open = true
    target.scrollIntoView({ block: 'center' })
    target.style.animation = 'flash 2.4s ease-out'
  }, [loadedId])

  if (loading) return <Skeleton rows={4} />
  if (error) return <ErrorState message={error} onRetry={() => void load()} />
  if (!document) return <EmptyState title="Document not found" description="This record may have been removed." action={<Link href="/documents" className="btn btn-primary">Return to documents</Link>} />

  const tabs = [
    { id: 'summary', label: 'Summary' },
    { id: 'policy-match', label: 'Policy Match' },
    { id: 'version-changes', label: 'Lifecycle & Metadata' },
  ]
  const status = processingLabel(document.processing_status || document.status)
  const isProcessing = status === 'Processing'

  const matchedFindings = findings.filter(
    finding =>
      finding.document_ids.includes(document.id) ||
      finding.evidence.some(ev => ev.document_id === document.id || ev.document.toLowerCase().includes(document.title.toLowerCase())),
  )

  return (
    <div className="stagger space-y-6">
      <Link href="/documents" className="group inline-flex items-center gap-2 rounded text-sm font-medium text-secondary hover:text-ink">
        <ArrowLeft size={16} aria-hidden="true" className="transition-transform duration-300 group-hover:-translate-x-1" />Documents
      </Link>
      <PageHeader title={document.title} description={document.filename} />
      <div className="flex flex-wrap items-center gap-3">
        <span className="rounded-full bg-stone px-3 py-1 text-xs font-semibold">{humanize(document.document_type)}</span>
        <StatusBadge status={document.status} />
        {status !== 'Ready' && <StatusBadge status={status} />}
      </div>
      <Tabs tabs={tabs} activeTab={activeTab} onChange={setActiveTab} ariaLabel="Document sections" />

      <section key={activeTab} role="tabpanel" tabIndex={0} aria-labelledby={`tab-${activeTab}`} className="animate-rise space-y-5 rounded-lg">
        {activeTab === 'summary' && (
          <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_300px]">
            <div className="min-w-0 space-y-5">
              <section className="exhibit px-6 py-2 md:px-10 [--fold:34px]">
                <h2 className="section-title border-b border-[var(--paper-edge)] py-5">Source clauses &amp; chunks</h2>
                {document.clauses.length ? (
                  <div className="divide-y divide-[var(--paper-edge)]">
                    {document.clauses.map(clause => (
                      <article id={clause.id} key={clause.id} className="scroll-mt-24 rounded py-6">
                        <h3 className="flex flex-wrap items-baseline gap-x-3 font-bold">
                          {clause.reference && <span>{clause.reference}</span>}
                          <span>{clause.heading || 'Source clause'}</span>
                        </h3>
                        <p className="mt-1 flex flex-wrap gap-x-3 text-xs text-ink-soft">
                          {clause.page ? <span>Page {clause.page}</span> : null}
                          <span>{humanize(clause.type)}</span>
                        </p>
                        <p className="quote mt-3 max-w-[70ch]">{clause.text}</p>
                      </article>
                    ))}
                  </div>
                ) : <p className="py-10 text-center text-ink-soft">No clauses were extracted from this document.</p>}
              </section>
              {document.source_text && (
                <details id="source-text" className="panel scroll-mt-24 overflow-hidden">
                  <summary className="cursor-pointer px-6 py-5 font-semibold transition-colors hover:bg-muted">Original source text</summary>
                  <pre className="max-h-[620px] overflow-auto whitespace-pre-wrap border-t border-border p-6 font-mono text-[13px] leading-6">{document.source_text}</pre>
                </details>
              )}
            </div>
            <aside className="panel order-first p-6 xl:sticky xl:top-24 xl:order-none">
              <h2 className="section-title">Source file</h2>
              <dl className="mt-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-1">
                <div><dt className="text-sm text-secondary">File name</dt><dd className="mt-1 break-all font-mono text-[13px]">{document.filename}</dd></div>
                <div><dt className="text-sm text-secondary">Pages</dt><dd className="font-display text-3xl">{document.page_count}</dd></div>
                <div><dt className="text-sm text-secondary">Clauses</dt><dd className="font-display text-3xl">{document.clauses.length}</dd></div>
                <div><dt className="text-sm text-secondary">Obligations</dt><dd className="font-display text-3xl">{document.provisions.length}</dd></div>
                {document.jurisdictions && document.jurisdictions.length > 0 && (
                  <div><dt className="text-sm text-secondary">Jurisdictions</dt><dd className="mt-1 text-sm font-medium">{document.jurisdictions.join(', ')}</dd></div>
                )}
                {document.parties && document.parties.length > 0 && (
                  <div><dt className="text-sm text-secondary">Parties</dt><dd className="mt-1 text-sm font-medium">{document.parties.join(', ')}</dd></div>
                )}
              </dl>
            </aside>
          </div>
        )}

        {activeTab === 'policy-match' && (
          <div className="space-y-5">
            {isProcessing && (
              <div role="status" aria-label="Document processing" className="h-1 overflow-hidden rounded-full bg-muted">
                <div className="progress-indeterminate h-full w-1/3 rounded-full bg-ink" />
              </div>
            )}

            <section className="space-y-3">
              <h2 className="section-title">Linked compliance findings ({matchedFindings.length})</h2>
              {matchedFindings.length > 0 ? (
                <div className="grid gap-4">
                  {matchedFindings.map(finding => (
                    <article key={finding.id} className="panel p-5 transition-colors hover:border-control">
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div className="space-y-1">
                          <Link href={`/findings/${finding.id}`} className="font-semibold hover:underline">
                            {finding.title}
                          </Link>
                          <p className="text-sm text-secondary">{finding.description}</p>
                        </div>
                        <div className="flex items-center gap-2">
                          <SeverityBadge severity={finding.severity} />
                          <StatusBadge status={finding.status} />
                        </div>
                      </div>
                    </article>
                  ))}
                </div>
              ) : (
                <EmptyState
                  title="No conflicts or findings linked"
                  description="This document has no open policy conflicts or regulatory gaps detected."
                />
              )}
            </section>

            <section className="space-y-3">
              <h2 className="section-title">Extracted obligations ({document.provisions.length})</h2>
              {document.provisions.length > 0 ? (
                <div className="divide-y divide-border rounded-[var(--radius-panel)] border border-border bg-paper">
                  {document.provisions.map(provision => (
                    <article key={provision.id} className="p-5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <p className="font-semibold">{provision.action}</p>
                        {provision.deadline && (
                          <span className="rounded-full bg-stone px-3 py-1 text-xs font-semibold">
                            {provision.deadline}
                          </span>
                        )}
                      </div>
                      <p className="mt-1 text-xs text-secondary">
                        {provision.actor ? `Actor: ${provision.actor} · ` : ''}
                        Confidence: {Math.round(provision.confidence <= 1 ? provision.confidence * 100 : provision.confidence)}%
                      </p>
                      <blockquote className="exhibit quote mt-3 p-4 !text-sm">{provision.source_text}</blockquote>
                    </article>
                  ))}
                </div>
              ) : (
                <EmptyState title="No obligations extracted" description="No structured obligations were extracted from this document." />
              )}
            </section>
          </div>
        )}

        {activeTab === 'version-changes' && (
          <div className="grid gap-6 lg:grid-cols-2">
            <section className="panel p-6">
              <h2 className="section-title">Lifecycle &amp; provenance</h2>
              <dl className="mt-4 space-y-4">
                <div>
                  <dt className="text-sm text-secondary">Document status</dt>
                  <dd className="mt-1"><StatusBadge status={document.status} /></dd>
                </div>
                <div>
                  <dt className="text-sm text-secondary">Effective date</dt>
                  <dd className="mt-1 font-medium">{document.effective_date ? formatComplianceDate(document.effective_date) : 'Not specified'}</dd>
                </div>
                <div>
                  <dt className="text-sm text-secondary">Expiry date</dt>
                  <dd className="mt-1 font-medium">{document.expiry_date ? formatComplianceDate(document.expiry_date) : 'Not specified'}</dd>
                </div>
                <div>
                  <dt className="text-sm text-secondary">Indexed on</dt>
                  <dd className="mt-1 font-medium">{document.created_at ? formatComplianceDate(document.created_at) : 'Not provided'}</dd>
                </div>
                {document.file_hash && (
                  <div>
                    <dt className="text-sm text-secondary">File SHA-256</dt>
                    <dd className="mt-1 break-all font-mono text-xs text-secondary">{document.file_hash}</dd>
                  </div>
                )}
              </dl>
            </section>

            <section className="panel p-6">
              <h2 className="section-title">Scope &amp; classification</h2>
              <dl className="mt-4 space-y-4">
                <div>
                  <dt className="text-sm text-secondary">Critical systems affected</dt>
                  <dd className="mt-1 text-sm font-medium">
                    {document.critical_systems_affected?.length ? document.critical_systems_affected.join(', ') : 'None tagged'}
                  </dd>
                </div>
                <div>
                  <dt className="text-sm text-secondary">Data categories</dt>
                  <dd className="mt-1 text-sm font-medium">
                    {document.data_categories?.length ? document.data_categories.join(', ') : 'None tagged'}
                  </dd>
                </div>
                <div>
                  <dt className="text-sm text-secondary">Processing state</dt>
                  <dd className="mt-1 text-sm font-medium">{status}</dd>
                </div>
              </dl>
            </section>
          </div>
        )}
      </section>
    </div>
  )
}
