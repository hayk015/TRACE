'use client'

import { useCallback, useEffect, useState } from 'react'
import Link from 'next/link'
import { useParams } from 'next/navigation'
import { ArrowLeft } from 'lucide-react'
import { api, type DocumentDetail } from '@/lib/api'
import { EmptyState, ErrorState, PageHeader, Skeleton, StatusBadge, Tabs } from '@/components/ui/shared'
import { humanize } from '@/lib/utils'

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
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [activeTab, setActiveTab] = useState('summary')

  const load = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      setDocument(await api.document(id))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load document')
    } finally {
      setLoading(false)
    }
  }, [id])

  useEffect(() => { void load() }, [load])

  // Clauses arrive after navigation, so scroll to a linked clause once they exist.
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
    { id: 'version-changes', label: 'Version Changes' },
  ]
  const status = processingLabel(document.status)
  const isProcessing = status === 'Processing'

  return (
    <div className="stagger space-y-6">
      <Link href="/documents" className="group inline-flex items-center gap-2 rounded text-sm font-medium text-secondary hover:text-ink">
        <ArrowLeft size={16} aria-hidden="true" className="transition-transform duration-300 group-hover:-translate-x-1" />Documents
      </Link>
      <PageHeader title={document.title} description={document.filename} />
      <div className="flex flex-wrap items-center gap-3">
        <span className="rounded-full bg-stone px-3 py-1 text-xs font-semibold">{humanize(document.document_type)}</span>
        {status !== 'Ready' && <StatusBadge status={status} />}
      </div>
      <Tabs tabs={tabs} activeTab={activeTab} onChange={setActiveTab} ariaLabel="Document sections" />

      <section key={activeTab} role="tabpanel" tabIndex={0} aria-labelledby={`tab-${activeTab}`} className="animate-rise space-y-5 rounded-lg">
        {activeTab === 'summary' && (
          <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_300px]">
            <div className="min-w-0 space-y-5">
              <section className="exhibit px-6 py-2 md:px-10 [--fold:34px]">
                <h2 className="section-title border-b border-[var(--paper-edge)] py-5">Source clauses</h2>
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
              <details id="source-text" className="panel scroll-mt-24 overflow-hidden">
                <summary className="cursor-pointer px-6 py-5 font-semibold transition-colors hover:bg-muted">Original source text</summary>
                <pre className="max-h-[620px] overflow-auto whitespace-pre-wrap border-t border-border p-6 font-mono text-[13px] leading-6">{document.source_text}</pre>
              </details>
            </div>
            <aside className="panel order-first p-6 xl:sticky xl:top-24 xl:order-none">
              <h2 className="section-title">Source file</h2>
              <dl className="mt-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-1">
                <div><dt className="text-sm text-secondary">File name</dt><dd className="mt-1 break-all font-mono text-[13px]">{document.filename}</dd></div>
                <div><dt className="text-sm text-secondary">Pages</dt><dd className="font-display text-3xl">{document.page_count}</dd></div>
                <div><dt className="text-sm text-secondary">Clauses</dt><dd className="font-display text-3xl">{document.clauses.length}</dd></div>
                <div><dt className="text-sm text-secondary">Provisions</dt><dd className="font-display text-3xl">{document.provisions.length}</dd></div>
                {status !== 'Ready' && <div><dt className="text-sm text-secondary">Processing status</dt><dd className="mt-1">{status}</dd></div>}
              </dl>
            </aside>
          </div>
        )}

        {activeTab === 'policy-match' && (
          <div className="space-y-4">
            <h2 className="section-title">Policy Match</h2>
            {isProcessing && (
              <div role="status" aria-label="Document processing" className="h-1 overflow-hidden rounded-full bg-muted">
                <div className="progress-indeterminate h-full w-1/3 rounded-full bg-ink" />
              </div>
            )}
            <EmptyState
              title={isProcessing ? 'Document processing' : 'Policy matching is not available yet'}
              description={isProcessing ? 'Policy-match results will appear when processing completes.' : 'Matched policies and clauses will appear here once the service provides them.'}
            />
          </div>
        )}

        {activeTab === 'version-changes' && (
          <div className="space-y-4">
            <h2 className="section-title">Version Changes</h2>
            <EmptyState title="Version comparison is not available yet" description="Added, modified and removed clauses will appear here once version history is provided." />
          </div>
        )}
      </section>
    </div>
  )
}
