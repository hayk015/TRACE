'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import Link from 'next/link'
import { useParams } from 'next/navigation'
import { ArrowLeft } from 'lucide-react'
import { api, type DocumentDetail, type Finding } from '@/lib/api'
import { ClauseComparison, EmptyState, ErrorState, Exhibit, PageHeader, SeverityBadge, Skeleton, Tabs, type Clause } from '@/components/ui/shared'
import { CountUp } from '@/components/ui/motion'
import { humanize } from '@/lib/utils'

type EvidenceView = Finding['evidence'][number] & {
  clause?: DocumentDetail['clauses'][number]
}

export default function FindingDetail() {
  const { id } = useParams<{ id: string }>()
  const [finding, setFinding] = useState<Finding | null>(null)
  const [documents, setDocuments] = useState<Record<string, DocumentDetail>>({})
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [sourceError, setSourceError] = useState('')
  const [activeTab, setActiveTab] = useState('evidence')

  const load = useCallback(async () => {
    setLoading(true)
    setError('')
    setSourceError('')
    try {
      const result = await api.findings()
      const record = result.items.find(item => item.id === id) ?? null
      setFinding(record)
      setDocuments({})
      if (!record) return

      const documentIds = [...new Set(record.evidence.map(item => item.document_id))]
      const results = await Promise.allSettled(documentIds.map(documentId => api.document(documentId)))
      const loadedDocuments: Record<string, DocumentDetail> = {}
      results.forEach((documentResult, index) => {
        if (documentResult.status === 'fulfilled') {
          loadedDocuments[documentIds[index]] = documentResult.value
        } else {
          setSourceError('Some source documents could not be loaded. Quotes shown below are from the finding evidence record.')
        }
      })
      setDocuments(loadedDocuments)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load finding')
    } finally {
      setLoading(false)
    }
  }, [id])

  useEffect(() => { void load() }, [load])

  const evidence: EvidenceView[] = useMemo(() => (finding?.evidence ?? []).map(item => {
    const document = documents[item.document_id]
    const clause = document?.clauses.find(candidate => {
      const text = item.text.trim()
      return text.length > 0 && (candidate.text.trim() === text || candidate.text.includes(text))
    })
    return { ...item, clause }
  }), [documents, finding])

  async function updateStatus(status: string) {
    if (!finding) return
    try {
      const result = await api.updateFinding(finding.id, status)
      setFinding(current => current ? { ...current, status: result.status } : current)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to update finding')
    }
  }

  if (loading) return <Skeleton rows={4} />
  if (error) return <ErrorState message={error} onRetry={() => void load()} />
  if (!finding) return <EmptyState title="Finding not found" description="This record may have been removed." action={<Link href="/findings" className="btn btn-primary">Return to findings</Link>} />

  const tabs = [
    { id: 'evidence', label: 'Evidence' },
    { id: 'risk-factors', label: 'Risk Factors' },
    { id: 'what-if', label: 'What-If' },
  ]
  const clauses: Clause[] = evidence.map(item => ({
    title: item.document,
    source: item.document,
    section: item.clause?.reference ?? item.clause?.heading ?? undefined,
    page: item.clause?.page,
    text: item.text,
    highlight: item.deadline,
    href: `/documents/${item.document_id}${item.clause ? `#${item.clause.id}` : ''}`,
    linkLabel: 'Open source document',
  }))
  const confidence = Math.round(finding.confidence * 100)

  return (
    <div className="stagger space-y-6">
      <Link href="/findings" className="group inline-flex items-center gap-2 rounded text-sm font-medium text-secondary hover:text-ink">
        <ArrowLeft size={16} aria-hidden="true" className="transition-transform duration-300 group-hover:-translate-x-1" />Findings
      </Link>
      <PageHeader
        title={finding.title}
        description={`Finding ID: ${finding.id}`}
        action={(
          <label className="flex items-center gap-3 text-sm text-secondary">
            Status
            <select
              aria-label="Update finding status"
              value={finding.status}
              onChange={event => void updateStatus(event.target.value)}
              className="field min-w-36"
            >
              <option value="OPEN">Open</option>
              <option value="IN_REVIEW">In review</option>
              <option value="RESOLVED">Resolved</option>
              <option value="DISMISSED">Dismissed</option>
            </select>
          </label>
        )}
      />
      <div className="flex flex-wrap items-center gap-3">
        <SeverityBadge severity={finding.severity} />
        <span className="text-sm text-secondary">{humanize(finding.finding_type)}</span>
        <span className="text-sm text-secondary">{confidence}% confidence</span>
      </div>
      <Tabs tabs={tabs} activeTab={activeTab} onChange={setActiveTab} ariaLabel="Finding detail sections" />

      <section key={activeTab} role="tabpanel" tabIndex={0} aria-labelledby={`tab-${activeTab}`} className="animate-rise space-y-5 rounded-lg">
        {activeTab === 'evidence' && (
          <>
            <h2 className="section-title">Source evidence</h2>
            {sourceError && <p role="status" className="text-sm text-high">{sourceError}</p>}
            {clauses.length >= 2 ? (
              <>
                <ClauseComparison left={clauses[0]} right={clauses[1]} gap={finding.description} />
                {clauses.length > 2 && (
                  <div className="grid gap-4 lg:grid-cols-2">
                    {clauses.slice(2).map((clause, index) => <Exhibit key={`${clause.source}-${index}`} clause={clause} />)}
                  </div>
                )}
              </>
            ) : clauses.length ? (
              <div className="space-y-4">
                <Exhibit clause={clauses[0]} />
                <p className="max-w-3xl text-[15px] text-secondary">{finding.description}</p>
              </div>
            ) : <EmptyState title="No source evidence available" description="This finding record has no source clauses to display." />}
          </>
        )}

        {activeTab === 'risk-factors' && (
          <div className="space-y-5">
            <h2 className="section-title">Risk Factors</h2>
            <section className="panel p-6">
              <div className="flex items-end justify-between gap-3">
                <span className="text-sm text-secondary">Backend confidence</span>
                <span className="font-display text-5xl leading-none tabular-nums"><CountUp value={confidence} />%</span>
              </div>
              <div className="mt-5 h-3 overflow-hidden rounded-full bg-stone">
                <div className="animate-grow-x h-full rounded-full bg-gradient-to-r from-sand to-ink" style={{ width: `${Math.min(100, Math.max(0, finding.confidence * 100))}%` }} />
              </div>
              <p className="mt-4 text-sm text-secondary">Confidence is not a risk score. A factor breakdown is not available yet.</p>
            </section>
            <details className="panel group p-6">
              <summary className="cursor-pointer rounded font-semibold">Assessment reasoning</summary>
              <p className="animate-rise mt-4 max-w-3xl text-[15px] leading-7 text-secondary">{finding.description}</p>
            </details>
          </div>
        )}

        {activeTab === 'what-if' && (
          <div className="space-y-4">
            <h2 className="section-title">What-If</h2>
            <EmptyState title="Scenario analysis is not available yet" description="Modelled impact results will appear here once the service provides them." />
          </div>
        )}
      </section>
    </div>
  )
}
