'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import Link from 'next/link'
import { useParams } from 'next/navigation'
import { ArrowLeft, CheckCircle2, ShieldCheck } from 'lucide-react'
import { api, type ProofBundle } from '@/lib/api'
import { ClauseComparison, EmptyState, ErrorState, Exhibit, PageHeader, SeverityBadge, Skeleton, StatusBadge, Tabs, type Clause } from '@/components/ui/shared'
import { CountUp } from '@/components/ui/motion'
import { humanize } from '@/lib/utils'

export default function FindingDetail() {
  const { id } = useParams<{ id: string }>()
  const [finding, setFinding] = useState<ProofBundle | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [activeTab, setActiveTab] = useState('evidence')
  const [selectedActions, setSelectedActions] = useState<Record<string, boolean>>({})

  const load = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const bundle = await api.finding(id)
      setFinding(bundle)
      const initial: Record<string, boolean> = {}
      ;(bundle.actions || []).forEach(action => {
        initial[action.id] = action.status === 'COMPLETED'
      })
      setSelectedActions(initial)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load finding')
    } finally {
      setLoading(false)
    }
  }, [id])

  useEffect(() => { void load() }, [load])

  async function updateStatus(status: string) {
    if (!finding) return
    try {
      const result = await api.updateFinding(finding.id, status)
      setFinding(current => current ? { ...current, status: result.status as ProofBundle['status'] } : current)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to update finding')
    }
  }

  const riskFactors = useMemo(() => {
    const r = finding?.risk_assessment
    if (!r) return []
    return [
      { label: 'Cybersecurity impact', value: r.cybersecurity_impact },
      { label: 'Data privacy impact', value: r.data_privacy_impact },
      { label: 'Legal impact', value: r.legal_impact },
      { label: 'Financial exposure', value: r.financial_exposure },
      { label: 'Operational impact', value: r.operational_impact },
      { label: 'Contractual impact', value: r.contractual_impact },
      { label: 'Deadline urgency', value: r.deadline_urgency },
      { label: 'Affected systems', value: r.affected_systems_score },
      { label: 'Affected customers', value: r.affected_customers_score },
      { label: 'Document scope', value: r.document_scope_score },
      { label: 'Evidence confidence', value: r.evidence_confidence },
    ]
  }, [finding])

  if (loading) return <Skeleton rows={4} />
  if (error) return <ErrorState message={error} onRetry={() => void load()} />
  if (!finding) return <EmptyState title="Finding not found" description="This record may have been removed." action={<Link href="/findings" className="btn btn-primary">Return to findings</Link>} />

  const tabs = [
    { id: 'evidence', label: 'Evidence & Proof' },
    { id: 'risk-factors', label: 'Risk Factors' },
    { id: 'what-if', label: 'What-If Remediation' },
  ]

  const clauses: Clause[] = (finding.evidence || []).map(item => ({
    title: humanize(item.evidence_type),
    source: item.source_section || 'Source record',
    section: item.source_section || undefined,
    page: item.source_page ?? undefined,
    text: item.content,
    href: item.source_document_id ? `/documents/${item.source_document_id}` : '/documents',
    linkLabel: item.source_document_id ? 'Open source document' : 'Browse documents',
  }))

  if (clauses.length < 2 && finding.conflict?.source_text_a && finding.conflict?.source_text_b) {
    clauses.splice(
      0,
      clauses.length,
      {
        title: 'Primary source clause',
        source: 'Source A',
        text: finding.conflict.source_text_a,
        href: '/documents',
        linkLabel: 'Browse documents',
      },
      {
        title: 'Conflicting clause / requirement',
        source: 'Source B',
        text: finding.conflict.source_text_b,
        href: '/documents',
        linkLabel: 'Browse documents',
      },
    )
  }

  const rawConfidence = finding.conflict_confidence ?? finding.conflict?.verification_confidence ?? 0.85
  const confidence = rawConfidence <= 1 ? Math.round(rawConfidence * 100) : Math.round(rawConfidence)
  const baseRisk = Math.round(finding.risk_assessment?.overall_score ?? finding.risk_score ?? 50)
  const totalActions = finding.actions?.length ?? 0
  const checkedActions = Object.values(selectedActions).filter(Boolean).length
  const projectedReduction = totalActions > 0 ? Math.round((checkedActions / totalActions) * Math.min(baseRisk * 0.72, 65)) : 0
  const projectedRisk = Math.max(5, baseRisk - projectedReduction)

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
              <option value="DETECTED">Detected</option>
              <option value="UNDER_REVIEW">Under review</option>
              <option value="CONFIRMED">Confirmed</option>
              <option value="RESOLVED">Resolved</option>
              <option value="DISMISSED">Dismissed</option>
            </select>
          </label>
        )}
      />
      <div className="flex flex-wrap items-center gap-3">
        <SeverityBadge severity={finding.priority} />
        <StatusBadge status={finding.status} />
        <span className="text-sm text-secondary">{humanize(finding.finding_type)}</span>
        {finding.legal_domain && <span className="text-sm text-secondary">· {humanize(finding.legal_domain)}</span>}
        <span className="text-sm text-secondary">· {confidence}% confidence</span>
      </div>
      <Tabs tabs={tabs} activeTab={activeTab} onChange={setActiveTab} ariaLabel="Finding detail sections" />

      <section key={activeTab} role="tabpanel" tabIndex={0} aria-labelledby={`tab-${activeTab}`} className="animate-rise space-y-6 rounded-lg">
        {activeTab === 'evidence' && (
          <>
            <h2 className="section-title">Source evidence</h2>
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
            ) : (
              <p className="panel p-6 text-[15px] leading-7 text-secondary">{finding.description}</p>
            )}

            {finding.authority_mechanism && (
              <section className="panel p-6">
                <h3 className="section-title">Authority &amp; reporting mechanism</h3>
                <dl className="mt-4 grid gap-4 sm:grid-cols-3">
                  <div><dt className="text-xs text-secondary">Authority</dt><dd className="mt-1 font-semibold">{finding.authority_mechanism.authority_name}</dd></div>
                  <div><dt className="text-xs text-secondary">Jurisdiction</dt><dd className="mt-1 font-medium">{finding.authority_mechanism.jurisdiction}</dd></div>
                  {finding.authority_mechanism.statutory_deadline_hours !== undefined && (
                    <div><dt className="text-xs text-secondary">Statutory deadline</dt><dd className="mt-1 font-mono text-sm font-semibold">{finding.authority_mechanism.statutory_deadline_hours} hours</dd></div>
                  )}
                </dl>
                {finding.authority_mechanism.reporting_channel && (
                  <p className="mt-3 text-sm text-secondary">Channel: {finding.authority_mechanism.reporting_channel}</p>
                )}
              </section>
            )}

            {finding.reasoning_traces && finding.reasoning_traces.length > 0 && (
              <section className="panel p-6">
                <h3 className="section-title">Reasoning chain</h3>
                <ol className="mt-4 space-y-4">
                  {finding.reasoning_traces.map(step => (
                    <li key={step.id} className="flex gap-4 border-l-2 border-sand pl-4">
                      <span className="font-mono text-xs font-semibold text-secondary">0{step.step_number}</span>
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-semibold uppercase tracking-wider text-secondary">{humanize(step.step_type)} · {step.agent_name}</p>
                        <p className="mt-1 text-sm">{step.description}</p>
                      </div>
                    </li>
                  ))}
                </ol>
              </section>
            )}

            {finding.verification_results && finding.verification_results.length > 0 && (
              <section className="panel p-6">
                <h3 className="section-title">Verification checks</h3>
                <div className="mt-4 divide-y divide-border">
                  {finding.verification_results.map(ver => (
                    <div key={ver.id} className="flex flex-wrap items-center justify-between gap-3 py-3 first:pt-0 last:pb-0">
                      <div className="min-w-0 flex-1">
                        <p className="text-sm font-medium">{ver.claim}</p>
                        <p className="text-xs text-secondary">{humanize(ver.verification_type)}</p>
                      </div>
                      <span className="inline-flex items-center gap-1.5 rounded-full bg-stone px-3 py-1 text-xs font-semibold">
                        <ShieldCheck size={14} aria-hidden="true" />
                        {ver.result} ({Math.round(ver.confidence <= 1 ? ver.confidence * 100 : ver.confidence)}%)
                      </span>
                    </div>
                  ))}
                </div>
              </section>
            )}
          </>
        )}

        {activeTab === 'risk-factors' && (
          <div className="space-y-5">
            <h2 className="section-title">Risk Factors</h2>
            <div className="grid gap-4 sm:grid-cols-2">
              <section className="panel p-6">
                <div className="flex items-end justify-between gap-3">
                  <span className="text-sm text-secondary">Overall risk score</span>
                  <span className="font-display text-5xl leading-none tabular-nums"><CountUp value={baseRisk} /> / 100</span>
                </div>
                <div className="mt-5 h-3 overflow-hidden rounded-full bg-stone">
                  <div className="animate-grow-x h-full rounded-full bg-gradient-to-r from-sand to-critical" style={{ width: `${Math.min(100, Math.max(0, baseRisk))}%` }} />
                </div>
                {finding.risk_assessment?.explanation && (
                  <p className="mt-4 text-sm text-secondary">{finding.risk_assessment.explanation}</p>
                )}
              </section>
              <section className="panel p-6">
                <div className="flex items-end justify-between gap-3">
                  <span className="text-sm text-secondary">Verification confidence</span>
                  <span className="font-display text-5xl leading-none tabular-nums"><CountUp value={confidence} />%</span>
                </div>
                <div className="mt-5 h-3 overflow-hidden rounded-full bg-stone">
                  <div className="animate-grow-x h-full rounded-full bg-gradient-to-r from-sand to-ink" style={{ width: `${Math.min(100, Math.max(0, confidence))}%` }} />
                </div>
                <p className="mt-4 text-sm text-secondary">{finding.priority_reason || finding.description}</p>
              </section>
            </div>

            {riskFactors.length > 0 && (
              <section className="panel p-6">
                <h3 className="section-title">11-dimension IT risk breakdown</h3>
                <div className="mt-5 grid gap-x-8 gap-y-4 sm:grid-cols-2">
                  {riskFactors.map(factor => {
                    const pct = Math.min(100, Math.max(0, Math.round(factor.value <= 1 ? factor.value * 100 : factor.value)))
                    return (
                      <div key={factor.label} className="space-y-1.5">
                        <div className="flex items-center justify-between text-sm">
                          <span className="font-medium">{factor.label}</span>
                          <span className="font-mono text-xs text-secondary">{pct}</span>
                        </div>
                        <div className="h-2 overflow-hidden rounded-full bg-stone">
                          <div className="h-full rounded-full bg-ink transition-[width] duration-700" style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </section>
            )}
          </div>
        )}

        {activeTab === 'what-if' && (
          <div className="space-y-5">
            <h2 className="section-title">What-If Remediation Simulator</h2>
            <section className="panel p-6">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <p className="text-sm text-secondary">Projected risk score after selected actions</p>
                  <p className="font-display mt-1 text-4xl tabular-nums">
                    {projectedRisk} <span className="text-lg text-secondary">/ 100</span>
                    {projectedReduction > 0 && (
                      <span className="ml-3 rounded-full bg-low-surface px-3 py-1 font-sans text-xs font-semibold text-low">
                        -{projectedReduction} pts
                      </span>
                    )}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => void updateStatus('RESOLVED')}
                  className="btn btn-primary"
                >
                  <CheckCircle2 size={16} aria-hidden="true" />
                  Mark finding resolved
                </button>
              </div>
            </section>

            {finding.actions && finding.actions.length > 0 ? (
              <div className="space-y-3">
                {finding.actions.map(action => {
                  const checked = Boolean(selectedActions[action.id])
                  return (
                    <label
                      key={action.id}
                      className={`panel flex cursor-pointer items-start gap-4 p-5 transition-colors ${checked ? 'border-ink bg-linen' : 'hover:border-control'}`}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={e => setSelectedActions(prev => ({ ...prev, [action.id]: e.target.checked }))}
                        className="mt-1 h-4 w-4 accent-ink"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-semibold">{action.description}</span>
                          <span className="rounded-full bg-stone px-2.5 py-0.5 text-xs font-semibold">{humanize(action.action_type)}</span>
                        </div>
                        <p className="mt-1 text-sm text-secondary">{action.reason}</p>
                        {action.potential_consequences && (
                          <p className="mt-2 text-xs text-ink-soft">If unaddressed: {action.potential_consequences}</p>
                        )}
                      </div>
                    </label>
                  )
                })}
              </div>
            ) : (
              <EmptyState title="No remediation actions listed" description="Use the status control above to record resolution." />
            )}
          </div>
        )}
      </section>
    </div>
  )
}
