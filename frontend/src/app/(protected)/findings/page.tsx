'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import Link from 'next/link'
import { useRouter, useSearchParams } from 'next/navigation'
import { api, type Finding, type FindingsResponse } from '@/lib/api'
import { DataTable, EmptyState, ErrorState, PageHeader, SegmentedToggle, SeverityBadge, Skeleton, type DataTableColumn } from '@/components/ui/shared'
import { Search } from 'lucide-react'
import { humanize, isOpenConflict } from '@/lib/utils'

const severityOrder: Record<string, number> = { CRITICAL: 0, HIGH: 1, MEDIUM: 2, LOW: 3, REVIEW: 4 }

function documentNames(finding: Finding) {
  return [...new Set(finding.evidence.map(item => item.document).filter(Boolean))].join(', ') || (finding.legal_domain ? humanize(finding.legal_domain) : 'Workspace')
}

function severityColor(severity: string) {
  switch (severity.toUpperCase()) {
    case 'CRITICAL': return 'var(--critical)'
    case 'HIGH': return 'var(--high)'
    case 'MEDIUM': return 'var(--medium)'
    case 'LOW': return 'var(--low)'
    default: return 'var(--text-secondary)'
  }
}

export default function Findings() {
  const [data, setData] = useState<FindingsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [severityFilter, setSeverityFilter] = useState('All')
  const [view, setView] = useState('list')
  const [search, setSearch] = useState('')
  const [focusedFindingId, setFocusedFindingId] = useState<string | null>(null)
  const router = useRouter()
  const searchParams = useSearchParams()
  const conflictsOnly = searchParams.get('filter') === 'open-conflicts'

  const load = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      setData(await api.findings())
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load findings')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { void load() }, [load])

  const baseRows = useMemo(
    () => (data?.items ?? []).filter(finding => !conflictsOnly || isOpenConflict(finding)),
    [conflictsOnly, data],
  )
  const severities = useMemo(
    () => [...new Set(baseRows.map(finding => finding.severity))].sort(
      (a, b) => (severityOrder[a.toUpperCase()] ?? 5) - (severityOrder[b.toUpperCase()] ?? 5),
    ),
    [baseRows],
  )
  const visibleRows = severityFilter === 'All'
    ? baseRows
    : baseRows.filter(finding => finding.severity === severityFilter)
  const mapRows = visibleRows.filter(finding => {
    if (!search.trim()) return true
    const needle = search.toLowerCase()
    return `${finding.id} ${finding.title} ${finding.description} ${finding.finding_type} ${documentNames(finding)}`.toLowerCase().includes(needle)
  })

  const columns: DataTableColumn<Finding>[] = [
    {
      key: 'finding',
      header: 'Finding',
      value: finding => `${finding.id} ${finding.title}`,
      render: finding => (
        <div className="min-w-52">
          <Link href={`/findings/${finding.id}`} className="font-medium text-foreground hover:underline">{finding.title}</Link>
          <div className="mt-1 break-all font-mono text-xs text-secondary">{finding.id}</div>
        </div>
      ),
    },
    { key: 'document', header: 'Domain / Source', value: documentNames },
    { key: 'type', header: 'Type', value: finding => humanize(finding.finding_type) },
    {
      key: 'risk',
      header: 'Priority',
      value: finding => finding.severity,
      render: finding => <SeverityBadge severity={finding.severity} />,
    },
    {
      key: 'confidence',
      header: 'Confidence',
      value: finding => finding.confidence,
      render: finding => (
        <div className="inline-flex min-w-16 flex-col gap-1.5">
          <span className="tabular-nums">{Math.round(finding.confidence)}%</span>
          <span aria-hidden="true" className="h-1 w-16 overflow-hidden rounded-full bg-stone">
            <span className="animate-grow-x block h-full rounded-full bg-link" style={{ width: `${Math.min(100, Math.max(0, finding.confidence))}%` }} />
          </span>
        </div>
      ),
    },
    {
      key: 'status',
      header: 'Status',
      value: finding => finding.status,
      sortable: false,
      render: finding => (
        <select
          aria-label={`Update status for finding ${finding.id}`}
          value={finding.status}
          onChange={async event => {
            const status = event.target.value
            try {
              await api.updateFinding(finding.id, status)
              await load()
            } catch (cause) {
              setError(cause instanceof Error ? cause.message : 'Unable to update finding')
            }
          }}
          className="field min-w-36"
        >
          <option value="DETECTED">Detected</option>
          <option value="UNDER_REVIEW">Under review</option>
          <option value="CONFIRMED">Confirmed</option>
          <option value="RESOLVED">Resolved</option>
          <option value="DISMISSED">Dismissed</option>
        </select>
      ),
    },
  ]

  const impactMaximum = Math.max(1, ...mapRows.map(finding => Math.max(finding.affected_document_count ?? 0, new Set(finding.document_ids).size)))
  const mapHeight = Math.max(230, severities.length * 52 + 48)
  const plotWidth = 640
  const plotLeft = 100
  const plotRight = 30
  const focusedFinding = mapRows.find(finding => finding.id === focusedFindingId)
  const occurrences = new Map<string, number>()

  return (
    <div className="stagger space-y-6">
      <PageHeader
        title="Findings"
        description={conflictsOnly ? 'Open conflict records linked from Overview.' : 'Potential inconsistencies, gaps, and compliance risks identified across source documents.'}
      />

      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Filter findings by severity">
          {['All', ...severities].map(severity => {
            const count = severity === 'All' ? baseRows.length : baseRows.filter(finding => finding.severity === severity).length
            const selected = severityFilter === severity
            return (
              <button
                key={severity}
                type="button"
                aria-pressed={selected}
                onClick={() => setSeverityFilter(severity)}
                className={`inline-flex min-h-11 items-center gap-2.5 rounded-full border py-1 pl-4 pr-1.5 text-sm font-semibold transition duration-300 active:scale-95 ${selected ? 'border-sand bg-sand text-ink' : 'border-border text-secondary hover:-translate-y-0.5 hover:border-control hover:text-ink'}`}
              >
                {humanize(severity)}
                <span className={`flex h-7 min-w-7 items-center justify-center rounded-full px-2 text-xs tabular-nums ${selected ? 'bg-ink text-porcelain' : 'bg-stone text-ink'}`}>{count}</span>
              </button>
            )
          })}
        </div>
        <SegmentedToggle
          label="Findings display"
          options={[{ value: 'list', label: 'List' }, { value: 'map', label: 'Map' }]}
          value={view}
          onChange={setView}
        />
      </div>

      <label className="relative block">
        <span className="sr-only">Search findings</span>
        <Search size={17} aria-hidden="true" className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-secondary" />
        <input
          type="search"
          value={search}
          onChange={event => setSearch(event.target.value)}
          placeholder="Search findings"
          className="field !h-12 w-full !pl-11"
        />
      </label>

      {error && <ErrorState message={error} onRetry={() => void load()} />}
      {loading ? <Skeleton /> : error ? null : visibleRows.length === 0 ? (
        <EmptyState title="No findings match this filter" description="Try another severity or clear the Overview filter." />
      ) : view === 'list' ? (
        <DataTable
          rows={visibleRows}
          columns={columns}
          getRowId={finding => finding.id}
          searchValue={search}
          onSearchChange={setSearch}
          hideSearch
          searchPlaceholder="Search findings"
        />
      ) : (
        <section className="panel animate-rise space-y-3 p-5" aria-label="Finding impact and risk map">
          <p className="text-sm text-secondary">Dots are placed by severity and by the number of affected documents. Select one to open the proof bundle.</p>
          <div className="overflow-x-auto">
            <svg viewBox={`0 0 ${plotWidth} ${mapHeight + 14}`} className="mx-auto w-full min-w-[600px] max-w-[880px]" role="img" aria-label="Findings by affected document count and severity">
              <line x1={plotLeft} y1="16" x2={plotLeft} y2={mapHeight - 36} stroke="var(--border)" />
              <line x1={plotLeft} y1={mapHeight - 36} x2={plotWidth - plotRight} y2={mapHeight - 36} stroke="var(--border)" />
              {severities.map((severity, index) => {
                const y = 30 + index * 52
                return (
                  <g key={severity}>
                    <line x1={plotLeft} y1={y} x2={plotWidth - plotRight} y2={y} stroke="var(--edge)" strokeOpacity="0.55" strokeDasharray="2 6" />
                    <text x={plotLeft - 10} y={y + 4} textAnchor="end" fontSize="12" fill="var(--text-secondary)">{humanize(severity)}</text>
                  </g>
                )
              })}
              {Array.from({ length: impactMaximum + 1 }, (_, count) => {
                const x = plotLeft + (count / impactMaximum) * (plotWidth - plotLeft - plotRight)
                return <g key={count}><line x1={x} y1={mapHeight - 36} x2={x} y2={mapHeight - 31} stroke="var(--text-secondary)" /><text x={x} y={mapHeight - 12} textAnchor="middle" fontSize="12" fill="var(--text-secondary)">{count}</text></g>
              })}
              <text x={(plotLeft + plotWidth - plotRight) / 2} y={mapHeight + 9} textAnchor="middle" fontSize="12" fill="var(--text-secondary)">Affected documents</text>
              {mapRows.map(finding => {
                const severityIndex = Math.max(0, severities.indexOf(finding.severity))
                const impact = Math.max(finding.affected_document_count ?? 0, new Set(finding.document_ids).size)
                const key = `${severityIndex}:${impact}`
                const occurrence = occurrences.get(key) ?? 0
                occurrences.set(key, occurrence + 1)
                const groupSize = mapRows.filter(item => item.severity === finding.severity && Math.max(item.affected_document_count ?? 0, new Set(item.document_ids).size) === impact).length
                const spread = (occurrence - (groupSize - 1) / 2) * 13
                const cx = plotLeft + (impact / impactMaximum) * (plotWidth - plotLeft - plotRight) + spread
                const cy = 30 + severityIndex * 52
                const label = `${finding.title} · ${finding.severity} · ${impact} affected documents`
                return (
                  <g key={finding.id}>
                    {finding.severity.toUpperCase() === 'CRITICAL' && <circle cx={cx} cy={cy} r="9" fill="none" stroke={severityColor(finding.severity)} className="pulse-ring" />}
                    <circle cx={cx} cy={cy} r={focusedFindingId === finding.id ? 18 : 11} fill={severityColor(finding.severity)} opacity="0.18" className="pointer-events-none transition-all duration-300" />
                    <circle
                      cx={cx}
                      cy={cy}
                      r={focusedFindingId === finding.id ? 9 : 6}
                      fill={severityColor(finding.severity)}
                      stroke="var(--paper)"
                      strokeWidth="2"
                      className="pop cursor-pointer transition-[r] duration-300"
                      style={{ animationDelay: `${Math.min(occurrences.size, 10) * 80}ms` }}
                      tabIndex={0}
                      role="button"
                      aria-label={label}
                      onMouseEnter={() => setFocusedFindingId(finding.id)}
                      onMouseLeave={() => setFocusedFindingId(null)}
                      onFocus={() => setFocusedFindingId(finding.id)}
                      onBlur={() => setFocusedFindingId(null)}
                      onKeyDown={event => {
                        if (event.key === 'Enter' || event.key === ' ') {
                          event.preventDefault()
                          router.push(`/findings/${finding.id}`)
                        }
                      }}
                      onClick={() => router.push(`/findings/${finding.id}`)}
                    >
                      <title>{label}</title>
                    </circle>
                  </g>
                )
              })}
            </svg>
          </div>
          {focusedFinding && (
            <p aria-live="polite" className="text-sm font-medium text-foreground">
              <Link href={`/findings/${focusedFinding.id}`} className="link">{focusedFinding.title}</Link>
              <span className="ml-3 text-secondary">{humanize(focusedFinding.severity)}, {Math.max(focusedFinding.affected_document_count ?? 0, new Set(focusedFinding.document_ids).size)} affected documents</span>
            </p>
          )}
        </section>
      )}
    </div>
  )
}
