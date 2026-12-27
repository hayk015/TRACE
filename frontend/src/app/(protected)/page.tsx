'use client'

import { useCallback, useEffect, useState } from 'react'
import Link from 'next/link'
import { Activity, AlertTriangle, CalendarClock, FileText, RotateCcw, ShieldAlert } from 'lucide-react'
import { api, type DashboardOverview } from '@/lib/api'
import {
  DataTable,
  ErrorState,
  PageHeader,
  SeverityBadge,
  Skeleton,
  StatCard,
  StatusBadge,
  type DataTableColumn,
} from '@/components/ui/shared'
import { formatRelativeTime, humanize } from '@/lib/utils'

type PriorityFindingRow = DashboardOverview['priority_findings'][number]

export default function OverviewPage() {
  const [data, setData] = useState<DashboardOverview | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [resetting, setResetting] = useState(false)
  const isDemo = process.env.NEXT_PUBLIC_DEMO_MODE !== 'false'

  const load = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      setData(await api.dashboard())
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load workspace overview')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
  }, [load])

  async function handleResetDemo() {
    if (!confirm('Reset the demo workspace to its initial seeded state?')) return
    setResetting(true)
    try {
      await api.resetDemo()
      await load()
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to reset demo workspace')
    } finally {
      setResetting(false)
    }
  }

  const columns: DataTableColumn<PriorityFindingRow>[] = [
    {
      key: 'finding',
      header: 'Finding',
      value: item => item.title,
      render: item => (
        <div className="min-w-60">
          <Link href={`/findings/${item.id}`} className="font-semibold hover:underline">
            {item.title}
          </Link>
          {item.legal_domain && (
            <div className="mt-1 text-xs text-secondary">{humanize(item.legal_domain)}</div>
          )}
        </div>
      ),
    },
    {
      key: 'severity',
      header: 'Priority',
      value: item => item.priority,
      render: item => <SeverityBadge severity={item.priority} />,
    },
    {
      key: 'status',
      header: 'Status',
      value: item => humanize(item.status),
      render: item => <StatusBadge status={item.status} />,
    },
    {
      key: 'risk',
      header: 'Risk score',
      value: item => Math.round(item.risk_score ?? 0),
      render: item => (
        <span className="font-mono text-xs font-semibold">
          {item.risk_score !== undefined ? `${Math.round(item.risk_score)} / 100` : '—'}
        </span>
      ),
    },
    {
      key: 'action',
      header: 'Action',
      value: () => 'Inspect proof',
      sortable: false,
      render: item => (
        <Link href={`/findings/${item.id}`} className="btn btn-ghost whitespace-nowrap">
          Inspect proof
        </Link>
      ),
    },
  ]

  const riskEntries = data
    ? ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].map(level => ({
        level,
        count: data.risk_distribution?.[level] ?? 0,
      }))
    : []
  const maxRiskCount = Math.max(1, ...riskEntries.map(e => e.count))

  const areaEntries = data ? Object.entries(data.compliance_areas || {}) : []
  const maxAreaCount = Math.max(1, ...areaEntries.map(([, count]) => count))

  return (
    <div className="stagger space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <PageHeader
          title="Overview"
          description="Live compliance posture across indexed contracts, policies, and regulatory obligations."
        />
        {isDemo && (
          <button
            type="button"
            disabled={resetting}
            onClick={() => void handleResetDemo()}
            className="btn btn-ghost"
          >
            <RotateCcw size={15} aria-hidden="true" />
            {resetting ? 'Resetting…' : 'Reset demo workspace'}
          </button>
        )}
      </div>

      <section aria-label="Workspace metrics" className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Documents"
          value={data ? data.kpis.total_documents : '—'}
          href="/documents"
          icon={<FileText size={20} aria-hidden="true" />}
        />
        <StatCard
          tone="critical"
          label="Conflicts detected"
          value={data ? data.kpis.total_conflicts : '—'}
          href="/findings?filter=open-conflicts"
          icon={<ShieldAlert size={20} aria-hidden="true" />}
        />
        <StatCard
          tone="critical"
          label="High-risk findings"
          value={data ? data.kpis.high_risk_count : '—'}
          href="/findings"
          icon={<AlertTriangle size={20} aria-hidden="true" />}
        />
        <StatCard
          label="Obligations"
          value={data ? data.kpis.total_obligations : '—'}
          href="/obligations"
          icon={<CalendarClock size={20} aria-hidden="true" />}
        />
      </section>

      {loading ? (
        <Skeleton rows={4} />
      ) : error ? (
        <ErrorState message={error} onRetry={() => void load()} />
      ) : data ? (
        <>
          <div className="grid gap-6 lg:grid-cols-2">
            <section className="panel p-6">
              <div className="flex items-baseline justify-between gap-4">
                <div>
                  <h2 className="section-title">Risk distribution</h2>
                  <p className="mt-1 text-sm text-secondary">
                    Overall compliance score:{' '}
                    <span className="font-semibold text-ink">
                      {Number.isFinite(data.kpis.overall_compliance_score)
                        ? `${Math.round(data.kpis.overall_compliance_score)}%`
                        : '—'}
                    </span>
                  </p>
                </div>
                <Link href="/findings" className="link text-sm">
                  View all findings
                </Link>
              </div>
              <dl className="mt-6 space-y-4">
                {riskEntries.map(({ level, count }) => (
                  <div key={level} className="space-y-1.5">
                    <div className="flex items-center justify-between text-sm">
                      <SeverityBadge severity={level} />
                      <span className="font-mono text-xs font-semibold text-secondary">{count}</span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-stone">
                      <div
                        className="h-full rounded-full bg-ink transition-[width] duration-700 ease-[var(--ease-out)]"
                        style={{ width: `${(count / maxRiskCount) * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </dl>
            </section>

            <section className="panel p-6">
              <div className="flex items-baseline justify-between gap-4">
                <div>
                  <h2 className="section-title">Compliance domains</h2>
                  <p className="mt-1 text-sm text-secondary">Findings grouped by IT &amp; regulatory domain.</p>
                </div>
                <Link href="/graph" className="link text-sm">
                  Explore graph
                </Link>
              </div>
              <dl className="mt-6 space-y-4">
                {areaEntries.map(([area, count]) => (
                  <div key={area} className="space-y-1.5">
                    <div className="flex items-center justify-between text-sm">
                      <span className="font-medium">{area}</span>
                      <span className="font-mono text-xs font-semibold text-secondary">{count}</span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-stone">
                      <div
                        className="h-full rounded-full bg-ink-soft transition-[width] duration-700 ease-[var(--ease-out)]"
                        style={{ width: `${(count / maxAreaCount) * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </dl>
            </section>
          </div>

          <section className="space-y-4">
            <div className="flex items-end justify-between gap-4">
              <div>
                <h2 className="section-title">Priority findings</h2>
                <p className="mt-1 text-sm text-secondary">Highest-risk conflicts and gaps requiring review.</p>
              </div>
              <Link href="/findings" className="link text-sm">
                All findings
              </Link>
            </div>
            <DataTable
              rows={data.priority_findings || []}
              columns={columns}
              getRowId={item => item.id}
              hideSearch
            />
          </section>

          {data.recent_activity && data.recent_activity.length > 0 && (
            <section className="panel p-6">
              <div className="flex items-center gap-2">
                <Activity size={18} aria-hidden="true" className="text-secondary" />
                <h2 className="section-title">Recent activity</h2>
              </div>
              <ol className="mt-4 divide-y divide-border">
                {data.recent_activity.slice(0, 6).map(event => (
                  <li key={event.id} className="flex flex-wrap items-baseline justify-between gap-3 py-3.5">
                    <div className="min-w-0 flex-1">
                      <p className="font-medium">{event.title}</p>
                      <p className="mt-0.5 text-sm text-secondary">{event.description}</p>
                    </div>
                    <time className="text-xs text-secondary whitespace-nowrap">
                      {event.timestamp ? formatRelativeTime(event.timestamp) : 'Recent'}
                    </time>
                  </li>
                ))}
              </ol>
            </section>
          )}
        </>
      ) : null}
    </div>
  )
}
