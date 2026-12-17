'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import Link from 'next/link'
import { useSearchParams } from 'next/navigation'
import { CalendarClock, CalendarDays, CalendarRange, Search } from 'lucide-react'
import { api, type Deadline, type DeadlinesResponse } from '@/lib/api'
import { DataTable, EmptyState, ErrorState, PageHeader, SegmentedToggle, Skeleton, StatCard, StatusBadge, type DataTableColumn } from '@/components/ui/shared'
import { formatComplianceDate, getDeadlineBucket, getDaysUntil, getToday, sortDeadlinesByDate } from '@/lib/utils'

function sourceLabel(deadline: Deadline) {
  return `${deadline.document} · ${deadline.section}`
}

function dueLabel(deadline: Deadline, today: Date) {
  if (!deadline.deadline_date) return deadline.deadline
  const days = getDaysUntil(deadline.deadline_date, today)
  return days === null ? deadline.deadline : formatComplianceDate(deadline.deadline_date)
}

function relativeDue(deadlineDate: string, today: Date) {
  const days = getDaysUntil(deadlineDate, today)
  return days === null ? '' : days < 0 ? `Overdue by ${Math.abs(days)} ${Math.abs(days) === 1 ? 'day' : 'days'}` : days === 0 ? 'Due today' : `Due in ${days} ${days === 1 ? 'day' : 'days'}`
}

const bucketTone = {
  overdue: { dot: 'border-critical bg-critical', text: 'text-critical', pill: 'bg-critical-surface text-critical' },
  week: { dot: 'border-high bg-high', text: 'text-high', pill: 'bg-high-surface text-high' },
  later: { dot: 'border-link bg-porcelain', text: 'text-secondary', pill: 'bg-medium-surface text-medium' },
  undated: { dot: 'border-control bg-porcelain', text: 'text-secondary', pill: 'bg-medium-surface text-medium' },
}

export default function Obligations() {
  const [data, setData] = useState<DeadlinesResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [view, setView] = useState('list')
  const [search, setSearch] = useState('')
  const searchParams = useSearchParams()
  const dueFilter = searchParams.get('due')
  const today = getToday()

  const load = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      setData(await api.deadlines())
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load obligations')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { void load() }, [load])

  const allRecords = useMemo(
    () => sortDeadlinesByDate(data?.items ?? [], today),
    [data, today],
  )
  const overdueCount = allRecords.filter(item => getDeadlineBucket(item.deadline_date, today) === 'overdue').length
  const dueThisWeekCount = allRecords.filter(item => getDeadlineBucket(item.deadline_date, today) === 'week').length
  const next30Count = allRecords.filter(item => {
    const days = item.deadline_date ? getDaysUntil(item.deadline_date, today) : null
    return days !== null && days >= 0 && days <= 30
  }).length
  const filteredRecords = allRecords.filter(item => {
    const matchesDate = !dueFilter || (dueFilter === 'next30'
      ? (() => {
          const days = item.deadline_date ? getDaysUntil(item.deadline_date, today) : null
          return days !== null && days >= 0 && days <= 30
        })()
      : getDeadlineBucket(item.deadline_date, today) === dueFilter)
    const searchText = `${item.document} ${item.filename} ${item.section} ${item.actor ?? ''} ${item.action} ${item.deadline}`.toLowerCase()
    return matchesDate && searchText.includes(search.trim().toLowerCase())
  })

  const columns: DataTableColumn<Deadline>[] = [
    { key: 'obligation', header: 'Obligation', value: item => item.action, render: item => <p className="min-w-56 font-semibold">{item.action}</p> },
    {
      key: 'source',
      header: 'Source',
      value: sourceLabel,
      render: item => (
        <div>
          <Link href={`/documents/${item.document_id}`} className="link">{item.document}</Link>
          <div className="mt-1 text-xs text-secondary">{item.section}</div>
        </div>
      ),
    },
    { key: 'actor', header: 'Actor', value: item => item.actor || 'Not specified' },
    {
      key: 'due',
      header: 'Due',
      value: item => item.deadline_date ?? '9999-12-31',
      render: item => (
        <div className="whitespace-nowrap">
          <div className="font-semibold">{dueLabel(item, today)}</div>
          {item.deadline_date && (
            <span className={`mt-1.5 inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ${bucketTone[getDeadlineBucket(item.deadline_date, today)].pill}`}>
              {relativeDue(item.deadline_date, today)}
            </span>
          )}
        </div>
      ),
    },
    {
      key: 'action',
      header: 'Action',
      value: () => 'Open source',
      sortable: false,
      render: item => <Link href={`/documents/${item.document_id}`} className="btn btn-ghost whitespace-nowrap">Open source</Link>,
    },
  ]

  return (
    <div className="stagger space-y-6">
      <PageHeader title="Obligations" description="Source-stated deadlines from the indexed documents." />
      <section aria-label="Deadline counters" className="grid gap-4 sm:grid-cols-3">
        <StatCard tone="critical" selected={dueFilter === 'overdue'} label="Overdue" value={data ? overdueCount : '—'} href="/obligations?due=overdue" icon={<CalendarClock size={20} aria-hidden="true" />} />
        <StatCard selected={dueFilter === 'week'} label="Due this week" value={data ? dueThisWeekCount : '—'} href="/obligations?due=week" icon={<CalendarDays size={20} aria-hidden="true" />} />
        <StatCard selected={dueFilter === 'next30'} label="Next 30 days" value={data ? next30Count : '—'} href="/obligations?due=next30" icon={<CalendarRange size={20} aria-hidden="true" />} />
      </section>

      <div className="flex flex-wrap items-center gap-3">
        <label className="relative block min-w-60 flex-1">
          <span className="sr-only">Search obligations</span>
          <Search size={17} aria-hidden="true" className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-secondary" />
          <input
            type="search"
            value={search}
            onChange={event => setSearch(event.target.value)}
            placeholder="Search obligations"
            className="field !h-12 w-full !pl-11"
          />
        </label>
        {dueFilter && <Link href="/obligations" className="btn btn-ghost animate-fade">Clear date filter</Link>}
        <SegmentedToggle
          label="Obligation display"
          options={[{ value: 'list', label: 'List' }, { value: 'timeline', label: 'Timeline' }]}
          value={view}
          onChange={setView}
        />
      </div>

      {loading ? <Skeleton /> : error ? <ErrorState message={error} onRetry={() => void load()} /> : filteredRecords.length === 0 ? (
        <EmptyState
          title={dueFilter === 'overdue' ? 'No overdue obligations' : dueFilter === 'week' ? 'Nothing due this week' : dueFilter === 'next30' ? 'Nothing due in the next 30 days' : 'No dated obligations'}
          description="Only obligations with a calendar deadline are shown here."
        />
      ) : view === 'list' ? (
        <DataTable
          key={dueFilter ?? 'all'}
          rows={filteredRecords}
          columns={columns}
          getRowId={item => item.id}
          searchValue={search}
          onSearchChange={setSearch}
          hideSearch
        />
      ) : (
        <ol key="timeline" aria-label="Obligation timeline" className="relative">
          {filteredRecords.map((item, index) => {
            const tone = bucketTone[getDeadlineBucket(item.deadline_date, today)]
            const delay = `${Math.min(index, 8) * 90}ms`
            return (
              <li key={item.id} className="relative grid gap-x-6 pb-6 pl-10 md:grid-cols-[150px_minmax(0,1fr)] md:pl-0">
                {index < filteredRecords.length - 1 && (
                  <span aria-hidden="true" className="absolute bottom-0 left-[7px] top-6 w-px origin-top bg-sand [animation:thread-down_500ms_var(--ease-out)_backwards] md:left-[177px]" style={{ animationDelay: delay }} />
                )}
                <span aria-hidden="true" className={`pop absolute left-0 top-1.5 h-[15px] w-[15px] rounded-full border-[3px] md:left-[170px] ${tone.dot}`} style={{ animationDelay: delay }} />
                <div className="md:pr-12 md:text-right">
                  <time dateTime={item.deadline_date ?? undefined} className="font-display text-xl">{dueLabel(item, today)}</time>
                  {item.deadline_date && <div className={`text-sm font-medium ${tone.text}`}>{relativeDue(item.deadline_date, today)}</div>}
                </div>
                <article className="panel animate-rise mt-3 min-w-0 p-5 transition-colors hover:border-control md:ml-8 md:mt-0" style={{ animationDelay: delay }}>
                  <h3 className="font-semibold">{item.action}</h3>
                  <p className="mt-1 flex flex-wrap gap-x-4 text-sm text-secondary">
                    <span>{item.document}</span>
                    <span>{item.section}</span>
                    {item.actor && <span>Actor: {item.actor}</span>}
                  </p>
                  <blockquote className="exhibit quote mt-4 p-5 !text-base">{item.source_text}</blockquote>
                  <Link href={`/documents/${item.document_id}`} className="link mt-3 inline-block text-sm">Open source</Link>
                </article>
              </li>
            )
          })}
        </ol>
      )}
    </div>
  )
}
