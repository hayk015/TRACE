'use client'

import Link from 'next/link'
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { ArrowLeftRight, ArrowUp } from 'lucide-react'
import { CountUp, trackPointer, useSlidingIndicator } from '@/components/ui/motion'
import { humanize } from '@/lib/utils'

export function PageHeader({
  title,
  description,
  action,
}: {
  title: string
  description?: string
  action?: ReactNode
}) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0">
        <h1 className="page-title break-words">{title}</h1>
        {description && <p className="mt-3 max-w-2xl break-words text-[15px] text-secondary">{description}</p>}
      </div>
      {action}
    </header>
  )
}

export function StatCard({
  label,
  value,
  href,
  icon,
  tone = 'default',
  selected = false,
}: {
  label: string
  value: number | string
  href?: string
  icon?: ReactNode
  tone?: 'default' | 'critical'
  selected?: boolean
}) {
  const alert = tone === 'critical' && typeof value === 'number' && value > 0
  const content = (
    <>
      <span className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl transition-transform duration-300 group-hover:-rotate-6 group-hover:scale-110 ${alert ? 'bg-critical-surface text-critical' : 'bg-stone text-ink'}`}>
        {icon}
      </span>
      <span className="flex min-w-0 flex-col-reverse">
        <span className="text-sm text-secondary">{label}</span>
        <span className={`font-display text-[2.5rem] font-normal leading-none tabular-nums ${alert ? 'text-critical' : 'text-ink'}`}>
          {typeof value === 'number' ? <CountUp value={value} /> : value}
        </span>
      </span>
    </>
  )
  const className = `group panel flex items-center gap-4 p-5 text-left ${selected ? '!border-ink ring-1 ring-[var(--ink)]' : ''}`

  return href ? (
    <Link
      href={href}
      aria-current={selected ? 'true' : undefined}
      onPointerMove={trackPointer}
      className={`${className} spotlight transition duration-300 hover:-translate-y-1 hover:border-border-strong hover:shadow-[var(--shadow-lift)]`}
    >
      {content}
    </Link>
  ) : (
    <div className={className}>{content}</div>
  )
}

const severityColors: Record<string, string> = {
  critical: 'bg-critical-surface text-critical',
  high: 'bg-high-surface text-high',
  medium: 'bg-medium-surface text-medium',
  low: 'bg-low-surface text-low',
}

export function SeverityBadge({ severity }: { severity: string }) {
  const normalized = severity.toLowerCase()
  const color = severityColors[normalized] ?? 'bg-muted text-secondary'

  return (
    <span className={`inline-flex items-center gap-2 whitespace-nowrap rounded-full px-3 py-1 text-xs font-semibold ${color}`}>
      <span aria-hidden="true" className="relative flex h-1.5 w-1.5">
        {normalized === 'critical' && <span className="absolute inset-0 animate-ping rounded-full bg-current" />}
        <span className="relative h-1.5 w-1.5 rounded-full bg-current" />
      </span>
      {humanize(severity)}
    </span>
  )
}

export function StatusBadge({ status }: { status: string }) {
  const normalized = status.toLowerCase()
  const color = normalized === 'failed' || normalized === 'overdue'
    ? 'bg-critical-surface text-critical'
    : normalized === 'processing' || normalized === 'in_review'
      ? 'bg-high-surface text-high'
      : ['ready', 'processed', 'active', 'completed', 'resolved'].includes(normalized)
        ? 'bg-low-surface text-low'
        : 'bg-medium-surface text-medium'

  return <span className={`inline-flex whitespace-nowrap rounded-full px-3 py-1 text-xs font-semibold ${color}`}>{humanize(status)}</span>
}

export interface DataTableColumn<Row> {
  key: string
  header: string
  value: (row: Row) => string | number | null | undefined
  render?: (row: Row) => ReactNode
  sortable?: boolean
}

export interface DataTableFilter<Row> {
  label: string
  value: (row: Row) => string
  options: Array<{ label: string; value: string }>
}

function useIsDesktop() {
  const [isDesktop, setIsDesktop] = useState(true)
  useEffect(() => {
    const query = window.matchMedia('(min-width: 768px)')
    setIsDesktop(query.matches)
    const onChange = (event: MediaQueryListEvent) => setIsDesktop(event.matches)
    query.addEventListener('change', onChange)
    return () => query.removeEventListener('change', onChange)
  }, [])
  return isDesktop
}

export function DataTable<Row>({
  rows,
  columns,
  getRowId,
  searchPlaceholder = 'Search',
  searchValue,
  onSearchChange,
  hideSearch = false,
  filters = [],
  pageSize = 10,
}: {
  rows: Row[]
  columns: DataTableColumn<Row>[]
  getRowId: (row: Row) => string
  searchPlaceholder?: string
  searchValue?: string
  onSearchChange?: (value: string) => void
  hideSearch?: boolean
  filters?: DataTableFilter<Row>[]
  pageSize?: number
}) {
  const [query, setQuery] = useState('')
  const [filterValues, setFilterValues] = useState<string[]>(filters.map(() => ''))
  const [sortKey, setSortKey] = useState<string | null>(null)
  const [sortDirection, setSortDirection] = useState<'asc' | 'desc'>('asc')
  const [page, setPage] = useState(0)
  const isDesktop = useIsDesktop()
  const activeQuery = searchValue ?? query

  const filteredRows = useMemo(() => {
    const search = activeQuery.trim().toLowerCase()
    const matching = rows.filter(row => {
      const matchesSearch = !search || columns.some(column =>
        String(column.value(row) ?? '').toLowerCase().includes(search),
      )
      const matchesFilters = filters.every((filter, index) =>
        !filterValues[index] || filter.value(row) === filterValues[index],
      )
      return matchesSearch && matchesFilters
    })
    const column = columns.find(item => item.key === sortKey)

    if (!column) return matching
    return [...matching].sort((a, b) => {
      const left = column.value(a)
      const right = column.value(b)
      const comparison = typeof left === 'number' && typeof right === 'number'
        ? left - right
        : String(left ?? '').localeCompare(String(right ?? ''), undefined, { numeric: true, sensitivity: 'base' })
      return sortDirection === 'asc' ? comparison : -comparison
    })
  }, [activeQuery, columns, filterValues, filters, rows, sortDirection, sortKey])

  const pageCount = Math.max(1, Math.ceil(filteredRows.length / pageSize))
  const currentPage = Math.min(page, pageCount - 1)
  const visibleRows = filteredRows.slice(currentPage * pageSize, (currentPage + 1) * pageSize)

  function changeSort(key: string) {
    if (sortKey === key) setSortDirection(direction => direction === 'asc' ? 'desc' : 'asc')
    else {
      setSortKey(key)
      setSortDirection('asc')
    }
    setPage(0)
  }

  return (
    <section className="panel overflow-hidden">
      {(!hideSearch || filters.length > 0) && (
        <div className="flex flex-wrap items-center gap-3 border-b border-border p-4">
          {!hideSearch && (
            <label className="min-w-48 flex-1">
              <span className="sr-only">{searchPlaceholder}</span>
              <input
                type="search"
                value={activeQuery}
                onChange={event => {
                  setQuery(event.target.value)
                  onSearchChange?.(event.target.value)
                  setPage(0)
                }}
                placeholder={searchPlaceholder}
                className="field w-full"
              />
            </label>
          )}
          {filters.map((filter, index) => (
            <label key={filter.label} className="text-sm text-secondary">
              <span className="sr-only">{filter.label}</span>
              <select
                value={filterValues[index]}
                onChange={event => {
                  setFilterValues(values => values.map((value, i) => i === index ? event.target.value : value))
                  setPage(0)
                }}
                className="field"
              >
                <option value="">All {filter.label}</option>
                {filter.options.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
              </select>
            </label>
          ))}
        </div>
      )}
      {filteredRows.length === 0 ? (
        <EmptyState bare title="No matching records" description="Try changing your search or filters." />
      ) : (
        <>
          {isDesktop ? (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-sm">
                <thead className="border-b border-border text-[13px] text-secondary">
                  <tr>{columns.map(column => (
                    <th
                      key={column.key}
                      scope="col"
                      aria-sort={sortKey === column.key ? (sortDirection === 'asc' ? 'ascending' : 'descending') : undefined}
                      className="px-5 py-3.5 font-medium"
                    >
                      {column.sortable === false ? column.header : (
                        <button
                          type="button"
                          onClick={() => changeSort(column.key)}
                          aria-label={`Sort by ${column.header}`}
                          className={`inline-flex items-center gap-1.5 font-medium transition-colors hover:text-ink ${sortKey === column.key ? 'text-ink' : ''}`}
                        >
                          {column.header}
                          <ArrowUp
                            size={13}
                            aria-hidden="true"
                            className={`transition duration-300 ${sortKey === column.key ? 'opacity-100' : 'opacity-0'} ${sortDirection === 'desc' ? 'rotate-180' : ''}`}
                          />
                        </button>
                      )}
                    </th>
                  ))}</tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {visibleRows.map((row, rowIndex) => (
                    <tr key={`${getRowId(row)}-${rowIndex}`} className="row-hover animate-rise" style={{ animationDelay: `${Math.min(rowIndex, 9) * 40}ms` }}>
                      {columns.map(column => <td key={column.key} className="px-5 py-4 align-top text-foreground">{column.render ? column.render(row) : column.value(row)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="divide-y divide-border">
              {visibleRows.map((row, rowIndex) => (
                <article key={`${getRowId(row)}-${rowIndex}`} className="animate-rise space-y-3 p-4" style={{ animationDelay: `${Math.min(rowIndex, 9) * 40}ms` }}>
                  {columns.map((column, index) => (
                    <div key={column.key} className={index === 0 ? 'font-medium text-foreground' : 'flex items-start justify-between gap-4 text-sm'}>
                      {index > 0 && <span className="shrink-0 text-secondary">{column.header}</span>}
                      <div className={index > 0 ? 'min-w-0 text-right text-foreground' : ''}>{column.render ? column.render(row) : column.value(row)}</div>
                    </div>
                  ))}
                </article>
              ))}
            </div>
          )}
          <footer className="flex flex-wrap items-center justify-between gap-3 border-t border-border px-5 py-3 text-sm text-secondary">
            <span>{filteredRows.length} {filteredRows.length === 1 ? 'record' : 'records'}</span>
            {pageCount > 1 && (
              <div className="flex items-center gap-3">
                <button type="button" disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)} className="btn btn-ghost">Previous</button>
                <span aria-live="polite" className="tabular-nums">{currentPage + 1} / {pageCount}</span>
                <button type="button" disabled={currentPage + 1 >= pageCount} onClick={() => setPage(currentPage + 1)} className="btn btn-ghost">Next</button>
              </div>
            )}
          </footer>
        </>
      )}
    </section>
  )
}

export function Tabs({
  tabs,
  activeTab,
  onChange,
  ariaLabel = 'Sections',
}: {
  tabs: Array<{ id: string; label: string }>
  activeTab: string
  onChange: (id: string) => void
  ariaLabel?: string
}) {
  function handleKeyDown(event: KeyboardEvent<HTMLButtonElement>, currentIndex: number) {
    let nextIndex: number
    if (event.key === 'ArrowRight') nextIndex = (currentIndex + 1) % tabs.length
    else if (event.key === 'ArrowLeft') nextIndex = (currentIndex - 1 + tabs.length) % tabs.length
    else if (event.key === 'Home') nextIndex = 0
    else if (event.key === 'End') nextIndex = tabs.length - 1
    else return

    event.preventDefault()
    const buttons = event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="tab"]')
    buttons?.[nextIndex]?.focus()
    onChange(tabs[nextIndex].id)
  }

  const { ref, box } = useSlidingIndicator<HTMLDivElement>(`${activeTab}:${tabs.length}`)

  return (
    <div ref={ref} role="tablist" aria-label={ariaLabel} className="relative flex gap-1 overflow-x-auto border-b border-border">
      {tabs.map(tab => (
        <button
          key={tab.id}
          id={`tab-${tab.id}`}
          type="button"
          role="tab"
          data-active={activeTab === tab.id}
          aria-selected={activeTab === tab.id}
          tabIndex={activeTab === tab.id ? 0 : -1}
          onClick={() => onChange(tab.id)}
          onKeyDown={event => handleKeyDown(event, tabs.findIndex(item => item.id === tab.id))}
          className={`min-h-12 whitespace-nowrap rounded-t-lg px-4 text-sm font-medium transition-colors duration-200 ${activeTab === tab.id ? 'text-ink' : 'text-secondary hover:bg-muted hover:text-ink'}`}
        >
          {tab.label}
        </button>
      ))}
      {box && (
        <span
          aria-hidden="true"
          className="absolute bottom-0 h-[3px] rounded-t-full bg-ink transition-all duration-500 ease-[var(--ease-spring)]"
          style={{ left: box.left, width: box.width }}
        />
      )}
    </div>
  )
}

export function SidePanel({
  open,
  title,
  onClose,
  children,
}: {
  open: boolean
  title: string
  onClose: () => void
  children: ReactNode
}) {
  const panelRef = useRef<HTMLElement>(null)
  const onCloseRef = useRef(onClose)
  const [mounted, setMounted] = useState(open)
  // Keep the last content on screen while the panel slides away.
  const lastChildren = useRef(children)
  if (open) lastChildren.current = children

  useEffect(() => {
    if (open) {
      setMounted(true)
      return
    }
    const timer = window.setTimeout(() => setMounted(false), 240)
    return () => window.clearTimeout(timer)
  }, [open])

  useEffect(() => { onCloseRef.current = onClose }, [onClose])
  useEffect(() => {
    if (!open) return
    const previouslyFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null
    const panel = panelRef.current
    const focusable = () => panel?.querySelectorAll<HTMLElement>('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])') ?? []
    focusable()[0]?.focus()

    function onKeyDown(event: globalThis.KeyboardEvent) {
      if (event.key === 'Escape') {
        event.preventDefault()
        onCloseRef.current()
      } else if (event.key === 'Tab') {
        const items = focusable()
        if (!items.length) {
          event.preventDefault()
          panel?.focus()
          return
        }
        const first = items[0]
        const last = items[items.length - 1]
        if (!panel?.contains(document.activeElement)) {
          event.preventDefault()
          const target = event.shiftKey ? last : first
          target.focus()
        } else if (event.shiftKey && document.activeElement === first) {
          event.preventDefault()
          last.focus()
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault()
          first.focus()
        }
      }
    }

    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('keydown', onKeyDown)
      previouslyFocused?.focus()
    }
  }, [open])

  if (!open && !mounted) return null

  return (
    <div
      className={`fixed inset-0 z-50 flex justify-end bg-[rgb(42_32_24/38%)] backdrop-blur-sm ${open ? 'animate-fade' : 'pointer-events-none [animation:fade-out_240ms_ease_forwards]'}`}
      onMouseDown={event => { if (event.target === event.currentTarget) onClose() }}
    >
      <section
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        tabIndex={-1}
        className={`h-full w-full max-w-md overflow-y-auto border-l border-border-strong bg-background p-6 shadow-[var(--shadow-lift)] ${open ? '[animation:panel-in_420ms_var(--ease-out)]' : '[animation:panel-out_240ms_ease-in_forwards]'}`}
      >
        <div className="mb-6 flex items-center justify-between gap-4">
          <h2 className="section-title">{title}</h2>
          <button type="button" onClick={onClose} aria-label="Close panel" className="btn btn-ghost">Close</button>
        </div>
        {open ? children : lastChildren.current}
      </section>
    </div>
  )
}

export function SegmentedToggle({
  options,
  value,
  onChange,
  label,
}: {
  options: Array<{ value: string; label: string }>
  value: string
  onChange: (value: string) => void
  label: string
}) {
  const { ref, box } = useSlidingIndicator<HTMLDivElement>(`${value}:${options.length}`)

  return (
    <div ref={ref} role="group" aria-label={label} className="relative inline-flex rounded-xl border border-border bg-linen p-1">
      {box && (
        <span
          aria-hidden="true"
          className="absolute rounded-lg bg-sand transition-all duration-500 ease-[var(--ease-spring)]"
          style={{ left: box.left, top: box.top, width: box.width, height: box.height }}
        />
      )}
      {options.map(option => (
        <button
          key={option.value}
          type="button"
          data-active={value === option.value}
          aria-pressed={value === option.value}
          onClick={() => onChange(option.value)}
          className={`relative min-h-10 rounded-lg px-5 text-sm font-semibold transition-colors duration-300 ${value === option.value ? 'text-ink' : 'text-secondary hover:text-ink'}`}
        >
          {option.label}
        </button>
      ))}
    </div>
  )
}

export interface Clause {
  title: string
  source: string
  section?: string
  page?: number | null
  text: string
  /** A phrase from the source record to mark inside the quote. */
  highlight?: string
  href?: string
  linkLabel?: string
}

function MarkedText({ text, highlight }: { text: string; highlight?: string }) {
  const needle = highlight?.trim()
  const index = needle ? text.toLowerCase().indexOf(needle.toLowerCase()) : -1
  if (!needle || index < 0) return <>{text}</>
  return (
    <>
      {text.slice(0, index)}
      <mark className="marker">{text.slice(index, index + needle.length)}</mark>
      {text.slice(index + needle.length)}
    </>
  )
}

export function Exhibit({ clause, clamp = false, className = '' }: { clause: Clause; clamp?: boolean; className?: string }) {
  const showSource = clause.source !== clause.title
  const location = [showSource ? clause.source : '', clause.section ?? '', clause.page ? `Page ${clause.page}` : ''].filter(Boolean)

  return (
    <article className={`exhibit flex min-w-0 flex-col p-6 ${className}`}>
      <h3 className="pr-6 text-sm font-bold">{clause.title}</h3>
      {location.length > 0 && (
        <p className="mt-1 flex flex-wrap gap-x-3 text-xs text-ink-soft">
          {location.map(part => <span key={part}>{part}</span>)}
        </p>
      )}
      <blockquote className={`quote mt-4 ${clamp ? 'line-clamp-5' : ''}`}>
        <MarkedText text={clause.text} highlight={clause.highlight} />
      </blockquote>
      {clause.href && (
        <Link href={clause.href} className="mt-auto inline-block self-start pt-5 text-sm font-semibold text-ink underline decoration-sand decoration-1 underline-offset-4 hover:decoration-2">
          {clause.linkLabel ?? 'Open source'}
        </Link>
      )}
    </article>
  )
}

/** Draws the link between two exhibits: across on wide screens, down on narrow ones. */
function TraceThread() {
  return (
    <div aria-hidden="true" className="relative flex h-16 items-center justify-center lg:h-auto lg:w-24">
      <svg className="absolute inset-0 hidden h-full w-full [animation:reveal-x_900ms_350ms_var(--ease-out)_backwards] lg:block" viewBox="0 0 96 100" preserveAspectRatio="none">
        <path d="M0 30 C 48 30, 48 70, 96 70" fill="none" stroke="var(--critical)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
        <path d="M0 70 C 48 70, 48 30, 96 30" fill="none" stroke="var(--border-strong)" strokeWidth="1.5" vectorEffect="non-scaling-stroke" className="flow" />
      </svg>
      <svg className="absolute inset-y-0 left-1/2 h-full w-2 -translate-x-1/2 lg:hidden" viewBox="0 0 8 64" preserveAspectRatio="none">
        <path d="M4 0 V64" fill="none" stroke="var(--critical)" strokeWidth="2" className="flow" />
      </svg>
      <span className="relative flex h-11 w-11 items-center justify-center">
        <span className="absolute inset-0 animate-ping rounded-full bg-critical opacity-20 [animation-duration:2.4s]" />
        <span className="pop relative flex h-11 w-11 items-center justify-center rounded-full border-2 border-critical bg-paper text-critical" style={{ animationDelay: '650ms' }}>
          <ArrowLeftRight size={18} className="rotate-90 lg:rotate-0" />
        </span>
      </span>
    </div>
  )
}

export function ClauseComparison({
  left,
  right,
  gap,
  clamp = false,
}: {
  left: Clause
  right: Clause
  gap?: string
  clamp?: boolean
}) {
  return (
    <div className="space-y-5">
      <div className="grid lg:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)]">
        <Exhibit clause={left} clamp={clamp} className="animate-rise" />
        <TraceThread />
        <Exhibit clause={right} clamp={clamp} className="animate-rise [animation-delay:160ms]" />
      </div>
      {gap && <p className="max-w-3xl text-[15px] text-secondary">{gap}</p>}
    </div>
  )
}

export function EmptyState({ title, description, action, bare = false }: { title: string; description?: string; action?: ReactNode; bare?: boolean }) {
  return (
    <div className={`animate-fade flex flex-col items-center justify-center gap-2 px-6 py-12 text-center ${bare ? '' : 'rounded-[var(--radius-panel)] border border-dashed border-border-strong'}`}>
      <svg width="76" height="28" viewBox="0 0 76 28" aria-hidden="true" className="mb-2">
        <path d="M8 20 L28 8 L48 20 L68 8" fill="none" stroke="var(--border-strong)" strokeWidth="1.5" className="flow" />
        {[[8, 20], [28, 8], [48, 20], [68, 8]].map(([x, y]) => <circle key={x} cx={x} cy={y} r="4" fill="var(--linen)" stroke="var(--edge)" strokeWidth="1.5" />)}
      </svg>
      <h2 className="section-title">{title}</h2>
      {description && <p className="max-w-md text-sm text-secondary">{description}</p>}
      {action && <div className="mt-3">{action}</div>}
    </div>
  )
}

export function ErrorState({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <div role="alert" className="animate-rise flex flex-wrap items-center justify-between gap-4 rounded-[var(--radius-card)] border border-[rgb(159_38_23/30%)] bg-critical-surface p-4 text-sm text-critical">
      <span className="min-w-0 break-words">{message}</span>
      <button type="button" onClick={onRetry} className="btn border-[rgb(159_38_23/45%)] hover:bg-critical-surface">Retry</button>
    </div>
  )
}

export function Skeleton({ rows = 3 }: { rows?: number }) {
  return (
    <div aria-label="Loading" role="status" className="space-y-3">
      {Array.from({ length: rows }, (_, index) => <div key={index} className="shimmer h-14 rounded-[var(--radius-card)]" style={{ animationDelay: `${index * 110}ms` }} />)}
      <span className="sr-only">Loading content</span>
    </div>
  )
}
