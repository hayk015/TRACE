import { type ClassValue, clsx } from "clsx"
import { twMerge } from "tailwind-merge"
import { differenceInCalendarDays, endOfWeek, format, formatDistanceToNow, isValid, parseISO, startOfDay } from "date-fns"
import type { Deadline, DocumentListItem, Finding } from "@/lib/api"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

function parseSafeDate(date?: Date | string | null): Date | null {
  if (!date) return null
  if (date instanceof Date) return isValid(date) ? date : null
  const iso = parseISO(date)
  if (isValid(iso)) return iso
  const fallback = new Date(date)
  return isValid(fallback) ? fallback : null
}

export function formatDate(date?: Date | string | null) {
  const parsed = parseSafeDate(date)
  return parsed ? format(parsed, "MMM d, yyyy") : 'Date not provided'
}

export function formatComplianceDate(date: Date | string) {
  const parsed = typeof date === 'string' ? parseISO(date) : date
  return isValid(parsed) ? format(parsed, "d MMM yyyy") : 'Date not provided'
}

export function formatRelativeTime(date?: Date | string | null) {
  const parsed = parseSafeDate(date)
  return parsed ? formatDistanceToNow(parsed, { addSuffix: true }) : 'Recent'
}

let todayOverride: Date | null = null

export function getToday() {
  return startOfDay(todayOverride ? new Date(todayOverride) : new Date())
}

export function setTodayOverride(date: Date | null) {
  todayOverride = date ? startOfDay(new Date(date)) : null
}

export function getDeadlineBucket(deadlineDate: string | null, today: Date): 'overdue' | 'week' | 'later' | 'undated' {
  if (!deadlineDate) return 'undated'
  const parsed = parseISO(deadlineDate)
  if (!isValid(parsed)) return 'undated'
  const due = startOfDay(parsed)
  if (due < today) return 'overdue'
  if (due <= endOfWeek(today, { weekStartsOn: 1 })) return 'week'
  return 'later'
}

export function getDaysUntil(deadlineDate: string, today: Date) {
  const parsed = parseISO(deadlineDate)
  return isValid(parsed) ? differenceInCalendarDays(startOfDay(parsed), today) : null
}

export function isOpenConflict(finding: Finding) {
  const type = (finding.finding_type || '').toUpperCase()
  const status = (finding.status || '').toUpperCase()
  return !['RESOLVED', 'DISMISSED'].includes(status) && (type.includes('CONFLICT') || type.includes('INCONSISTENCY'))
}

export function isContractDocument(document: DocumentListItem) {
  const type = (document.document_type || '').toUpperCase()
  return ['MSA', 'SOW', 'NDA', 'SLA', 'DPA'].includes(type) || type.includes('AGREEMENT') || type.includes('CONTRACT')
}

export function getAffectedContracts(findings: Finding[], documents: DocumentListItem[]) {
  const affectedIds = new Set(
    findings.filter(isOpenConflict).flatMap(finding => finding.document_ids || []),
  )
  return documents.filter(document => affectedIds.has(document.id) && isContractDocument(document))
}

export function sortDeadlinesByDate(records: Deadline[], today: Date) {
  return [...records].sort((a, b) => {
    const bucketOrder = { overdue: 0, week: 1, later: 2, undated: 3 }
    const leftBucket = getDeadlineBucket(a.deadline_date, today)
    const rightBucket = getDeadlineBucket(b.deadline_date, today)
    if (leftBucket !== rightBucket) return bucketOrder[leftBucket] - bucketOrder[rightBucket]
    if (leftBucket === 'undated') return 0
    const left = parseISO(a.deadline_date as string).getTime()
    const right = parseISO(b.deadline_date as string).getTime()
    return left - right
  })
}

export function getRiskColor(level: string) {
  switch (level.toLowerCase()) {
    case 'critical': return 'bg-red-500/10 text-red-500 border-red-500/20'
    case 'high': return 'bg-orange-500/10 text-orange-500 border-orange-500/20'
    case 'medium': return 'bg-yellow-500/10 text-yellow-500 border-yellow-500/20'
    case 'low': return 'bg-green-500/10 text-green-500 border-green-500/20'
    default: return 'bg-slate-500/10 text-slate-500 border-slate-500/20'
  }
}

export function getConfidenceColor(percentage: number) {
  if (percentage >= 90) return 'text-green-500'
  if (percentage >= 70) return 'text-yellow-500'
  return 'text-red-500'
}

export function truncateText(text: string, length: number) {
  if (text.length <= length) return text
  return text.substring(0, length) + "..."
}

/** Display form of an API enum: "VENDOR_AGREEMENT" -> "Vendor agreement". Short acronyms are kept. */
export function humanize(value: string) {
  if (!value) return ''
  if (!/^[A-Z0-9_]+$/.test(value)) return value
  if (!value.includes('_') && value.length <= 4 && !['HIGH', 'LOW', 'OPEN'].includes(value)) return value
  const words = value.toLowerCase().replace(/_/g, ' ')
  return words.charAt(0).toUpperCase() + words.slice(1)
}
