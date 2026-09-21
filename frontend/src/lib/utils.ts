import { type ClassValue, clsx } from "clsx"
import { twMerge } from "tailwind-merge"
import { format, formatDistanceToNow } from "date-fns"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatDate(date: Date | string) {
  return format(new Date(date), "MMM d, yyyy")
}

export function formatRelativeTime(date: Date | string) {
  return formatDistanceToNow(new Date(date), { addSuffix: true })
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
