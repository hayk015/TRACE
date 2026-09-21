"use client"

import { FileText, AlertCircle, CheckCircle2, RefreshCw, Activity } from "lucide-react"
import { ActivityEvent } from "@/types"

const icons = { DOCUMENT_INGESTED: FileText, CONFLICT_DETECTED: AlertCircle, FINDING_CREATED: AlertCircle, FINDING_VERIFIED: CheckCircle2, REGULATORY_CHANGE: RefreshCw }

export function RecentActivity({ activities = [] }: { activities?: ActivityEvent[] }) {
  return <div className="space-y-5">
    {activities.length === 0 ? <p className="text-sm text-muted-foreground">Activity will appear as the workspace changes.</p> : activities.map((activity) => {
      const Icon = icons[activity.event_type as keyof typeof icons] || Activity
      const color = activity.severity === "CRITICAL" || activity.severity === "HIGH" ? "text-rose-500" : activity.severity === "SUCCESS" ? "text-emerald-500" : "text-blue-500"
      return <div key={activity.id} className="flex items-start gap-3"><div className={`mt-0.5 rounded-full bg-muted p-1.5 ${color}`}><Icon className="h-4 w-4" /></div><div className="flex-1 space-y-1"><p className="text-sm font-medium leading-tight">{activity.title}</p><p className="text-xs text-muted-foreground">{activity.description}</p><p className="text-[11px] text-muted-foreground">{activity.timestamp}</p></div></div>
    })}
  </div>
}
