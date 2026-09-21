"use client"

import { FileText, ListChecks, AlertTriangle, ShieldAlert, Scale, FileSignature } from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { DashboardKPIs } from "@/types"

export function KPICards({ data }: { data?: DashboardKPIs }) {
  const kpis = [
    { title: "IT Documents", value: data?.total_documents ?? 0, trend: "Live workspace count", subtext: "Contracts, policies & laws", icon: FileText, color: "text-blue-500" },
    { title: "Obligations Tracked", value: data?.total_obligations ?? 0, trend: "Extracted from sources", subtext: "With page & clause evidence", icon: ListChecks, color: "text-emerald-500" },
    { title: "Active Conflicts", value: data?.total_conflicts ?? 0, trend: "Evidence-backed review", subtext: "Contract ↔ regulation / policy", icon: AlertTriangle, color: "text-amber-500" },
    { title: "High-Risk Issues", value: data?.high_risk_count ?? 0, trend: "Requires action", subtext: "Critical IT exposure", icon: ShieldAlert, color: "text-rose-500" },
    { title: "Regulatory Changes", value: data?.regulatory_changes_count ?? 0, trend: "Monitoring profile", subtext: "CERT-In, DPDP, TRAI & DPBI", icon: Scale, color: "text-purple-500" },
    { title: "Affected Contracts", value: data?.affected_contracts_count ?? 0, trend: "Impact traversal", subtext: "Vendors & customers", icon: FileSignature, color: "text-indigo-500" },
  ]

  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
      {kpis.map((kpi) => (
        <Card key={kpi.title} className="border-border/50 bg-card/60 backdrop-blur-sm shadow-sm hover:border-primary/40 transition-colors">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-xs font-medium text-muted-foreground">{kpi.title}</CardTitle>
            <kpi.icon className={`h-4 w-4 ${kpi.color}`} />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold tracking-tight">{kpi.value}</div>
            <p className="text-[11px] font-medium text-primary mt-1">{kpi.trend}</p>
            <p className="text-[10px] text-muted-foreground truncate">{kpi.subtext}</p>
          </CardContent>
        </Card>
      ))}
    </div>
  )
}
