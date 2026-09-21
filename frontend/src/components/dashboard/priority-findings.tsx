"use client"

import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { RiskBadge } from "@/components/common/risk-badge"
import { ArrowRight, Server } from "lucide-react"
import Link from "next/link"
import { Finding } from "@/types"

export function PriorityFindings({ findings = [] }: { findings?: Finding[] }) {
  return (
    <div className="overflow-x-auto">
      {findings.length === 0 ? <p className="text-sm text-muted-foreground py-8">No findings have been generated yet.</p> : (
        <Table>
          <TableHeader><TableRow className="hover:bg-transparent border-border/40">
            <TableHead className="w-[90px] text-xs">ID</TableHead><TableHead className="text-xs">Issue & System</TableHead>
            <TableHead className="text-xs">Domain</TableHead><TableHead className="text-xs text-center">Confidence</TableHead>
            <TableHead className="text-xs text-center">Risk</TableHead><TableHead className="text-xs">Priority</TableHead><TableHead className="text-right text-xs">Action</TableHead>
          </TableRow></TableHeader>
          <TableBody>{findings.map((f) => {
            const id = f.reference || f.id
            return <TableRow key={f.id} className="hover:bg-muted/40 border-border/30">
              <TableCell className="font-mono text-xs font-semibold text-primary">{id}</TableCell>
              <TableCell><div className="font-medium text-xs text-foreground line-clamp-1">{f.title}</div><div className="text-[11px] text-muted-foreground flex items-center gap-1 mt-0.5"><Server className="h-3 w-3" /><span>{f.affected_systems?.[0] || "Workspace scope"}</span><span className="mx-1">•</span><span>{f.affected_document_count || f.affected_documents || 1} docs</span></div></TableCell>
              <TableCell><span className="text-[11px] font-medium text-muted-foreground bg-muted/60 px-2 py-0.5 rounded">{f.legal_domain || "REVIEW"}</span></TableCell>
              <TableCell className="text-center font-mono text-xs font-semibold"><span className="text-amber-400">{f.conflict_confidence ?? 0}%</span></TableCell>
              <TableCell className="text-center font-mono text-xs font-bold"><span className={Number(f.risk_score || 0) >= 80 ? "text-rose-500" : "text-amber-500"}>{f.risk_score ?? 0}</span></TableCell>
              <TableCell><RiskBadge level={f.priority as any} /></TableCell>
              <TableCell className="text-right"><Link href={`/findings/${id}`}><span className="inline-flex items-center gap-1 text-xs text-primary hover:underline font-medium">Proof <ArrowRight className="h-3 w-3" /></span></Link></TableCell>
            </TableRow>
          })}</TableBody>
        </Table>
      )}
    </div>
  )
}
