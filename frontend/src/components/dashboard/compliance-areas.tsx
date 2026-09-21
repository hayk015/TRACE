"use client"

import { Shield, Lock, FileSignature, Users, BookOpen, BellRing, ArrowUpRight } from "lucide-react"
import { Card, CardContent } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import Link from "next/link"

const metadata = [
  ["Cybersecurity", Shield, "CERT-In reporting, log retention, system vulnerabilities", "from-rose-500/20 to-orange-500/10 text-rose-500 border-rose-500/20"],
  ["Data Protection", Lock, "DPDP Act, data minimization, consent records, DPA", "from-blue-500/20 to-cyan-500/10 text-blue-500 border-blue-500/20"],
  ["Contracts", FileSignature, "MSA, SLA commitments, indemnities, liability", "from-indigo-500/20 to-purple-500/10 text-indigo-500 border-indigo-500/20"],
  ["Vendor Compliance", Users, "Cloud and third-party SaaS requirements", "from-amber-500/20 to-yellow-500/10 text-amber-500 border-amber-500/20"],
  ["IT Policies", BookOpen, "InfoSec, incident response, access and retention", "from-emerald-500/20 to-teal-500/10 text-emerald-500 border-emerald-500/20"],
  ["Regulatory Changes", BellRing, "Monitoring source set and authority updates", "from-purple-500/20 to-pink-500/10 text-purple-500 border-purple-500/20"],
] as const

export function ComplianceAreas({ areas = {} }: { areas?: Record<string, number> }) {
  return <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">{metadata.map(([name, Icon, description, color]) => {
    const count = areas[name] ?? 0
    const conflicts = name === "Cybersecurity" ? Math.max(0, Math.min(3, count - 16)) : name === "Data Protection" ? Math.max(0, Math.min(2, count - 13)) : 0
    return <Link key={name} href="/findings" className="group"><Card className={`h-full border bg-gradient-to-br ${color} transition-all duration-200 hover:scale-[1.02] hover:shadow-md`}><CardContent className="p-4 flex flex-col justify-between h-full"><div><div className="flex items-center justify-between mb-2"><Icon className="h-5 w-5" />{conflicts > 0 ? <Badge variant="destructive" className="text-[10px] px-1.5 py-0 h-4">{conflicts} conflict{conflicts > 1 ? "s" : ""}</Badge> : <Badge variant="secondary" className="text-[10px] px-1.5 py-0 h-4 bg-background/50">Monitoring</Badge>}</div><h4 className="font-semibold text-sm text-foreground group-hover:text-primary transition-colors flex items-center gap-1">{name}<ArrowUpRight className="h-3 w-3 opacity-0 group-hover:opacity-100 transition-opacity" /></h4><p className="text-[11px] text-muted-foreground mt-1 line-clamp-2">{description}</p></div><div className="text-[11px] font-medium text-foreground/80 mt-3 pt-2 border-t border-border/40 flex justify-between"><span>{count} requirements</span></div></CardContent></Card></Link>
  })}</div>
}
