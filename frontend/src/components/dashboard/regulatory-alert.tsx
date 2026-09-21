"use client"

import { ArrowRight, ShieldAlert, Zap } from "lucide-react"
import { Button } from "@/components/ui/button"
import Link from "next/link"
import { Finding } from "@/types"

export function RegulatoryAlert({ finding }: { finding?: Finding }) {
  const id = finding?.reference || finding?.id || "FIND-1024"
  const title = finding?.title || "CERT-In 6-hour cyber incident mandate detected"
  const description = finding?.description || "The seeded regulatory profile is connected to the CloudHost agreement and internal incident response plan."
  return <div className="relative overflow-hidden rounded-xl border border-rose-500/30 bg-gradient-to-r from-rose-950/40 via-background to-amber-950/20 p-4 sm:p-5 shadow-lg"><div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4"><div className="flex items-start gap-3.5"><div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-rose-500/20 border border-rose-500/30 text-rose-400"><ShieldAlert className="h-5 w-5 animate-pulse" /></div><div><div className="flex items-center gap-2"><span className="text-xs font-semibold uppercase tracking-wider text-rose-400 flex items-center gap-1"><Zap className="h-3 w-3" /> Live regulatory impact alert</span><span className="rounded-full bg-rose-500/20 px-2 py-0.5 text-[10px] font-medium text-rose-300 border border-rose-500/30">Active workspace</span></div><h3 className="text-base font-semibold text-foreground mt-0.5">{title} — {id}</h3><p className="text-xs text-muted-foreground mt-1 max-w-3xl">{description}</p></div></div><div className="flex items-center gap-2.5 shrink-0 self-end sm:self-center"><Link href={`/findings/${id}`}><Button size="sm" className="bg-rose-600 hover:bg-rose-500 text-white gap-1.5 shadow-md">Investigate proof <ArrowRight className="h-4 w-4" /></Button></Link></div></div></div>
}
