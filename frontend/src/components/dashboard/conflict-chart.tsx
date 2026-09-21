"use client"

import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts"

export function ConflictChart({ overview = {} }: { overview?: Record<string, number> }) {
  const labels: Record<string, string> = { CONTRACT_VS_POLICY: "Contract-Policy", CONTRACT_VS_REGULATION: "Contract-Reg", POLICY_VS_REGULATION: "Policy-Reg", CONTRACT_VS_CONTRACT: "Contract-Contract" }
  const data = Object.entries(overview).map(([name, value]) => ({ name: labels[name] || name, value }))
  return <div className="h-[300px] w-full">{data.length === 0 ? <div className="h-full flex items-center justify-center text-sm text-muted-foreground">Conflict data will appear after analysis.</div> : <ResponsiveContainer width="100%" height="100%"><BarChart data={data} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}><CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#334155" /><XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis allowDecimals={false} tick={{ fill: '#94a3b8', fontSize: 12 }} axisLine={false} tickLine={false} /><Tooltip cursor={{ fill: '#334155', opacity: 0.4 }} contentStyle={{ backgroundColor: '#1e293b', border: 'none', borderRadius: '8px', color: '#f8fafc' }} /><Bar dataKey="value" fill="#3b82f6" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer>}</div>
}
