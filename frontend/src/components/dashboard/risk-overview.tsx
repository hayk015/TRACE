"use client"

import { PieChart, Pie, Cell, ResponsiveContainer, Legend, Tooltip } from "recharts"

const colors: Record<string, string> = { CRITICAL: "#ef4444", HIGH: "#f97316", MEDIUM: "#eab308", LOW: "#22c55e" }

export function RiskOverview({ distribution = {} }: { distribution?: Record<string, number> }) {
  const data = Object.entries(distribution).map(([name, value]) => ({ name: name[0] + name.slice(1).toLowerCase(), value, color: colors[name] || "#64748b" }))
  return <div className="h-[300px] w-full">{data.length === 0 ? <div className="h-full flex items-center justify-center text-sm text-muted-foreground">Risk data will appear after analysis.</div> : <ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={data} cx="50%" cy="50%" innerRadius={60} outerRadius={100} paddingAngle={2} dataKey="value">{data.map((entry, index) => <Cell key={`cell-${index}`} fill={entry.color} />)}</Pie><Tooltip contentStyle={{ backgroundColor: '#1e293b', border: 'none', borderRadius: '8px', color: '#f8fafc' }} /><Legend verticalAlign="bottom" height={36} /></PieChart></ResponsiveContainer>}</div>
}
