"use client"

import { getRiskColor } from "@/lib/utils"
import { Shield, ShieldAlert, ShieldCheck, AlertTriangle } from "lucide-react"

interface RiskBadgeProps {
  level: string
  showIcon?: boolean
  className?: string
}

export function RiskBadge({ level, showIcon = true, className = "" }: RiskBadgeProps) {
  const getIcon = () => {
    switch (level.toLowerCase()) {
      case 'critical': return <ShieldAlert className="w-3 h-3 mr-1" />
      case 'high': return <AlertTriangle className="w-3 h-3 mr-1" />
      case 'medium': return <Shield className="w-3 h-3 mr-1" />
      case 'low': return <ShieldCheck className="w-3 h-3 mr-1" />
      default: return null
    }
  }

  return (
    <div className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${getRiskColor(level)} ${className}`}>
      {showIcon && getIcon()}
      {level.toUpperCase()}
    </div>
  )
}
