"use client"

interface ConfidenceMeterProps {
  percentage: number
  size?: 'sm' | 'md' | 'lg'
}

export function ConfidenceMeter({ percentage, size = 'md' }: ConfidenceMeterProps) {
  const getColor = (pct: number) => {
    if (pct >= 90) return 'stroke-green-500'
    if (pct >= 70) return 'stroke-yellow-500'
    return 'stroke-red-500'
  }

  const getTrackColor = (pct: number) => {
    if (pct >= 90) return 'stroke-green-500/20'
    if (pct >= 70) return 'stroke-yellow-500/20'
    return 'stroke-red-500/20'
  }

  const dimensions = {
    sm: { radius: 16, stroke: 3, text: 'text-xs' },
    md: { radius: 24, stroke: 4, text: 'text-sm' },
    lg: { radius: 36, stroke: 6, text: 'text-xl' }
  }

  const d = dimensions[size]
  const circumference = 2 * Math.PI * d.radius
  const strokeDashoffset = circumference - (percentage / 100) * circumference

  return (
    <div className="relative inline-flex items-center justify-center">
      <svg
        className="transform -rotate-90"
        width={d.radius * 2 + d.stroke * 2}
        height={d.radius * 2 + d.stroke * 2}
      >
        <circle
          className={getTrackColor(percentage)}
          strokeWidth={d.stroke}
          fill="transparent"
          r={d.radius}
          cx={d.radius + d.stroke}
          cy={d.radius + d.stroke}
        />
        <circle
          className={`${getColor(percentage)} transition-all duration-1000 ease-in-out`}
          strokeWidth={d.stroke}
          strokeDasharray={circumference}
          strokeDashoffset={strokeDashoffset}
          strokeLinecap="round"
          fill="transparent"
          r={d.radius}
          cx={d.radius + d.stroke}
          cy={d.radius + d.stroke}
        />
      </svg>
      <div className={`absolute font-bold ${d.text} ${getColor(percentage).replace('stroke-', 'text-')}`}>
        {percentage}%
      </div>
    </div>
  )
}
