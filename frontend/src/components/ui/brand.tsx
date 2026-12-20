/** The TRACE mark: one thread linking three records. */
export function TraceMark({ size = 40, animated = false }: { size?: number; animated?: boolean }) {
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" aria-hidden="true" className="shrink-0">
      <rect width="40" height="40" rx="11" fill="var(--ink)" />
      <path
        d="M10 28 L17 14 L25 24 L31 11"
        pathLength={1}
        fill="none"
        stroke="var(--sand)"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
        className={animated ? 'draw' : undefined}
      />
      <circle cx="10" cy="28" r="3.4" fill="var(--porcelain)" />
      <circle cx="17" cy="14" r="2.6" fill="var(--sand)" />
      <circle cx="25" cy="24" r="2.6" fill="var(--sand)" />
      <circle cx="31" cy="11" r="3.4" fill="var(--porcelain)" />
    </svg>
  )
}
