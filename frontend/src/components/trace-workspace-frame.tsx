"use client"

interface TraceWorkspaceFrameProps {
  view?: string
  findingId?: string
  authenticated?: boolean
}

export function TraceWorkspaceFrame({
  view = "dashboard",
  findingId,
  authenticated = true,
}: TraceWorkspaceFrameProps) {
  // Always pass the API base so the static SPA never falls back to localhost.
  // In production this is the deployed backend URL set via NEXT_PUBLIC_API_URL.
  // In development the Next.js rewrite proxy at /api/v1/* handles requests, so
  // we pass a relative "/api/v1" which works for any host.
  const apiBase =
    process.env.NEXT_PUBLIC_API_URL || "/api/v1"

  const params = new URLSearchParams({ view, api: apiBase })
  if (authenticated) params.set("session", "1")
  if (findingId) params.set("finding", findingId)

  return (
    <iframe
      title="TRACE Enterprise Compliance Intelligence"
      src={`/trace/index.html?${params.toString()}`}
      className="block h-screen w-full border-0"
    />
  )
}
