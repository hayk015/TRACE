"use client"

import { useEffect } from "react"

declare global {
  interface Window {
    TRACE_getAuthToken?: () => Promise<string | null>
    TRACE_uploadDocument?: (file: File) => Promise<unknown>
  }
}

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
  useEffect(() => {
    window.TRACE_getAuthToken = async () => {
      try {
        const { auth, isFirebaseConfigured } = await import("@/lib/firebase")
        if (isFirebaseConfigured && auth.currentUser) {
          return auth.currentUser.getIdToken()
        }
      } catch {
        // The backend verifies any fallback demo token independently.
      }
      return process.env.NEXT_PUBLIC_DEMO_MODE !== "false"
        ? localStorage.getItem("trace_token")
        : null
    }
    window.TRACE_uploadDocument = async (file) => {
      const { api } = await import("@/lib/api")
      return api.uploadDocument(file)
    }
    return () => {
      delete window.TRACE_getAuthToken
      delete window.TRACE_uploadDocument
    }
  }, [])

  // Always pass the API base so the static SPA never falls back to localhost.
  // In production this is the deployed backend URL set via NEXT_PUBLIC_API_URL.
  // In development the Next.js rewrite proxy at /api/v1/* handles requests, so
  // we pass a relative "/api/v1" which works for any host.
  const apiBase =
    process.env.NEXT_PUBLIC_API_URL || "/api/v1"

  const params = new URLSearchParams({ view, api: apiBase, v: "20261109" })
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
