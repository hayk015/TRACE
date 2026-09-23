'use client'

import { useEffect } from 'react'
import { useAuth } from '@/context/AuthContext'

/**
 * Sets/clears a cookie 'trace_firebase_session' so Next.js middleware
 * can gate protected routes without running Firebase client SDK in the edge runtime.
 *
 * Also respects local/backend auth (trace_token / trace_current_user in localStorage)
 * so the app works even when Firebase credentials are not configured.
 */
export function FirebaseSessionManager() {
  const { user } = useAuth()

  useEffect(() => {
    const hasLocalSession =
      typeof window !== 'undefined' &&
      (!!localStorage.getItem('trace_token') || !!localStorage.getItem('trace_current_user'))

    if (user || hasLocalSession) {
      document.cookie = 'trace_firebase_session=1; path=/; max-age=86400; SameSite=Lax'
    } else {
      document.cookie = 'trace_firebase_session=; path=/; max-age=0; SameSite=Lax'
    }
  }, [user])

  return null
}
