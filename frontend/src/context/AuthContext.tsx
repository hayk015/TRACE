'use client'

import React, { createContext, useContext, useEffect, useState } from 'react'

export interface UserProfile {
  uid?: string
  email: string
  full_name: string
  role: string
}

interface AuthContextValue {
  user: UserProfile | null
  userProfile: UserProfile | null
  loading: boolean
  logout: () => Promise<void>
}

const AuthContext = createContext<AuthContextValue>({
  user: null,
  userProfile: null,
  loading: true,
  logout: async () => { },
})

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<UserProfile | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let active = true
    let unsubscribe: (() => void) | undefined

    const loadBackendDemoUser = async () => {
      if (process.env.NEXT_PUBLIC_DEMO_MODE === 'false') {
        if (active) setUser(null)
        return
      }
      const token = localStorage.getItem('trace_token')
      if (!token) {
        if (active) setUser(null)
        return
      }
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL || '/api/v1'}/auth/me`, {
        headers: { Authorization: `Bearer ${token}` },
      })
      if (!response.ok) {
        localStorage.removeItem('trace_token')
        localStorage.removeItem('trace_current_user')
        if (active) setUser(null)
        return
      }
      const verifiedUser = await response.json() as UserProfile
      if (active) setUser(verifiedUser)
      localStorage.setItem('trace_current_user', JSON.stringify(verifiedUser))
    }

    const initializeAuth = async () => {
      try {
        const firebase = await import('@/lib/firebase')
        if (!firebase.isFirebaseConfigured) {
          await loadBackendDemoUser()
          if (active) setLoading(false)
          return
        }
        unsubscribe = firebase.subscribeToAuth((firebaseUser) => {
          if (!active) return
          if (!firebaseUser) {
            setUser(null)
            localStorage.removeItem('trace_current_user')
          } else {
            const mapped: UserProfile = {
              uid: firebaseUser.uid,
              email: firebaseUser.email ?? '',
              full_name: firebaseUser.displayName ?? firebaseUser.email?.split('@')[0] ?? 'User',
              role: 'ANALYST',
            }
            setUser(mapped)
            localStorage.setItem('trace_current_user', JSON.stringify(mapped))
          }
          setLoading(false)
        })
      } catch {
        await loadBackendDemoUser()
        if (active) setLoading(false)
      }
    }

    void initializeAuth().catch(() => {
      if (active) {
        setUser(null)
        setLoading(false)
      }
    })
    return () => {
      active = false
      unsubscribe?.()
    }
  }, [])

  const logout = async () => {
    // Clear local auth state
    localStorage.removeItem('trace_token')
    localStorage.removeItem('trace_current_user')
    setUser(null)

    // Also sign out of Firebase if available
    try {
      const { isFirebaseConfigured, logoutFirebase } = await import('@/lib/firebase')
      if (isFirebaseConfigured) await logoutFirebase()
    } catch (_) { }
  }

  return (
    <AuthContext.Provider value={{ user, userProfile: user, loading, logout }}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  return useContext(AuthContext)
}

export default AuthProvider
