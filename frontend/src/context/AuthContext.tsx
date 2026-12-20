'use client'

import React, { createContext, useContext, useEffect, useState } from 'react'

export interface UserProfile {
  id?: string
  uid?: string
  email: string
  full_name: string
  role: string
}

interface AuthContextValue {
  user: UserProfile | null
  userProfile: UserProfile | null
  loading: boolean
  login: (email: string, password: string) => Promise<void>
  register: (fullName: string, email: string, password: string, role?: string) => Promise<void>
  logout: () => Promise<void>
}

const AuthContext = createContext<AuthContextValue>({
  user: null,
  userProfile: null,
  loading: true,
  login: async () => {},
  register: async () => {},
  logout: async () => {},
})

const API_BASE = process.env.NEXT_PUBLIC_API_URL || '/api/v1'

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
      const response = await fetch(`${API_BASE}/auth/me`, {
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

  const login = async (email: string, password: string) => {
    const { isFirebaseConfigured, loginWithFirebase } = await import('@/lib/firebase')
    if (isFirebaseConfigured) {
      const { user: firebaseUser, idToken } = await loginWithFirebase(email, password)
      const mappedUser: UserProfile = {
        uid: firebaseUser.uid,
        email: firebaseUser.email || email,
        full_name: firebaseUser.displayName || email.split('@')[0],
        role: 'ANALYST',
      }
      localStorage.removeItem('trace_token')
      localStorage.setItem('trace_current_user', JSON.stringify(mappedUser))
      const syncRes = await fetch(`${API_BASE}/firebase/auth/sync`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id_token: idToken, full_name: mappedUser.full_name, role: mappedUser.role }),
      })
      if (!syncRes.ok) {
        throw new Error('Firebase sign-in succeeded, but the TRACE backend could not verify this account.')
      }
      setUser(mappedUser)
      return
    }

    if (process.env.NEXT_PUBLIC_DEMO_MODE === 'false') {
      throw new Error('Firebase Authentication is not configured for this deployment.')
    }

    const body = new URLSearchParams({ username: email, password })
    const res = await fetch(`${API_BASE}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body,
    })
    if (!res.ok) {
      const data = await res.json().catch(() => ({}))
      throw new Error(data.detail || 'Invalid email or password')
    }
    const data = await res.json()
    if (data.access_token) {
      localStorage.setItem('trace_token', data.access_token)
      const meRes = await fetch(`${API_BASE}/auth/me`, {
        headers: { Authorization: `Bearer ${data.access_token}` },
      })
      if (meRes.ok) {
        const meData = await meRes.json() as UserProfile
        localStorage.setItem('trace_current_user', JSON.stringify(meData))
        setUser(meData)
        return
      }
    }
    const fallbackUser: UserProfile = { email, full_name: email.split('@')[0], role: 'ANALYST' }
    setUser(fallbackUser)
    localStorage.setItem('trace_current_user', JSON.stringify(fallbackUser))
  }

  const register = async (fullName: string, email: string, password: string, role = 'ANALYST') => {
    const { isFirebaseConfigured, registerWithFirebase } = await import('@/lib/firebase')
    if (isFirebaseConfigured) {
      const { user: firebaseUser, idToken } = await registerWithFirebase(email, password, fullName)
      const mappedUser: UserProfile = {
        uid: firebaseUser.uid,
        email: firebaseUser.email || email,
        full_name: fullName || email.split('@')[0],
        role,
      }
      localStorage.removeItem('trace_token')
      localStorage.setItem('trace_current_user', JSON.stringify(mappedUser))
      const syncRes = await fetch(`${API_BASE}/firebase/auth/sync`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id_token: idToken, full_name: mappedUser.full_name, role }),
      })
      if (!syncRes.ok) {
        throw new Error('Firebase registration succeeded, but backend sync failed.')
      }
      setUser(mappedUser)
      return
    }

    if (process.env.NEXT_PUBLIC_DEMO_MODE === 'false') {
      throw new Error('Firebase Authentication is not configured for this deployment.')
    }

    const res = await fetch(`${API_BASE}/auth/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password, full_name: fullName, role }),
    })
    if (!res.ok) {
      const data = await res.json().catch(() => ({}))
      throw new Error(data.detail || 'Registration failed')
    }
    await login(email, password)
  }

  const logout = async () => {
    localStorage.removeItem('trace_token')
    localStorage.removeItem('trace_current_user')
    setUser(null)
    try {
      const { isFirebaseConfigured, logoutFirebase } = await import('@/lib/firebase')
      if (isFirebaseConfigured) await logoutFirebase()
    } catch { }
  }

  return (
    <AuthContext.Provider value={{ user, userProfile: user, loading, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  )
}

export function useAuth() {
  return useContext(AuthContext)
}
