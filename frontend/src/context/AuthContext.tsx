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
  logout: async () => {},
})

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<UserProfile | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    // Check for a locally-stored user (backend login or demo mode)
    const loadLocalUser = () => {
      try {
        const raw = localStorage.getItem('trace_current_user')
        if (raw) {
          const parsed = JSON.parse(raw) as UserProfile
          setUser(parsed)
          return true
        }
      } catch (_) {}
      return false
    }

    // Try Firebase auth first (only if proper credentials exist)
    const firebaseApiKey = process.env.NEXT_PUBLIC_FIREBASE_API_KEY || ''
    const isFirebaseConfigured =
      firebaseApiKey &&
      firebaseApiKey !== 'your-web-api-key-from-firebase-console' &&
      !firebaseApiKey.includes('Dummy')

    if (isFirebaseConfigured) {
      // Dynamically import Firebase to avoid crashing when not configured
      import('@/lib/firebase')
        .then(({ subscribeToAuth, getUserProfile }) => {
          const unsubscribe = subscribeToAuth(async (firebaseUser) => {
            if (firebaseUser) {
              try {
                const profile = await getUserProfile(firebaseUser.uid)
                const mapped: UserProfile = profile
                  ? profile
                  : {
                      uid: firebaseUser.uid,
                      email: firebaseUser.email ?? '',
                      full_name:
                        firebaseUser.displayName ??
                        firebaseUser.email?.split('@')[0] ??
                        'User',
                      role: 'ANALYST',
                    }
                setUser(mapped)
                localStorage.setItem('trace_current_user', JSON.stringify(mapped))
              } catch (_) {
                // Fallback to local user
                loadLocalUser()
              }
            } else {
              // Firebase says no user — check local storage before clearing
              const hasLocal = loadLocalUser()
              if (!hasLocal) setUser(null)
            }
            setLoading(false)
          })
          return () => unsubscribe()
        })
        .catch(() => {
          // Firebase import failed — fall back to local
          loadLocalUser()
          setLoading(false)
        })
    } else {
      // Firebase not configured — use local/backend auth only
      loadLocalUser()
      setLoading(false)
    }
  }, [])

  const logout = async () => {
    // Clear local auth state
    localStorage.removeItem('trace_token')
    localStorage.removeItem('trace_current_user')
    setUser(null)

    // Also sign out of Firebase if available
    try {
      const firebaseApiKey = process.env.NEXT_PUBLIC_FIREBASE_API_KEY || ''
      const isFirebaseConfigured =
        firebaseApiKey &&
        firebaseApiKey !== 'your-web-api-key-from-firebase-console' &&
        !firebaseApiKey.includes('Dummy')
      if (isFirebaseConfigured) {
        const { logoutFirebase } = await import('@/lib/firebase')
        await logoutFirebase()
      }
    } catch (_) {}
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
