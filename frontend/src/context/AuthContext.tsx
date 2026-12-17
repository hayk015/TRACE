'use client'
import React, { createContext, useContext, useEffect, useState } from 'react'
import { api, type UserProfile } from '@/lib/api'

interface AuthContextValue { user: UserProfile | null; loading: boolean; login: (email: string, password: string) => Promise<void>; logout: () => void }
const AuthContext = createContext<AuthContextValue>({ user: null, loading: true, login: async () => {}, logout: () => {} })

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<UserProfile | null>(null)
  const [loading, setLoading] = useState(true)
  useEffect(() => {
    const token = localStorage.getItem('trace_token')
    if (!token) { setLoading(false); return }
    api.me()
      .then(setUser)
      .catch(() => { localStorage.removeItem('trace_token'); setUser(null) })
      .finally(() => setLoading(false))
  }, [])
  const login = async (email: string, password: string) => {
    const data = await api.login(email, password)
    localStorage.setItem('trace_token', data.access_token)
    setUser(data.user)
  }
  const logout = () => { localStorage.removeItem('trace_token'); setUser(null) }
  return <AuthContext.Provider value={{ user, loading, login, logout }}>{children}</AuthContext.Provider>
}
export const useAuth = () => useContext(AuthContext)
export default AuthProvider
