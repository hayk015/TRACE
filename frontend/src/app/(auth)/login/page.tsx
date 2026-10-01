'use client'

import { useState, Suspense } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { Shield, Eye, EyeOff, Loader2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'

type Tab = 'login' | 'register'

const ROLE_OPTIONS = [
  { value: 'ANALYST', label: 'Compliance Analyst' },
  { value: 'COMPLIANCE_OFFICER', label: 'Compliance Officer' },
  { value: 'LEGAL_COUNSEL', label: 'Legal Counsel' },
]

function LoginForm() {
  const router = useRouter()
  const searchParams = useSearchParams()
  const redirectTo = searchParams.get('redirect') || '/dashboard'

  const isDemo = process.env.NEXT_PUBLIC_DEMO_MODE !== 'false'

  const [tab, setTab] = useState<Tab>('login')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [showPassword, setShowPassword] = useState(false)

  // Login fields — pre-filled with default demo credentials
  const [email, setEmail] = useState(isDemo ? 'demo@trace.ai' : '')
  const [password, setPassword] = useState(isDemo ? 'trace2026' : '')

  // Register fields
  const [fullName, setFullName] = useState('')
  const [regEmail, setRegEmail] = useState('')
  const [regPassword, setRegPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [role, setRole] = useState('ANALYST')

  const apiBase = process.env.NEXT_PUBLIC_API_URL || '/api/v1'

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setSuccess('')
    setLoading(true)

    try {
      const { isFirebaseConfigured, loginWithFirebase } = await import('@/lib/firebase')
      if (isFirebaseConfigured) {
        const { user: firebaseUser, idToken } = await loginWithFirebase(email, password)
        const mappedUser = {
          uid: firebaseUser.uid,
          email: firebaseUser.email || email,
          full_name: firebaseUser.displayName || email.split('@')[0],
          role: 'ANALYST',
        }
        localStorage.removeItem('trace_token')
        localStorage.setItem('trace_current_user', JSON.stringify(mappedUser))
        const syncRes = await fetch(`${apiBase}/firebase/auth/sync`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id_token: idToken, full_name: mappedUser.full_name, role: mappedUser.role }),
        })
        if (!syncRes.ok) throw new Error('Firebase sign-in succeeded, but the TRACE backend could not verify this account. Configure Firebase Admin credentials on the backend.')
        router.replace(redirectTo)
        return
      }

      if (process.env.NEXT_PUBLIC_DEMO_MODE === 'false') {
        throw new Error('Firebase Authentication is not configured for this deployment.')
      }

      const body = new URLSearchParams({ username: email, password })
      const res = await fetch(`${apiBase}/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body,
      })

      if (res.ok) {
        const data = await res.json()
        if (data.access_token) {
          localStorage.setItem('trace_token', data.access_token)
          // Try to get /auth/me
          try {
            const meRes = await fetch(`${apiBase}/auth/me`, {
              headers: { Authorization: `Bearer ${data.access_token}` },
            })
            if (meRes.ok) {
              const meData = await meRes.json()
              localStorage.setItem('trace_current_user', JSON.stringify(meData))
            }
          } catch (_) { }
        }
        router.replace(redirectTo)
        return
      }

      const errData = await res.json().catch(() => null)
      setError(errData?.detail || 'Incorrect email or password. Please try again.')
    } catch (err: any) {
      const code = err?.code || ''
      if (code === 'auth/user-not-found' || code === 'auth/wrong-password' || code === 'auth/invalid-credential') {
        setError('Incorrect email or password. Please try again.')
      } else if (code === 'auth/too-many-requests') {
        setError('Too many failed attempts. Please try again later.')
      } else if (code === 'auth/network-request-failed') {
        setError('Network error. Check your internet connection and try again.')
      } else if (code === 'auth/invalid-email') {
        setError('Invalid email address format.')
      } else if (err?.message?.includes('TRACE backend')) {
        setError(err.message)
      } else if (err?.message?.includes('Firebase is not configured')) {
        setError('Firebase Authentication is not configured. Set NEXT_PUBLIC_FIREBASE_* environment variables or enable demo mode.')
      } else {
        setError(err?.message || 'Unable to authenticate. Please verify your credentials and Firebase configuration.')
      }
    } finally {
      setLoading(false)
    }
  }

  const handleRegister = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setSuccess('')

    if (regPassword !== confirmPassword) {
      setError('Passwords do not match.')
      return
    }
    if (regPassword.length < 6) {
      setError('Password must be at least 6 characters.')
      return
    }

    setLoading(true)

    try {
      const { isFirebaseConfigured, registerWithFirebase } = await import('@/lib/firebase')
      if (isFirebaseConfigured) {
        const { user: firebaseUser, idToken } = await registerWithFirebase(regEmail, regPassword, fullName, role)
        const syncRes = await fetch(`${apiBase}/firebase/auth/sync`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ id_token: idToken, full_name: fullName, role }),
        })
        if (!syncRes.ok) {
          const detail = await syncRes.text()
          throw new Error(`Firebase account was created, but TRACE backend verification failed. ${detail}`)
        }
        localStorage.removeItem('trace_token')
        localStorage.setItem('trace_current_user', JSON.stringify({
          uid: firebaseUser.uid, email: firebaseUser.email || regEmail, full_name: fullName, role,
        }))
        setSuccess('Account created successfully! Redirecting...')
        setTimeout(() => router.replace('/dashboard'), 500)
        return
      }

      if (process.env.NEXT_PUBLIC_DEMO_MODE === 'false') {
        throw new Error('Firebase Authentication is not configured for this deployment.')
      }

      const res = await fetch(`${apiBase}/auth/register`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email: regEmail,
          password: regPassword,
          full_name: fullName,
          role,
        }),
      })

      if (res.ok) {
        // Now login
        const loginRes = await fetch(`${apiBase}/auth/login`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
          body: new URLSearchParams({ username: regEmail, password: regPassword }),
        })
        if (loginRes.ok) {
          const data = await loginRes.json()
          if (data.access_token) localStorage.setItem('trace_token', data.access_token)
          const meRes = await fetch(`${apiBase}/auth/me`, { headers: { Authorization: `Bearer ${data.access_token}` } })
          if (meRes.ok) localStorage.setItem('trace_current_user', JSON.stringify(await meRes.json()))
        }
        setSuccess('Account created successfully! Redirecting...')
        setTimeout(() => router.replace('/dashboard'), 500)
        return
      }
      const detail = await res.json().catch(() => null)
      throw new Error(detail?.detail || 'Could not create account.')
    } catch (_) {
      const code = (_ as any)?.code || ''
      if (code === 'auth/email-already-in-use') {
        setError('This email is already registered. Try signing in instead.')
      } else if (code === 'auth/weak-password') {
        setError('Password is too weak. Use at least 6 characters.')
      } else if (code === 'auth/invalid-email') {
        setError('Invalid email address format.')
      } else if (code === 'auth/network-request-failed') {
        setError('Network error. Check your internet connection and try again.')
      } else if ((_ as Error)?.message?.includes('Firebase is not configured')) {
        setError('Firebase Authentication is not configured. Set NEXT_PUBLIC_FIREBASE_* environment variables or enable demo mode.')
      } else {
        setError((_ as Error)?.message || 'Could not create account. Check your connection and Firebase settings.')
      }
      setLoading(false)
      return
    }
    setLoading(false)
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-background px-4 py-8">
      <div className="relative w-full max-w-md">
        {/* Logo + Branding */}
        <div className="mb-8 text-center">
          <div className="mx-auto mb-4 flex h-16 w-16 items-center justify-center rounded-2xl shadow-md overflow-hidden bg-background border border-border/50">
            <img src="/trace-logo.png" alt="TRACE Logo" className="h-full w-full object-contain" />
          </div>
          <h1 className="text-3xl font-bold tracking-tight text-foreground font-serif">TRACE</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Traceable Reasoning &amp; Compliance Engine
          </p>
        </div>

        {/* Card */}
        <div className="rounded-xl border border-border bg-card shadow-lg p-6 sm:p-8">
          {/* Tab switcher */}
          <div className="flex border-b border-border mb-6">
            <button
              onClick={() => { setTab('login'); setError(''); setSuccess('') }}
              className={`flex-1 pb-3 text-sm font-semibold transition-colors ${tab === 'login'
                ? 'border-b-2 border-primary text-primary'
                : 'text-muted-foreground hover:text-foreground'
                }`}
            >
              Sign In
            </button>
            <button
              onClick={() => { setTab('register'); setError(''); setSuccess('') }}
              className={`flex-1 pb-3 text-sm font-semibold transition-colors ${tab === 'register'
                ? 'border-b-2 border-primary text-primary'
                : 'text-muted-foreground hover:text-foreground'
                }`}
            >
              Create Account
            </button>
          </div>

          {isDemo && (
            <div className="mb-4 rounded-lg bg-primary/10 px-3.5 py-2.5 text-sm text-primary border border-primary/20">
              <div className="flex items-center justify-between">
                <span><strong>Default Demo Account</strong></span>
                <button
                  type="button"
                  onClick={() => { setEmail('demo@trace.ai'); setPassword('trace2026'); }}
                  className="text-xs font-semibold text-primary underline hover:text-foreground transition-colors cursor-pointer"
                >
                  Auto-Fill
                </button>
              </div>
              <div className="mt-1 text-xs text-muted-foreground">
                Email: <code className="bg-background px-1 py-0.5 rounded text-foreground font-mono">demo@trace.ai</code> &nbsp;|&nbsp; 
                Password: <code className="bg-background px-1 py-0.5 rounded text-foreground font-mono">trace2026</code>
              </div>
            </div>
          )}

          {error && (
            <p className="mb-4 rounded-lg bg-destructive/10 px-3.5 py-2.5 text-sm text-destructive border border-destructive/20">
              {error}
            </p>
          )}

          {success && (
            <p className="mb-4 rounded-lg bg-primary/10 px-3.5 py-2.5 text-sm text-primary border border-primary/20">
              {success}
            </p>
          )}

          {/* Login Form */}
          {tab === 'login' && (
            <form onSubmit={handleLogin} className="space-y-4">
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-foreground">
                  Email Address
                </label>
                <Input
                  type="email"
                  placeholder="name@organization.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  required
                  autoComplete="email"
                  disabled={loading}
                  className="h-11 bg-background border-border text-foreground"
                />
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-foreground">
                    Password
                  </label>
                </div>
                <div className="relative">
                  <Input
                    type={showPassword ? 'text' : 'password'}
                    placeholder="••••••••"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    required
                    autoComplete="current-password"
                    disabled={loading}
                    className="h-11 pr-10 bg-background border-border text-foreground"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPassword(!showPassword)}
                    className="absolute right-3 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                    tabIndex={-1}
                  >
                    {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>

              <Button type="submit" className="w-full h-11 text-base font-medium shadow-sm" disabled={loading}>
                {loading ? (
                  <><Loader2 className="mr-2 h-4 w-4 animate-spin" /> Signing in...</>
                ) : (
                  'Sign In to TRACE'
                )}
              </Button>

              <p className="text-center text-xs text-muted-foreground pt-2">
                Don&apos;t have an account?{' '}
                <button
                  type="button"
                  onClick={() => { setTab('register'); setError(''); setSuccess('') }}
                  className="text-primary font-semibold hover:underline"
                >
                  Create credentials
                </button>
              </p>
            </form>
          )}

          {/* Register Form */}
          {tab === 'register' && (
            <form onSubmit={handleRegister} className="space-y-4">
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-foreground">
                  Full Name
                </label>
                <Input
                  type="text"
                  placeholder="Elena Vance"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  required
                  disabled={loading}
                  className="h-10 bg-background border-border text-foreground"
                />
              </div>

              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-foreground">
                  Email Address
                </label>
                <Input
                  type="email"
                  placeholder="elena@company.com"
                  value={regEmail}
                  onChange={(e) => setRegEmail(e.target.value)}
                  required
                  autoComplete="email"
                  disabled={loading}
                  className="h-10 bg-background border-border text-foreground"
                />
              </div>

              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-foreground">
                  Organization Role
                </label>
                <select
                  value={role}
                  onChange={(e) => setRole(e.target.value)}
                  disabled={loading}
                  className="w-full h-10 rounded-md border border-border bg-background px-3 py-1 text-sm text-foreground focus:outline-none focus:ring-1 focus:ring-primary"
                >
                  {ROLE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-foreground">
                  Password
                </label>
                <Input
                  type="password"
                  placeholder="At least 6 characters"
                  value={regPassword}
                  onChange={(e) => setRegPassword(e.target.value)}
                  required
                  disabled={loading}
                  className="h-10 bg-background border-border text-foreground"
                />
              </div>

              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-foreground">
                  Confirm Password
                </label>
                <Input
                  type="password"
                  placeholder="Repeat your password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  required
                  disabled={loading}
                  className="h-10 bg-background border-border text-foreground"
                />
              </div>

              <Button type="submit" className="w-full h-11 text-base font-medium shadow-sm mt-2" disabled={loading}>
                {loading ? (
                  <><Loader2 className="mr-2 h-4 w-4 animate-spin" /> Creating Account...</>
                ) : (
                  'Create Account & Sign In'
                )}
              </Button>

              <p className="text-center text-xs text-muted-foreground pt-2">
                Already registered?{' '}
                <button
                  type="button"
                  onClick={() => { setTab('login'); setError(''); setSuccess('') }}
                  className="text-primary font-semibold hover:underline"
                >
                  Sign in here
                </button>
              </p>
            </form>
          )}
        </div>
      </div>
    </div>
  )
}

export default function LoginPage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-screen items-center justify-center bg-background">
          <div className="h-8 w-8 animate-spin rounded-full border-4 border-primary border-t-transparent" />
        </div>
      }
    >
      <LoginForm />
    </Suspense>
  )
}
