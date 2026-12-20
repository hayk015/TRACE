'use client'
import { useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { useAuth } from '@/context/AuthContext'
import { AppShell } from '@/components/layout/app-shell'
import { TraceMark } from '@/components/ui/brand'

export default function ProtectedLayout({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth()
  const router = useRouter()

  useEffect(() => {
    if (!loading && !user) router.replace('/login')
  }, [user, loading, router])

  if (loading) {
    return (
      <div role="status" className="flex min-h-screen flex-col items-center justify-center gap-4 text-sm text-secondary">
        <TraceMark size={64} animated />
        Loading TRACE…
      </div>
    )
  }
  if (!user) return null
  return <AppShell>{children}</AppShell>
}
