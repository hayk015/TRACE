'use client'

import Link from 'next/link'
import { usePathname, useRouter } from 'next/navigation'
import { Activity, ClipboardList, FileText, LogOut, Menu, MessageSquare, Network, ShieldAlert, X } from 'lucide-react'
import { useAuth } from '@/context/AuthContext'
import { useEffect, useRef, useState } from 'react'
import { TraceMark } from '@/components/ui/brand'
import { useSlidingIndicator } from '@/components/ui/motion'
import { formatComplianceDate, getToday } from '@/lib/utils'

const nav = [
  { href: '/', label: 'Overview', icon: Activity },
  { href: '/documents', label: 'Documents', icon: FileText },
  { href: '/findings', label: 'Findings', icon: ShieldAlert },
  { href: '/obligations', label: 'Obligations', icon: ClipboardList },
  { href: '/graph', label: 'Graph', icon: Network },
  { href: '/copilot', label: 'Copilot', icon: MessageSquare },
]

function formatIso(date: Date) {
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const path = usePathname()
  const router = useRouter()
  const { user, logout } = useAuth()
  const [open, setOpen] = useState(false)
  const menuButton = useRef<HTMLButtonElement>(null)
  const closeMenuButton = useRef<HTMLButtonElement>(null)
  const navDrawer = useRef<HTMLElement>(null)
  const pageTitle = nav.find(item => item.href === path || (item.href !== '/' && path.startsWith(`${item.href}/`)))?.label ?? 'Workspace'
  const [scrolled, setScrolled] = useState(false)
  const { ref: navList, box } = useSlidingIndicator<HTMLElement>(path)
  const signOut = () => {
    logout()
    router.replace('/login')
  }

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 56)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  useEffect(() => {
    if (!open) return
    closeMenuButton.current?.focus()
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault()
        setOpen(false)
      } else if (event.key === 'Tab') {
        const items = navDrawer.current?.querySelectorAll<HTMLElement>('a[href], button:not([disabled])') ?? []
        if (!items.length) return
        const first = items[0]
        const last = items[items.length - 1]
        if (!navDrawer.current?.contains(document.activeElement)) {
          event.preventDefault()
          first.focus()
        } else if (event.shiftKey && document.activeElement === first) {
          event.preventDefault()
          last.focus()
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault()
          first.focus()
        }
      }
    }
    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('keydown', handleKeyDown)
      menuButton.current?.focus()
    }
  }, [open])

  const name = user?.full_name || user?.email || 'Account'

  return (
    <div className="min-h-screen text-foreground md:flex">
      <button
        type="button"
        aria-label="Close navigation menu"
        aria-hidden={!open}
        tabIndex={open ? 0 : -1}
        onClick={() => setOpen(false)}
        className={`fixed inset-0 z-30 bg-[rgb(42_32_24/38%)] backdrop-blur-sm transition-[opacity,visibility] duration-300 md:hidden ${open ? 'visible opacity-100' : 'invisible opacity-0'}`}
      />
      <aside
        ref={navDrawer}
        aria-label="Workspace navigation"
        className={`${open ? 'visible translate-x-0 transition-transform' : 'invisible -translate-x-full transition-[transform,visibility]'} fixed inset-y-0 left-0 z-40 flex w-64 flex-col overflow-y-auto border-r border-border bg-linen p-4 duration-300 ease-[var(--ease-out)] md:visible md:sticky md:top-0 md:h-screen md:translate-x-0`}
      >
        <div className="mb-9 flex items-center justify-between gap-3 px-2 pt-1">
          <Link href="/" onClick={() => setOpen(false)} className="group flex items-center gap-3 rounded-lg">
            <span className="transition-transform duration-500 ease-[var(--ease-spring)] group-hover:-rotate-6 group-hover:scale-105"><TraceMark animated /></span>
            <span>
              <span className="font-display block text-2xl font-semibold leading-none tracking-wide">TRACE</span>
              <span className="mt-1 block text-xs text-secondary">Compliance workspace</span>
            </span>
          </Link>
          <button ref={closeMenuButton} type="button" onClick={() => setOpen(false)} aria-label="Close navigation menu" className="flex min-h-11 min-w-11 items-center justify-center rounded-lg text-secondary hover:bg-muted md:hidden">
            <X size={18} />
          </button>
        </div>
        <nav ref={navList} aria-label="Main navigation" className="relative flex flex-col gap-1">
          {box && (
            <span
              aria-hidden="true"
              className="absolute left-0 w-full rounded-xl bg-sand shadow-[0_12px_24px_-14px_rgb(74_52_30/55%)] transition-[top,height] duration-500 ease-[var(--ease-spring)]"
              style={{ top: box.top, height: box.height }}
            />
          )}
          {nav.map(item => {
            const active = item.href === path || (item.href !== '/' && path.startsWith(`${item.href}/`))
            const Icon = item.icon
            return (
              <Link
                onClick={() => setOpen(false)}
                key={item.href}
                href={item.href}
                data-active={active}
                aria-current={active ? 'page' : undefined}
                className={`group relative flex min-h-12 items-center gap-3 rounded-xl px-4 text-sm font-semibold transition-colors duration-300 ${active ? 'text-ink' : 'text-secondary hover:bg-muted hover:text-ink'}`}
              >
                <Icon size={18} aria-hidden="true" className="transition-transform duration-300 ease-[var(--ease-spring)] group-hover:scale-[1.18]" />
                {item.label}
              </Link>
            )
          })}
        </nav>
        <div className="mt-auto rounded-[var(--radius-panel)] border border-border bg-porcelain p-3">
          <div className="flex items-center gap-3">
            <span aria-hidden="true" className="font-display flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-sand text-lg font-semibold uppercase">{name.charAt(0)}</span>
            <div className="min-w-0">
              <div className="truncate text-sm font-semibold">{name}</div>
              {user?.full_name && <div className="truncate text-xs text-secondary">{user.email}</div>}
            </div>
          </div>
          <button onClick={signOut} className="group mt-2 flex min-h-11 w-full items-center gap-3 rounded-lg px-3 text-sm text-secondary transition-colors hover:bg-muted hover:text-ink">
            <LogOut size={17} aria-hidden="true" className="transition-transform duration-300 group-hover:translate-x-1" />Sign out
          </button>
        </div>
      </aside>
      <div className="min-w-0 flex-1">
        <header className={`sticky top-0 z-20 flex h-16 items-center gap-3 border-b px-4 transition-[background-color,border-color] duration-300 md:px-10 ${scrolled ? 'border-border bg-[rgb(249_248_246/84%)] backdrop-blur-xl' : 'border-transparent max-md:bg-[rgb(249_248_246/84%)] max-md:backdrop-blur-xl'}`}>
          <button
            ref={menuButton}
            type="button"
            onClick={() => setOpen(true)}
            aria-label="Open navigation menu"
            aria-expanded={open}
            className="flex min-h-11 min-w-11 items-center justify-center rounded-lg text-ink hover:bg-muted md:hidden"
          >
            <Menu size={20} aria-hidden="true" />
          </button>
          <span aria-hidden="true" className={`font-display text-xl font-medium transition duration-300 ${scrolled ? 'translate-y-0 opacity-100' : 'translate-y-2 opacity-0'}`}>{pageTitle}</span>
          <time dateTime={formatIso(getToday())} className="ml-auto text-sm text-secondary">{formatComplianceDate(getToday())}</time>
        </header>
        <main className="mx-auto w-full max-w-[1360px] px-4 pb-12 pt-4 md:px-10">{children}</main>
      </div>
    </div>
  )
}
