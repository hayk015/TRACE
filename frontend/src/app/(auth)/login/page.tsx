'use client'
import { FormEvent, useState } from 'react'
import { useRouter } from 'next/navigation'
import { useAuth } from '@/context/AuthContext'
import { LockKeyhole } from 'lucide-react'
import { TraceMark } from '@/components/ui/brand'

/* Decorative thread: one obligation traced across records. */
const points = [[40, 250], [150, 120], [262, 196], [372, 64], [496, 142]] as const
const branches = ['M150 120 L96 34', 'M262 196 L318 276', 'M372 64 L470 22', 'M262 196 L172 272']
const leaves = [[96, 34], [318, 276], [470, 22], [172, 272]] as const

function ThreadArt() {
  return (
    <svg viewBox="0 0 540 300" aria-hidden="true" className="w-full max-w-[600px] overflow-visible">
      {branches.map((path, index) => <path key={path} d={path} pathLength={1} fill="none" stroke="var(--porcelain)" strokeWidth="2" className="draw" style={{ animationDelay: `${900 + index * 150}ms` }} />)}
      <path d={`M${points.map(point => point.join(' ')).join(' L')}`} pathLength={1} fill="none" stroke="var(--ink)" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" className="draw [animation-duration:1800ms]" style={{ animationDelay: '250ms' }} />
      {leaves.map(([x, y], index) => <circle key={`${x}-${y}`} cx={x} cy={y} r="6" fill="var(--porcelain)" stroke="var(--ink)" strokeWidth="2" className="pop" style={{ animationDelay: `${1500 + index * 120}ms` }} />)}
      {points.map(([x, y], index) => (
        <g key={`${x}-${y}`}>
          {index === points.length - 1 && <circle cx={x} cy={y} r="16" fill="none" stroke="var(--critical)" className="pulse-ring" />}
          <circle cx={x} cy={y} r="10" fill={index === points.length - 1 ? 'var(--critical)' : 'var(--ink)'} stroke="var(--sand)" strokeWidth="4" className="pop" style={{ animationDelay: `${250 + index * 380}ms` }} />
        </g>
      ))}
    </svg>
  )
}

export default function LoginPage() {
  const [email, setEmail] = useState('admin@trace.com'); const [password, setPassword] = useState('TRACE@123456'); const [error, setError] = useState(''); const [busy, setBusy] = useState(false)
  const { login } = useAuth(); const router = useRouter()
  async function submit(e: FormEvent) { e.preventDefault(); setError(''); setBusy(true); try { await login(email, password); router.replace('/') } catch (err: any) { setError(err.message || 'Sign-in failed') } finally { setBusy(false) } }
  const field = 'mt-2 h-12 w-full rounded-[10px] border border-control bg-paper px-4 text-sm text-ink outline-none transition duration-200 focus:border-ink focus:shadow-[0_0_0_4px_rgb(201_181_156/55%)]'
  return (
    <main className="grid min-h-screen lg:grid-cols-[1.15fr_1fr]">
      <section className="flex flex-col justify-between gap-10 bg-sand p-8 lg:p-14">
        <div className="animate-fade flex items-center gap-3">
          <TraceMark size={44} animated />
          <span className="font-display text-3xl font-semibold tracking-wide">TRACE</span>
        </div>
        <div className="stagger max-w-xl">
          <h1 className="font-display text-[clamp(2.4rem,1.4rem+3.4vw,4.4rem)] font-normal leading-[1.04] tracking-[-0.02em]">Every obligation, traced to its source.</h1>
          <p className="mt-5 max-w-md text-base text-[#3D3026]">Compare contracts, policies and regulations, and see the clause behind every conflict and deadline.</p>
        </div>
        <div className="hidden lg:block"><ThreadArt /></div>
      </section>
      <section className="flex items-center justify-center bg-porcelain px-6 py-14 text-ink">
        <div className="stagger w-full max-w-[380px]">
          <h2 className="font-display text-4xl font-medium">Sign in</h2>
          <p className="mt-2 text-sm text-ink-soft">Use your local workspace credentials.</p>
          <form onSubmit={submit} className="mt-8 space-y-5">
            <label className="block text-sm font-semibold">Email<input required type="email" value={email} onChange={e => setEmail(e.target.value)} className={field} /></label>
            <label className="block text-sm font-semibold">Password<input required type="password" value={password} onChange={e => setPassword(e.target.value)} className={field} /></label>
            {error && <p role="alert" className="animate-rise rounded-[10px] bg-critical-surface px-4 py-3 text-sm font-medium text-critical">{error}</p>}
            <button disabled={busy} className="btn btn-primary !h-12 w-full"><LockKeyhole size={16} aria-hidden="true" />{busy ? 'Signing in…' : 'Continue'}</button>
          </form>
          <p className="mt-6 text-xs text-ink-soft">Local authentication. No external identity provider.</p>
        </div>
      </section>
    </main>
  )
}
