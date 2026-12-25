'use client'

import { FormEvent, useCallback, useEffect, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'
import { ArrowUp, FileText } from 'lucide-react'
import { TraceMark } from '@/components/ui/brand'
import { trackPointer } from '@/components/ui/motion'
import { api, type CopilotCitation, type CopilotMessage } from '@/lib/api'
import { ErrorState, PageHeader, Skeleton } from '@/components/ui/shared'

const COPILOT_STORAGE_KEY = 'trace.copilot.messages.v1'

function readStoredMessages(): CopilotMessage[] {
  if (typeof window === 'undefined') return []
  try {
    const raw = window.sessionStorage.getItem(COPILOT_STORAGE_KEY)
    const parsed = raw ? JSON.parse(raw) : []
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

const suggestedPrompts = [
  'What is our CERT-In incident reporting deadline vs CloudHost MSA?',
  'Summarize DPDP Act compliance gaps in our indexed documents.',
  'What evidence supports the open conflicts in this workspace?',
]

export default function Copilot() {
  const [messages, setMessages] = useState<CopilotMessage[]>([])
  const [value, setValue] = useState('')
  const [busy, setBusy] = useState(false)
  const [historyLoading, setHistoryLoading] = useState(true)
  const [error, setError] = useState('')
  const [citationError, setCitationError] = useState('')
  const [openingCitation, setOpeningCitation] = useState<string | null>(null)
  const bottom = useRef<HTMLDivElement>(null)
  const composer = useRef<HTMLTextAreaElement>(null)
  const router = useRouter()

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true)
    setError('')
    const cached = readStoredMessages()
    if (cached.length) setMessages(cached)
    try {
      const serverItems = (await api.history()).items
      if (serverItems.length) setMessages(serverItems)
      else if (cached.length) setMessages(cached)
    } catch (cause) {
      if (!cached.length) setError(cause instanceof Error ? cause.message : 'Unable to load conversation history')
    } finally {
      setHistoryLoading(false)
    }
  }, [])

  useEffect(() => { void loadHistory() }, [loadHistory])
  useEffect(() => {
    if (historyLoading || typeof window === 'undefined') return
    try {
      if (messages.length) window.sessionStorage.setItem(COPILOT_STORAGE_KEY, JSON.stringify(messages))
      else window.sessionStorage.removeItem(COPILOT_STORAGE_KEY)
    } catch {
      // ignore storage quota errors
    }
  }, [messages, historyLoading])
  useEffect(() => {
    if (messages.length) bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages, busy])

  function clearChat() {
    setMessages([])
    setError('')
    setCitationError('')
    if (typeof window !== 'undefined') {
      try { window.sessionStorage.removeItem(COPILOT_STORAGE_KEY) } catch {}
    }
  }

  async function sendMessage(message: string) {
    const question = message.trim()
    if (!question || busy) return
    setValue('')
    setError('')
    setMessages(current => [...current, { id: crypto.randomUUID(), role: 'user', content: question, citations: [], created_at: new Date().toISOString() }])
    setBusy(true)
    try {
      const response = await api.ask(question)
      setMessages(current => [...current, {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: response.response,
        citations: response.citations || [],
        reasoning_summary: response.reasoning_summary,
        suggested_actions: response.suggested_actions,
        provider: response.provider,
        created_at: new Date().toISOString(),
      }])
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to send message')
    } finally {
      setBusy(false)
    }
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    await sendMessage(value)
  }

  async function openCitation(citation: CopilotCitation) {
    const key = citation.source_id || citation.document_id || citation.document
    setCitationError('')
    setOpeningCitation(key)

    try {
      if (citation.kind === 'finding' && citation.source_id) {
        router.push(`/findings/${citation.source_id}`)
        return
      }
      if (citation.kind === 'graph_relationship') {
        router.push('/graph')
        return
      }
      if (citation.document_id) {
        router.push(`/documents/${citation.document_id}`)
        return
      }

      const list = await api.documents()
      const sourceDocument = list.items.find(document =>
        (citation.filename && document.filename === citation.filename) ||
        document.title.toLowerCase().includes(citation.document.toLowerCase()),
      )
      if (!sourceDocument) {
        throw new Error(`The cited document "${citation.document}" is not available in the document library.`)
      }
      router.push(`/documents/${sourceDocument.id}`)
    } catch (cause) {
      setCitationError(cause instanceof Error ? cause.message : 'Unable to open citation source')
    } finally {
      setOpeningCitation(null)
    }
  }

  return (
    <div className="mx-auto flex min-h-[calc(100vh-7rem)] max-w-[780px] flex-col">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <PageHeader title="Copilot" description="Ask questions about the documents, findings, and obligations indexed in this workspace." />
        {messages.length > 0 && (
          <button type="button" disabled={busy} onClick={clearChat} className="btn btn-ghost">
            Clear chat
          </button>
        )}
      </div>

      <div className="mt-8 flex flex-1 flex-col">
        {historyLoading ? <Skeleton rows={3} /> : error && messages.length === 0 ? <ErrorState message={error} onRetry={() => void loadHistory()} /> : (
          <div className="flex flex-1 flex-col gap-6 pb-6">
            {!messages.length && (
              <div className="stagger my-auto flex flex-col items-center gap-3 py-6 text-center">
                <TraceMark size={64} animated />
                <h2 className="font-display mt-2 text-3xl font-medium">Ask your documents</h2>
                <p className="mb-4 text-secondary">Responses are grounded in retrieved source records and the compliance graph.</p>
                <div className="grid w-full gap-3 sm:grid-cols-3">
                  {suggestedPrompts.map((prompt, index) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => {
                        setValue(prompt)
                        composer.current?.focus()
                      }}
                      onPointerMove={trackPointer}
                      className="panel spotlight animate-rise min-h-28 p-4 text-left text-sm leading-6 transition duration-300 hover:-translate-y-1 hover:border-control"
                      style={{ animationDelay: `${250 + index * 90}ms` }}
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map(message => message.role === 'user' ? (
              <article key={message.id} aria-label="You" className="animate-rise flex justify-end">
                <p className="max-w-[85%] whitespace-pre-wrap break-words rounded-2xl rounded-br-md bg-sand px-5 py-3 text-sm font-medium leading-6 text-ink">{message.content}</p>
              </article>
            ) : (
              <article key={message.id} aria-label="Copilot" className="animate-rise flex gap-3">
                <span className="hidden sm:block"><TraceMark size={34} /></span>
                <div className="min-w-0 flex-1">
                  <div className="panel rounded-tl-md px-5 py-4">
                    <p className="whitespace-pre-wrap break-words text-[15px] leading-7">{message.content}</p>
                    {message.reasoning_summary && (
                      <p className="mt-3 border-t border-border pt-3 text-xs text-secondary">
                        <span className="font-semibold text-ink">Reasoning:</span> {message.reasoning_summary}
                      </p>
                    )}
                    {message.provider && (
                      <p className="mt-2 text-[11px] font-mono text-secondary">Provider: {message.provider}</p>
                    )}
                  </div>
                  {message.citations && message.citations.length > 0 && (
                    <div className="mt-4">
                      <h3 className="mb-2 text-sm font-semibold text-secondary">Sources</h3>
                      <div className="grid gap-3 sm:grid-cols-2">
                        {message.citations.map((citation, index) => {
                          const key = citation.source_id || citation.document_id || citation.document
                          const citationKey = `${message.id}-${key}-${index}`
                          return (
                            <button
                              key={citationKey}
                              type="button"
                              disabled={openingCitation === key}
                              onClick={() => void openCitation(citation)}
                              className="group animate-rise flex min-w-0 text-left transition duration-300 ease-[var(--ease-spring)] hover:-translate-y-1 disabled:opacity-60"
                              style={{ animationDelay: `${150 + index * 90}ms` }}
                            >
                              <span className="exhibit block w-full p-4">
                                <span className="flex items-center gap-2 pr-4 text-[13px] font-bold">
                                  <FileText size={15} aria-hidden="true" className="shrink-0" />
                                  <span className="min-w-0 break-all">{citation.filename || citation.document}</span>
                                </span>
                                <span className="mt-1 block text-xs text-ink-soft">
                                  {citation.document}{citation.section ? `, ${citation.section}` : ''}{citation.page ? `, page ${citation.page}` : ''}
                                </span>
                                <span className="font-display mt-3 line-clamp-4 text-[15px] leading-6">{citation.excerpt}</span>
                                <span className="mt-3 block text-xs font-semibold text-ink underline decoration-sand underline-offset-4 group-hover:decoration-ink">
                                  {openingCitation === key ? 'Opening source…' : 'Open source'}
                                </span>
                              </span>
                            </button>
                          )
                        })}
                      </div>
                    </div>
                  )}
                </div>
              </article>
            ))}
            {busy && (
              <div role="status" className="animate-rise flex items-center gap-3 text-sm text-secondary">
                <span className="hidden sm:block"><TraceMark size={34} animated /></span>
                <span aria-hidden="true" className="flex gap-1.5">
                  {[0, 1, 2].map(dot => <span key={dot} className="typing-dot h-2 w-2 rounded-full bg-ink" style={{ animationDelay: `${dot * 150}ms` }} />)}
                </span>
                Retrieving evidence and preparing an answer…
              </div>
            )}
            <div ref={bottom} className="scroll-mb-44" />
          </div>
        )}
      </div>

      <div className="sticky bottom-0 z-10 -mx-1 bg-gradient-to-t from-porcelain from-70% to-transparent px-1 pb-4 pt-6">
        {error && messages.length > 0 && <p role="alert" className="animate-rise mb-3 rounded-lg bg-critical-surface px-3 py-2 text-sm text-critical">{error}</p>}
        {citationError && <p role="alert" className="animate-rise mb-3 rounded-lg bg-critical-surface px-3 py-2 text-sm text-critical">{citationError}</p>}

        <form onSubmit={submit} className="rounded-[var(--radius-panel)] border border-control bg-paper p-2 shadow-[var(--shadow-lift)] transition duration-300 focus-within:border-ink focus-within:shadow-[0_0_0_4px_rgb(201_181_156/50%),var(--shadow-lift)]">
          <textarea
            ref={composer}
            value={value}
            onChange={event => setValue(event.target.value)}
            onKeyDown={event => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                void sendMessage(value)
              }
            }}
            rows={2}
            placeholder="Ask a question about your documents…"
            aria-label="Ask Copilot a question"
            className="w-full resize-none border-0 bg-transparent px-3 py-2 text-[15px] text-foreground outline-none placeholder:text-secondary focus-visible:outline-none"
          />
          <div className="flex items-center justify-between gap-3 px-2 pb-1">
            <span className="text-xs text-secondary">Enter to send, Shift + Enter for a new line</span>
            <button type="submit" disabled={!value.trim() || busy} aria-label="Send message" className="btn btn-primary !w-11 !px-0">
              <ArrowUp size={18} aria-hidden="true" />
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
