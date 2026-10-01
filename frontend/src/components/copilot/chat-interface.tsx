"use client"

import { useState, useEffect } from "react"
import { Send, Bot, User, FileText, ChevronRight, Sparkles, Loader2, Network, Paperclip, X, ShieldAlert, CheckCircle2 } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Avatar, AvatarFallback } from "@/components/ui/avatar"
import { ScrollArea } from "@/components/ui/scroll-area"
import { api, CopilotStreamEvent } from "@/lib/api"
import { Citation, ChatMessage as ChatMessageType, Document } from "@/types"

interface Message extends ChatMessageType {
  citations?: Citation[]
  conflict_confidence?: number
  risk_score?: number
  provider?: string
  graph_context_used?: boolean
  graph_source?: string
  graph_references?: ChatMessageType["graph_references"]
}

export function ChatInterface() {
  const [messages, setMessages] = useState<Message[]>([
    {
      id: 1,
      role: "assistant",
      content: "I’m TRACE Copilot, grounded in the TRACE workspace, documents, and knowledge graph. Select or attach any policy or contract to ask questions, verify obligations, and detect compliance conflicts."
    }
  ])
  const [input, setInput] = useState("")
  const [busy, setBusy] = useState(false)
  const [streamStatus, setStreamStatus] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [documents, setDocuments] = useState<Document[]>([])
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null)

  useEffect(() => {
    api.getDocuments(0, 50).then((res) => {
      setDocuments(res.items || [])
    }).catch(() => {})
  }, [])

  const selectedDoc = documents.find((d) => d.id === selectedDocId || d.reference === selectedDocId)

  const samplePrompts = selectedDoc
    ? [
        `Summarize obligations in ${selectedDoc.title}`,
        "What are the incident notification SLAs?",
        "Are there conflicts or statutory gaps?",
        "What are the system log retention rules?",
      ]
    : [
        "What policies are attached in the workspace?",
        "Why is CloudHost vendor agreement high risk?",
        "Which contracts have cybersecurity conflicts?",
        "What are the CERT-In 6-hour reporting rules?",
        "Show me evidence for the incident notification conflict",
      ]

  const handleSend = async (text?: string) => {
    const query = (text || input).trim()
    if (!query || busy) return
    setInput("")
    setError(null)
    setBusy(true)
    setStreamStatus("Analyzing attached documents and knowledge graph…")
    const assistantId = Date.now() + 1

    setMessages((current) => [
      ...current,
      { id: assistantId - 1, role: "user", content: query },
      { id: assistantId, role: "assistant", content: "" }
    ])

    const contextPayload = selectedDocId ? { document_id: selectedDocId } : undefined

    try {
      await api.streamCopilotMessage(
        query,
        (event: CopilotStreamEvent) => {
          if (event.type === "status") {
            setStreamStatus(event.message || "TRACE is working…")
          }
          if (event.type === "token" && event.content) {
            setMessages((current) =>
              current.map((item) =>
                item.id === assistantId ? { ...item, content: item.content + event.content } : item
              )
            )
          }
          if (event.type === "citations") {
            setMessages((current) =>
              current.map((item) =>
                item.id === assistantId ? { ...item, citations: event.citations } : item
              )
            )
          }
          if (event.type === "metadata") {
            setMessages((current) =>
              current.map((item) =>
                item.id === assistantId
                  ? {
                      ...item,
                      conflict_confidence: event.conflict_confidence,
                      risk_score: event.risk_score,
                      graph_context_used: event.graph_context_used,
                      graph_source: event.graph_source,
                      graph_references: event.graph_references,
                    }
                  : item
              )
            )
          }
          if (event.type === "done") {
            setMessages((current) =>
              current.map((item) =>
                item.id === assistantId ? { ...item, provider: event.provider } : item
              )
            )
            setStreamStatus(null)
          }
        },
        contextPayload
      )
    } catch (err) {
      setMessages((current) => current.filter((item) => item.id !== assistantId))
      setError(err instanceof Error ? err.message : "Copilot is unavailable")
    } finally {
      setBusy(false)
      setStreamStatus(null)
    }
  }

  return (
    <div className="flex flex-col h-full relative">
      <ScrollArea className="flex-1 p-4 md:p-6">
        <div className="flex flex-col items-center justify-center text-center space-y-2 py-6 text-muted-foreground">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-primary/10 border border-primary/20 text-primary">
            <Sparkles className="h-6 w-6" />
          </div>
          <div>
            <h3 className="font-bold text-base text-foreground">TRACE Copilot — Document & Policy Assistant</h3>
            <p className="text-xs text-muted-foreground max-w-md mt-1">
              Select or attach any contract, policy, or statutory regulation below to inspect clauses, deadlines, and cross-document conflicts.
            </p>
          </div>
        </div>

        {messages.map((message) => (
          <div
            key={message.id}
            className={`flex gap-3 mb-6 ${message.role === "user" ? "justify-end" : "justify-start"}`}
          >
            {message.role === "assistant" && (
              <Avatar className="h-8 w-8 border bg-primary/10 shrink-0">
                <AvatarFallback>
                  <Bot className="h-4 w-4 text-primary" />
                </AvatarFallback>
              </Avatar>
            )}
            <div className={`flex flex-col gap-2 max-w-[88%] ${message.role === "user" ? "items-end" : "items-start"}`}>
              <div
                className={`rounded-xl px-4 py-3.5 text-xs leading-relaxed whitespace-pre-wrap ${
                  message.role === "user"
                    ? "bg-primary text-primary-foreground font-medium shadow-sm"
                    : "bg-card/90 border border-border/60 text-foreground shadow-sm"
                }`}
              >
                {message.content || (busy && message.role === "assistant" ? "Analyzing workspace evidence…" : "")}
                
                {(message.conflict_confidence || message.risk_score) && (
                  <div className="flex items-center gap-3 mt-3 pt-2.5 border-t border-border/40 text-[11px]">
                    <span className="text-amber-400 font-mono">
                      Conflict Confidence: <strong>{message.conflict_confidence}%</strong>
                    </span>
                    <span className="text-rose-400 font-mono">
                      Risk Score: <strong>{message.risk_score}/100</strong>
                    </span>
                  </div>
                )}
              </div>

              {message.graph_context_used && (
                <div className="flex items-center gap-1.5 text-[11px] text-primary">
                  <Network className="h-3 w-3" /> {message.graph_source || "Knowledge graph"} · {message.graph_references?.length || 0} entities linked
                </div>
              )}

              {message.citations && message.citations.length > 0 && (
                <div className="flex flex-col gap-1.5 w-full mt-1">
                  <div className="text-[11px] font-semibold text-muted-foreground flex items-center gap-1">
                    <FileText className="h-3 w-3 text-primary" /> Verified source evidence ({message.citations.length})
                  </div>
                  <div className="flex gap-2 flex-wrap">
                    {message.citations.map((citation, index) => (
                      <div
                        key={`${citation.source_id}-${index}`}
                        className="flex items-center gap-1.5 bg-background/80 border border-border/50 text-[11px] px-2.5 py-1 rounded-md"
                      >
                        <span className="font-semibold text-foreground">{citation.doc}</span>
                        <ChevronRight className="h-3 w-3 text-muted-foreground" />
                        <span className="text-muted-foreground font-mono">
                          {citation.section}
                          {citation.page ? ` · p.${citation.page}` : ""}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
            {message.role === "user" && (
              <Avatar className="h-8 w-8 bg-muted border shrink-0">
                <AvatarFallback>
                  <User className="h-4 w-4" />
                </AvatarFallback>
              </Avatar>
            )}
          </div>
        ))}

        {busy && (
          <div className="flex items-center gap-2 text-xs text-muted-foreground py-2">
            <Loader2 className="h-4 w-4 animate-spin text-primary" /> {streamStatus || "TRACE is analyzing evidence…"}
          </div>
        )}
      </ScrollArea>

      <div className="p-4 bg-card/70 backdrop-blur-sm border-t border-border/50">
        {/* Document Attachment & Scope Selector */}
        <div className="flex items-center gap-2 mb-3">
          <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
            <Paperclip className="h-3.5 w-3.5 text-primary" />
            <span className="font-medium text-[11px]">Context:</span>
          </div>

          <select
            value={selectedDocId || ""}
            onChange={(e) => setSelectedDocId(e.target.value || null)}
            className="text-xs bg-background/90 border border-border/60 rounded-md px-2.5 py-1 text-foreground focus:outline-none focus:ring-1 focus:ring-primary max-w-[280px] truncate"
            disabled={busy}
          >
            <option value="">🌐 All Documents & Policies (Workspace)</option>
            {documents.map((doc) => (
              <option key={doc.id} value={doc.id}>
                {doc.title || doc.filename}
              </option>
            ))}
          </select>

          {selectedDoc && (
            <div className="flex items-center gap-1 text-[11px] bg-primary/10 border border-primary/20 text-primary px-2 py-0.5 rounded-full">
              <span className="truncate max-w-[160px] font-medium">{selectedDoc.title}</span>
              <button
                type="button"
                onClick={() => setSelectedDocId(null)}
                className="hover:text-foreground text-primary/70 ml-0.5"
                title="Remove attached document filter"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          )}
        </div>

        {error && <p className="text-xs text-rose-400 mb-2">{error}</p>}

        <div className="flex gap-2 mb-3 overflow-x-auto pb-1">
          {samplePrompts.map((prompt) => (
            <Button
              key={prompt}
              variant="secondary"
              size="sm"
              className="whitespace-nowrap rounded-full text-[11px] h-7 px-3 bg-muted/60 hover:bg-muted"
              onClick={() => handleSend(prompt)}
              disabled={busy}
            >
              {prompt}
            </Button>
          ))}
        </div>

        <form
          className="relative flex items-center"
          onSubmit={(event) => {
            event.preventDefault()
            handleSend()
          }}
        >
          <Input
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder={
              selectedDoc
                ? `Ask about ${selectedDoc.title} (obligations, deadlines, compliance)...`
                : "Ask TRACE about contracts, policies, regulations, or uploaded evidence…"
            }
            className="pr-12 py-5 bg-background/80 border-border/50 text-xs"
            disabled={busy}
          />
          <Button type="submit" size="icon" className="absolute right-2 h-7 w-7 rounded-full" disabled={busy}>
            <Send className="h-3.5 w-3.5" />
          </Button>
        </form>
      </div>
    </div>
  )
}

