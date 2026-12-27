'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Link from 'next/link'
import { useSearchParams } from 'next/navigation'
import { Download, FileText, FileUp, X } from 'lucide-react'
import { api, type DocumentListItem, type DocumentListResponse, type Finding } from '@/lib/api'
import { DataTable, EmptyState, ErrorState, PageHeader, Skeleton, StatusBadge, type DataTableColumn } from '@/components/ui/shared'
import { formatComplianceDate, getAffectedContracts, humanize } from '@/lib/utils'

const acceptedExtensions = ['.pdf', '.docx', '.txt', '.md', '.html', '.htm']

const samplePackFiles = [
  '01-master-services-agreement.md',
  '02-data-processing-addendum.md',
  '03-incident-response-policy.md',
  '04-customer-service-level-schedule.md',
  '05-information-retention-standard.md',
]

function addedDate(document: DocumentListItem) {
  return document.created_at ? formatComplianceDate(document.created_at) : 'Not provided'
}

function csvCell(value: string) {
  return `"${value.replace(/"/g, '""')}"`
}

export default function Documents() {
  const [data, setData] = useState<DocumentListResponse | null>(null)
  const [relatedFindings, setRelatedFindings] = useState<Finding[] | null>(null)
  const [loading, setLoading] = useState(true)
  const [files, setFiles] = useState<File[]>([])
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const searchParams = useSearchParams()
  const filter = searchParams.get('filter')

  const loadDocuments = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      setData(await api.documents())
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load documents')
    } finally {
      setLoading(false)
    }
  }, [])

  const loadFindings = useCallback(async () => {
    try {
      setRelatedFindings((await api.findings()).items)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load related findings')
    }
  }, [])

  useEffect(() => {
    void loadDocuments()
    if (filter === 'affected-contracts') void loadFindings()
  }, [filter, loadDocuments, loadFindings])

  const isAffectedFilter = filter === 'affected-contracts'
  const visibleDocuments = isAffectedFilter
    ? data && relatedFindings ? getAffectedContracts(relatedFindings, data.items) : []
    : data?.items ?? []
  const tableLoading = loading || (isAffectedFilter && relatedFindings === null && !error)

  function retry() {
    void loadDocuments()
    if (isAffectedFilter) void loadFindings()
  }

  const typeOptions = useMemo(() => [...new Set((data?.items ?? []).map(item => item.document_type))].map(value => ({ label: humanize(value), value })), [data])
  const statusOptions = useMemo(() => [...new Set((data?.items ?? []).map(item => item.status))].map(value => ({ label: humanize(value), value })), [data])

  const columns: DataTableColumn<DocumentListItem>[] = [
    {
      key: 'name',
      header: 'Name',
      value: document => `${document.title} ${document.filename}`,
      render: document => (
        <div className="flex min-w-60 items-start gap-3">
          <span aria-hidden="true" className="exhibit flex h-11 w-9 shrink-0 items-center justify-center [--fold:10px]"><FileText size={16} /></span>
          <div className="min-w-0">
            <Link href={`/documents/${document.id}`} className="font-semibold hover:underline">{document.title}</Link>
            <div className="mt-1 break-all font-mono text-xs text-secondary">{document.filename}</div>
          </div>
        </div>
      ),
    },
    { key: 'type', header: 'Type', value: document => humanize(document.document_type) },
    { key: 'status', header: 'Status', value: document => humanize(document.status), render: document => <StatusBadge status={document.status} /> },
    { key: 'pages', header: 'Pages', value: document => document.page_count },
    { key: 'added', header: 'Added', value: document => document.created_at ?? '', render: addedDate },
  ]

  function chooseFiles(selected: File[]) {
    const accepted = selected.filter(file => acceptedExtensions.some(extension => file.name.toLowerCase().endsWith(extension)))
    setFiles(accepted)
    setMessage(accepted.length < selected.length ? `${selected.length - accepted.length} unsupported file(s) were left out.` : '')
  }

  async function upload() {
    if (!files.length) return
    setBusy(true)
    setError('')
    setMessage('')
    try {
      const result = await api.upload(files)
      setMessage(`${result.processed} processed · ${result.duplicates} duplicates · ${result.errors.length} errors`)
      if (result.errors.length) setError(result.errors.map(item => `${item.filename}: ${item.error}`).join(' | '))
      setFiles([])
      if (input.current) input.current.value = ''
      await loadDocuments()
      if (filter === 'affected-contracts') await loadFindings()
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to upload documents')
    } finally {
      setBusy(false)
    }
  }

  async function loadSamplePack() {
    setBusy(true)
    setError('')
    setMessage('')
    try {
      const sampleFiles = await Promise.all(
        samplePackFiles.map(async name => {
          const response = await fetch(`/sample-documents/${name}`)
          if (!response.ok) throw new Error(`Unable to fetch ${name}`)
          const blob = await response.blob()
          return new File([blob], name, { type: 'text/markdown' })
        }),
      )
      const result = await api.upload(sampleFiles)
      setMessage(`Sample pack: ${result.processed} processed · ${result.duplicates} duplicates · ${result.errors.length} errors`)
      if (result.errors.length) setError(result.errors.map(item => `${item.filename}: ${item.error}`).join(' | '))
      await loadDocuments()
      if (filter === 'affected-contracts') await loadFindings()
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load sample pack')
    } finally {
      setBusy(false)
    }
  }

  function exportCsv() {
    if (!data) return
    const header = ['Name', 'File name', 'Type', 'Status', 'Pages', 'Added']
    const rows = data.items.map(document => [
      document.title,
      document.filename,
      document.document_type,
      document.status,
      String(document.page_count),
      addedDate(document),
    ])
    const content = [header, ...rows].map(row => row.map(csvCell).join(',')).join('\r\n')
    const url = URL.createObjectURL(new Blob([content], { type: 'text/csv;charset=utf-8' }))
    const anchor = window.document.createElement('a')
    anchor.href = url
    anchor.download = 'trace-documents.csv'
    anchor.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="stagger space-y-6">
      <PageHeader title="Documents" description="Browse source files and their processing records." />

      <section
        id="upload-document"
        onDragOver={event => { event.preventDefault(); if (!busy) setDragging(true) }}
        onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setDragging(false) }}
        onDrop={event => {
          event.preventDefault()
          setDragging(false)
          if (!busy) chooseFiles(Array.from(event.dataTransfer.files))
        }}
        className={`relative overflow-hidden rounded-[var(--radius-panel)] border-2 border-dashed p-6 transition duration-300 ${dragging ? 'scale-[1.01] border-ink bg-stone' : 'border-control bg-[rgb(239_233_227/65%)]'}`}
      >
        <div className="flex flex-col items-center gap-5 text-center md:flex-row md:text-left">
          <div aria-hidden="true" className={`exhibit flex h-20 w-16 shrink-0 items-center justify-center transition duration-500 ease-[var(--ease-spring)] ${dragging ? '-translate-y-2 -rotate-6' : ''}`}>
            <FileUp size={26} />
          </div>
          <div className="min-w-0 flex-1">
            <h2 className="section-title">{dragging ? 'Release to add these files' : 'Drop documents here'}</h2>
            <p className="mt-1 text-sm text-secondary">PDF, DOCX, TXT, Markdown or HTML. Up to 25 MB per file.</p>
          </div>
          <div className="flex flex-wrap items-center justify-center gap-3">
            <input
              ref={input}
              type="file"
              multiple
              tabIndex={-1}
              aria-hidden="true"
              accept={acceptedExtensions.join(',')}
              onChange={event => chooseFiles(Array.from(event.target.files || []))}
              className="hidden"
            />
            <button
              type="button"
              disabled={busy}
              onClick={() => input.current?.click()}
              className="btn btn-ghost"
            >
              Choose files
            </button>
            <button type="button" disabled={busy} onClick={() => void loadSamplePack()} className="btn btn-ghost">
              Load sample pack (5)
            </button>
            <button type="button" disabled={!files.length || busy} onClick={() => void upload()} className="btn btn-primary">
              {busy ? 'Processing documents…' : 'Upload and process'}
            </button>
          </div>
        </div>
        {files.length > 0 && (
          <ul aria-label={`${files.length} file(s) selected`} className="mt-5 flex flex-wrap gap-2">
            {files.map((file, index) => (
              <li key={`${file.name}-${index}`} className="animate-rise flex max-w-full items-center gap-1 rounded-full bg-stone py-1 pl-4 pr-1 text-xs" style={{ animationDelay: `${Math.min(index, 10) * 40}ms` }}>
                <span className="truncate">{file.name}</span>
                <button
                  type="button"
                  disabled={busy}
                  aria-label={`Remove ${file.name}`}
                  onClick={() => {
                    setFiles(current => current.filter((_, i) => i !== index))
                    if (input.current) input.current.value = ''
                  }}
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full hover:bg-sand"
                >
                  <X size={14} aria-hidden="true" />
                </button>
              </li>
            ))}
          </ul>
        )}
        {busy && <div aria-hidden="true" className="absolute inset-x-0 bottom-0 h-1 bg-stone"><div className="progress-indeterminate h-full w-1/3 rounded-full bg-ink" /></div>}
      </section>

      {message && <div role="status" className="animate-rise rounded-[var(--radius-control)] bg-low-surface px-4 py-3 text-sm text-low">{message}</div>}
      {error && <ErrorState message={error} onRetry={retry} />}

      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="section-title">Document library</h2>
            {filter === 'affected-contracts' && <p className="mt-1 text-sm text-secondary">Contracts linked to open conflicts. <Link href="/documents" className="link">Show all documents</Link></p>}
            {data && <p className="mt-1 text-sm text-secondary">{visibleDocuments.length} of {data.total} documents shown.</p>}
          </div>
          <button type="button" disabled={!data?.items.length} onClick={exportCsv} className="btn btn-ghost"><Download size={16} aria-hidden="true" />Export CSV</button>
        </div>
        {tableLoading ? <Skeleton /> : error && (!data || (isAffectedFilter && relatedFindings === null)) ? null : data?.items.length ? (
          <DataTable
            rows={visibleDocuments}
            columns={columns}
            getRowId={document => document.id}
            searchPlaceholder="Search documents"
            filters={[
              { label: 'types', value: document => document.document_type, options: typeOptions },
              { label: 'statuses', value: document => document.status, options: statusOptions },
            ]}
          />
        ) : (
          <EmptyState title="No documents yet" description="Upload a source document to start building the library." />
        )}
      </section>
    </div>
  )
}
