'use client'

import { useCallback, useDeferredValue, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import Link from 'next/link'
import { api, type GraphNode, type GraphResponse } from '@/lib/api'
import { EmptyState, ErrorState, PageHeader, SidePanel, Skeleton } from '@/components/ui/shared'
import { layoutGraph } from '@/lib/graph-layout'
import { humanize } from '@/lib/utils'
import { Database, GitBranch, Maximize2, Network, RefreshCw, Search, ZoomIn, ZoomOut } from 'lucide-react'

const typeColors: Record<string, string> = {
  document: 'var(--node-document)',
  entity: 'var(--node-entity)',
  clause: 'var(--node-clause)',
  obligation: 'var(--node-obligation)',
  prohibition: 'var(--node-prohibition)',
  permission: 'var(--node-permission)',
  regulation: 'var(--node-clause)',
  finding: 'var(--critical)',
}

function nodeColor(type: string) {
  return typeColors[type.toLowerCase()] ?? 'var(--text-secondary)'
}

function isConflictEdge(label: string) {
  const upper = label.toUpperCase()
  return upper === 'POTENTIALLY_INCONSISTENT_WITH' || upper.includes('CONFLICT')
}

export default function GraphPage() {
  const [graph, setGraph] = useState<GraphResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [search, setSearch] = useState('')
  const [typeFilter, setTypeFilter] = useState('All')
  const [selected, setSelected] = useState<GraphNode | null>(null)
  const [focusedNodeId, setFocusedNodeId] = useState<string | null>(null)
  const [zoom, setZoom] = useState(1)
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null)
  const viewport = useRef<HTMLDivElement>(null)
  const drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null)
  const fitted = useRef('')

  const load = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      setGraph(await api.graph())
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Unable to load graph')
    } finally {
      setLoading(false)
    }
  }, [])

  // Fit once per layout. Small screens keep a readable minimum and pan instead.
  useEffect(() => { void load() }, [load])

  const allNodes = useMemo(() => {
    const seen = new Set<string>()
    return (graph?.nodes ?? []).filter(node => {
      if (!node.id || seen.has(node.id)) return false
      seen.add(node.id)
      return true
    })
  }, [graph])
  const allNodeIds = useMemo(() => new Set(allNodes.map(node => node.id)), [allNodes])
  const allEdges = useMemo(() => {
    const seen = new Set<string>()
    return (graph?.edges ?? []).filter(edge => {
      if (!allNodeIds.has(edge.source) || !allNodeIds.has(edge.target)) return false
      const key = `${edge.source}\0${edge.target}\0${edge.label}`
      if (seen.has(key)) return false
      seen.add(key)
      return true
    })
  }, [allNodeIds, graph])
  const types = useMemo(() => [...new Set(allNodes.map(node => node.type))].sort(), [allNodes])
  const typeCounts = useMemo(() => {
    const counts = new Map<string, number>()
    allNodes.forEach(node => counts.set(node.type, (counts.get(node.type) ?? 0) + 1))
    return counts
  }, [allNodes])
  const query = useDeferredValue(search).trim().toLowerCase()
  const visibleNodes = useMemo(() => allNodes.filter(node =>
    (typeFilter === 'All' || node.type === typeFilter)
    && (!query || `${node.label} ${node.type}`.toLowerCase().includes(query)),
  ), [allNodes, query, typeFilter])
  const visibleIds = useMemo(() => new Set(visibleNodes.map(node => node.id)), [visibleNodes])
  const edges = useMemo(
    () => allEdges.filter(edge => visibleIds.has(edge.source) && visibleIds.has(edge.target)),
    [allEdges, visibleIds],
  )
  const { width: canvasWidth, height: canvasHeight, positions } = useMemo(
    () => layoutGraph(visibleNodes, edges),
    [visibleNodes, edges],
  )
  const activeId = hoveredNodeId ?? focusedNodeId ?? selected?.id ?? null
  const neighbourIds = useMemo(() => {
    if (!activeId || !visibleIds.has(activeId)) return null
    const ids = new Set([activeId])
    graph?.edges.forEach(edge => {
      if (edge.source === activeId) ids.add(edge.target)
      if (edge.target === activeId) ids.add(edge.source)
    })
    return ids
  }, [activeId, graph, visibleIds])

  const fit = useCallback(() => {
    const box = viewport.current
    if (!box) return
    setZoom(Math.max(0.25, Math.min(1.25, (box.clientWidth - 8) / canvasWidth, (box.clientHeight - 8) / canvasHeight)))
  }, [canvasHeight, canvasWidth])

  // Fit once per layout. Small screens keep a readable minimum and pan instead.
  useEffect(() => {
    const box = viewport.current
    const key = `${canvasWidth}x${canvasHeight}`
    if (!box || fitted.current === key) return
    fitted.current = key
    const next = Math.max(0.6, Math.min(1.15, box.clientWidth / canvasWidth, box.clientHeight / canvasHeight))
    setZoom(next)
    box.scrollTo({ left: (canvasWidth * next - box.clientWidth) / 2, top: (canvasHeight * next - box.clientHeight) / 2 })
  }, [canvasHeight, canvasWidth, loading])

  function startPan(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.pointerType !== 'mouse' || event.button !== 0 || (event.target as Element).closest('[role="button"]')) return
    drag.current = { x: event.clientX, y: event.clientY, left: event.currentTarget.scrollLeft, top: event.currentTarget.scrollTop }
    event.currentTarget.setPointerCapture(event.pointerId)
  }
  function pan(event: ReactPointerEvent<HTMLDivElement>) {
    if (!drag.current) return
    event.currentTarget.scrollLeft = drag.current.left - (event.clientX - drag.current.x)
    event.currentTarget.scrollTop = drag.current.top - (event.clientY - drag.current.y)
  }
  const stopPan = () => { drag.current = null }
  const selectedNode = selected ? allNodes.find(node => node.id === selected.id) ?? null : null
  const connectedEdges = selected ? allEdges.filter(edge => edge.source === selected.id || edge.target === selected.id) : []
  const selectedDocumentId = selectedNode?.id.startsWith('doc:')
    ? selectedNode.id.slice(4)
    : selectedNode
      ? allEdges.find(edge => edge.target === selectedNode.id && edge.source.startsWith('doc:'))?.source.slice(4)
      : undefined
  const selectedClauseId = selectedNode?.id.startsWith('clause:') ? selectedNode.id.slice(7) : undefined

  return (
    <div className="stagger graph-page space-y-6">
      <PageHeader
        title="Knowledge graph"
        description="Explore the connections between your documents, regulations, and compliance findings."
        action={(
          <button type="button" onClick={() => void load()} className="btn btn-ghost" disabled={loading}>
            <RefreshCw size={16} aria-hidden="true" className={loading ? 'animate-spin' : ''} />
            Refresh graph
          </button>
        )}
      />

      {loading ? <Skeleton rows={5} /> : error ? <ErrorState message={error} onRetry={() => void load()} /> : !graph || graph.nodes.length === 0 ? (
        <EmptyState title="No graph data" description="Relationships will appear after documents are indexed." />
      ) : (
        <>
          <section className="grid gap-4 sm:grid-cols-3" aria-label="Graph overview">
            <div className="graph-stat">
              <span className="graph-stat-icon"><Network size={18} aria-hidden="true" /></span>
              <span className="min-w-0">
                <span className="graph-stat-label">Nodes</span>
                <span className="graph-stat-value">{allNodes.length.toLocaleString()}</span>
              </span>
              <span className="graph-stat-detail">Across {types.length} categories</span>
            </div>
            <div className="graph-stat">
              <span className="graph-stat-icon"><GitBranch size={18} aria-hidden="true" /></span>
              <span className="min-w-0">
                <span className="graph-stat-label">Relationships</span>
                <span className="graph-stat-value">{allEdges.length.toLocaleString()}</span>
              </span>
              <span className="graph-stat-detail">Connections in this workspace</span>
            </div>
            <div className="graph-stat">
              <span className="graph-stat-icon"><Database size={18} aria-hidden="true" /></span>
              <span className="min-w-0">
                <span className="graph-stat-label">Graph storage</span>
                <span className="graph-stat-storage">{graph.storage}</span>
              </span>
              <span className="graph-stat-detail">{graph.neo4j?.connected ? 'Neo4j Aura connected' : 'Workspace graph mirror'}</span>
            </div>
          </section>

          <section className="panel graph-panel overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-5 py-4">
              <div>
                <h2 className="font-semibold text-foreground">Relationship map</h2>
                <p className="mt-1 text-sm text-secondary">Select a node to inspect it and highlight its connections.</p>
              </div>
              <span className="graph-live-indicator"><span aria-hidden="true" /> Live workspace graph</span>
            </div>
            <div className="flex flex-wrap items-center gap-3 border-b border-border bg-white/45 p-4">
              <label className="relative min-w-52 flex-1">
                <span className="sr-only">Search graph nodes</span>
                <Search size={17} aria-hidden="true" className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-secondary" />
                <input
                  type="search"
                  value={search}
                  onChange={event => setSearch(event.target.value)}
                  placeholder="Search nodes"
                  className="field w-full !pl-11"
                />
              </label>
              <label>
                <span className="sr-only">Filter node type</span>
                <select value={typeFilter} onChange={event => setTypeFilter(event.target.value)} className="field max-w-56">
                  <option value="All">All types ({allNodes.length})</option>
                  {types.map(type => <option key={type} value={type}>{humanize(type)} ({typeCounts.get(type) ?? 0})</option>)}
                </select>
              </label>
              <div className="flex items-center gap-2" role="group" aria-label="Graph zoom controls">
                <button type="button" aria-label="Zoom out" onClick={() => setZoom(value => Math.max(0.25, value - 0.15))} className="btn btn-ghost !h-10 !min-h-10 !w-10 !px-0"><ZoomOut size={17} aria-hidden="true" /></button>
                <span className="min-w-12 text-center text-sm font-medium tabular-nums text-secondary">{Math.round(zoom * 100)}%</span>
                <button type="button" aria-label="Zoom in" onClick={() => setZoom(value => Math.min(3, value + 0.15))} className="btn btn-ghost !h-10 !min-h-10 !w-10 !px-0"><ZoomIn size={17} aria-hidden="true" /></button>
                <button type="button" onClick={fit} className="btn btn-ghost !h-10 !min-h-10"><Maximize2 size={15} aria-hidden="true" />Fit</button>
              </div>
            </div>

            <div
              ref={viewport}
              onPointerDown={startPan}
              onPointerMove={pan}
              onPointerUp={stopPan}
              onPointerCancel={stopPan}
              className="graph-viewport flex h-[min(68vh,760px)] min-h-[460px] cursor-grab overflow-auto active:cursor-grabbing"
              aria-label="Scrollable relationship graph"
            >
              {visibleNodes.length === 0 ? (
                <div className="m-auto"><EmptyState bare title="No matching nodes" description="Try a different search or node type." /></div>
              ) : (
                <svg
                  viewBox={`0 0 ${canvasWidth} ${canvasHeight}`}
                  role="group"
                  aria-label="Relationship graph. Use Tab to focus nodes and Enter to inspect a node."
                  className="graph-svg m-auto block max-w-none shrink-0 select-none transition-[width,height] duration-300 ease-[var(--ease-out)]"
                  style={{ width: canvasWidth * zoom, height: canvasHeight * zoom }}
                >
                  {edges.map((edge, index) => {
                    const source = positions.get(edge.source)
                    const target = positions.get(edge.target)
                    if (!source || !target) return null
                    const conflict = isConflictEdge(edge.label)
                    const touching = !neighbourIds || edge.source === activeId || edge.target === activeId
                    const bend = conflict ? 0.22 : 0.09
                    const path = `M${source.x} ${source.y} Q ${(source.x + target.x) / 2 - (target.y - source.y) * bend} ${(source.y + target.y) / 2 + (target.x - source.x) * bend} ${target.x} ${target.y}`
                    return (
                      <g key={`${edge.source}-${edge.target}-${edge.label}-${index}`} className="graph-edge transition-opacity duration-300" opacity={!activeId ? 0.36 : touching ? 1 : 0.12}>
                        {conflict && <path d={path} fill="none" stroke="var(--critical)" strokeWidth="9" strokeOpacity="0.16" />}
                        <path
                          d={path}
                          pathLength={conflict ? undefined : 1}
                          fill="none"
                          stroke={conflict ? 'var(--critical)' : neighbourIds && touching ? 'var(--ink)' : 'var(--edge)'}
                          strokeWidth={conflict ? 2.5 : neighbourIds && touching ? 2 : 1.2}
                          className={conflict ? 'flow transition-[stroke] duration-300' : 'draw transition-[stroke] duration-300'}
                          style={conflict || neighbourIds ? undefined : { animationDelay: `${120 + Math.min(index, 30) * 18}ms` }}
                        />
                        <title>{conflict ? 'Potential conflict' : humanize(edge.label)}</title>
                      </g>
                    )
                  })}
                  {visibleNodes.map((node, index) => {
                    const point = positions.get(node.id)
                    if (!point) return null
                    const label = `${node.label}, ${node.type}${node.status ? `, ${node.status}` : ''}`
                    const marked = selected?.id === node.id || focusedNodeId === node.id
                    const hovered = hoveredNodeId === node.id
                    const isDocument = node.type.toLowerCase() === 'document'
                    return (
                      <g key={node.id} transform={`translate(${point.x} ${point.y})`}>
                        <g
                          role="button"
                          tabIndex={0}
                          aria-label={`Inspect ${label}`}
                          onClick={() => setSelected(node)}
                          onPointerEnter={() => setHoveredNodeId(node.id)}
                          onPointerLeave={() => setHoveredNodeId(null)}
                          onFocus={() => setFocusedNodeId(node.id)}
                          onBlur={() => setFocusedNodeId(null)}
                          onKeyDown={event => {
                            if (event.key === 'Enter' || event.key === ' ') {
                              event.preventDefault()
                              setSelected(node)
                            }
                          }}
                          className="cursor-pointer outline-none transition-opacity duration-300"
                          opacity={!neighbourIds || neighbourIds.has(node.id) ? 1 : 0.22}
                        >
                          <g className="pop" style={{ animationDelay: `${Math.min(index, 30) * 24}ms` }}>
                            <circle r={marked || hovered ? 34 : 27} fill={nodeColor(node.type)} opacity={marked || hovered ? '0.2' : '0.12'} className="transition-[r,opacity] duration-300" />
                            {isDocument ? (
                              <path d="M-13 -17 H6 L13 -10 V17 H-13 Z" fill={nodeColor(node.type)} stroke={marked ? 'var(--focus)' : 'var(--paper)'} strokeWidth={marked ? 4 : 3} />
                            ) : (
                              <circle r={15} fill={nodeColor(node.type)} stroke={marked ? 'var(--focus)' : 'var(--paper)'} strokeWidth={marked ? 4 : 3} />
                            )}
                          </g>
                          <g aria-hidden="true" textAnchor="middle" paintOrder="stroke" stroke="var(--porcelain)" strokeWidth="5" strokeLinejoin="round" className="graph-label">
                            <text y="42" fontSize="13" fontWeight="600" fill="var(--text)">
                              {node.label.length > 28 ? `${node.label.slice(0, 26)}…` : node.label}
                            </text>
                            <text y="59" fontSize="11" fontWeight="500" letterSpacing=".06em" fill="var(--text-secondary)">{humanize(node.type).toUpperCase()}</text>
                          </g>
                        </g>
                      </g>
                    )
                  })}
                </svg>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-x-5 gap-y-3 border-t border-border bg-white/45 px-5 py-4">
              <span className="graph-legend-title">Node types</span>
              {types.map(type => (
                <span key={type} className="inline-flex items-center gap-2 text-sm text-secondary">
                  <span aria-hidden="true" className={`h-2.5 w-2.5 ${type.toLowerCase() === 'document' ? 'rounded-[3px]' : 'rounded-full'}`} style={{ backgroundColor: nodeColor(type) }} />
                  {humanize(type)} <span className="text-secondary/70">{typeCounts.get(type) ?? 0}</span>
                </span>
              ))}
              <span className="inline-flex items-center gap-2 text-sm text-secondary">
                <span aria-hidden="true" className="w-5 border-t-2 border-dashed border-critical" />Potential conflict
              </span>
              <span className="ml-auto rounded-full bg-linen px-3 py-1 text-xs font-medium text-secondary">{visibleNodes.length} nodes · {edges.length} relationships shown</span>
            </div>
          </section>
        </>
      )}

      <SidePanel open={selectedNode !== null} title="Graph node" onClose={() => setSelected(null)}>
        {selectedNode && (
          <div className="space-y-4">
            <div>
              <p className="text-sm text-secondary">Type</p>
              <p className="font-medium capitalize text-foreground">{selectedNode.type.toLowerCase()}</p>
            </div>
            <div>
              <p className="text-sm text-secondary">Name</p>
              <p className="font-display break-words text-2xl text-foreground">{selectedNode.label}</p>
            </div>
            {selectedNode.details && (
              <div>
                <p className="text-sm text-secondary">Details</p>
                <p className="text-sm font-medium">{selectedNode.details}</p>
              </div>
            )}
            {selectedNode.status && <div><p className="text-sm text-secondary">Status</p><p className="font-medium">{selectedNode.status}</p></div>}
            <p className="text-sm text-secondary">{connectedEdges.length} connected relationships</p>
            {selectedDocumentId && (
              <Link href={`/documents/${selectedDocumentId}${selectedClauseId ? `#${selectedClauseId}` : ''}`} className="btn btn-primary">
                Open source document
              </Link>
            )}
          </div>
        )}
      </SidePanel>
    </div>
  )
}
