"use client"

import { ReactFlow, Background, Controls, MiniMap } from "@xyflow/react"
import type { Node, Edge } from "@xyflow/react"
import { GraphNode } from "@/types"

export function FlowCanvas({ nodes, edges, graphNodes, onSelect }: { nodes: Node[]; edges: Edge[]; graphNodes: GraphNode[]; onSelect: (node: GraphNode) => void }) {
  return <ReactFlow nodes={nodes} edges={edges} fitView onNodeClick={(_, node) => onSelect(graphNodes.find((item) => item.id === node.id) || graphNodes[0])}><Background color="#334155" gap={24} /><Controls /><MiniMap nodeColor={(node) => ({ document: "#2563eb", regulation: "#8b5cf6", obligation: "#10b981", finding: "#f43f5e", system: "#f59e0b", vendor: "#06b6d4" }[(graphNodes.find((item) => item.id === node.id)?.type || "")] || "#64748b")} /></ReactFlow>
}
