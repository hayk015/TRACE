import type { GraphEdge, GraphNode } from '@/lib/api'

export interface Point { x: number; y: number }

/** Space reserved per node so that labels do not collide. */
const BOX_W = 190
const BOX_H = 92
const PADDING = 110

/**
 * Small deterministic force layout: nodes repel, relationships pull together,
 * then a final pass separates any overlapping label boxes.
 * The same records always produce the same picture.
 */
export function layoutGraph(nodes: GraphNode[], edges: GraphEdge[]) {
  const count = nodes.length
  const index = new Map(nodes.map((node, i) => [node.id, i]))
  const links = edges
    .map(edge => [index.get(edge.source), index.get(edge.target)])
    .filter((pair): pair is [number, number] => pair[0] !== undefined && pair[1] !== undefined && pair[0] !== pair[1])

  // Sunflower seeding spreads the starting points without randomness.
  const points = nodes.map((_, i) => {
    const radius = 70 * Math.sqrt(i + 0.5)
    const angle = i * 2.399963
    return { x: radius * Math.cos(angle) * 1.5, y: radius * Math.sin(angle) }
  })

  const iterations = count > 250 ? 90 : 260
  for (let step = 0; step < iterations; step++) {
    const heat = 1 - step / iterations
    const force = points.map(point => ({ x: -point.x * 0.1, y: -point.y * 0.22 }))
    for (let a = 0; a < count; a++) {
      for (let b = a + 1; b < count; b++) {
        const dx = (points[a].x - points[b].x) / 1.6
        const dy = points[a].y - points[b].y
        const distance2 = Math.max(100, dx * dx + dy * dy)
        const push = 1800 / distance2
        force[a].x += dx * push; force[a].y += dy * push
        force[b].x -= dx * push; force[b].y -= dy * push
      }
    }
    for (const [a, b] of links) {
      const dx = points[b].x - points[a].x
      const dy = points[b].y - points[a].y
      const distance = Math.hypot(dx, dy) || 1
      const pull = ((distance - 150) / distance) * 0.09
      force[a].x += dx * pull; force[a].y += dy * pull
      force[b].x -= dx * pull; force[b].y -= dy * pull
    }
    points.forEach((point, i) => {
      const size = Math.hypot(force[i].x, force[i].y) || 1
      const limit = Math.min(size, 34 * heat + 1)
      point.x += (force[i].x / size) * limit
      point.y += (force[i].y / size) * limit
    })
  }

  for (let pass = 0; pass < 80; pass++) {
    let moved = false
    for (let a = 0; a < count; a++) {
      for (let b = a + 1; b < count; b++) {
        const dx = points[b].x - points[a].x
        const dy = points[b].y - points[a].y
        const overlapX = BOX_W - Math.abs(dx)
        const overlapY = BOX_H - Math.abs(dy)
        if (overlapX <= 0 || overlapY <= 0) continue
        moved = true
        if (overlapX / BOX_W < overlapY / BOX_H) {
          const shift = ((dx < 0 ? -1 : 1) * overlapX) / 2
          points[a].x -= shift; points[b].x += shift
        } else {
          const shift = ((dy < 0 ? -1 : 1) * overlapY) / 2
          points[a].y -= shift; points[b].y += shift
        }
      }
    }
    if (!moved) break
  }

  const xs = points.map(point => point.x)
  const ys = points.map(point => point.y)
  const minX = count ? Math.min(...xs) : 0
  const minY = count ? Math.min(...ys) : 0
  const spanX = count ? Math.max(...xs) - minX : 0
  const spanY = count ? Math.max(...ys) - minY : 0
  const width = Math.max(720, spanX + PADDING * 2)
  const height = Math.max(440, spanY + PADDING * 2)
  const offsetX = (width - spanX) / 2 - minX
  const offsetY = (height - spanY) / 2 - minY

  return {
    width,
    height,
    positions: new Map<string, Point>(nodes.map((node, i) => [node.id, { x: points[i].x + offsetX, y: points[i].y + offsetY }])),
  }
}
