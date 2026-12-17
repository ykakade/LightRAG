import type { DirectedGraph } from 'graphology'

interface Visit {
  id: string
  order: number
  low: number
  size: number
  parts: number[]
}

interface Connector {
  id: string
  label: string
  groups: number
  pairs: number
}

// Iterative low-link DFS: a long chain can exceed the browser's call stack.
// neighbors() combines incoming and outgoing links and deduplicates reciprocal edges.
export function findConnectors(graph: DirectedGraph): Connector[] {
  const seen = new Map<string, Visit>()
  const results: Connector[] = []

  for (const root of graph.nodes()) {
    if (seen.has(root)) continue
    const component: Visit[] = []
    const enter = (id: string) => {
      const order = seen.size
      const node: Visit = { id, order, low: order, size: 1, parts: [] }
      seen.set(id, node)
      component.push(node)
      return { node, remaining: graph.neighbors(id) }
    }

    const stack = [enter(root)]
    while (stack.length) {
      const { node, remaining } = stack[stack.length - 1]
      const parent = stack[stack.length - 2]?.node
      const next = remaining.pop()
      if (next !== undefined) {
        const visited = seen.get(next)
        if (!visited) stack.push(enter(next))
        else if (next !== parent?.id) node.low = Math.min(node.low, visited.order)
        continue
      }

      stack.pop()
      if (parent) {
        parent.size += node.size
        parent.low = Math.min(parent.low, node.low)
        // This subtree cannot reach an ancestor without going through the parent.
        if (node.low >= parent.order) parent.parts.push(node.size)
      }
    }

    for (const { id, parts } of component) {
      // All vertices outside the detached subtrees stay together on the
      // ancestor side. For a DFS root this remainder is always zero.
      let rest = component.length - 1
      let pairs = 0
      for (const size of parts) {
        rest -= size
        pairs += size * rest
      }
      if (pairs > 0) {
        results.push({
          id,
          label: graph.getNodeAttribute(id, 'label') || id,
          groups: parts.length + Number(rest > 0),
          pairs
        })
      }
    }
  }

  return results.sort((a, b) => b.pairs - a.pairs || a.label.localeCompare(b.label))
}
