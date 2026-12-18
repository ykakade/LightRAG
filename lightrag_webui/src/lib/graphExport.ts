import type { RawGraph } from '@/stores/graph'

/**
 * Export the knowledge graph the viewer is showing: a PNG of the canvas, or
 * the displayed nodes and edges as JSON or GraphML.
 *
 * Everything here works on what is already loaded in the browser. It is
 * bounded by the viewer's max-nodes setting, so it never asks the server for
 * the whole graph. Full-graph exports stay with `lightrag-export-graph`.
 */

export type GraphExportFormat = 'png' | 'json' | 'graphml'

export const GRAPH_EXPORT_FORMATS: readonly GraphExportFormat[] = ['png', 'json', 'graphml']

export const GRAPH_JSON_FORMAT = 'lightrag-graph-view'
export const GRAPH_JSON_VERSION = 1

export type GraphSnapshotNode = {
  id: string
  label: string
  labels: string[]
  properties: Record<string, unknown>
  x: number
  y: number
  size: number
  color: string
}

export type GraphSnapshotEdge = {
  id: string
  source: string
  target: string
  type?: string
  properties: Record<string, unknown>
}

export type GraphSnapshot = {
  nodes: GraphSnapshotNode[]
  edges: GraphSnapshotEdge[]
}

export type GraphExportMeta = {
  label: string
  maxDepth: number
  maxNodes: number
  exportedAt: Date
}

/** The subset of a graphology graph the snapshot reads. */
export type SnapshotSourceGraph = {
  forEachNode: (cb: (node: string, attributes: Record<string, any>) => void) => void
  forEachEdge: (
    cb: (edge: string, attributes: Record<string, any>, source: string, target: string) => void
  ) => void
}

const finiteOr = (value: unknown, fallback: number): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback

/**
 * Pair every node and edge the viewer draws with the properties the server
 * sent for it. Positions, sizes and colors come from the rendered graph, so
 * the export keeps the layout the user arranged. Nodes with no matching raw
 * node (such as the "graph is empty" placeholder) are left out, and so are
 * the edges that touch them.
 */
export const snapshotGraph = (
  sigmaGraph: SnapshotSourceGraph | null,
  rawGraph: RawGraph | null
): GraphSnapshot => {
  const nodes: GraphSnapshotNode[] = []
  const edges: GraphSnapshotEdge[] = []
  if (!sigmaGraph || !rawGraph) return { nodes, edges }

  const kept = new Set<string>()
  sigmaGraph.forEachNode((id, attributes) => {
    const raw = rawGraph.getNode(id)
    if (!raw) return
    kept.add(id)
    nodes.push({
      id,
      label: typeof attributes.label === 'string' ? attributes.label : id,
      labels: [...(raw.labels ?? [])],
      properties: { ...(raw.properties ?? {}) },
      x: finiteOr(attributes.x, 0),
      y: finiteOr(attributes.y, 0),
      size: finiteOr(attributes.size, finiteOr(raw.size, 1)),
      color: typeof attributes.color === 'string' ? attributes.color : raw.color
    })
  })

  sigmaGraph.forEachEdge((key, _attributes, source, target) => {
    if (!kept.has(source) || !kept.has(target)) return
    const raw = rawGraph.getEdge(key)
    const edge: GraphSnapshotEdge = {
      id: raw?.id ?? key,
      source,
      target,
      properties: { ...(raw?.properties ?? {}) }
    }
    if (raw?.type) edge.type = raw.type
    edges.push(edge)
  })

  return { nodes, edges }
}

/** JSON document with the displayed nodes and edges and the query that loaded them. */
export const toGraphJson = (snapshot: GraphSnapshot, meta: GraphExportMeta): string =>
  JSON.stringify(
    {
      format: GRAPH_JSON_FORMAT,
      version: GRAPH_JSON_VERSION,
      exported_at: meta.exportedAt.toISOString(),
      query: { label: meta.label, max_depth: meta.maxDepth, max_nodes: meta.maxNodes },
      node_count: snapshot.nodes.length,
      edge_count: snapshot.edges.length,
      nodes: snapshot.nodes,
      edges: snapshot.edges
    },
    null,
    2
  )

// XML 1.0 forbids most C0 controls, U+FFFE/U+FFFF and lone surrogates even
// when escaped, so they are dropped rather than written as character refs.
// eslint-disable-next-line no-control-regex
const XML_INVALID = /[\u0000-\u0008\u000B\u000C\u000E-\u001F￾￿]|[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g

export const escapeXml = (value: string): string =>
  value
    .replace(XML_INVALID, '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;')

type GraphMLType = 'string' | 'double' | 'long' | 'boolean'

const valueType = (value: unknown): GraphMLType => {
  if (typeof value === 'boolean') return 'boolean'
  if (typeof value === 'number' && Number.isFinite(value)) {
    return Number.isInteger(value) ? 'long' : 'double'
  }
  return 'string'
}

// One type per key: a key mixing integers and fractions is a double, any
// other mix (or a non-scalar value) falls back to string.
const mergeType = (current: GraphMLType | undefined, next: GraphMLType): GraphMLType => {
  if (current === undefined || current === next) return next
  if ((current === 'long' && next === 'double') || (current === 'double' && next === 'long')) {
    return 'double'
  }
  return 'string'
}

const formatValue = (value: unknown): string => {
  if (typeof value === 'string') return value
  if (typeof value === 'number' || typeof value === 'boolean') return String(value)
  return JSON.stringify(value) ?? ''
}

const hexToRgb = (color: string): [number, number, number] | null => {
  const match = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(color.trim())
  if (!match) return null
  const hex = match[1].length === 3 ? match[1].replace(/./g, (c) => c + c) : match[1]
  return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16)) as [number, number, number]
}

type KeySpec = { id: string; name: string; type: GraphMLType }

// Attribute names Gephi reads as node visuals. A LightRAG property with one
// of these names is written as `property.<name>` so it cannot overwrite them.
const NODE_VISUAL_KEYS: readonly KeySpec[] = [
  { id: 'label', name: 'label', type: 'string' },
  { id: 'x', name: 'x', type: 'double' },
  { id: 'y', name: 'y', type: 'double' },
  { id: 'size', name: 'size', type: 'double' },
  { id: 'r', name: 'r', type: 'long' },
  { id: 'g', name: 'g', type: 'long' },
  { id: 'b', name: 'b', type: 'long' },
  { id: 'color', name: 'color', type: 'string' },
  { id: 'labels', name: 'labels', type: 'string' }
]
const EDGE_FIXED_KEYS: readonly KeySpec[] = [{ id: 'type', name: 'type', type: 'string' }]
// Where the view came from, as graph-level attributes (NetworkX: `G.graph`).
const GRAPH_META_KEYS: readonly KeySpec[] = [
  { id: 'format', name: 'format', type: 'string' },
  { id: 'exported_at', name: 'exported_at', type: 'string' },
  { id: 'label', name: 'query_label', type: 'string' },
  { id: 'max_depth', name: 'query_max_depth', type: 'long' },
  { id: 'max_nodes', name: 'query_max_nodes', type: 'long' }
]

const collectKeys = (
  records: Array<Record<string, unknown>>,
  reserved: readonly KeySpec[],
  idPrefix: string
): Map<string, KeySpec> => {
  const reservedNames = new Set(reserved.map((k) => k.name))
  const types = new Map<string, GraphMLType>()
  for (const properties of records) {
    for (const [name, value] of Object.entries(properties)) {
      if (value === null || value === undefined) continue
      types.set(name, mergeType(types.get(name), valueType(value)))
    }
  }
  const keys = new Map<string, KeySpec>()
  let index = 0
  for (const name of [...types.keys()].sort()) {
    keys.set(name, {
      id: `${idPrefix}${index++}`,
      name: reservedNames.has(name) ? `property.${name}` : name,
      type: types.get(name)!
    })
  }
  return keys
}

const keyDecl = (spec: KeySpec, domain: 'graph' | 'node' | 'edge', idPrefix: string): string =>
  `  <key id="${idPrefix}${escapeXml(spec.id)}" for="${domain}" attr.name="${escapeXml(spec.name)}" attr.type="${spec.type}"/>`

const dataLine = (key: string, value: string): string =>
  `      <data key="${escapeXml(key)}">${escapeXml(value)}</data>`

/**
 * GraphML 1.0 for Gephi, yEd, Cytoscape and NetworkX (`read_graphml`).
 * Every node and edge property becomes a typed GraphML attribute. Each node
 * also carries its label, position, size and color (hex plus Gephi's r/g/b),
 * so the layout opens the way it looked in the viewer.
 */
export const toGraphML = (snapshot: GraphSnapshot, meta: GraphExportMeta): string => {
  const nodeKeys = collectKeys(
    snapshot.nodes.map((n) => n.properties),
    NODE_VISUAL_KEYS,
    'np'
  )
  const edgeKeys = collectKeys(
    snapshot.edges.map((e) => e.properties),
    EDGE_FIXED_KEYS,
    'ep'
  )

  const lines: string[] = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<graphml xmlns="http://graphml.graphdrawing.org/xmlns"',
    '         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"',
    '         xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">',
  ]
  for (const spec of GRAPH_META_KEYS) lines.push(keyDecl(spec, 'graph', 'g_'))
  for (const spec of NODE_VISUAL_KEYS) lines.push(keyDecl(spec, 'node', 'n_'))
  for (const spec of nodeKeys.values()) lines.push(keyDecl(spec, 'node', ''))
  for (const spec of EDGE_FIXED_KEYS) lines.push(keyDecl(spec, 'edge', 'e_'))
  for (const spec of edgeKeys.values()) lines.push(keyDecl(spec, 'edge', ''))

  lines.push('  <graph id="G" edgedefault="undirected">')
  lines.push(
    ...[
      dataLine('g_format', GRAPH_JSON_FORMAT),
      dataLine('g_exported_at', meta.exportedAt.toISOString()),
      dataLine('g_label', meta.label),
      dataLine('g_max_depth', String(meta.maxDepth)),
      dataLine('g_max_nodes', String(meta.maxNodes))
    ].map((line) => line.slice(2))
  )

  for (const node of snapshot.nodes) {
    lines.push(`    <node id="${escapeXml(node.id)}">`)
    lines.push(dataLine('n_label', node.label))
    lines.push(dataLine('n_x', String(node.x)))
    lines.push(dataLine('n_y', String(node.y)))
    lines.push(dataLine('n_size', String(node.size)))
    const rgb = hexToRgb(node.color)
    if (rgb) {
      lines.push(dataLine('n_r', String(rgb[0])))
      lines.push(dataLine('n_g', String(rgb[1])))
      lines.push(dataLine('n_b', String(rgb[2])))
    }
    lines.push(dataLine('n_color', node.color))
    if (node.labels.length > 0) lines.push(dataLine('n_labels', node.labels.join(';')))
    for (const [name, value] of Object.entries(node.properties)) {
      const spec = nodeKeys.get(name)
      if (!spec || value === null || value === undefined) continue
      lines.push(dataLine(spec.id, formatValue(value)))
    }
    lines.push('    </node>')
  }

  snapshot.edges.forEach((edge, index) => {
    lines.push(
      `    <edge id="e${index}" source="${escapeXml(edge.source)}" target="${escapeXml(edge.target)}">`
    )
    if (edge.type) lines.push(dataLine('e_type', edge.type))
    for (const [name, value] of Object.entries(edge.properties)) {
      const spec = edgeKeys.get(name)
      if (!spec || value === null || value === undefined) continue
      lines.push(dataLine(spec.id, formatValue(value)))
    }
    lines.push('    </edge>')
  })

  lines.push('  </graph>', '</graphml>', '')
  return lines.join('\n')
}

// Sigma's own pointer-capture layer: always transparent, never drawn.
const SKIPPED_LAYERS = new Set(['mouse'])

/**
 * Flatten sigma's stacked layer canvases (WebGL edges and nodes, 2D labels)
 * into one canvas over a solid background.
 *
 * Sigma's WebGL contexts do not preserve their drawing buffer, so the caller
 * must render synchronously (`sigma.refresh()`) immediately before this call,
 * in the same task, or the WebGL layers read back empty.
 */
export const composeLayers = (
  layers: Record<string, HTMLCanvasElement>,
  background: string,
  createCanvas: () => HTMLCanvasElement = () => document.createElement('canvas')
): HTMLCanvasElement => {
  const drawn = Object.entries(layers).filter(([name]) => !SKIPPED_LAYERS.has(name))
  const width = Math.max(1, ...drawn.map(([, c]) => c.width))
  const height = Math.max(1, ...drawn.map(([, c]) => c.height))

  const output = createCanvas()
  output.width = width
  output.height = height
  const ctx = output.getContext('2d')
  if (!ctx) throw new Error('Canvas 2D context is not available')
  ctx.fillStyle = background
  ctx.fillRect(0, 0, width, height)
  for (const [, canvas] of drawn) {
    if (canvas.width === 0 || canvas.height === 0) continue
    ctx.drawImage(canvas, 0, 0, width, height)
  }
  return output
}

export const canvasToPngBlob = (canvas: HTMLCanvasElement): Promise<Blob> =>
  new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob)
      else reject(new Error('The browser could not encode the graph as PNG'))
    }, 'image/png')
  })

const pad = (n: number) => String(n).padStart(2, '0')

/**
 * `lightrag-graph-<label>-<YYYYMMDD-HHMMSS>.<ext>`, using local time. The
 * label is kept as Unicode letters and digits, so a CJK entity name keeps a
 * readable file name, and `*` (all nodes) becomes `all`.
 */
export const graphExportFileName = (
  label: string,
  format: GraphExportFormat,
  when: Date
): string => {
  const trimmed = label.trim()
  const slug =
    trimmed === '*' || trimmed === ''
      ? 'all'
      : trimmed
        .normalize('NFKC')
        .replace(/[^\p{L}\p{N}]+/gu, '-')
        .replace(/^-+|-+$/g, '')
        .slice(0, 60) || 'graph'
  const stamp =
    `${when.getFullYear()}${pad(when.getMonth() + 1)}${pad(when.getDate())}-` +
    `${pad(when.getHours())}${pad(when.getMinutes())}${pad(when.getSeconds())}`
  return `lightrag-graph-${slug}-${stamp}.${format}`
}

export const GRAPH_EXPORT_MIME: Record<GraphExportFormat, string> = {
  png: 'image/png',
  json: 'application/json',
  graphml: 'application/graphml+xml'
}

/** Save a blob through a temporary object URL and a synthetic link click. */
export const downloadBlob = (blob: Blob, fileName: string): void => {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = fileName
  link.rel = 'noopener'
  link.style.display = 'none'
  document.body.appendChild(link)
  try {
    link.click()
  } finally {
    link.remove()
    // Revoke on the next task: some browsers start the download after click()
    // returns, and revoking synchronously can cancel it.
    setTimeout(() => URL.revokeObjectURL(url), 0)
  }
}
