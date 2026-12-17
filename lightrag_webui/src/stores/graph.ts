import { create } from 'zustand'
import { createSelectors } from '@/lib/utils'
import { DirectedGraph } from 'graphology'
import MiniSearch from 'minisearch'
import { resolveNodeColor, entityTypeKey, DEFAULT_NODE_COLOR } from '@/utils/graphColor'

// Minimal imperative handle the store needs to own a running layout: enough to
// terminate the previous one before a new layout takes over.
export interface LayoutSupervisorHandle {
  kill: () => void
}

const createErrorWithCause = (message: string, cause: unknown): Error => {
  const error = new Error(message) as Error & { cause?: unknown }
  error.cause = cause
  return error
}

export type RawNodeType = {
  // for NetworkX: id is identical to properties['entity_id']
  // for Neo4j: id is unique identifier for each node
  id: string
  labels: string[]
  properties: Record<string, any>

  size: number
  x: number
  y: number
  color: string

  degree: number
}

export type RawEdgeType = {
  // for NetworkX: id is "source-target"
  // for Neo4j: id is unique identifier for each edge
  id: string
  source: string
  target: string
  type?: string
  properties: Record<string, any>
  // dynamicId: key for sigmaGraph
  dynamicId: string
}

/**
 * Interface for tracking edges that need updating when a node ID changes
 */
interface EdgeToUpdate {
  originalDynamicId: string
  newEdgeId: string
  edgeIndex: number
}

export class RawGraph {
  nodes: RawNodeType[] = []
  edges: RawEdgeType[] = []
  // nodeIDMap: map node id to index in nodes array (SigmaGraph has nodeId as key)
  nodeIdMap: Record<string, number> = {}
  // edgeIDMap: map edge id to index in edges array (SigmaGraph not use id as key)
  edgeIdMap: Record<string, number> = {}
  // edgeDynamicIdMap: map edge dynamic id to index in edges array (SigmaGraph has DynamicId as key)
  edgeDynamicIdMap: Record<string, number> = {}

  getNode = (nodeId: string) => {
    const nodeIndex = this.nodeIdMap[nodeId]
    if (nodeIndex !== undefined) {
      return this.nodes[nodeIndex]
    }
    return undefined
  }

  getEdge = (edgeId: string, dynamicId: boolean = true) => {
    const edgeIndex = dynamicId ? this.edgeDynamicIdMap[edgeId] : this.edgeIdMap[edgeId]
    if (edgeIndex !== undefined) {
      return this.edges[edgeIndex]
    }
    return undefined
  }

  buildDynamicMap = () => {
    // Null-prototype: dynamic ids are graph-generated, but keep this consistent
    // with the null-proto node/edge id maps so a missing-key lookup never
    // returns an inherited Object.prototype member.
    this.edgeDynamicIdMap = Object.create(null) as Record<string, number>
    for (let i = 0; i < this.edges.length; i++) {
      const edge = this.edges[i]
      this.edgeDynamicIdMap[edge.dynamicId] = i
    }
  }
}

interface GraphState {
  selectedNode: string | null
  focusedNode: string | null
  selectedEdge: string | null
  focusedEdge: string | null

  rawGraph: RawGraph | null
  sigmaGraph: DirectedGraph | null
  sigmaInstance: any | null

  // Reactive node/edge counts. The sigma graph is mutated in place by
  // expand/prune (no setSigmaGraph, no version bump), so `sigmaGraph.order` /
  // `.size` are NOT reactive in React. These mirror them and are the single
  // source of truth for: the status bar (SettingsDisplay) and the edge-count
  // adaptive behavior (curved vs straight edges, edge-event gating). Kept as a
  // store invariant — see setSigmaGraph/reset/setGraphCounts.
  graphNodeCount: number
  graphEdgeCount: number

  searchEngine: MiniSearch | null

  moveToSelectedNode: boolean
  isFetching: boolean
  graphIsEmpty: boolean
  lastSuccessfulQueryLabel: string

  typeColorMap: Map<string, string>

  // Entity type keys (entityTypeKey) the Legend filter hides. Kept across graph
  // reloads, like typeColorMap, so a filter survives switching labels.
  hiddenEntityTypes: ReadonlySet<string>

  // Global flags to track data fetching attempts
  graphDataFetchAttempted: boolean
  labelsFetchAttempted: boolean

  setSigmaInstance: (instance: any) => void
  setSelectedNode: (nodeId: string | null, moveToSelectedNode?: boolean) => void
  setFocusedNode: (nodeId: string | null) => void
  setSelectedEdge: (edgeId: string | null) => void
  setFocusedEdge: (edgeId: string | null) => void
  clearSelection: () => void
  reset: () => void

  setMoveToSelectedNode: (moveToSelectedNode: boolean) => void
  setGraphIsEmpty: (isEmpty: boolean) => void
  setLastSuccessfulQueryLabel: (label: string) => void

  setRawGraph: (rawGraph: RawGraph | null) => void
  setSigmaGraph: (sigmaGraph: DirectedGraph | null) => void
  // Update the reactive node/edge counts together (one set call → one notify).
  // Call after in-place mutations (expand/prune) and to override the synthetic
  // empty placeholder graph back to 0/0.
  setGraphCounts: (nodeCount: number, edgeCount: number) => void
  setIsFetching: (isFetching: boolean) => void

  // True while a layout (sync or worker) is computing. Drives the loading
  // overlay so a layout click doesn't look like a frozen UI on large graphs.
  isLayoutComputing: boolean
  setIsLayoutComputing: (running: boolean) => void

  // Single-owner handle for the running worker-layout supervisor. Only ONE
  // layout may run at a time: the initial FA2 (GraphControl) and a manually
  // selected worker layout (LayoutsControl) both register here. Registering a
  // new owner (or null) kills the previous supervisor first, so two layouts
  // never mutate the same node coordinates concurrently (the tug-of-war/jitter
  // bug). Not reactive — consumers read it via getState().
  activeLayoutSupervisor: LayoutSupervisorHandle | null
  setActiveLayoutSupervisor: (next: LayoutSupervisorHandle | null) => void
  // Release `handle` ONLY if it still owns the shared slot (clears it, which
  // kills it); otherwise just kill `handle` directly because a newer layout
  // already took the slot. Collapses the "release-if-owner-else-kill" dance
  // that consumers (GraphControl, LayoutsControl) would otherwise each repeat.
  releaseLayoutSupervisor: (handle: LayoutSupervisorHandle | null) => void

  // Legend color mapping methods
  setTypeColorMap: (typeColorMap: Map<string, string>) => void
  // Legend type filter. Hiding the type of the selected or focused node clears
  // that selection, since a hidden node can no longer be seen or clicked;
  // setSelectedNode on a hidden node shows its type again.
  toggleEntityTypeHidden: (typeKey: string) => void
  showOnlyEntityType: (typeKey: string, allTypeKeys: Iterable<string>) => void
  showAllEntityTypes: () => void

  // Search engine methods
  setSearchEngine: (engine: MiniSearch | null) => void
  resetSearchEngine: () => void

  // Methods to set global flags
  setGraphDataFetchAttempted: (attempted: boolean) => void
  setLabelsFetchAttempted: (attempted: boolean) => void

  // Event trigger methods for node operations
  triggerNodeExpand: (nodeId: string | null) => void
  triggerNodePrune: (nodeId: string | null) => void

  // Node operation state
  nodeToExpand: string | null
  nodeToPrune: string | null

  // Version counter to trigger data refresh
  graphDataVersion: number
  incrementGraphDataVersion: () => void

  // Methods for updating graph elements and UI state together
  updateNodeAndSelect: (nodeId: string, entityId: string, propertyName: string, newValue: string) => Promise<void>
  updateEdgeAndSelect: (edgeId: string, dynamicId: string, sourceId: string, targetId: string, propertyName: string, newValue: string) => Promise<void>
}

// The selection fields that point at a node whose type `hidden` hides, or at
// an edge with such an endpoint, set to null. Sigma hides those edges too, so
// a hidden item keeps neither its selection nor its hover focus.
type SelectionFields = 'selectedNode' | 'focusedNode' | 'selectedEdge' | 'focusedEdge'
const selectionClearedFor = (
  state: Pick<GraphState, 'sigmaGraph' | SelectionFields>,
  hidden: ReadonlySet<string>
): Partial<Pick<GraphState, SelectionFields>> => {
  const { sigmaGraph } = state
  const cleared: Partial<Pick<GraphState, SelectionFields>> = {}
  if (!sigmaGraph || hidden.size === 0) return cleared
  const nodeHidden = (node: string) =>
    sigmaGraph.hasNode(node) && hidden.has(sigmaGraph.getNodeAttribute(node, 'entityType'))
  const edgeHidden = (edge: string) =>
    sigmaGraph.hasEdge(edge) &&
    (nodeHidden(sigmaGraph.source(edge)) || nodeHidden(sigmaGraph.target(edge)))
  for (const field of ['selectedNode', 'focusedNode'] as const) {
    const node = state[field]
    if (node && nodeHidden(node)) cleared[field] = null
  }
  for (const field of ['selectedEdge', 'focusedEdge'] as const) {
    const edge = state[field]
    if (edge && edgeHidden(edge)) cleared[field] = null
  }
  return cleared
}

const useGraphStoreBase = create<GraphState>()((set, get) => ({
  selectedNode: null,
  focusedNode: null,
  selectedEdge: null,
  focusedEdge: null,

  moveToSelectedNode: false,
  isFetching: false,
  graphIsEmpty: false,
  lastSuccessfulQueryLabel: '', // Initialize as empty to ensure fetchAllDatabaseLabels runs on first query

  // Initialize global flags
  graphDataFetchAttempted: false,
  labelsFetchAttempted: false,

  rawGraph: null,
  sigmaGraph: null,
  sigmaInstance: null,

  graphNodeCount: 0,
  graphEdgeCount: 0,

  typeColorMap: new Map<string, string>(),

  hiddenEntityTypes: new Set<string>(),

  searchEngine: null,

  setGraphIsEmpty: (isEmpty: boolean) => set({ graphIsEmpty: isEmpty }),
  setLastSuccessfulQueryLabel: (label: string) => set({ lastSuccessfulQueryLabel: label }),


  setIsFetching: (isFetching: boolean) => set({ isFetching }),

  isLayoutComputing: false,
  setIsLayoutComputing: (running: boolean) => set({ isLayoutComputing: running }),

  activeLayoutSupervisor: null,
  setActiveLayoutSupervisor: (next: LayoutSupervisorHandle | null) => {
    const prev = get().activeLayoutSupervisor
    if (prev && prev !== next) {
      try {
        prev.kill()
      } catch {
        /* worker already terminated */
      }
    }
    set({ activeLayoutSupervisor: next })
  },
  releaseLayoutSupervisor: (handle: LayoutSupervisorHandle | null) => {
    if (get().activeLayoutSupervisor === handle) {
      get().setActiveLayoutSupervisor(null) // clears the slot, killing `handle`
    } else {
      try {
        handle?.kill()
      } catch {
        /* worker already terminated */
      }
    }
  },

  setSelectedNode: (nodeId: string | null, moveToSelectedNode?: boolean) => {
    // Search results and the properties panel's neighbor links can name a node
    // the Legend filter hides: show its type again rather than select (and
    // move the camera to) a node nobody can see.
    const { sigmaGraph, hiddenEntityTypes } = get()
    if (nodeId && hiddenEntityTypes.size > 0 && sigmaGraph?.hasNode(nodeId)) {
      const typeKey = sigmaGraph.getNodeAttribute(nodeId, 'entityType')
      if (hiddenEntityTypes.has(typeKey)) {
        const next = new Set(hiddenEntityTypes)
        next.delete(typeKey)
        set({ selectedNode: nodeId, moveToSelectedNode, hiddenEntityTypes: next })
        return
      }
    }
    set({ selectedNode: nodeId, moveToSelectedNode })
  },
  setFocusedNode: (nodeId: string | null) => set({ focusedNode: nodeId }),
  setSelectedEdge: (edgeId: string | null) => set({ selectedEdge: edgeId }),
  setFocusedEdge: (edgeId: string | null) => set({ focusedEdge: edgeId }),
  clearSelection: () =>
    set({
      selectedNode: null,
      focusedNode: null,
      selectedEdge: null,
      focusedEdge: null
    }),
  reset: () => {
    set({
      selectedNode: null,
      focusedNode: null,
      selectedEdge: null,
      focusedEdge: null,
      rawGraph: null,
      sigmaGraph: null,  // to avoid other components from acccessing graph objects
      searchEngine: null,
      moveToSelectedNode: false,
      graphIsEmpty: false,
      graphNodeCount: 0,
      graphEdgeCount: 0
    });
  },

  setRawGraph: (rawGraph: RawGraph | null) =>
    set({
      rawGraph
    }),

  setSigmaGraph: (sigmaGraph: DirectedGraph | null) => {
    // Replace graph instance, no need to keep WebGL context. Sync the reactive
    // counts in the SAME set call so "graph" and "counts" are never observed out
    // of step (avoids GraphViewer briefly seeing a stale count and allocating an
    // edge picking buffer it must immediately rebuild away). The synthetic empty
    // placeholder graph carries a non-zero order/size but means "empty"; callers
    // override it back to 0/0 via setGraphCounts right after.
    set({
      sigmaGraph,
      graphNodeCount: sigmaGraph ? sigmaGraph.order : 0,
      graphEdgeCount: sigmaGraph ? sigmaGraph.size : 0
    });
  },

  setGraphCounts: (nodeCount: number, edgeCount: number) =>
    set({ graphNodeCount: nodeCount, graphEdgeCount: edgeCount }),

  setMoveToSelectedNode: (moveToSelectedNode?: boolean) => set({ moveToSelectedNode }),

  setSigmaInstance: (instance: any) => set({ sigmaInstance: instance }),

  setTypeColorMap: (typeColorMap: Map<string, string>) => set({ typeColorMap }),

  toggleEntityTypeHidden: (typeKey: string) => {
    const next = new Set(get().hiddenEntityTypes)
    if (!next.delete(typeKey)) next.add(typeKey)
    set({ hiddenEntityTypes: next, ...selectionClearedFor(get(), next) })
  },
  showOnlyEntityType: (typeKey: string, allTypeKeys: Iterable<string>) => {
    const next = new Set<string>()
    for (const key of allTypeKeys) {
      if (key !== typeKey) next.add(key)
    }
    set({ hiddenEntityTypes: next, ...selectionClearedFor(get(), next) })
  },
  showAllEntityTypes: () => set({ hiddenEntityTypes: new Set<string>() }),

  setSearchEngine: (engine: MiniSearch | null) => set({ searchEngine: engine }),
  resetSearchEngine: () => set({ searchEngine: null }),

  // Methods to set global flags
  setGraphDataFetchAttempted: (attempted: boolean) => set({ graphDataFetchAttempted: attempted }),
  setLabelsFetchAttempted: (attempted: boolean) => set({ labelsFetchAttempted: attempted }),

  // Node operation state
  nodeToExpand: null,
  nodeToPrune: null,

  // Event trigger methods for node operations
  triggerNodeExpand: (nodeId: string | null) => set({ nodeToExpand: nodeId }),
  triggerNodePrune: (nodeId: string | null) => set({ nodeToPrune: nodeId }),

  // Version counter implementation
  graphDataVersion: 0,
  incrementGraphDataVersion: () => set((state) => ({ graphDataVersion: state.graphDataVersion + 1 })),

  // Methods for updating graph elements and UI state together
  updateNodeAndSelect: async (nodeId: string, entityId: string, propertyName: string, newValue: string) => {
    // Get current state
    const state = get()
    const { sigmaGraph, rawGraph } = state

    // Validate graph state
    if (!sigmaGraph || !rawGraph || !sigmaGraph.hasNode(nodeId)) {
      return
    }

    try {
      const nodeAttributes = sigmaGraph.getNodeAttributes(nodeId)

      console.log('updateNodeAndSelect', nodeId, entityId, propertyName, newValue)

      // For entity_id changes (node renaming) with raw graph storage
      if ((nodeId === entityId) && (propertyName === 'entity_id')) {
        // Create new node with updated ID but same attributes
        sigmaGraph.addNode(newValue, { ...nodeAttributes, label: newValue })

        const edgesToUpdate: EdgeToUpdate[] = []

        // Process all edges connected to this node
        sigmaGraph.forEachEdge(nodeId, (edge, attributes, source, target) => {
          const otherNode = source === nodeId ? target : source
          const isOutgoing = source === nodeId

          // Get original edge dynamic ID for later reference
          const originalEdgeDynamicId = edge
          const edgeIndexInRawGraph = rawGraph.edgeDynamicIdMap[originalEdgeDynamicId]

          // Create new edge with updated node reference
          const newEdgeId = sigmaGraph.addEdge(
            isOutgoing ? newValue : otherNode,
            isOutgoing ? otherNode : newValue,
            attributes
          )

          // Track edges that need updating in the raw graph
          if (edgeIndexInRawGraph !== undefined) {
            edgesToUpdate.push({
              originalDynamicId: originalEdgeDynamicId,
              newEdgeId: newEdgeId,
              edgeIndex: edgeIndexInRawGraph
            })
          }

          // Remove the old edge
          sigmaGraph.dropEdge(edge)
        })

        // Remove the old node after all edges are processed
        sigmaGraph.dropNode(nodeId)

        // Update node reference in raw graph data
        const nodeIndex = rawGraph.nodeIdMap[nodeId]
        if (nodeIndex !== undefined) {
          rawGraph.nodes[nodeIndex].id = newValue
          rawGraph.nodes[nodeIndex].labels = [newValue]
          rawGraph.nodes[nodeIndex].properties.entity_id = newValue
          delete rawGraph.nodeIdMap[nodeId]
          rawGraph.nodeIdMap[newValue] = nodeIndex
        }

        // Update all edge references in raw graph data
        edgesToUpdate.forEach(({ originalDynamicId, newEdgeId, edgeIndex }) => {
          if (rawGraph.edges[edgeIndex]) {
            // Update source/target references
            if (rawGraph.edges[edgeIndex].source === nodeId) {
              rawGraph.edges[edgeIndex].source = newValue
            }
            if (rawGraph.edges[edgeIndex].target === nodeId) {
              rawGraph.edges[edgeIndex].target = newValue
            }

            // Update dynamic ID mappings
            rawGraph.edges[edgeIndex].dynamicId = newEdgeId
            delete rawGraph.edgeDynamicIdMap[originalDynamicId]
            rawGraph.edgeDynamicIdMap[newEdgeId] = edgeIndex
          }
        })

        // Update selected node in store
        set({ selectedNode: newValue, moveToSelectedNode: true })
      } else {
        // For non-NetworkX nodes or non-entity_id changes
        const nodeIndex = rawGraph.nodeIdMap[String(nodeId)]
        if (nodeIndex !== undefined) {
          const nodeRef = rawGraph.nodes[nodeIndex]
          nodeRef.properties[propertyName] = newValue
          if (propertyName === 'entity_id') {
            nodeRef.labels = [newValue]
            sigmaGraph.setNodeAttribute(String(nodeId), 'label', newValue)
          }
          if (propertyName === 'entity_type') {
            const { color, map, updated } = resolveNodeColor(newValue, state.typeColorMap)
            const resolvedColor = color || DEFAULT_NODE_COLOR
            nodeRef.color = resolvedColor
            sigmaGraph.setNodeAttribute(String(nodeId), 'color', resolvedColor)
            sigmaGraph.setNodeAttribute(String(nodeId), 'entityType', entityTypeKey(newValue))
            if (updated) {
              set({ typeColorMap: map })
            }
          }
        }

        // Trigger a re-render by incrementing the version counter
        set((state) => ({ graphDataVersion: state.graphDataVersion + 1 }))
      }
    } catch (error) {
      console.error('Error updating node in graph:', error)
      throw createErrorWithCause('Failed to update node in graph', error)
    }
  },

  updateEdgeAndSelect: async (edgeId: string, dynamicId: string, sourceId: string, targetId: string, propertyName: string, newValue: string) => {
    // Get current state
    const state = get()
    const { sigmaGraph, rawGraph } = state

    // Validate graph state
    if (!sigmaGraph || !rawGraph) {
      return
    }

    try {
      const edgeIndex = rawGraph.edgeIdMap[String(edgeId)]
      if (edgeIndex !== undefined && rawGraph.edges[edgeIndex]) {
        rawGraph.edges[edgeIndex].properties[propertyName] = newValue
        if(dynamicId !== undefined && propertyName === 'keywords') {
          sigmaGraph.setEdgeAttribute(dynamicId, 'label', newValue)
        }
      }

      // Trigger a re-render by incrementing the version counter
      set((state) => ({ graphDataVersion: state.graphDataVersion + 1 }))

      // Update selected edge in store to ensure UI reflects changes
      set({ selectedEdge: dynamicId })
    } catch (error) {
      console.error(`Error updating edge ${sourceId}->${targetId} in graph:`, error)
      throw createErrorWithCause('Failed to update edge in graph', error)
    }
  }
}))

const useGraphStore = createSelectors(useGraphStoreBase)

export { useGraphStore }
