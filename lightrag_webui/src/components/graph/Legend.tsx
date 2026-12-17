import React, { useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import { useGraphStore } from '@/stores/graph'
import { Card } from '@/components/ui/Card'
import { ScrollArea } from '@/components/ui/ScrollArea'
import { cn } from '@/lib/utils'

interface LegendProps {
  className?: string
}

/**
 * Node count per entity type key in the rendered graph. Nodes without an
 * entityType attribute (the empty-graph placeholder) are not counted.
 */
const countNodesByType = (
  graph: { forEachNode: (cb: (node: string, attributes: Record<string, any>) => void) => void } | null
): Map<string, number> => {
  const counts = new Map<string, number>()
  graph?.forEachNode((_node, attributes) => {
    const key = attributes.entityType
    if (typeof key === 'string') counts.set(key, (counts.get(key) ?? 0) + 1)
  })
  return counts
}

/**
 * Entity type legend and type filter. Each row is a toggle button that hides
 * or shows the nodes of one type; "Only" hides every other type. Rows list the
 * types in the rendered graph plus any hidden type, so a filter never becomes
 * invisible after a graph reload.
 */
const Legend: React.FC<LegendProps> = ({ className }) => {
  const { t } = useTranslation()
  const typeColorMap = useGraphStore.use.typeColorMap()
  const sigmaGraph = useGraphStore.use.sigmaGraph()
  // The graph is mutated in place on expand/prune and on an entity_type edit,
  // so these drive the recount: the node count and the data version.
  const graphNodeCount = useGraphStore.use.graphNodeCount()
  const graphDataVersion = useGraphStore.use.graphDataVersion()
  const hiddenEntityTypes = useGraphStore.use.hiddenEntityTypes()
  const toggleEntityTypeHidden = useGraphStore.use.toggleEntityTypeHidden()
  const showOnlyEntityType = useGraphStore.use.showOnlyEntityType()
  const showAllEntityTypes = useGraphStore.use.showAllEntityTypes()

  const counts = useMemo(
    () => countNodesByType(sigmaGraph),
    // graphNodeCount and graphDataVersion are change signals, not inputs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [sigmaGraph, graphNodeCount, graphDataVersion]
  )

  if (!typeColorMap || typeColorMap.size === 0) {
    return null
  }

  const rows = Array.from(typeColorMap.entries()).filter(
    ([type]) => (counts.get(type) ?? 0) > 0 || hiddenEntityTypes.has(type)
  )
  if (rows.length === 0) {
    return null
  }

  const typeKeys = rows.map(([type]) => type)
  let totalNodes = 0
  let shownNodes = 0
  for (const [type, count] of counts) {
    totalNodes += count
    if (!hiddenEntityTypes.has(type)) shownNodes += count
  }
  const filterActive = typeKeys.some((type) => hiddenEntityTypes.has(type))
  const typeLabel = (type: string) =>
    t(`graphPanel.nodeTypes.${String(type).toLowerCase().replace(/\s+/g, '')}`, type)

  return (
    <Card className={`p-2 max-w-xs ${className}`}>
      <div className="mb-2 flex items-center justify-between gap-2">
        <h3 className="text-sm font-medium" title={t('graphPanel.legendFilter.hint')}>
          {t('graphPanel.legend')}
        </h3>
        {filterActive && (
          <button
            type="button"
            className="text-primary text-xs underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-offset-2 rounded"
            onClick={showAllEntityTypes}
          >
            {t('graphPanel.legendFilter.showAll')}
          </button>
        )}
      </div>
      <ScrollArea className="max-h-80">
        <ul className="flex flex-col gap-0.5" aria-label={t('graphPanel.legend')}>
          {rows.map(([type, color]) => {
            const hidden = hiddenEntityTypes.has(type)
            const label = typeLabel(type)
            const count = counts.get(type) ?? 0
            return (
              <li key={type} className="group flex items-center gap-1">
                <button
                  type="button"
                  aria-pressed={!hidden}
                  title={t('graphPanel.legendFilter.hint')}
                  onClick={() => toggleEntityTypeHidden(type)}
                  className={cn(
                    'flex min-w-0 grow items-center gap-2 rounded px-1 py-0.5 text-left',
                    'hover:bg-muted focus-visible:outline-2 focus-visible:outline-offset-1',
                    hidden && 'opacity-50'
                  )}
                >
                  <span
                    aria-hidden="true"
                    className="h-4 w-4 shrink-0 rounded-full border-2"
                    style={{
                      backgroundColor: hidden ? 'transparent' : color,
                      borderColor: color
                    }}
                  />
                  <span className={cn('truncate text-xs', hidden && 'line-through')}>{label}</span>
                  <span className="text-muted-foreground ml-auto pl-1 text-xs tabular-nums">{count}</span>
                </button>
                {typeKeys.length > 1 && (
                  <button
                    type="button"
                    aria-label={t('graphPanel.legendFilter.showOnly', { type: label })}
                    title={t('graphPanel.legendFilter.showOnly', { type: label })}
                    onClick={() => showOnlyEntityType(type, typeKeys)}
                    className={cn(
                      'text-muted-foreground hover:text-foreground shrink-0 rounded px-1 text-[10px] uppercase',
                      'opacity-0 group-hover:opacity-100 focus-visible:opacity-100 focus-visible:outline-2',
                      '[@media(any-hover:none)]:opacity-100'
                    )}
                  >
                    {t('graphPanel.legendFilter.only')}
                  </button>
                )}
              </li>
            )
          })}
        </ul>
      </ScrollArea>
      {/* Always mounted: a live region announces changes, not its first render. */}
      <p className={cn('text-muted-foreground text-xs', filterActive && 'mt-2')} role="status">
        {filterActive
          ? t('graphPanel.legendFilter.nodesShown', { shown: shownNodes, total: totalNodes })
          : ''}
      </p>
    </Card>
  )
}

export default Legend
