import { useMemo, useState } from 'react'
import { Waypoints } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import Button from '@/components/ui/Button'
import Input from '@/components/ui/Input'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/Popover'
import { controlButtonVariant, searchResultLimit } from '@/lib/constants'
import { useGraphStore } from '@/stores/graph'
import { findConnectors } from './findConnectors'

function ConnectorList({ close }: { close: () => void }) {
  const { t, i18n } = useTranslation()
  const graph = useGraphStore.use.sigmaGraph()
  const [query, setQuery] = useState('')
  const connectors = useMemo(() => graph ? findConnectors(graph) : [], [graph])
  const term = query.trim().toLowerCase()
  const matches = term ? connectors.filter(item => item.label.toLowerCase().includes(term)) : connectors
  const rows = matches.slice(0, searchResultLimit)
  const format = new Intl.NumberFormat(i18n.language)

  const select = (id: string) => {
    const store = useGraphStore.getState()
    if (store.sigmaGraph !== graph || !graph?.hasNode(id)) return
    store.clearSelection()
    store.setSelectedNode(id, true)
    close()
  }

  return (
    <>
      <h3 className="font-medium">{t('graphPanel.connectors.title')}</h3>
      <p className="text-muted-foreground my-2 text-xs">{t('graphPanel.connectors.hint')}</p>
      {!connectors.length ? <p>{t('graphPanel.connectors.empty')}</p> : (
        <>
          <Input
            type="search"
            aria-label={t('graphPanel.connectors.filter')}
            placeholder={t('graphPanel.connectors.filter')}
            value={query}
            onChange={event => setQuery(event.target.value)}
          />
          <p role="status" className="text-muted-foreground my-2 text-xs">
            {matches.length ? `${rows.length} / ${matches.length}` : t('graphPanel.graphLabels.noLabels')}
          </p>
          <div className="max-h-[40vh] overflow-y-auto">
            {rows.map(({ id, label, groups, pairs }) => (
              <button key={id} type="button" onClick={() => select(id)}
                className="hover:bg-accent focus-visible:bg-accent block w-full rounded px-2 py-1.5 text-start">
                <span className="block truncate font-medium" title={label}>{label}</span>
                <span className="text-muted-foreground text-xs">
                  {t('graphPanel.connectors.impact', { groups: format.format(groups), pairs: format.format(pairs) })}
                </span>
              </button>
            ))}
          </div>
        </>
      )}
    </>
  )
}

export default function GraphConnectors() {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  const nodes = useGraphStore.use.graphNodeCount()
  const edges = useGraphStore.use.graphEdgeCount()
  const version = useGraphStore.use.graphDataVersion()
  const title = t('graphPanel.connectors.title')

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant={controlButtonVariant} size="icon" tooltip={title} disabled={!nodes}>
          <Waypoints />
        </Button>
      </PopoverTrigger>
      <PopoverContent side="right" align="end" avoidCollisions collisionPadding={8}
        portalContainer={open ? document.fullscreenElement : null}
        aria-label={title} className="max-h-[85vh] w-80 max-w-[85vw] overflow-y-auto text-sm">
        {/* Expand/prune mutate the graph in place. Recompute only while open. */}
        {open && <ConnectorList key={`${nodes}-${edges}-${version}`} close={() => setOpen(false)} />}
      </PopoverContent>
    </Popover>
  )
}
