import { useMemo, useState } from 'react'
import { ChevronLeft, ChevronRight, Link2 } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import Button from '@/components/ui/Button'
import Input from '@/components/ui/Input'
import { useGraphStore } from '@/stores/graph'

export type Relationship = {
  edgeId: string
  id: string
  label: string
  keywords: string
  weight?: number
}

const PAGE_SIZE = 6

export default function RelationshipExplorer({ relationships }: { relationships: Relationship[] }) {
  const { t } = useTranslation()
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(0)

  const ranked = useMemo(() => [...relationships].sort((a, b) =>
    (b.weight ?? -Infinity) - (a.weight ?? -Infinity) || a.label.localeCompare(b.label)
  ), [relationships])
  const matches = useMemo(() => {
    const term = query.trim().toLowerCase()
    return term ? ranked.filter(({ label, keywords }) =>
      label.toLowerCase().includes(term) || keywords.toLowerCase().includes(term)
    ) : ranked
  }, [query, ranked])

  // Pruning can remove the current page without changing the selected node.
  const lastPage = Math.max(0, Math.ceil(matches.length / PAGE_SIZE) - 1)
  const current = Math.min(page, lastPage)
  const start = current * PAGE_SIZE
  const visible = matches.slice(start, start + PAGE_SIZE)
  const searchLabel = t('graphPanel.propertiesView.node.filterRelationships')

  return (
    <section className="flex flex-col gap-2">
      <h3 className="pl-1 font-bold tracking-wide text-emerald-700 dark:text-emerald-400">
        {t('graphPanel.propertiesView.node.relationships')} ({relationships.length})
      </h3>
      <Input
        type="search"
        className="h-8 w-full px-2 text-xs md:text-xs"
        aria-label={searchLabel}
        placeholder={searchLabel}
        value={query}
        onChange={(event) => {
          setQuery(event.target.value)
          setPage(0)
        }}
      />
      <div className="flex items-center justify-between gap-1">
        <span role="status" className="text-muted-foreground">
          {matches.length
            ? t('pagination.showing', { start: start + 1, end: start + visible.length, total: matches.length })
            : t('graphPanel.propertiesView.node.noRelationships')}
        </span>
        {lastPage > 0 && (
          <div className="flex">
            <Button variant="ghost" size="icon" aria-label={t('pagination.prevPage')}
              disabled={current === 0} onClick={() => setPage(current - 1)}>
              <ChevronLeft className="rtl:rotate-180" />
            </Button>
            <Button variant="ghost" size="icon" aria-label={t('pagination.nextPage')}
              disabled={current === lastPage} onClick={() => setPage(current + 1)}>
              <ChevronRight className="rtl:rotate-180" />
            </Button>
          </div>
        )}
      </div>
      <ul className="bg-primary/5 divide-y rounded">
        {visible.map(({ edgeId, id, label, keywords, weight }) => (
          <li className="flex items-center gap-1 p-1" key={edgeId}>
            <button
              type="button"
              className="hover:bg-accent focus-visible:ring-ring min-w-0 flex-1 cursor-pointer rounded p-1 text-start focus-visible:ring-2"
              onClick={() => {
                const state = useGraphStore.getState()
                state.clearSelection()
                state.setSelectedNode(id, true)
              }}
            >
              <span className="block truncate font-medium" title={label}>{label}</span>
              {keywords && <span className="text-muted-foreground block truncate" title={keywords}>{keywords}</span>}
            </button>
            {weight !== undefined && (
              <span className="bg-background rounded px-1 tabular-nums">
                {t('graphPanel.propertiesView.node.propertyNames.weight')} {weight}
              </span>
            )}
            <Button
              variant="ghost"
              size="icon"
              side="left"
              tooltip={t('graphPanel.propertiesView.node.inspectRelationship', { label })}
              onClick={() => {
                const state = useGraphStore.getState()
                state.clearSelection()
                state.setSelectedEdge(edgeId)
              }}
            >
              <Link2 />
            </Button>
          </li>
        ))}
      </ul>
    </section>
  )
}
