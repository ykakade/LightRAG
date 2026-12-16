import { useCallback, useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { toast } from 'sonner'
import { CopyIcon, NetworkIcon, RefreshCwIcon } from 'lucide-react'

import {
  queryData,
  type QueryDataRequest,
  type QueryDataResponse
} from '@/api/lightrag'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/Dialog'
import Badge from '@/components/ui/Badge'
import Button from '@/components/ui/Button'
import Input from '@/components/ui/Input'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/Tabs'
import { errorMessage } from '@/lib/utils'
import { useSettingsStore } from '@/stores/settings'
import { copyToClipboard } from '@/utils/clipboard'

/** Text longer than this starts collapsed and can be expanded in place. */
const PREVIEW_CHARS = 280

type InspectorTab = 'entities' | 'relations' | 'chunks' | 'references'

type LoadState =
  | { kind: 'idle' }
  | { kind: 'loading' }
  | { kind: 'error'; message: string }
  | { kind: 'done'; result: QueryDataResponse }

export interface RetrievalInspectorDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  /** The retrieval to replay; the dialog fetches it each time it opens. */
  request: QueryDataRequest | undefined
  /** Injectable for tests; defaults to `POST /query/data`. */
  fetchData?: (request: QueryDataRequest, signal?: AbortSignal) => Promise<QueryDataResponse>
}

/**
 * Case-insensitive match of `needle` against any of the given fields.
 * Exported for tests.
 */
// eslint-disable-next-line react-refresh/only-export-components
export const matchesFilter = (
  needle: string,
  ...fields: (string | number | undefined | null)[]
): boolean => {
  const term = needle.trim().toLowerCase()
  if (!term) return true
  return fields.some((field) => field != null && String(field).toLowerCase().includes(term))
}

function ExpandableText({ text }: { text: string }) {
  const { t } = useTranslation()
  const [expanded, setExpanded] = useState(false)
  const long = text.length > PREVIEW_CHARS
  const shown = !long || expanded ? text : `${text.slice(0, PREVIEW_CHARS).trimEnd()}…`
  return (
    <div className="text-muted-foreground text-xs leading-relaxed">
      <span className="break-words whitespace-pre-wrap">{shown}</span>
      {long && (
        <button
          type="button"
          className="text-primary ml-1 font-medium hover:underline"
          onClick={() => setExpanded((value) => !value)}
          aria-expanded={expanded}
        >
          {expanded
            ? t('retrievePanel.inspector.showLess')
            : t('retrievePanel.inspector.showMore')}
        </button>
      )}
    </div>
  )
}

function ReferenceTag({ id }: { id?: string }) {
  if (!id) return null
  return (
    <Badge variant="outline" className="shrink-0 font-mono text-[10px]">
      [{id}]
    </Badge>
  )
}

function FilePath({ path }: { path?: string }) {
  if (!path) return null
  return (
    <span className="text-muted-foreground truncate font-mono text-[11px]" title={path}>
      {path}
    </span>
  )
}

function EmptyRow({ children }: { children: string }) {
  return <p className="text-muted-foreground py-6 text-center text-sm">{children}</p>
}

/**
 * Shows what retrieval found for one answer: the keywords the query was
 * split into, the entities, relations and chunks that made it into the
 * context, and the reference list. Backed by `POST /query/data`, which runs
 * the same retrieval as `/query` without calling the answering LLM.
 */
export default function RetrievalInspectorDialog({
  open,
  onOpenChange,
  request,
  fetchData = queryData
}: RetrievalInspectorDialogProps) {
  const { t } = useTranslation()
  // Mounted per inspected answer (see MessageList), so every opening starts
  // from a clean view and the first fetch is already loading.
  const [state, setState] = useState<LoadState>(() =>
    request ? { kind: 'loading' } : { kind: 'idle' }
  )
  const [filter, setFilter] = useState('')
  const [tab, setTab] = useState<InspectorTab>('entities')
  // Bumped by the Re-run button to fetch again without reopening.
  const [runId, setRunId] = useState(0)

  useEffect(() => {
    if (!open || !request) return
    const controller = new AbortController()
    fetchData(request, controller.signal)
      .then((result) => {
        if (controller.signal.aborted) return
        if (result.status !== 'success') {
          setState({
            kind: 'error',
            message: result.message || t('retrievePanel.inspector.failed')
          })
          return
        }
        setState({ kind: 'done', result })
      })
      .catch((err) => {
        if (controller.signal.aborted) return
        setState({ kind: 'error', message: errorMessage(err) })
      })
    return () => controller.abort()
  }, [open, request, fetchData, runId, t])

  const result = state.kind === 'done' ? state.result : null
  const entities = useMemo(
    () =>
      (result?.data.entities ?? []).filter((e) =>
        matchesFilter(filter, e.entity_name, e.entity_type, e.description, e.file_path)
      ),
    [result, filter]
  )
  const relations = useMemo(
    () =>
      (result?.data.relationships ?? []).filter((r) =>
        matchesFilter(filter, r.src_id, r.tgt_id, r.keywords, r.description, r.file_path)
      ),
    [result, filter]
  )
  const chunks = useMemo(
    () =>
      (result?.data.chunks ?? []).filter((c) =>
        matchesFilter(filter, c.content, c.file_path, c.chunk_id)
      ),
    [result, filter]
  )
  const references = useMemo(
    () =>
      (result?.data.references ?? []).filter((r) =>
        matchesFilter(filter, r.reference_id, r.file_path)
      ),
    [result, filter]
  )

  const showInGraph = useCallback(
    (entityName: string) => {
      const settings = useSettingsStore.getState()
      settings.setQueryLabel(entityName)
      settings.setCurrentTab('knowledge-graph')
      onOpenChange(false)
    },
    [onOpenChange]
  )

  const handleCopyJson = useCallback(async () => {
    if (!result) return
    const copied = await copyToClipboard(JSON.stringify(result, null, 2))
    if (copied.success) {
      toast.success(t('retrievePanel.inspector.copied'))
    } else {
      toast.error(t('retrievePanel.chatMessage.copyFailed'), { description: copied.error })
    }
  }, [result, t])

  const info = result?.metadata.processing_info
  const highLevel = result?.metadata.keywords?.high_level ?? []
  const lowLevel = result?.metadata.keywords?.low_level ?? []

  const counts: Record<InspectorTab, number> = {
    entities: result?.data.entities?.length ?? 0,
    relations: result?.data.relationships?.length ?? 0,
    chunks: result?.data.chunks?.length ?? 0,
    references: result?.data.references?.length ?? 0
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="flex max-h-[85vh] w-[calc(100vw-2rem)] max-w-4xl flex-col gap-3 overflow-hidden">
        <DialogHeader>
          <DialogTitle>{t('retrievePanel.inspector.title')}</DialogTitle>
          <DialogDescription className="line-clamp-2 break-words">
            {request?.query}
          </DialogDescription>
        </DialogHeader>

        {state.kind === 'loading' && (
          <p className="text-muted-foreground py-10 text-center text-sm" role="status">
            {t('retrievePanel.inspector.loading')}
          </p>
        )}

        {state.kind === 'error' && (
          <div
            role="alert"
            className="border-destructive/40 bg-destructive/10 text-destructive rounded-md border p-3 text-sm"
          >
            <p className="font-medium">{t('retrievePanel.inspector.failed')}</p>
            <p className="mt-1 break-words">{state.message}</p>
          </div>
        )}

        {result && (
          <>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <Badge variant="secondary">
                {t('retrievePanel.inspector.mode', {
                  mode: result.metadata.query_mode ?? request?.mode
                })}
              </Badge>
              {info && (
                <>
                  <Badge variant="outline">
                    {t('retrievePanel.inspector.entitiesKept', {
                      kept: info.entities_after_truncation ?? counts.entities,
                      found: info.total_entities_found ?? counts.entities
                    })}
                  </Badge>
                  <Badge variant="outline">
                    {t('retrievePanel.inspector.relationsKept', {
                      kept: info.relations_after_truncation ?? counts.relations,
                      found: info.total_relations_found ?? counts.relations
                    })}
                  </Badge>
                  <Badge variant="outline">
                    {t('retrievePanel.inspector.chunksKept', {
                      count: info.final_chunks_count ?? counts.chunks
                    })}
                  </Badge>
                  {typeof info.rerank_applied === 'boolean' && (
                    <Badge variant="outline">
                      {info.rerank_applied
                        ? t('retrievePanel.inspector.rerankOn')
                        : t('retrievePanel.inspector.rerankOff')}
                    </Badge>
                  )}
                </>
              )}
            </div>

            {(highLevel.length > 0 || lowLevel.length > 0) && (
              <div className="grid gap-1 text-xs sm:grid-cols-[auto_1fr] sm:gap-x-3">
                <span className="text-muted-foreground font-medium">
                  {t('retrievePanel.inspector.highLevelKeywords')}
                </span>
                <div className="flex flex-wrap gap-1">
                  {highLevel.length === 0 ? (
                    <span className="text-muted-foreground">—</span>
                  ) : (
                    highLevel.map((k) => (
                      <Badge key={k} variant="secondary" className="font-normal">
                        {k}
                      </Badge>
                    ))
                  )}
                </div>
                <span className="text-muted-foreground font-medium">
                  {t('retrievePanel.inspector.lowLevelKeywords')}
                </span>
                <div className="flex flex-wrap gap-1">
                  {lowLevel.length === 0 ? (
                    <span className="text-muted-foreground">—</span>
                  ) : (
                    lowLevel.map((k) => (
                      <Badge key={k} variant="secondary" className="font-normal">
                        {k}
                      </Badge>
                    ))
                  )}
                </div>
              </div>
            )}

            <Input
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder={t('retrievePanel.inspector.filterPlaceholder')}
              aria-label={t('retrievePanel.inspector.filterPlaceholder')}
              className="h-8 text-sm"
            />

            <Tabs
              value={tab}
              onValueChange={(value) => setTab(value as InspectorTab)}
              className="flex min-h-0 flex-1 flex-col"
            >
              <TabsList className="h-auto w-full flex-wrap justify-start">
                {(['entities', 'relations', 'chunks', 'references'] as const).map((key) => (
                  <TabsTrigger key={key} value={key} className="text-xs sm:text-sm">
                    {t(`retrievePanel.inspector.tabs.${key}`)} ({counts[key]})
                  </TabsTrigger>
                ))}
              </TabsList>

              <div className="mt-2 min-h-0 flex-1 overflow-y-auto pr-1">
                <TabsContent value="entities" className="h-auto">
                  {entities.length === 0 ? (
                    <EmptyRow>{t('retrievePanel.inspector.empty')}</EmptyRow>
                  ) : (
                    <ul className="divide-y">
                      {entities.map((entity, idx) => (
                        <li key={`${entity.entity_name}-${idx}`} className="flex flex-col gap-1 py-2">
                          <div className="flex min-w-0 items-center gap-2">
                            <span className="truncate text-sm font-semibold">
                              {entity.entity_name}
                            </span>
                            {entity.entity_type && (
                              <Badge variant="secondary" className="shrink-0 text-[10px]">
                                {entity.entity_type}
                              </Badge>
                            )}
                            <ReferenceTag id={entity.reference_id} />
                            <Button
                              variant="ghost"
                              size="sm"
                              className="ml-auto h-6 shrink-0 px-2 text-xs"
                              onClick={() => showInGraph(entity.entity_name)}
                            >
                              <NetworkIcon className="mr-1 size-3" aria-hidden="true" />
                              {t('retrievePanel.inspector.showInGraph')}
                            </Button>
                          </div>
                          {entity.description && <ExpandableText text={entity.description} />}
                          <FilePath path={entity.file_path} />
                        </li>
                      ))}
                    </ul>
                  )}
                </TabsContent>

                <TabsContent value="relations" className="h-auto">
                  {relations.length === 0 ? (
                    <EmptyRow>{t('retrievePanel.inspector.empty')}</EmptyRow>
                  ) : (
                    <ul className="divide-y">
                      {relations.map((relation, idx) => (
                        <li
                          key={`${relation.src_id}-${relation.tgt_id}-${idx}`}
                          className="flex flex-col gap-1 py-2"
                        >
                          <div className="flex min-w-0 flex-wrap items-center gap-2 text-sm">
                            <span className="font-semibold break-all">{relation.src_id}</span>
                            <span className="text-muted-foreground" aria-hidden="true">→</span>
                            <span className="font-semibold break-all">{relation.tgt_id}</span>
                            {typeof relation.weight === 'number' && (
                              <Badge variant="outline" className="text-[10px]">
                                {t('retrievePanel.inspector.weight', { weight: relation.weight })}
                              </Badge>
                            )}
                            <ReferenceTag id={relation.reference_id} />
                          </div>
                          {relation.keywords && (
                            <p className="text-xs italic">{relation.keywords}</p>
                          )}
                          {relation.description && <ExpandableText text={relation.description} />}
                          <FilePath path={relation.file_path} />
                        </li>
                      ))}
                    </ul>
                  )}
                </TabsContent>

                <TabsContent value="chunks" className="h-auto">
                  {chunks.length === 0 ? (
                    <EmptyRow>{t('retrievePanel.inspector.empty')}</EmptyRow>
                  ) : (
                    <ol className="divide-y">
                      {chunks.map((chunk, idx) => (
                        <li key={chunk.chunk_id ?? idx} className="flex flex-col gap-1 py-2">
                          <div className="flex min-w-0 items-center gap-2">
                            <span className="text-muted-foreground font-mono text-xs">
                              #{idx + 1}
                            </span>
                            <ReferenceTag id={chunk.reference_id} />
                            <FilePath path={chunk.file_path} />
                          </div>
                          <ExpandableText text={chunk.content} />
                        </li>
                      ))}
                    </ol>
                  )}
                </TabsContent>

                <TabsContent value="references" className="h-auto">
                  {references.length === 0 ? (
                    <EmptyRow>{t('retrievePanel.inspector.empty')}</EmptyRow>
                  ) : (
                    <ul className="divide-y">
                      {references.map((reference) => (
                        <li
                          key={reference.reference_id}
                          className="flex min-w-0 items-center gap-2 py-2"
                        >
                          <ReferenceTag id={reference.reference_id} />
                          <span className="font-mono text-xs break-all">{reference.file_path}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </TabsContent>
              </div>
            </Tabs>
          </>
        )}

        <DialogFooter className="gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              setState({ kind: 'loading' })
              setRunId((n) => n + 1)
            }}
            disabled={!request || state.kind === 'loading'}
          >
            <RefreshCwIcon className="mr-1 size-3.5" aria-hidden="true" />
            {t('retrievePanel.inspector.rerun')}
          </Button>
          <Button variant="outline" size="sm" onClick={handleCopyJson} disabled={!result}>
            <CopyIcon className="mr-1 size-3.5" aria-hidden="true" />
            {t('retrievePanel.inspector.copyJson')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
