import { useCallback } from 'react'
import type { DocStatusResponse } from '@/api/lightrag'
import Button from '@/components/ui/Button'
import { useSettingsStore } from '@/stores/settings'
import { useQuerySettingsStore } from '@/stores/querySettings'
import { useWebuiRetrievalHistoryStore } from '@/stores/webuiRetrievalHistory'
import QuerySettings from '@/components/retrieval/QuerySettings'
import MessageList from '@/features/retrieval/MessageList'
import QueryComposer from '@/features/retrieval/QueryComposer'
import { useQuerySession } from '@/features/retrieval/useQuerySession'
import { useTranslation } from 'react-i18next'
import { prepareQueryInput, SUPPORTED_QUERY_MODES } from '@/features/retrieval/queryInput'

/**
 * The ADMIN query page: composes the shared query session, message list and
 * composer with the QuerySettings sidebar and the `/mode` prefix override.
 * Its history storage is the admin entry's own store; the document filter
 * is added to the request snapshot without changing shared settings.
 */
export default function RetrievalView({ documents, onClearDocuments }: {
  documents?: Pick<DocStatusResponse, 'id' | 'file_path'>[]
  onClearDocuments?: () => void
}) {
  const { t } = useTranslation()
  // Get current tab to determine if this tab is active (for performance optimization)
  const currentTab = useSettingsStore.use.currentTab()
  const isRetrievalTabActive = currentTab === 'retrieval'

  const getQuerySettingsSnapshot = useCallback(
    () => {
      const settings = useQuerySettingsStore.getState().querySettings
      return documents?.length ? { ...settings, doc_ids: documents.map(doc => doc.id) } : settings
    },
    [documents]
  )

  const onUserPromptUsed = useCallback((prompt: string) => {
    useSettingsStore.getState().addUserPromptToHistory(prompt)
  }, [])

  const session = useQuerySession({
    historyStore: useWebuiRetrievalHistoryStore,
    getQuerySettingsSnapshot,
    onUserPromptUsed
  })

  // A leading `/mode ` prefix overrides the query mode for this one request.
  // The workspace entry uses the same shared preparation contract.
  const handleSend = useCallback(
    (input: string): string | null => {
      const { mode, doc_ids } = getQuerySettingsSnapshot()
      const prepared = prepareQueryInput(input, mode)
      if (!prepared.ok) {
        return t(`retrievePanel.retrieval.${prepared.error}`, {
          modes: SUPPORTED_QUERY_MODES.join(', ')
        })
      }

      if (doc_ids?.length && (prepared.modeOverride ?? mode) === 'bypass') {
        return t('retrievePanel.retrieval.documentBypass')
      }

      // The displayed user message keeps the original input (prefix and all);
      // the request carries the stripped query — same as before extraction.
      void session.submitQuery(prepared.query, {
        modeOverride: prepared.modeOverride,
        displayedInput: input
      })
      return null
    },
    [getQuerySettingsSnapshot, session, t]
  )

  // Match DocumentManager's 24px content padding plus its 8px inner-card
  // margin. The resulting 32px clearance also stays above StatusIndicator.
  return (
    <div className="flex size-full gap-2 overflow-hidden px-2 pb-8">
      <div className="flex min-w-0 grow flex-col gap-4">
        <MessageList
          messages={session.messages}
          isLoading={session.isLoading}
          queryProgress={session.queryProgress}
          isActive={isRetrievalTabActive}
          emptyState={
            <div className="text-muted-foreground text-lg">
              {t('retrievePanel.retrieval.startPrompt')}
            </div>
          }
        />
        {documents && documents.length > 0 && (
          <div className="flex items-start gap-2 rounded-md border bg-muted/40 p-2 text-sm">
            <details className="min-w-0 flex-1 self-center">
              <summary className="cursor-pointer font-medium">
                {t('retrievePanel.retrieval.documentFilter', { count: documents.length })}
              </summary>
              <p className="my-1 text-xs text-muted-foreground">
                {t('retrievePanel.retrieval.documentFilterHint')}
              </p>
              <ul className="max-h-28 space-y-1 overflow-auto break-all">
                {documents.map(doc => (
                  <li key={doc.id}>
                    {doc.file_path} <code className="text-xs text-muted-foreground">{doc.id}</code>
                  </li>
                ))}
              </ul>
            </details>
            <Button size="sm" variant="outline" onClick={onClearDocuments}>
              {t('retrievePanel.retrieval.clearDocumentFilter')}
            </Button>
          </div>
        )}
        <QueryComposer
          isLoading={session.isLoading}
          stopDisabled={session.stopDisabled}
          onSend={handleSend}
          onStop={session.handleStop}
          onClear={session.clearMessages}
          hasMessages={session.messages.length > 0}
        />
      </div>
      <QuerySettings />
    </div>
  )
}
