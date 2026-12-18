import { toast } from 'sonner'
import type { TFunction } from 'i18next'
import type { MessageWithError } from '@/types/retrieval'
import {
  conversationToEvalDataset,
  conversationToMarkdown,
  downloadTextFile,
  exportFileName,
  type ConversationExportFormat
} from '@/features/retrieval/exportConversation'

export interface RunConversationExportOptions {
  /** Injected by tests; defaults to a browser download. */
  download?: (fileName: string, text: string, mimeType: string) => void
  now?: () => Date
  /** The eval dataset's `project` field. */
  project?: string
}

/**
 * Export `messages` in `format` and tell the user what happened. An eval
 * export with no answered question downloads nothing: the evaluation script
 * rejects an empty dataset, so an empty file would only fail later.
 */
export function runConversationExport(
  format: ConversationExportFormat,
  messages: readonly MessageWithError[],
  t: TFunction,
  { download = downloadTextFile, now = () => new Date(), project }: RunConversationExportOptions = {}
): void {
  const exportedAt = now()
  const fileName = exportFileName(format, exportedAt)
  try {
    if (format === 'markdown') {
      download(fileName, conversationToMarkdown(messages, { exportedAt }), 'text/markdown')
      toast.success(t('retrievePanel.retrieval.exportDone', { fileName }))
      return
    }

    const result = conversationToEvalDataset(messages, { project })
    if (result.included === 0) {
      toast.error(t('retrievePanel.retrieval.exportEvalEmpty'))
      return
    }
    download(fileName, JSON.stringify(result.dataset, null, 2) + '\n', 'application/json')
    const skipped = Object.values(result.skipped).reduce((sum, count) => sum + count, 0)
    toast.success(
      skipped > 0
        ? t('retrievePanel.retrieval.exportEvalDoneSkipped', {
          count: result.included,
          skipped,
          fileName
        })
        : t('retrievePanel.retrieval.exportEvalDone', { count: result.included, fileName })
    )
  } catch (error) {
    console.error('Conversation export failed:', error)
    toast.error(t('retrievePanel.retrieval.exportFailed'))
  }
}
