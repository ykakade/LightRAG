import { useCallback, useState } from 'react'
import { useSigma } from '@react-sigma/core'
import { DownloadIcon } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { toast } from 'sonner'

import Button from '@/components/ui/Button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/Popover'
import { Command, CommandGroup, CommandItem, CommandList } from '@/components/ui/Command'
import { controlButtonVariant } from '@/lib/constants'
import {
  GRAPH_EXPORT_FORMATS,
  GRAPH_EXPORT_MIME,
  GraphExportFormat,
  canvasToPngBlob,
  composeLayers,
  downloadBlob,
  graphExportFileName,
  snapshotGraph,
  toGraphJson,
  toGraphML
} from '@/lib/graphExport'
import { useGraphStore } from '@/stores/graph'
import { useSettingsStore } from '@/stores/settings'

const LIGHT_BACKGROUND = '#ffffff'
const DARK_BACKGROUND = '#09090b'

/**
 * The PNG background: the graph container's own color when it has one, so
 * the image matches the theme on screen, else a plain light or dark fill.
 */
const resolveBackground = (container: HTMLElement): string => {
  const color = getComputedStyle(container).backgroundColor
  if (color && color !== 'transparent' && !/rgba\(.*,\s*0\)$/.test(color)) return color
  return document.documentElement.classList.contains('dark') ? DARK_BACKGROUND : LIGHT_BACKGROUND
}

/**
 * Save the graph on screen as a PNG image, or its displayed nodes and edges
 * as JSON or GraphML (Gephi, yEd, Cytoscape, NetworkX).
 */
const ExportControl = () => {
  const sigma = useSigma()
  const { t } = useTranslation()
  const [opened, setOpened] = useState(false)
  const hasData = useGraphStore((s) => s.rawGraph !== null && s.graphNodeCount > 0)

  const exportAs = useCallback(
    async (format: GraphExportFormat) => {
      setOpened(false)
      const { sigmaGraph, rawGraph } = useGraphStore.getState()
      const { queryLabel, graphQueryMaxDepth, graphMaxNodes } = useSettingsStore.getState()
      const exportedAt = new Date()
      const fileName = graphExportFileName(queryLabel, format, exportedAt)
      try {
        let blob: Blob
        if (format === 'png') {
          // Render now, in this task: sigma's WebGL layers keep no drawing
          // buffer, so they read back empty once the frame is composited.
          sigma.refresh()
          const canvas = composeLayers(sigma.getCanvases(), resolveBackground(sigma.getContainer()))
          blob = await canvasToPngBlob(canvas)
        } else {
          const snapshot = snapshotGraph(sigmaGraph, rawGraph)
          if (snapshot.nodes.length === 0) {
            toast.error(t('graphPanel.sideBar.exportControl.empty'))
            return
          }
          const meta = {
            label: queryLabel,
            maxDepth: graphQueryMaxDepth,
            maxNodes: graphMaxNodes,
            exportedAt
          }
          const text = format === 'json' ? toGraphJson(snapshot, meta) : toGraphML(snapshot, meta)
          blob = new Blob([text], { type: GRAPH_EXPORT_MIME[format] })
        }
        downloadBlob(blob, fileName)
        toast.success(t('graphPanel.sideBar.exportControl.saved', { fileName }))
      } catch (error) {
        console.error('Graph export failed:', error)
        toast.error(
          t('graphPanel.sideBar.exportControl.failed', {
            error: error instanceof Error ? error.message : String(error)
          })
        )
      }
    },
    [sigma, t]
  )

  return (
    <Popover open={opened} onOpenChange={setOpened}>
      <PopoverTrigger asChild>
        <Button
          size="icon"
          variant={controlButtonVariant}
          disabled={!hasData}
          tooltip={t('graphPanel.sideBar.exportControl.exportGraph')}
        >
          <DownloadIcon />
        </Button>
      </PopoverTrigger>
      <PopoverContent
        side="right"
        align="start"
        sideOffset={8}
        collisionPadding={5}
        sticky="always"
        className="min-w-auto p-1"
      >
        <Command>
          <CommandList>
            <CommandGroup>
              {GRAPH_EXPORT_FORMATS.map((format) => (
                <CommandItem
                  key={format}
                  onSelect={() => void exportAs(format)}
                  className="cursor-pointer text-xs"
                >
                  {t(`graphPanel.sideBar.exportControl.formats.${format}`)}
                </CommandItem>
              ))}
            </CommandGroup>
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  )
}

export default ExportControl
