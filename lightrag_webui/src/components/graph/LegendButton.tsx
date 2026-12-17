import { useCallback } from 'react'
import { BookOpenIcon } from 'lucide-react'
import Button from '@/components/ui/Button'
import { controlButtonVariant } from '@/lib/constants'
import { useSettingsStore } from '@/stores/settings'
import { useGraphStore } from '@/stores/graph'
import { useTranslation } from 'react-i18next'

/**
 * Component that toggles legend visibility.
 */
const LegendButton = () => {
  const { t } = useTranslation()
  const showLegend = useSettingsStore.use.showLegend()
  const setShowLegend = useSettingsStore.use.setShowLegend()
  const hiddenTypeCount = useGraphStore.use.hiddenEntityTypes().size

  const toggleLegend = useCallback(() => {
    setShowLegend(!showLegend)
  }, [showLegend, setShowLegend])

  return (
    <Button
      variant={controlButtonVariant}
      onClick={toggleLegend}
      tooltip={
        hiddenTypeCount > 0
          ? `${t('graphPanel.sideBar.legendControl.toggleLegend')} (${t('graphPanel.legendFilter.hiddenTypes', { count: hiddenTypeCount })})`
          : t('graphPanel.sideBar.legendControl.toggleLegend')
      }
      aria-pressed={showLegend}
      size="icon"
      className="relative"
    >
      <BookOpenIcon />
      {/* A type filter hides nodes even while the legend is closed: say so. */}
      {hiddenTypeCount > 0 && (
        <span
          aria-hidden="true"
          className="bg-primary absolute top-1 right-1 h-2 w-2 rounded-full"
        />
      )}
    </Button>
  )
}

export default LegendButton
