import { CircleHelp } from 'lucide-react'
import { Tooltip } from './Tooltip'

/** A circled question mark after a measure's name; hovering or focusing it shows the measure's definition. */
export function InfoTip({ label, help }: { label: string; help?: string | null }) {
  if (!help) return null
  return (
    <Tooltip content={help}>
      <button
        type="button"
        aria-label={`About ${label}`}
        className="inline-flex shrink-0 items-center rounded-full align-middle font-normal text-faint normal-case transition-colors hover:text-ink focus-visible:text-ink focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
      >
        <CircleHelp className="size-3.5" aria-hidden />
      </button>
    </Tooltip>
  )
}
