import { Dialog } from 'radix-ui'
import { SlidersHorizontal, X } from 'lucide-react'
import type { ReactNode } from 'react'
import { useUi } from '@/state/ui'

/**
 * Input rail + workspace (contracts/ui.md Layout, FR-025): the rail is fixed beside the workspace
 * from 1280 px (Tailwind `xl`) and a toggleable drawer below it.
 */
export function Workspace({ rail, children, railTitle = 'Inputs' }: { rail: ReactNode; children: ReactNode; railTitle?: string }) {
  const open = useUi((s) => s.drawerOpen)
  const setOpen = useUi((s) => s.setDrawer)
  return (
    <div className="xl:grid xl:grid-cols-[320px_minmax(0,1fr)] xl:gap-6">
      <aside aria-label={railTitle} className="hidden xl:block">
        <div className="sticky top-[76px] max-h-[calc(100vh-92px)] overflow-y-auto rounded-xl border border-border bg-surface p-4 shadow-[var(--shadow-card)]">
          {rail}
        </div>
      </aside>
      <Dialog.Root open={open} onOpenChange={setOpen}>
        <div className="mb-4 xl:hidden">
          <Dialog.Trigger className="inline-flex h-9 items-center gap-2 rounded-lg border border-border-strong bg-raised px-3.5 text-sm font-medium text-ink">
            <SlidersHorizontal className="size-4" aria-hidden />
            {railTitle}
          </Dialog.Trigger>
        </div>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm xl:hidden" />
          <Dialog.Content className="fixed inset-y-0 left-0 z-50 w-[min(360px,92vw)] overflow-y-auto border-r border-border bg-surface p-4 shadow-2xl outline-none xl:hidden">
            <div className="mb-3 flex items-center justify-between">
              <Dialog.Title className="text-sm font-semibold">{railTitle}</Dialog.Title>
              <Dialog.Close aria-label="Close inputs" className="grid size-8 place-items-center rounded-lg text-muted hover:bg-raised hover:text-ink">
                <X className="size-4" aria-hidden />
              </Dialog.Close>
            </div>
            <Dialog.Description className="sr-only">Choose the inputs for the run.</Dialog.Description>
            {rail}
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
      <div className="min-w-0 space-y-5">{children}</div>
    </div>
  )
}
