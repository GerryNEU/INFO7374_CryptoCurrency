import { ArrowDown, ArrowUp, ArrowUpDown } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { Cell, Table } from '@/api/types'
import { InfoTip } from '@/components/ui/InfoTip'
import { cn } from '@/lib/cn'

const TONE: Record<string, string> = { pos: 'text-pos', neg: 'text-neg', muted: 'text-muted' }

function sortValue(c: Cell | undefined): number | string {
  if (!c || c.value === null) return Number.NEGATIVE_INFINITY
  return typeof c.value === 'number' ? c.value : String(c.value)
}

/**
 * A server Table view: every cell shows its `text` verbatim; tone, highlight and muted rows come from
 * the server; sorting uses the raw values (a display order, not a figure).
 */
export function DataTable({ table, caption, sortable = false, dense = false, renderRowExtra, className, label }: {
  table: Table
  caption?: string
  sortable?: boolean
  dense?: boolean
  label?: string
  className?: string
  renderRowExtra?: (rowKey: string) => React.ReactNode
}) {
  const [sort, setSort] = useState<{ key: string; dir: 1 | -1 } | null>(null)
  const rows = useMemo(() => {
    if (!sort) return table.rows
    return [...table.rows].sort((a, b) => {
      const x = sortValue(a.cells[sort.key])
      const y = sortValue(b.cells[sort.key])
      return (x < y ? -1 : x > y ? 1 : 0) * sort.dir
    })
  }, [table.rows, sort])

  const pad = dense ? 'px-3 py-2' : 'px-4 py-2.5'
  return (
    // A focusable scroll region so keyboard users can scroll wide tables (axe: scrollable-region-focusable).
    // oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex
    <div className={cn('overflow-x-auto', className)} role="region" aria-label={`${label ?? caption ?? 'Data'} (table)`} tabIndex={0}>
      <table className="w-full border-collapse text-sm">
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead>
          <tr className="border-b border-border">
            <th scope="col" className={cn(pad, 'text-left text-xs font-medium whitespace-nowrap text-muted')}>
              {table.index_label ?? <span className="sr-only">Row</span>}
            </th>
            {table.columns.map((c) => {
              const active = sort?.key === c.key
              const Icon = !active ? ArrowUpDown : sort!.dir === 1 ? ArrowUp : ArrowDown
              return (
                <th
                  key={c.key}
                  scope="col"
                  aria-sort={active ? (sort!.dir === 1 ? 'ascending' : 'descending') : undefined}
                  className={cn(pad, 'text-xs font-medium whitespace-nowrap text-muted', c.align === 'right' ? 'text-right' : 'text-left')}
                >
                  <span className="inline-flex items-center gap-1">
                    {sortable ? (
                      <button
                        type="button"
                        onClick={() => setSort(active ? { key: c.key, dir: sort!.dir === 1 ? -1 : 1 } : { key: c.key, dir: -1 })}
                        className={cn('inline-flex items-center gap-1 hover:text-ink', c.align === 'right' && 'flex-row-reverse')}
                      >
                        {c.label}
                        <Icon className={cn('size-3', active ? 'text-ink' : 'text-faint')} aria-hidden />
                      </button>
                    ) : (
                      c.label
                    )}
                    <InfoTip label={c.label} help={c.help} />
                  </span>
                </th>
              )
            })}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr
              key={r.key}
              className={cn(
                'border-b border-border/60 last:border-0 transition-colors hover:bg-raised/60',
                r.highlight && 'bg-highlight font-semibold hover:bg-highlight',
                r.muted && 'text-muted',
              )}
            >
              <th scope="row" className={cn(pad, 'text-left font-medium whitespace-nowrap', r.muted ? 'text-muted' : 'text-ink')}>
                <span className="flex items-center gap-2">
                  {r.highlight && <span aria-hidden className="inline-block size-1.5 rounded-full bg-accent" />}
                  {r.label}
                  <InfoTip label={r.label} help={r.help} />
                  {r.highlight && <span className="sr-only">(highlighted)</span>}
                </span>
                {renderRowExtra?.(r.key)}
              </th>
              {table.columns.map((c) => {
                const cell = r.cells[c.key]
                return (
                  <td key={c.key} className={cn(pad, 'num whitespace-nowrap', c.align === 'right' ? 'text-right' : 'text-left', cell?.tone ? TONE[cell.tone] : 'text-ink')}>
                    {cell?.text ?? ''}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
