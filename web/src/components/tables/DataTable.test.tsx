import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import type { Table } from '@/api/types'
import { TooltipProvider } from '@/components/ui/Tooltip'
import { DataTable } from './DataTable'

const table: Table = {
  index_label: 'Measure',
  columns: [
    { key: 'Strategy net', label: 'Strategy net', align: 'right', help: null },
    { key: 'Sharpe', label: 'Sharpe', align: 'right', help: 'Return per unit of risk.' },
  ],
  rows: [{
    key: 'Max drawdown', label: 'Max drawdown', highlight: false, muted: false, help: 'Worst fall from a peak.',
    cells: { 'Strategy net': { value: 0.5, text: '50.0%', tone: null }, Sharpe: { value: 1, text: '1.00', tone: null } },
  }],
}

describe('DataTable', () => {
  it('puts a (?) with the definition after measures that have one', async () => {
    render(<TooltipProvider><DataTable table={table} sortable /></TooltipProvider>)
    expect(screen.queryByRole('button', { name: 'About Strategy net' })).toBeNull()
    expect(screen.getByRole('button', { name: 'About Max drawdown' })).toBeTruthy()
    await userEvent.setup().hover(screen.getByRole('button', { name: 'About Sharpe' }))
    expect((await screen.findByRole('tooltip')).textContent).toContain('Return per unit of risk.')
  })
})
