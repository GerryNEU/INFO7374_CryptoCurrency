/**
 * View-model and meta types (spec 013 contracts/views.md, data-model.md View models).
 *
 * The server returns these from src/app/views.py. Wire types (requests, jobs, errors) come from the
 * generated schema.d.ts; view payloads are typed here and checked against real fixtures
 * (src/test/fixtures, exported by tests/api) at compile time in fixtures.ts.
 */

import type { components } from './schema'

export type RunRequest = components['schemas']['RunRequestIn']
export type Job = components['schemas']['JobOut']
export type JobStatus = Job['status']
export type Accepted = components['schemas']['Accepted']
export type ErrorOut = components['schemas']['ErrorOut']

export type ComparisonBody = Omit<components['schemas']['ComparisonIn'], 'models'> & { models: string[] }

export interface Issue {
  field: string
  message: string
}

// ----------------------------------------------------------------------------- primitives

export type Tone = 'pos' | 'neg' | 'muted' | null

export interface Cell {
  value: number | string | boolean | null
  text: string
  tone: Tone
}

export interface Column {
  key: string
  label: string
  align: 'left' | 'right'
  /** Hover definition of the measure, shown behind a (?) (src/app/copy.py METRIC_HELP). */
  help?: string | null
}

export interface Row {
  key: string
  label: string
  cells: Record<string, Cell>
  highlight: boolean
  muted: boolean
  /** Hover definition when the row is a measure (e.g. the backtest summary). */
  help?: string | null
  /** Registry or reference key of a leaderboard row (colour and identity). */
  entity?: string
}

export interface Table {
  index_label: string | null
  columns: Column[]
  rows: Row[]
}

export interface Delta {
  text: string
  direction: 'up' | 'down' | 'same' | null
  good: boolean | null
}

export interface Kpi {
  key: string
  label: string
  value: Cell
  delta: Delta | null
  help: string | null
}

export type SeriesKind = 'line' | 'area' | 'step' | 'band' | 'marker'

export interface Series {
  key: string
  label: string
  kind: SeriesKind
  points?: [string, number | null][]
  band?: [string, number | null, number | null][]
  color_key: string
  hidden: boolean
  dashed?: boolean
}

export interface Header {
  title: string
  chips: string[]
}

// ----------------------------------------------------------------------------- meta

export interface Option {
  key: string
  label: string
}

export interface AssetMeta {
  ticker: string
  name: string
  asset_class: string
  calendar: string
}

export interface ModelMeta {
  key: string
  label: string
  kind: 'forecaster' | 'classifier'
  note: string | null
  slow: boolean
}

export interface Knobs {
  signal_mode: string
  dead_band: number
  fill: string
  cost_per_side: number
  min_confidence: number
}

export interface Meta {
  version: string
  assets: AssetMeta[]
  models: ModelMeta[]
  targets: Option[]
  horizons: number[]
  schemes: Option[]
  defaults: {
    ticker: string
    start: string
    end: string
    model: string
    target: string
    horizon: number
    scheme: string
    compare_models: string[]
  }
  backtest: {
    defaults: Knobs
    bounds: {
      max_cost_per_side: number
      cost_step: number
      max_dead_band: number
      dead_band_step: number
      max_min_confidence: number
      min_confidence_step: number
    }
    signal_modes: Option[]
    fills: Option[]
    fixed_caption: string
  }
  texts: {
    how_to_read: Record<'forecast' | 'backtest' | 'compare', string[]>
    stale: string
    landing_steps: { title: string; body: string }[]
    holdout_locked: string
  }
  holdout: { mode: string; cutoff: string; locked: boolean }
}

export interface Validation {
  issues: Issue[]
  folds: number | null
  folds_text: string | null
  slow_warning: string | null
}

// ----------------------------------------------------------------------------- overview

export interface CoinOverview {
  ticker: string
  name: string
  latest_close: Cell | null
  latest_date: string | null
  first_close: Cell | null
  change: Cell | null
  period: { start: string; end: string }
  sparkline: [string, number][]
  error: ErrorOut | null
}

export interface Overview {
  period: { start: string; end: string }
  coins: CoinOverview[]
}

// ----------------------------------------------------------------------------- forecast

export interface ForwardView {
  target_date: string
  origin_date: string
  y_pred: Cell
  lower: Cell | null
  upper: Cell | null
  text: string
  fit_text: string
  tail: Series
  marker: Series
}

export interface DataQualityView {
  summary_text: string
  corrected: Table | null
  dropped: Table | null
}

export interface ForecastView {
  kind: 'forecaster'
  header: Header
  holdout_notice: string | null
  kpis: Kpi[]
  how_to_read: string[]
  chart: { target: string; y_format: 'pct' | 'price'; y_label: string; series: Series[] }
  metrics: Table
  metrics_caption: string
  forward: ForwardView | null
  report: Record<string, unknown>
  data_quality: DataQualityView
  notes: string[]
  exports: { csv: string; json: string; stem: string }
}

export interface ConfusionView {
  labels: string[]
  row_labels: string[]
  counts: number[][]
  max: number
}

export interface ClassificationView {
  kind: 'classifier'
  header: Header
  band_text: string
  holdout_notice: string | null
  info_text: string
  collapse_warning: string | null
  kpis: Kpi[]
  scores: Table
  scores_caption: string
  confusion: ConfusionView
  report: Record<string, unknown>
  notes: string[]
  exports: { csv: string; json: string; stem: string }
}

export interface RunResponse {
  run_id: string
  request: RunRequest
  kind: 'forecaster' | 'classifier'
  view: ForecastView | ClassificationView
}

// ----------------------------------------------------------------------------- backtest

export interface BacktestView {
  header: Header
  kpis: Kpi[]
  how_to_read: string[]
  equity: Series[]
  drawdown: Series[]
  exposure: Series
  summary: Table
  verdict: string
  execution: string
  settings_line: string
  notes: string[]
  stale_text: string
  exports: { csv: string; json: string; stem: string; query: Knobs }
}

export interface BacktestResponse {
  run_id: string
  request: RunRequest
  knobs: Knobs
  view: BacktestView
}

// ----------------------------------------------------------------------------- compare

export interface SharpeBar {
  key: string
  label: string
  value: Cell
  reference: boolean
}

export interface LeaderboardView {
  header: Header
  kpis: Kpi[]
  how_to_read: string[]
  basis: 'net' | 'gross'
  caption: string
  sharpe: SharpeBar[]
  table: Table
  overlay: Series[]
  failed: { key: string; label: string; message: string }[]
  reused: string[]
  notes: string[]
  exports: { csv: string; json: string; stem: string; query: Knobs }
}

export interface ComparisonResponse {
  comparison_id: string
  request: ComparisonBody
  knobs: Knobs
  view: LeaderboardView
}

export interface CompareEstimate {
  issues: Issue[]
  n_fits: number | null
  reused: string[]
  slow: string[]
  text: string | null
  slow_warning: string | null
}

// ----------------------------------------------------------------------------- models and findings (014)

export interface ModelInfo {
  key: string
  label: string
  kind: 'forecaster' | 'classifier'
  note: string | null
  settings: { key: string; value: unknown }[]
  config_file: string
}

export interface Verdict {
  key: string
  title: string
  answer: 'Yes' | 'No' | null
  tone: 'pos' | 'neg' | null
  text: string
  detail: string
}

export interface Provenance {
  fingerprint: string
  fingerprint_full: string | null
  created_at: string | null
  code_version: string | null
  run_id: string | null
  holdout_start: string | null
  holdout_end: string | null
  forced: boolean | null
  completed_runs: number
  runs_for_manifest: number
  results_dir: string | null
}

export interface FindingsView {
  available: boolean
  asset: string
  provenance: Provenance | null
  kpis: Kpi[]
  verdicts: Verdict[]
  equity: Partial<Record<'log_return' | 'price', Series[]>>
  tables: { key: string; title: string; table: Table }[]
  missing: string[]
}
