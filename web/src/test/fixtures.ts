/**
 * Real API responses exported by tests/api/export_fixtures.py, typed against the view types: if the
 * server's view shape drifts from src/api/types.ts, this file stops compiling.
 */

import backtest from './fixtures/backtest.json'
import compareEstimate from './fixtures/compare_estimate.json'
import leaderboard from './fixtures/leaderboard.json'
import leaderboardGross from './fixtures/leaderboard_gross.json'
import findings from './fixtures/findings.json'
import jobFinished from './fixtures/job_finished.json'
import meta from './fixtures/meta.json'
import models from './fixtures/models.json'
import overview from './fixtures/overview.json'
import runClassifier from './fixtures/run_classifier.json'
import runForecaster from './fixtures/run_forecaster.json'
import validateIssues from './fixtures/validate_issues.json'
import validateOk from './fixtures/validate_ok.json'
import type { BacktestResponse, CompareEstimate, ComparisonResponse, FindingsView, Job, Meta, ModelInfo, Overview, RunResponse, Validation } from '@/api/types'

export const fx = {
  meta: meta as Meta,
  overview: overview as Overview,
  runForecaster: runForecaster as unknown as RunResponse,
  runClassifier: runClassifier as unknown as RunResponse,
  validateOk: validateOk as Validation,
  validateIssues: validateIssues as Validation,
  jobFinished: jobFinished as unknown as Job,
  backtest: backtest as unknown as BacktestResponse,
  compareEstimate: compareEstimate as CompareEstimate,
  leaderboard: leaderboard as unknown as ComparisonResponse,
  leaderboardGross: leaderboardGross as unknown as ComparisonResponse,
  models: models as ModelInfo[],
  findings: findings as unknown as FindingsView,
}

/** A type with string-literal unions widened to string (JSON imports widen literals). */
type Widen<T> = T extends string
  ? string
  : T extends readonly (infer U)[]
    ? Widen<U>[]
    : T extends object
      ? { [K in keyof T]: Widen<T[K]> }
      : T

/** Compile-time shape checks: every field the UI reads exists in the real payload with its type. */
export const _checks: [Widen<Meta>, Widen<Overview>, Widen<Validation>, Widen<Validation>, Widen<RunResponse>, Widen<RunResponse>, Widen<BacktestResponse>, Widen<CompareEstimate>, Widen<ComparisonResponse>, Widen<ModelInfo[]>, Widen<FindingsView>] = [
  meta, overview, validateOk, validateIssues, runForecaster, runClassifier, backtest, compareEstimate, leaderboard, models, findings,
]
