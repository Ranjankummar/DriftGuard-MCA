import { useState } from 'react'
import { CircleCheck, CircleX, Scale, ShieldCheck, TriangleAlert } from 'lucide-react'

const DECISION = {
  'Recommend Replacement': { icon: CircleCheck, cls: 'bg-ok/10 text-ok border-ok/30' },
  Inconclusive: { icon: TriangleAlert, cls: 'bg-warn/10 text-warn border-warn/30' },
  'Do Not Replace': { icon: CircleX, cls: 'bg-bad/10 text-bad border-bad/30' },
}
const NAMES = { accuracy: 'Accuracy', balanced_accuracy: 'Balanced accuracy', precision: 'Precision', recall: 'Recall', f1: 'F1 (macro)', roc_auc: 'ROC-AUC', mae: 'MAE', rmse: 'RMSE', r2: 'R²' }
const STRATEGY = { new_only: 'new data only', combined: 'reference + new data' }
const fmt = (v) => (v == null ? '—' : Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(4))

/**
 * Existing vs candidate comparison plus the approval panel.
 * `result` = RetrainingResult (backend). onApprove({approver, overrideReason}) / onReject({reason}) are
 * supplied by the page; approval is impossible without the confirmation box and approver name, and needs
 * a written reason when the comparison did not recommend replacement.
 */
export default function ModelComparisonCard({ result, onApprove, onReject, busy = false }) {
  const [confirmed, setConfirmed] = useState(false)
  const [approver, setApprover] = useState('')
  const [reason, setReason] = useState('')
  if (!result) return null
  const c = result.comparison
  const d = DECISION[c.decision] ?? DECISION.Inconclusive
  const DIcon = d.icon
  const advised = c.decision === 'Recommend Replacement'
  const canApprove = confirmed && approver.trim() && (advised || reason.trim()) && !busy

  return (
    <section className="rounded-xl border border-line bg-surface p-5" aria-label="Model comparison">
      <header className="flex flex-wrap items-center gap-3">
        <Scale className="h-4 w-4 text-muted" aria-hidden />
        <h2 className="text-sm font-semibold">Existing vs candidate</h2>
        <span className={`ml-auto inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-sm font-semibold ${d.cls}`}>
          <DIcon className="h-4 w-4" aria-hidden />
          {c.decision}
        </span>
      </header>
      <p className="mt-2 text-xs text-muted">
        Candidate: {result.chosen_algorithm} · trained on {STRATEGY[result.chosen_data_strategy] ?? result.chosen_data_strategy} ·{' '}
        {result.training_seconds}s · tested on {c.n_test} independent rows ({result.data.split_method})
      </p>

      <table className="mt-4 w-full text-sm">
        <thead className="text-xs text-muted">
          <tr className="text-left">
            <th className="py-1 font-medium">Metric</th>
            <th className="py-1 text-right font-medium">Existing</th>
            <th className="py-1 text-right font-medium">Candidate</th>
            <th className="py-1 text-right font-medium">Change</th>
          </tr>
        </thead>
        <tbody>
          {c.metric_changes.map((m) => (
            <tr key={m.metric} className={`border-t border-line/60 ${m.primary ? 'font-semibold' : ''}`}>
              <td className="py-1.5">{NAMES[m.metric] ?? m.metric}{m.primary && <span className="ml-2 text-xs font-normal text-accent">primary</span>}</td>
              <td className="py-1.5 text-right font-mono">{fmt(m.existing)}</td>
              <td className="py-1.5 text-right font-mono">{fmt(m.candidate)}</td>
              <td className={`py-1.5 text-right font-mono ${m.direction === 'better' ? 'text-ok' : m.direction === 'worse' ? 'text-bad' : 'text-muted'}`}>
                {(m.relative_improvement * 100).toFixed(1)}% {m.direction === 'better' ? '▲' : m.direction === 'worse' ? '▼' : ''}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-1 text-xs text-muted">Change is shown as improvement: positive = candidate better (for error metrics, lower error).</p>

      <ul className="mt-4 space-y-1 text-sm">
        {c.criteria.map((cr) => (
          <li key={cr.id} className="flex items-start gap-2">
            {cr.passed ? <CircleCheck className="mt-0.5 h-4 w-4 shrink-0 text-ok" aria-label="passed" /> : <CircleX className="mt-0.5 h-4 w-4 shrink-0 text-bad" aria-label="failed" />}
            <span>{cr.criterion} <span className="text-muted">— {cr.detail}</span></span>
          </li>
        ))}
      </ul>

      {[...c.reasons, ...c.warnings].length > 0 && (
        <div className="mt-4 space-y-1 text-sm">
          {c.reasons.map((r) => <p key={r}>{r}</p>)}
          {c.warnings.map((w) => (
            <p key={w} className="flex gap-2 text-warn"><TriangleAlert className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />{w}</p>
          ))}
        </div>
      )}
      {c.backward_compatibility && (
        <p className="mt-3 text-xs text-muted">
          Old-data check ({c.backward_compatibility.n} held-out reference rows): {c.backward_compatibility.metric.toUpperCase()}{' '}
          {fmt(c.backward_compatibility.existing)} → {fmt(c.backward_compatibility.candidate)} (
          {(c.backward_compatibility.relative_improvement * 100).toFixed(1)}%)
        </p>
      )}

      {(onApprove || onReject) && (
        <div className="mt-5 rounded-lg border border-line bg-canvas/40 p-4">
          <h3 className="flex items-center gap-2 text-sm font-semibold"><ShieldCheck className="h-4 w-4 text-muted" aria-hidden />Approval</h3>
          <p className="mt-1 text-xs text-muted">The active model is never replaced automatically. The current model will be archived and stays available for rollback.</p>
          <div className="mt-3 grid gap-3 md:grid-cols-2">
            <label className="text-xs text-muted">Approver name
              <input value={approver} onChange={(e) => setApprover(e.target.value)} className="mt-1 w-full rounded-md border border-line bg-surface px-2.5 py-1.5 text-sm text-ink" />
            </label>
            {!advised && (
              <label className="text-xs text-muted">Reason for approving against the advice (required)
                <input value={reason} onChange={(e) => setReason(e.target.value)} className="mt-1 w-full rounded-md border border-line bg-surface px-2.5 py-1.5 text-sm text-ink" />
              </label>
            )}
          </div>
          <label className="mt-3 flex items-center gap-2 text-sm">
            <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
            I have reviewed the comparison and want to replace the active model.
          </label>
          <div className="mt-3 flex gap-2">
            <button type="button" disabled={!canApprove} onClick={() => onApprove?.({ approver: approver.trim(), overrideReason: reason.trim() || null })}
              className="rounded-md bg-accent px-3 py-1.5 text-sm font-medium text-canvas disabled:cursor-not-allowed disabled:opacity-40">
              Approve replacement
            </button>
            <button type="button" disabled={busy} onClick={() => onReject?.({ reason: reason.trim() || null })}
              className="rounded-md border border-line px-3 py-1.5 text-sm text-muted hover:text-ink disabled:opacity-40">
              Reject candidate
            </button>
          </div>
        </div>
      )}
    </section>
  )
}
