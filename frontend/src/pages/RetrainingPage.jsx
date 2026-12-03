import { FlaskConical, Hourglass, Play, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import Card from '../components/Card'
import ModelComparisonCard from '../components/retraining/ModelComparisonCard'
import { Alert, Button, EmptyState, Field, Loading, PageHeader, Table } from '../components/ui'
import { inputCls } from '../utils/styles'
import { useToast } from '../hooks/useToast'
import StatusPill from '../components/ui/StatusPill'
import useApi from '../hooks/useApi'
import { api, getErrorMessage } from '../services/api'
import { fmtDate, fmtNum, shortId } from '../utils/format'

async function loadCenter() {
  const models = await api.models.list()
  const details = await Promise.all(models.map((m) => api.models.get(m.id)))
  const comps = await Promise.all(models.map((m) => api.models.comparisons(m.id)))
  const analyses = (await api.analyses.list({ status: 'completed', limit: 200 })).items.filter((a) => a.labels_available)
  return { models: details.map((m, i) => ({ ...m, comparisons: comps[i] })), analyses }
}

function useDecision(onDone) {
  const toast = useToast()
  const [busy, setBusy] = useState(false)
  const run = async (fn, msg) => {
    setBusy(true)
    try { await fn(); toast(msg); onDone() } catch (e) { toast(getErrorMessage(e), 'error') } finally { setBusy(false) }
  }
  return [busy, run]
}

function ManualCandidate({ model, version, onDone }) {
  const [approver, setApprover] = useState('')
  const [reason, setReason] = useState('')
  const [confirmed, setConfirmed] = useState(false)
  const [busy, run] = useDecision(onDone)
  return (
    <div className="rounded-lg border border-line p-4">
      <p className="text-sm"><span className="font-medium">{model.name}</span> v{version.version_number} ({version.estimator}) was uploaded manually; there is <b>no comparison</b> with the active model.</p>
      <p className="mt-1 text-xs text-muted">Approving it needs a written reason. Better: run an analysis with labels and use “Train candidate” for a fair comparison.</p>
      <div className="mt-3 grid gap-2 md:grid-cols-2">
        <input className={inputCls} placeholder="Approver name" value={approver} onChange={(e) => setApprover(e.target.value)} aria-label="Approver name" />
        <input className={inputCls} placeholder="Reason for approving without comparison" value={reason} onChange={(e) => setReason(e.target.value)} aria-label="Reason" />
      </div>
      <label className="mt-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />I want to replace the active model.</label>
      <div className="mt-3 flex gap-2">
        <Button busy={busy} disabled={!confirmed || !approver.trim() || !reason.trim()}
          onClick={() => run(() => api.models.approve(model.id, version.id, { approver, confirm: true, override_reason: reason }), 'Candidate approved and now active.')}>Approve</Button>
        <Button variant="secondary" busy={busy} onClick={() => run(() => api.models.reject(model.id, version.id, { actor: approver || 'user', reason: reason || null }), 'Candidate rejected.')}>Reject</Button>
      </div>
    </div>
  )
}

function PendingComparison({ model, comparison, onDone }) {
  const [busy, run] = useDecision(onDone)
  const vid = comparison.candidate_version_id
  return (
    <div>
      <p className="mb-2 text-sm text-muted">{model.name} · candidate v{model.versions.find((v) => v.id === vid)?.version_number} from analysis{' '}
        <Link className="text-accent hover:underline" to={`/analyses/${comparison.analysis_id}`}>{shortId(comparison.analysis_id)}</Link> · {fmtDate(comparison.created_at)}</p>
      <ModelComparisonCard result={comparison.result} busy={busy}
        onApprove={({ approver, overrideReason }) => run(() => api.models.approve(model.id, vid, { approver, confirm: true, override_reason: overrideReason }), 'Candidate approved: it is now the active model. The previous version is archived.')}
        onReject={({ reason }) => run(() => api.models.reject(model.id, vid, { actor: 'user', reason }), 'Candidate rejected; the active model is unchanged.')} />
    </div>
  )
}

function StartRetraining({ analyses, onTrained }) {
  const [params] = useSearchParams()
  const toast = useToast()
  const [analysisId, setAnalysisId] = useState(params.get('analysis') ?? '')
  const [split, setSplit] = useState('random')
  const [timeCol, setTimeCol] = useState('')
  const [strategies, setStrategies] = useState({ new_only: true, combined: true })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const chosen = analyses.find((a) => a.id === analysisId)
  const newDs = useApi(() => (chosen ? api.datasets.get(chosen.new_dataset_id) : Promise.resolve(null)), [chosen?.new_dataset_id])

  const train = async () => {
    setBusy(true); setError(null)
    try {
      const rec = await api.analyses.retrain(analysisId, {
        split_method: split, time_column: split === 'chronological' ? timeCol || null : null,
        data_strategies: Object.keys(strategies).filter((k) => strategies[k]),
      })
      toast(`Candidate trained: ${rec.decision}. Review it below.`)
      onTrained()
    } catch (e) { setError(getErrorMessage(e)) } finally { setBusy(false) }
  }

  if (!analyses.length) {
    return <EmptyState icon={FlaskConical} title="No labelled analyses yet">Retraining needs an analysis run with actual labels (a target column). <Link to="/analysis/new" className="text-accent hover:underline">Run one</Link>.</EmptyState>
  }
  return (
    <div className="space-y-4">
      <Field label="Analysis to retrain from (labelled, completed)">
        <select className={inputCls} value={analysisId} onChange={(e) => setAnalysisId(e.target.value)}>
          <option value="">Choose an analysis…</option>
          {analyses.map((a) => <option key={a.id} value={a.id}>{fmtDate(a.created_at)} · {a.model_name} · {a.performance_status} · {a.recommendation}</option>)}
        </select>
      </Field>
      {chosen && (
        <>
          {chosen.recommendation !== 'Retraining Recommended'
            ? <Alert variant="warning" title={`Recommendation was “${chosen.recommendation}”`}>Retraining is not recommended for this analysis. You can still train a candidate to compare; it will not replace anything without approval.</Alert>
            : <Alert variant="info">Labels confirm degradation for this analysis; retraining is recommended.</Alert>}
          <div className="grid gap-4 md:grid-cols-3">
            <Field label="Split method" hint="Use chronological for time-ordered data (newest rows become the test set).">
              <select className={inputCls} value={split} onChange={(e) => setSplit(e.target.value)}>
                <option value="random">Random (stratified)</option><option value="chronological">Chronological</option>
              </select>
            </Field>
            {split === 'chronological' && (
              <Field label="Time column" hint="Empty = use the file's row order.">
                <select className={inputCls} value={timeCol} onChange={(e) => setTimeCol(e.target.value)}>
                  <option value="">Row order</option>
                  {(newDs.data?.columns ?? []).map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </Field>
            )}
            <fieldset className="text-sm">
              <legend className="mb-1 text-xs font-medium text-muted">Training data strategies to try</legend>
              {[['new_only', 'New data only'], ['combined', 'Reference + new']].map(([k, l]) => (
                <label key={k} className="flex items-center gap-2"><input type="checkbox" checked={strategies[k]} onChange={(e) => setStrategies((s) => ({ ...s, [k]: e.target.checked }))} />{l}</label>
              ))}
            </fieldset>
          </div>
          {error && <Alert variant="error">{error}</Alert>}
          <Button busy={busy} disabled={!Object.values(strategies).some(Boolean)} onClick={train}>
            <Play className="h-4 w-4" />{busy ? 'Training and comparing candidates…' : 'Train candidate'}
          </Button>
          <p className="text-xs text-muted">The test set (30 % of the new labelled data) is set aside before any training. The active model is never changed here.</p>
        </>
      )}
    </div>
  )
}

export default function RetrainingPage() {
  const { data, error, loading, reload } = useApi(loadCenter, [])
  if (error) return <Alert variant="error">{error}</Alert>
  if (loading && !data) return <Loading />

  const pending = data.models.flatMap((m) => m.versions.filter((v) => v.status === 'candidate').map((v) => ({ model: m, version: v,
    comparison: m.comparisons.find((c) => c.candidate_version_id === v.id) })))
  const history = data.models.flatMap((m) => m.comparisons.map((c) => ({ ...c, model_name: m.name,
    candidate_status: m.versions.find((v) => v.id === c.candidate_version_id)?.status })))
    .sort((x, y) => y.created_at.localeCompare(x.created_at))

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <PageHeader title="Retraining Center" description="Train candidate models, compare them fairly with the active model, and approve or reject replacements. Nothing is replaced automatically." />

      <Card title="Train a candidate" icon={RefreshCw}><StartRetraining analyses={data.analyses} onTrained={reload} /></Card>

      <Card title={`Awaiting approval (${pending.length})`} icon={Hourglass}>
        {pending.length === 0 ? <p className="text-sm text-muted">No candidate versions are waiting for a decision.</p> : (
          <div className="space-y-6">
            {pending.map(({ model, version, comparison }) => comparison?.result
              ? <PendingComparison key={version.id} model={model} comparison={comparison} onDone={reload} />
              : <ManualCandidate key={version.id} model={model} version={version} onDone={reload} />)}
          </div>
        )}
      </Card>

      <Card title="Comparison history" icon={FlaskConical}>
        <Table rows={history} empty="No retraining has been run yet."
          columns={[
            { key: 'created_at', label: 'Date', render: (c) => <span className="text-muted">{fmtDate(c.created_at)}</span> },
            { key: 'model_name', label: 'Model' },
            { key: 'chosen_algorithm', label: 'Candidate', render: (c) => <span className="text-xs">{c.chosen_algorithm} · {c.data_strategy}</span> },
            { key: 'metric', label: 'Primary metric', render: (c) => c.primary_metric ? <span className="font-mono text-xs">{c.primary_metric.toUpperCase()} {fmtNum(c.existing_value)} → {fmtNum(c.candidate_value)}</span> : '—' },
            { key: 'decision', label: 'Decision', render: (c) => <StatusPill status={c.decision ?? c.status} /> },
            { key: 'candidate_status', label: 'Candidate now', render: (c) => <StatusPill status={c.candidate_status} /> },
          ]} />
      </Card>
    </div>
  )
}
