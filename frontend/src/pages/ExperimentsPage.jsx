import { BookOpen, FlaskConical, History, Play } from 'lucide-react'
import { useEffect, useState } from 'react'
import Card from '../components/Card'
import ExperimentResults from '../components/experiments/ExperimentResults'
import { Alert, Button, Field, Loading, PageHeader, Table } from '../components/ui'
import StatusPill from '../components/ui/StatusPill'
import useApi from '../hooks/useApi'
import { useToast } from '../hooks/useToast'
import { api, getErrorMessage } from '../services/api'
import { fmtDate } from '../utils/format'
import { inputCls } from '../utils/styles'

const DESIGN_LABELS = {
  covariate_stable: 'Stable (no drift)', covariate_sudden: 'Covariate — sudden', covariate_gradual: 'Covariate — gradual',
  covariate_repeated: 'Covariate — repeated', concept_sudden: 'Concept — sudden',
}

function RunForm({ options, onStarted }) {
  const toast = useToast()
  const [f, setF] = useState({ name: 'My experiment', dataset: 'synthetic', tasks: ['regression'], designs: ['covariate_sudden', 'concept_sudden'],
    strategies: ['A', 'B', 'C', 'C1'], seeds: 2, persistence: 3, period: 5 })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const toggle = (key, v) => setF((x) => ({ ...x, [key]: x[key].includes(v) ? x[key].filter((y) => y !== v) : [...x[key], v] }))
  const streams = f.dataset === 'electricity' ? 1 : f.tasks.length * f.designs.length

  const start = async () => {
    setBusy(true); setError(null)
    try { const run = await api.experiments.run(f); toast('Experiment started; results appear when it finishes.'); onStarted(run.id) }
    catch (e) { setError(getErrorMessage(e)) } finally { setBusy(false) }
  }

  return (
    <div className="space-y-4">
      <div className="grid gap-4 md:grid-cols-3">
        <Field label="Name"><input className={inputCls} value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} maxLength={200} /></Field>
        <Field label="Data" hint={f.dataset === 'electricity' ? 'Needs data/real/electricity.csv or internet access to openml.org.' : 'Controlled drift with known ground truth.'}>
          <select className={inputCls} value={f.dataset} onChange={(e) => setF({ ...f, dataset: e.target.value })}>
            <option value="synthetic">Synthetic streams</option><option value="electricity">Real: OpenML Electricity</option>
          </select>
        </Field>
        <Field label={`Seeds (repetitions, max ${options.limits.max_seeds})`}>
          <input type="number" min={1} max={options.limits.max_seeds} className={inputCls} value={f.seeds} onChange={(e) => setF({ ...f, seeds: Number(e.target.value) })} />
        </Field>
      </div>
      {f.dataset === 'synthetic' && (
        <div className="grid gap-4 md:grid-cols-2">
          <fieldset className="text-sm"><legend className="mb-1 text-xs font-medium text-muted">Tasks</legend>
            {['classification', 'regression'].map((t) => <label key={t} className="mr-4 inline-flex items-center gap-2 capitalize"><input type="checkbox" checked={f.tasks.includes(t)} onChange={() => toggle('tasks', t)} />{t}</label>)}
          </fieldset>
          <fieldset className="text-sm"><legend className="mb-1 text-xs font-medium text-muted">Drift scenarios</legend>
            <div className="grid grid-cols-2 gap-1">{options.designs.map((d) => <label key={d} className="inline-flex items-center gap-2"><input type="checkbox" checked={f.designs.includes(d)} onChange={() => toggle('designs', d)} />{DESIGN_LABELS[d] ?? d}</label>)}</div>
          </fieldset>
        </div>
      )}
      <fieldset className="text-sm"><legend className="mb-1 text-xs font-medium text-muted">Strategies</legend>
        <div className="grid gap-1 md:grid-cols-2">{options.strategies.map((s) => <label key={s.key} className="inline-flex items-center gap-2"><input type="checkbox" checked={f.strategies.includes(s.key)} onChange={() => toggle('strategies', s.key)} />{s.name}</label>)}</div>
      </fieldset>
      <div className="grid gap-4 md:grid-cols-3">
        <Field label="Persistence k (strategy C)" hint="Consecutive drift signals required."><input type="number" min={1} max={10} className={inputCls} value={f.persistence} onChange={(e) => setF({ ...f, persistence: Number(e.target.value) })} /></Field>
        <Field label="Period (strategy B, windows)"><input type="number" min={1} max={20} className={inputCls} value={f.period} onChange={(e) => setF({ ...f, period: Number(e.target.value) })} /></Field>
        <div className="flex items-end text-xs text-muted">{streams} stream(s) × {f.seeds} seed(s) × {f.strategies.length} strategies = {streams * f.seeds * f.strategies.length} simulations</div>
      </div>
      {error && <Alert variant="error">{error}</Alert>}
      <Button busy={busy} disabled={!f.strategies.length || (f.dataset === 'synthetic' && (!f.tasks.length || !f.designs.length))} onClick={start}>
        <Play className="h-4 w-4" />Run experiment
      </Button>
    </div>
  )
}

export default function ExperimentsPage() {
  const options = useApi(() => api.experiments.options(), [])
  const bundled = useApi(() => api.experiments.bundled(), [])
  const runs = useApi(() => api.experiments.list(), [])
  const [view, setView] = useState(null)              // {kind: 'bundled'|'run', id}
  const running = (runs.data ?? []).some((r) => r.status === 'running')

  useEffect(() => {                                     // poll while an experiment runs
    if (!running) return undefined
    const id = setInterval(runs.reload, 3000)
    return () => clearInterval(id)
  }, [running, runs.reload])

  const bundledList = bundled.data ?? []
  const selected = view?.kind === 'run'
    ? (runs.data ?? []).find((r) => r.id === view.id)
    : bundledList.find((b) => b.id === view?.id) ?? bundledList[0]
  const result = view?.kind === 'run' ? selected?.summary && { ...selected.summary } : selected

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <PageHeader title="Research Experiments"
        description="Does persistence-based drift-triggered retraining keep performance while avoiding unnecessary updates, compared with no retraining and periodic retraining?" />

      <Card title="Results" icon={BookOpen}>
        {bundled.loading && !bundled.data ? <Loading /> : (
          <>
            <div className="mb-4 flex flex-wrap gap-2">
              {bundledList.map((b) => (
                <Button key={b.id} variant={selected?.id === b.id && view?.kind !== 'run' ? 'primary' : 'secondary'} onClick={() => setView({ kind: 'bundled', id: b.id })}>
                  {b.name} <span className="text-xs opacity-70">({b.experiment_type})</span>
                </Button>
              ))}
              {view?.kind === 'run' && selected && <Button variant="primary">{selected.name}</Button>}
            </div>
            {!bundledList.length && view?.kind !== 'run' && (
              <Alert variant="info" title="No stored results yet">Run <code>scripts/run_experiments.py</code> or start an experiment below.</Alert>
            )}
            {view?.kind === 'run' && selected?.status === 'running' && <Loading label="Experiment running…" />}
            {view?.kind === 'run' && selected?.status === 'failed' && <Alert variant="error" title="Experiment failed">{selected.error_message}</Alert>}
            {result?.summary && <ExperimentResults result={result} />}
            {selected?.dataset_verification && (
              <p className="mt-4 text-xs text-muted">Dataset checks: {selected.dataset_verification.checks.filter((c) => c.passed).length}/{selected.dataset_verification.checks.length} passed ·
                naive previous-label accuracy {selected.dataset_verification.naive_previous_label_accuracy?.toFixed(3)} (labels are autocorrelated)</p>
            )}
          </>
        )}
      </Card>

      <Card title="Run a new experiment" icon={FlaskConical}>
        {options.data ? <RunForm options={options.data} onStarted={(id) => { runs.reload(); setView({ kind: 'run', id }) }} /> : <Loading />}
      </Card>

      <Card title="Experiment runs" icon={History}>
        <Table rows={runs.data} empty="No experiments have been run from the app yet." onRowClick={(r) => setView({ kind: 'run', id: r.id })}
          columns={[
            { key: 'created_at', label: 'Started', render: (r) => <span className="text-muted">{fmtDate(r.created_at)}</span> },
            { key: 'name', label: 'Name' },
            { key: 'status', label: 'Status', render: (r) => <StatusPill status={r.status} /> },
            { key: 'cfg', label: 'Setup', render: (r) => <span className="text-xs text-muted">{r.config.dataset} · {r.config.seeds} seed(s) · {r.config.strategies.join(', ')}</span> },
            { key: 'duration_seconds', label: 'Duration', render: (r) => (r.duration_seconds ? `${r.duration_seconds}s` : '—') },
          ]} />
      </Card>
    </div>
  )
}
