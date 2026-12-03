import { Check, Play, Upload } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { Alert, Button, Field, FileInput, Loading, PageHeader } from '../components/ui'
import { inputCls } from '../utils/styles'
import { useToast } from '../hooks/useToast'
import StatusPill from '../components/ui/StatusPill'
import useApi from '../hooks/useApi'
import { api, getErrorMessage } from '../services/api'
import { fmtDate } from '../utils/format'

function Step({ n, title, done, active, children }) {
  return (
    <section className={`rounded-xl border p-5 ${active ? 'border-accent/40 bg-surface' : 'border-line bg-surface/60'}`}>
      <header className="mb-3 flex items-center gap-3">
        <span className={`grid h-7 w-7 place-items-center rounded-full text-xs font-semibold ${done ? 'bg-ok/20 text-ok' : active ? 'bg-accent text-canvas' : 'bg-surface-2 text-muted'}`}>
          {done ? <Check className="h-4 w-4" aria-label="done" /> : n}
        </span>
        <h2 className="text-sm font-semibold">{title}</h2>
      </header>
      {children}
    </section>
  )
}

function Choice({ selected, onClick, children }) {
  return (
    <button type="button" onClick={onClick} aria-pressed={selected}
      className={`w-full rounded-lg border px-3 py-2.5 text-left text-sm transition-colors ${selected ? 'border-accent bg-accent/10' : 'border-line hover:border-muted'}`}>
      {children}
    </button>
  )
}

const THRESHOLDS = [
  ['alpha', 'Significance level (α)', 0.001, 0.2, 0.001, 'Family-wise false-alarm rate after Holm correction.'],
  ['psi_moderate', 'PSI: moderate shift', 0.01, 1, 0.01, 'Minimum PSI for a change to count as practically meaningful.'],
  ['psi_major', 'PSI: major shift', 0.02, 2, 0.01, 'PSI above this is labelled a major shift.'],
  ['persistence_windows', 'Drift persistence (analyses)', 1, 20, 1, 'Consecutive drifting analyses that make drift "persistent".'],
]

export default function NewAnalysisPage() {
  const navigate = useNavigate()
  const toast = useToast()
  const [params] = useSearchParams()
  const models = useApi(() => api.models.list(), [])
  const refs = useApi(() => api.datasets.list({ kind: 'reference' }), [])
  const news = useApi(() => api.datasets.list({ kind: 'new' }), [])
  const settings = useApi(() => api.settings.get(), [])

  const [modelId, setModelId] = useState(params.get('model') ?? '')
  const [refChoice, setRefChoice] = useState('')   // '' = use the dataset linked to the model
  const [newId, setNewId] = useState('')
  const [target, setTarget] = useState(null)        // null = not chosen yet, '' = no labels
  const [overrides, setOverrides] = useState({})
  const [upload, setUpload] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState(null)

  const model = useApi(() => (modelId ? api.models.get(modelId) : Promise.resolve(null)), [modelId])
  const newDs = (news.data ?? []).find((d) => d.id === newId)
  const features = model.data?.info?.feature_names ?? []

  const refOptions = useMemo(() => {
    const list = refs.data ?? []
    return [...list.filter((d) => d.model_id === modelId), ...list.filter((d) => d.model_id !== modelId)]
  }, [refs.data, modelId])
  const targetOptions = (newDs?.columns ?? []).filter((c) => !features.includes(c))

  // Default to the reference dataset linked to the chosen model (derived, not stored).
  const refId = refChoice || (refs.data ?? []).find((d) => d.model_id === modelId)?.id || ''
  const chooseModel = (id) => { setModelId(id); setRefChoice('') }
  const chooseNew = (id) => { setNewId(id); setTarget(null) }

  const values = { ...(settings.data?.values ?? {}), ...overrides }
  const ready = modelId && refId && newId && target !== null

  const uploadNew = async () => {
    setUploading(true)
    const sent = upload
    try {
      const ds = await api.datasets.upload('new', { file: sent })
      toast(`New dataset uploaded (${ds.n_rows} rows).`)
      setUpload((f) => (f === sent ? null : f)); news.reload(); chooseNew(ds.id)
    } catch (e) { toast(getErrorMessage(e), 'error') } finally { setUploading(false) }
  }

  const run = async () => {
    setRunning(true); setError(null)
    try {
      const a = await api.analyses.create({ model_id: modelId, reference_dataset_id: refId, new_dataset_id: newId,
        target: target || null, settings: overrides })
      if (a.status !== 'completed') toast('The analysis could not complete — see the validation report.', 'warning')
      navigate(`/analyses/${a.id}`)
    } catch (e) { setError(getErrorMessage(e)); setRunning(false) }
  }

  if (models.loading && !models.data) return <Loading />
  if (models.data?.length === 0) {
    return <Alert variant="info" title="No models yet">Upload a model first on the <Link className="underline" to="/models">Models</Link> page.</Alert>
  }

  return (
    <div className="mx-auto max-w-4xl space-y-4">
      <PageHeader title="New Analysis" description="Compare new data with the reference data, check the model's predictions and, if labels are available, its performance." />

      <Step n={1} title="Select model" done={!!modelId} active={!modelId}>
        <div className="grid gap-2 sm:grid-cols-2">
          {models.data?.map((m) => (
            <Choice key={m.id} selected={modelId === m.id} onClick={() => chooseModel(m.id)}>
              <span className="font-medium">{m.name}</span>
              <span className="block text-xs text-muted capitalize">{m.task_type} · v{m.active_version?.version_number} {m.active_version?.estimator}</span>
            </Choice>
          ))}
        </div>
      </Step>

      <Step n={2} title="Select reference dataset" done={!!refId} active={!!modelId && !refId}>
        {refOptions.length === 0 ? <p className="text-sm text-muted">No reference datasets. <Link to="/datasets" className="text-accent hover:underline">Upload one</Link>.</p> : (
          <div className="grid gap-2 sm:grid-cols-2">
            {refOptions.map((d) => (
              <Choice key={d.id} selected={refId === d.id} onClick={() => setRefChoice(d.id)}>
                <span className="font-medium">{d.name}</span>{d.model_id === modelId && <span className="ml-2 text-xs text-accent">linked</span>}
                <span className="block text-xs text-muted">{d.n_rows} rows · {fmtDate(d.created_at)}</span>
              </Choice>
            ))}
          </div>
        )}
      </Step>

      <Step n={3} title="Choose or upload the new dataset" done={!!newId} active={!!refId && !newId}>
        <div className="grid gap-2 sm:grid-cols-2">
          {(news.data ?? []).map((d) => (
            <Choice key={d.id} selected={newId === d.id} onClick={() => chooseNew(d.id)}>
              <span className="font-medium">{d.name}</span> <StatusPill status={d.validation_status} />
              <span className="block text-xs text-muted">{d.n_rows} rows · {fmtDate(d.created_at)}</span>
            </Choice>
          ))}
        </div>
        <div className="mt-3 flex flex-col gap-2 sm:flex-row">
          <div className="flex-1"><FileInput accept=".csv" file={upload} onChange={setUpload} label="…or upload a new CSV here" disabled={uploading} /></div>
          <Button variant="secondary" busy={uploading} disabled={!upload} onClick={uploadNew}><Upload className="h-4 w-4" />Upload</Button>
        </div>
      </Step>

      <Step n={4} title="Actual labels (target column)" done={target !== null} active={!!newId && target === null}>
        {!newDs ? <p className="text-sm text-muted">Choose the new dataset first.</p> : (
          <>
            <div className="grid gap-2 sm:grid-cols-3">
              <Choice selected={target === ''} onClick={() => setTarget('')}>
                <span className="font-medium">No labels</span><span className="block text-xs text-muted">Drift and prediction analysis only</span>
              </Choice>
              {targetOptions.map((c) => (
                <Choice key={c} selected={target === c} onClick={() => setTarget(c)}>
                  <span className="font-mono text-sm">{c}</span><span className="block text-xs text-muted">use as actual labels</span>
                </Choice>
              ))}
            </div>
            {target === '' && <p className="mt-2 text-xs text-warn">Without labels, performance cannot be measured and degradation cannot be confirmed.</p>}
            {targetOptions.length === 0 && <p className="mt-2 text-xs text-muted">This dataset has no columns besides the model's features, so it contains no labels.</p>}
          </>
        )}
      </Step>

      <Step n={5} title="Drift thresholds" done={ready} active={false}>
        {settings.loading && !settings.data ? <Loading /> : (
          <>
            <div className="grid gap-4 sm:grid-cols-2">
              {THRESHOLDS.map(([key, label, min, max, step, hint]) => (
                <Field key={key} label={label} hint={hint}>
                  <input type="number" className={inputCls} min={min} max={max} step={step} value={values[key] ?? ''}
                    onChange={(e) => setOverrides((o) => ({ ...o, [key]: e.target.value === '' ? undefined : Number(e.target.value) }))} />
                </Field>
              ))}
            </div>
            <label className="mt-4 flex items-center gap-2 text-sm">
              <input type="checkbox" checked={!!values.multivariate_check}
                onChange={(e) => setOverrides((o) => ({ ...o, multivariate_check: e.target.checked }))} />
              Multivariate check (domain classifier; adds a few seconds)
            </label>
            <p className="mt-2 text-xs text-muted">Defaults come from <Link to="/settings" className="text-accent hover:underline">Settings</Link>; changes here apply to this analysis only.</p>
          </>
        )}
      </Step>

      <Step n={6} title="Run analysis" done={false} active={ready}>
        {error && <div className="mb-3"><Alert variant="error">{error}</Alert></div>}
        <Button busy={running} disabled={!ready} onClick={run}><Play className="h-4 w-4" />{running ? 'Running validation, drift tests, predictions…' : 'Run analysis'}</Button>
        {!ready && <p className="mt-2 text-xs text-muted">Complete steps 1–4 first.</p>}
      </Step>

      <Step n={7} title="Results" done={false} active={false}>
        <p className="text-sm text-muted">The results page opens automatically when the analysis finishes.</p>
      </Step>
    </div>
  )
}
