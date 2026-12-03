import { ArrowLeft, Database, FileSearch, GitBranch, History, Info, RotateCcw } from 'lucide-react'
import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import Card from '../components/Card'
import { Alert, Button, Loading, PageHeader, Table } from '../components/ui'
import { inputCls } from '../utils/styles'
import { useToast } from '../hooks/useToast'
import StatusPill from '../components/ui/StatusPill'
import useApi from '../hooks/useApi'
import { api, getErrorMessage } from '../services/api'
import { fmtBytes, fmtDate, shortId } from '../utils/format'

function RollbackForm({ model, version, onDone }) {
  const toast = useToast()
  const [actor, setActor] = useState('')
  const [reason, setReason] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const submit = async () => {
    setBusy(true); setError(null)
    try {
      await api.models.rollback(model.id, version.id, { actor, reason })
      toast(`Version ${version.version_number} is active again.`)
      onDone()
    } catch (e) { setError(getErrorMessage(e)) } finally { setBusy(false) }
  }
  return (
    <div className="mt-2 grid gap-2 rounded-lg border border-line p-3 md:grid-cols-[1fr_2fr_auto]">
      <input className={inputCls} placeholder="Your name" value={actor} onChange={(e) => setActor(e.target.value)} aria-label="Your name" />
      <input className={inputCls} placeholder="Reason for rollback (required)" value={reason} onChange={(e) => setReason(e.target.value)} aria-label="Reason" />
      <Button variant="secondary" busy={busy} disabled={!actor.trim() || !reason.trim()} onClick={submit}>Roll back</Button>
      {error && <div className="md:col-span-3"><Alert variant="error">{error}</Alert></div>}
    </div>
  )
}

export default function ModelDetailPage() {
  const { id } = useParams()
  const toast = useToast()
  const { data: m, error, loading, reload } = useApi(() => api.models.get(id), [id])
  const refs = useApi(() => api.datasets.list({ kind: 'reference' }), [])
  const [rollbackFor, setRollbackFor] = useState(null)
  const [refChoice, setRefChoice] = useState('')

  if (error) return <Alert variant="error">{error}</Alert>
  if (loading && !m) return <Loading />
  const info = m.info ?? {}

  const linkRef = async () => {
    try {
      await api.models.associateReference(m.id, refChoice)
      toast('Reference dataset linked.'); setRefChoice(''); reload()
    } catch (e) { toast(getErrorMessage(e), 'error') }
  }

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <Link to="/models" className="inline-flex items-center gap-1 text-sm text-muted hover:text-ink"><ArrowLeft className="h-4 w-4" />Models</Link>
      <PageHeader
        title={m.name}
        description={m.description || `${m.task_type} model · ${m.version_count} version(s) · ${m.analysis_count} analyses`}
        actions={<Link to={`/analysis/new?model=${m.id}`}><Button><FileSearch className="h-4 w-4" />Analyse this model</Button></Link>}
      />
      <Alert variant="warning">{m.security_notice}</Alert>

      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Active model" icon={Info} className="lg:col-span-1">
          <dl className="space-y-2 text-sm">
            {[
              ['Type', <span key="t" className="capitalize">{m.task_type}</span>],
              ['Estimator', info.final_estimator],
              ['Pipeline', info.is_pipeline ? `yes (${info.pipeline_steps?.join(' → ')})` : 'no'],
              ['Built-in preprocessing', info.has_builtin_preprocessing ? 'yes' : 'no'],
              ['Features', info.n_features],
              ['Classes', info.classes?.join(', ') ?? '—'],
              ['Probabilities', info.supports_predict_proba ? 'yes' : 'no'],
              ['Trained with scikit-learn', info.sklearn_version_trained ?? 'unknown'],
            ].map(([k, v]) => (
              <div key={k} className="flex justify-between gap-3 border-b border-line/60 pb-2 last:border-0">
                <dt className="text-muted">{k}</dt><dd className="text-right">{v ?? '—'}</dd>
              </div>
            ))}
          </dl>
          {info.feature_names && (
            <details className="mt-3 text-sm">
              <summary className="cursor-pointer text-muted">Feature order ({info.feature_names.length})</summary>
              <p className="mt-2 font-mono text-xs">{info.feature_names.join(', ')}</p>
            </details>
          )}
        </Card>

        <Card title="Version history" icon={GitBranch} className="lg:col-span-2">
          <Table
            rows={[...m.versions].reverse()}
            columns={[
              { key: 'version_number', label: 'Version', render: (v) => <span className="font-mono">v{v.version_number}</span> },
              { key: 'status', label: 'Status', render: (v) => <StatusPill status={v.status} /> },
              { key: 'estimator', label: 'Estimator' },
              { key: 'source', label: 'Source', render: (v) => <span className="capitalize text-muted">{v.source}</span> },
              { key: 'created_at', label: 'Created', render: (v) => <span className="text-muted">{fmtDate(v.created_at)}</span> },
              { key: 'approved', label: 'Approved', render: (v) => v.approved_by ? <span className="text-muted">{v.approved_by}</span> : '—' },
              {
                key: 'act', label: '', render: (v) => v.status === 'archived'
                  ? <Button variant="ghost" className="whitespace-nowrap" onClick={() => setRollbackFor(rollbackFor === v.id ? null : v.id)}><RotateCcw className="h-3.5 w-3.5" />Roll back</Button>
                  : v.status === 'candidate' ? <Link to="/retraining" className="text-xs text-accent hover:underline">Review</Link> : null,
              },
            ]}
          />
          {rollbackFor && <RollbackForm model={m} version={m.versions.find((v) => v.id === rollbackFor)} onDone={() => { setRollbackFor(null); reload() }} />}
          <p className="mt-3 text-xs text-muted">
            Files: {m.versions.map((v) => `v${v.version_number} ${fmtBytes(v.size_bytes)}`).join(' · ')}. Archived versions are kept for rollback.
          </p>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Reference datasets" icon={Database}>
          <Table rows={m.reference_datasets} empty="No reference dataset linked yet."
            columns={[{ key: 'name', label: 'Name' }, { key: 'n_rows', label: 'Rows' },
              { key: 'created_at', label: 'Uploaded', render: (d) => <span className="text-muted">{fmtDate(d.created_at)}</span> }]} />
          <div className="mt-4 flex gap-2">
            <select className={inputCls} value={refChoice} onChange={(e) => setRefChoice(e.target.value)} aria-label="Reference dataset to link">
              <option value="">Link a reference dataset…</option>
              {(refs.data ?? []).filter((d) => d.model_id !== m.id).map((d) => <option key={d.id} value={d.id}>{d.name} ({d.n_rows} rows)</option>)}
            </select>
            <Button variant="secondary" disabled={!refChoice} onClick={linkRef}>Link</Button>
          </div>
          <p className="mt-2 text-xs text-muted">No reference data uploaded? <Link to="/datasets" className="text-accent hover:underline">Upload one</Link>.</p>
        </Card>

        <Card title="Audit log" icon={History}>
          <ul className="max-h-72 space-y-2 overflow-y-auto text-sm">
            {[...m.audit_log].reverse().map((e, i) => (
              <li key={i} className="border-b border-line/60 pb-2 last:border-0">
                <div className="flex justify-between gap-2">
                  <span className="font-medium">{e.action.replaceAll('_', ' ')}</span>
                  <span className="text-xs text-muted">{fmtDate(e.created_at)}</span>
                </div>
                <p className="text-xs text-muted">
                  version {shortId(e.version_id)} · by {e.actor ?? 'system'}
                  {e.details?.reason ? ` · "${e.details.reason}"` : ''}{e.details?.override_reason ? ` · override: "${e.details.override_reason}"` : ''}
                </p>
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </div>
  )
}
