import { Boxes, ShieldAlert, Upload } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import Card from '../components/Card'
import ValidationIssues from '../components/ValidationIssues'
import { Alert, Button, Field, FileInput, Loading, PageHeader, Table } from '../components/ui'
import { inputCls } from '../utils/styles'
import { useToast } from '../hooks/useToast'
import StatusPill from '../components/ui/StatusPill'
import useApi from '../hooks/useApi'
import { api, getErrorMessage } from '../services/api'
import { fmtDate } from '../utils/format'

function UploadModelForm({ referenceDatasets, onUploaded }) {
  const toast = useToast()
  const [file, setFile] = useState(null)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [refId, setRefId] = useState('')
  const [trusted, setTrusted] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  const submit = async (e) => {
    e.preventDefault()
    setBusy(true)
    setError(null)
    const sent = file
    try {
      const res = await api.models.upload({ file: sent, name, description, referenceDatasetId: refId })
      toast(res.message)
      setFile((f) => (f === sent ? null : f)); setName(''); setDescription(''); setRefId(''); setTrusted(false)
      onUploaded(res.model)
    } catch (err) {
      setError({ message: getErrorMessage(err), report: err?.response?.data?.report })
    } finally {
      setBusy(false)
    }
  }

  return (
    <form onSubmit={submit} className="space-y-4">
      <Alert variant="warning" title="Trusted models only">
        A .joblib file can run code on the server the moment it is loaded. Upload only models you or your team created.
      </Alert>
      <FileInput accept=".joblib" file={file} onChange={setFile} label="Choose a .joblib model file" disabled={busy} />
      <div className="grid gap-4 md:grid-cols-2">
        <Field label="Model name"><input className={inputCls} value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Credit risk model" maxLength={200} /></Field>
        <Field label="Reference dataset (optional)" hint="Can also be linked later on the model page.">
          <select className={inputCls} value={refId} onChange={(e) => setRefId(e.target.value)}>
            <option value="">— none —</option>
            {referenceDatasets.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.n_rows} rows)</option>)}
          </select>
        </Field>
      </div>
      <Field label="Description (optional)"><textarea className={inputCls} rows={2} value={description} onChange={(e) => setDescription(e.target.value)} /></Field>
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={trusted} onChange={(e) => setTrusted(e.target.checked)} />
        This model file comes from a trusted source.
      </label>
      {error && (
        <div className="space-y-2">
          <Alert variant="error" title="Upload rejected">{error.message}</Alert>
          {error.report?.issues?.some((i) => i.severity !== 'info' && i.message !== error.message) && (
            <ValidationIssues report={{ ...error.report, issues: error.report.issues.filter((i) => i.message !== error.message) }} hideInfo />
          )}
        </div>
      )}
      <Button type="submit" busy={busy} disabled={!file || !trusted}><Upload className="h-4 w-4" />Upload model</Button>
    </form>
  )
}

export default function ModelsPage() {
  const navigate = useNavigate()
  const models = useApi(() => api.models.list(), [])
  const refs = useApi(() => api.datasets.list({ kind: 'reference' }), [])

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <PageHeader title="Model Management" description="Upload trained scikit-learn models (.joblib), including Pipelines, and track their versions." />
      <div className="grid gap-6 lg:grid-cols-5">
        <Card title="Upload a model" icon={Upload} className="lg:col-span-2">
          <UploadModelForm referenceDatasets={refs.data ?? []} onUploaded={(m) => navigate(`/models/${m.id}`)} />
        </Card>
        <Card title="Models" icon={Boxes} className="lg:col-span-3">
          {models.error && <Alert variant="error">{models.error}</Alert>}
          {models.loading && !models.data ? <Loading /> : (
            <Table
              rows={models.data}
              empty="No models uploaded yet."
              onRowClick={(m) => navigate(`/models/${m.id}`)}
              columns={[
                { key: 'name', label: 'Name', render: (m) => <span className="font-medium">{m.name}</span> },
                { key: 'task_type', label: 'Type', render: (m) => <span className="capitalize text-muted">{m.task_type}</span> },
                { key: 'est', label: 'Active version', render: (m) => m.active_version ? `v${m.active_version.version_number} · ${m.active_version.estimator}` : <StatusPill status="neutral" label="none" /> },
                { key: 'version_count', label: 'Versions', className: 'text-right' },
                { key: 'created_at', label: 'Uploaded', render: (m) => <span className="text-muted">{fmtDate(m.created_at)}</span> },
              ]}
            />
          )}
          <p className="mt-4 flex items-center gap-2 text-xs text-muted"><ShieldAlert className="h-3.5 w-3.5" />Supported: fitted scikit-learn classifiers and regressors (.joblib).</p>
        </Card>
      </div>
    </div>
  )
}
