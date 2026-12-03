import { Database, Upload } from 'lucide-react'
import { useState } from 'react'
import Card from '../components/Card'
import ValidationIssues from '../components/ValidationIssues'
import { Alert, Button, Field, FileInput, Loading, PageHeader, Table } from '../components/ui'
import { inputCls } from '../utils/styles'
import { useToast } from '../hooks/useToast'
import StatusPill from '../components/ui/StatusPill'
import useApi from '../hooks/useApi'
import { api, getErrorMessage } from '../services/api'
import { fmtBytes, fmtDate } from '../utils/format'

function UploadDatasetForm({ models, onUploaded }) {
  const toast = useToast()
  const [kind, setKind] = useState('reference')
  const [file, setFile] = useState(null)
  const [name, setName] = useState('')
  const [modelId, setModelId] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  const submit = async (e) => {
    e.preventDefault()
    setBusy(true); setError(null)
    const sent = file
    try {
      const ds = await api.datasets.upload(kind, { file: sent, name, modelId: kind === 'reference' ? modelId : undefined })
      toast(`${kind === 'reference' ? 'Reference' : 'New'} dataset uploaded (${ds.n_rows} rows).`, ds.validation_status === 'invalid' ? 'warning' : 'success')
      setFile((f) => (f === sent ? null : f))   // keep a file chosen while uploading
      setName('')
      onUploaded(ds)
    } catch (err) { setError(getErrorMessage(err)) } finally { setBusy(false) }
  }

  return (
    <form onSubmit={submit} className="space-y-4">
      <fieldset className="grid grid-cols-2 gap-2" aria-label="Dataset type">
        {[['reference', 'Reference', 'What the model was built on'], ['new', 'New', 'Recent data to analyse']].map(([k, l, d]) => (
          <label key={k} className={`cursor-pointer rounded-lg border p-3 text-sm ${kind === k ? 'border-accent bg-accent/5' : 'border-line'}`}>
            <input type="radio" name="kind" value={k} checked={kind === k} onChange={() => setKind(k)} className="sr-only" />
            <span className="font-medium">{l}</span><span className="block text-xs text-muted">{d}</span>
          </label>
        ))}
      </fieldset>
      <FileInput accept=".csv" file={file} onChange={setFile} label="Choose a CSV file" disabled={busy} />
      <Field label="Display name (optional)"><input className={inputCls} value={name} onChange={(e) => setName(e.target.value)} maxLength={200} /></Field>
      {kind === 'reference' && (
        <Field label="Link to model (optional)">
          <select className={inputCls} value={modelId} onChange={(e) => setModelId(e.target.value)}>
            <option value="">— none —</option>
            {models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          </select>
        </Field>
      )}
      {kind === 'new' && <p className="text-xs text-muted">If this file contains the actual outcomes (labels), you choose that column when running the analysis.</p>}
      {error && <Alert variant="error" title="Upload rejected">{error}</Alert>}
      <Button type="submit" busy={busy} disabled={!file}><Upload className="h-4 w-4" />Upload dataset</Button>
    </form>
  )
}

export default function DatasetsPage() {
  const [kind, setKind] = useState('')
  const [selected, setSelected] = useState(null)
  const list = useApi(() => api.datasets.list(kind ? { kind } : {}), [kind])
  const models = useApi(() => api.models.list(), [])
  const detail = useApi(() => (selected ? api.datasets.get(selected) : Promise.resolve(null)), [selected])

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <PageHeader title="Dataset Management" description="Upload reference and new datasets (CSV). Every file is validated on upload; problems are listed, never silently fixed." />
      <div className="grid gap-6 lg:grid-cols-5">
        <Card title="Upload a dataset" icon={Upload} className="lg:col-span-2">
          <UploadDatasetForm models={models.data ?? []} onUploaded={(ds) => { list.reload(); setSelected(ds.id) }} />
        </Card>
        <Card title="Datasets" icon={Database} className="lg:col-span-3"
          action={
            <select className="rounded-md border border-line bg-canvas/60 px-2 py-1 text-xs" value={kind} onChange={(e) => setKind(e.target.value)} aria-label="Filter by type">
              <option value="">All</option><option value="reference">Reference</option><option value="new">New</option>
            </select>
          }>
          {list.error && <Alert variant="error">{list.error}</Alert>}
          {list.loading && !list.data ? <Loading /> : (
            <Table rows={list.data} empty="No datasets uploaded yet." onRowClick={(d) => setSelected(d.id)}
              columns={[
                { key: 'name', label: 'Name', render: (d) => <span className={`font-medium ${selected === d.id ? 'text-accent' : ''}`}>{d.name}</span> },
                { key: 'kind', label: 'Type', render: (d) => <span className="capitalize text-muted">{d.kind}</span> },
                { key: 'n_rows', label: 'Rows', className: 'text-right' },
                { key: 'n_columns', label: 'Cols', className: 'text-right' },
                { key: 'validation_status', label: 'Validation', render: (d) => <StatusPill status={d.validation_status} /> },
                { key: 'created_at', label: 'Uploaded', render: (d) => <span className="text-muted">{fmtDate(d.created_at)}</span> },
              ]} />
          )}
        </Card>
      </div>

      {selected && detail.data && (
        <Card title={`${detail.data.name} — details`} icon={Database}>
          <div className="grid gap-6 lg:grid-cols-2">
            <div>
              <p className="text-sm text-muted">{detail.data.n_rows} rows · {detail.data.n_columns} columns · {fmtBytes(detail.data.size_bytes)} · file {detail.data.original_filename}</p>
              <table className="mt-3 w-full text-sm">
                <thead className="text-xs text-muted"><tr><th className="py-1 text-left font-medium">Column</th><th className="py-1 text-left font-medium">Type (for drift tests)</th></tr></thead>
                <tbody>
                  {detail.data.columns.map((c) => (
                    <tr key={c} className="border-t border-line/60"><td className="py-1.5 font-mono text-xs">{c}</td><td className="py-1.5 capitalize text-muted">{detail.data.column_types[c]}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div>
              <div className="mb-3 flex items-center gap-2 text-sm"><span className="text-muted">Validation:</span><StatusPill status={detail.data.validation_status} /></div>
              <ValidationIssues report={detail.data.validation} />
            </div>
          </div>
        </Card>
      )}
    </div>
  )
}
