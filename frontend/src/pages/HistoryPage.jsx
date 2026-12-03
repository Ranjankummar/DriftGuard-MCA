import { Download, FileJson, FileText, History } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import Card from '../components/Card'
import { Alert, Button, Loading, PageHeader, Table } from '../components/ui'
import { useToast } from '../hooks/useToast'
import StatusPill from '../components/ui/StatusPill'
import useApi from '../hooks/useApi'
import { api, downloadBlob, downloadJson, getErrorMessage } from '../services/api'
import { fmtDate, shortId } from '../utils/format'

const PAGE = 20

export default function HistoryPage() {
  const navigate = useNavigate()
  const toast = useToast()
  const [modelId, setModelId] = useState('')
  const [status, setStatus] = useState('')
  const [page, setPage] = useState(0)
  const models = useApi(() => api.models.list(), [])
  const list = useApi(() => api.analyses.list({ model_id: modelId || undefined, status: status || undefined, limit: PAGE, offset: page * PAGE }),
    [modelId, status, page])
  const pages = list.data ? Math.max(1, Math.ceil(list.data.total / PAGE)) : 1

  const report = async (e, id) => {
    e.stopPropagation()
    try { downloadJson(await api.analyses.report(id), `driftguard_report_${shortId(id)}.json`) } catch (err) { toast(getErrorMessage(err), 'error') }
  }
  const reportPdf = async (e, id) => {
    e.stopPropagation()
    toast('Preparing PDF report…')
    try { downloadBlob(await api.analyses.reportPdf(id), `driftguard_report_${shortId(id)}.pdf`) } catch (err) { toast(getErrorMessage(err), 'error') }
  }
  const select = 'rounded-md border border-line bg-canvas/60 px-2 py-1.5 text-sm'

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <PageHeader title="Analysis History" description="Every analysis is stored, including ones that failed validation." />
      <Card title="Analyses" icon={History}
        action={
          <div className="flex flex-wrap gap-2">
            <select className={select} value={modelId} onChange={(e) => { setModelId(e.target.value); setPage(0) }} aria-label="Filter by model">
              <option value="">All models</option>
              {(models.data ?? []).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
            </select>
            <select className={select} value={status} onChange={(e) => { setStatus(e.target.value); setPage(0) }} aria-label="Filter by status">
              <option value="">All statuses</option><option value="completed">Completed</option><option value="invalid">Invalid</option><option value="failed">Failed</option>
            </select>
          </div>
        }>
        {list.error && <Alert variant="error">{list.error}</Alert>}
        {list.loading && !list.data ? <Loading /> : (
          <>
            <Table rows={list.data?.items} empty="No analyses match these filters." onRowClick={(a) => navigate(`/analyses/${a.id}`)}
              columns={[
                { key: 'created_at', label: 'Date', render: (a) => <span className="whitespace-nowrap text-muted">{fmtDate(a.created_at)}</span> },
                { key: 'model_name', label: 'Model' },
                { key: 'target', label: 'Labels', render: (a) => a.labels_available ? <span className="font-mono text-xs">{a.target}</span> : <span className="text-muted">none</span> },
                { key: 'drift_status', label: 'Drift', render: (a) => <StatusPill status={a.drift_status ?? a.status} /> },
                { key: 'performance_status', label: 'Performance', render: (a) => <StatusPill status={a.performance_status} /> },
                { key: 'recommendation', label: 'Recommendation', render: (a) => <StatusPill status={a.recommendation} /> },
                { key: 'priority', label: 'Priority', render: (a) => <StatusPill status={a.priority} /> },
                {
                  key: 'dl', label: 'Downloads', render: (a) => (
                    <div className="flex gap-1" onClick={(e) => e.stopPropagation()}>
                      <Button variant="ghost" onClick={(e) => reportPdf(e, a.id)} title="Report (PDF)" aria-label="Download report as PDF"><FileText className="h-4 w-4" /></Button>
                      <Button variant="ghost" onClick={(e) => report(e, a.id)} title="Report (JSON)" aria-label="Download report as JSON"><FileJson className="h-4 w-4" /></Button>
                      {a.status === 'completed' && <a href={api.analyses.predictionsUrl(a.id)} download title="Predictions CSV" className="inline-flex items-center px-2 text-muted hover:text-ink"><Download className="h-4 w-4" /></a>}
                    </div>
                  ),
                },
              ]} />
            <div className="mt-4 flex items-center justify-between text-sm text-muted">
              <span>{list.data?.total ?? 0} analyses</span>
              <div className="flex items-center gap-2">
                <Button variant="secondary" disabled={page === 0} onClick={() => setPage((p) => p - 1)}>Previous</Button>
                <span>Page {page + 1} of {pages}</span>
                <Button variant="secondary" disabled={page + 1 >= pages} onClick={() => setPage((p) => p + 1)}>Next</Button>
              </div>
            </div>
          </>
        )}
      </Card>
    </div>
  )
}
