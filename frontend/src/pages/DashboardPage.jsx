import { Boxes, FileSearch, RefreshCw, Server } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'
import Card from '../components/Card'
import StatusBadge from '../components/StatusBadge'
import { Alert, Button, EmptyState, Loading, PageHeader, StatTile, Table } from '../components/ui'
import StatusPill from '../components/ui/StatusPill'
import useApi from '../hooks/useApi'
import useHealth from '../hooks/useHealth'
import { api } from '../services/api'
import { fmtDate } from '../utils/format'

const RECS = ['Monitor', 'Investigate', 'Retraining Recommended']

export default function DashboardPage() {
  const navigate = useNavigate()
  const health = useHealth()
  const { data, error, loading, reload } = useApi(() => api.dashboard(), [])

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <PageHeader
        title="Dashboard"
        description="Monitoring overview. Every number comes from the DriftGuard database."
        actions={<Link to="/analysis/new"><Button><FileSearch className="h-4 w-4" />New analysis</Button></Link>}
      />
      {error && <Alert variant="error">{error} <button type="button" className="underline" onClick={reload}>Retry</button></Alert>}
      {loading && !data && <Loading />}

      {data && data.total_models === 0 && (
        <EmptyState icon={Boxes} title="No models yet"
          action={<Link to="/models"><Button>Upload a model</Button></Link>}>
          Upload a trained scikit-learn model and its reference dataset to start monitoring. Sample files are in
          <code className="mx-1 rounded bg-surface-2 px-1">data/sample/</code>.
        </EmptyState>
      )}

      {data && (
        <>
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
            <StatTile label="Monitored models" value={data.total_models} />
            <StatTile label="Analyses" value={data.total_analyses} hint={`${data.completed_analyses} completed`} />
            <StatTile label="Drift alerts" value={data.drift_alerts} tone={data.drift_alerts ? 'warn' : undefined}
              hint="completed analyses with dataset or partial drift" />
            <StatTile label="Retraining recommended" value={data.retraining_recommendations}
              tone={data.retraining_recommendations ? 'bad' : undefined} />
            <StatTile label="Candidates awaiting approval" value={data.pending_candidates}
              tone={data.pending_candidates ? 'warn' : undefined} />
          </div>

          <div className="grid gap-6 lg:grid-cols-3">
            <Card title="Recent analyses" icon={FileSearch} className="lg:col-span-2"
              action={<Link to="/history" className="text-xs text-accent hover:underline">View all</Link>}>
              <Table
                rows={data.recent_analyses}
                empty="No analyses yet."
                onRowClick={(r) => navigate(`/analyses/${r.id}`)}
                columns={[
                  { key: 'model_name', label: 'Model' },
                  { key: 'created_at', label: 'Date', render: (r) => <span className="text-muted">{fmtDate(r.created_at)}</span> },
                  { key: 'drift_status', label: 'Drift', render: (r) => <StatusPill status={r.drift_status ?? r.status} /> },
                  { key: 'recommendation', label: 'Recommendation', render: (r) => <StatusPill status={r.recommendation} /> },
                ]}
              />
            </Card>

            <div className="space-y-6">
              <Card title="Monitoring summary" icon={RefreshCw}>
                <ul className="space-y-3">
                  {RECS.map((r) => {
                    const n = data.recommendation_counts[r] ?? 0
                    const share = data.completed_analyses ? n / data.completed_analyses : 0
                    return (
                      <li key={r}>
                        <div className="flex items-center justify-between text-sm">
                          <StatusPill status={r} />
                          <span className="font-mono">{n}</span>
                        </div>
                        <div className="mt-1.5 h-1.5 rounded-full bg-surface-2" aria-hidden>
                          <div className="h-1.5 rounded-full bg-muted" style={{ width: `${share * 100}%` }} />
                        </div>
                      </li>
                    )
                  })}
                </ul>
                <p className="mt-3 text-xs text-muted">Share of completed analyses by recommendation.</p>
              </Card>

              <Card title="Backend" icon={Server}>
                <div className="flex items-center justify-between text-sm">
                  <span className="text-muted">API</span>
                  <StatusBadge status={health.error ? 'offline' : health.data?.status ?? 'loading'} />
                </div>
                <div className="mt-2 flex items-center justify-between text-sm">
                  <span className="text-muted">Database</span>
                  <StatusBadge status={health.data?.components.database ?? (health.error ? 'error' : 'loading')}
                    label={health.data?.components.database === 'ok' ? 'Connected' : undefined} />
                </div>
                <p className="mt-2 text-xs text-muted">scikit-learn {health.data?.library_versions['scikit-learn'] ?? '—'} · API v{health.data?.version ?? '—'}</p>
              </Card>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
