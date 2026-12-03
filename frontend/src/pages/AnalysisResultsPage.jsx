import { ArrowLeft, BarChart3, ChevronDown, Download, FileJson, FileText, Gauge, ListChecks, RefreshCw, Sigma } from 'lucide-react'
import { Fragment, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import Card from '../components/Card'
import DistributionChart from '../components/drift/DistributionChart'
import FeatureDriftChart from '../components/drift/FeatureDriftChart'
import ConfusionMatrix from '../components/performance/ConfusionMatrix'
import MetricComparisonChart from '../components/performance/MetricComparisonChart'
import PredictedVsActualChart from '../components/performance/PredictedVsActualChart'
import RecommendationCard from '../components/recommendation/RecommendationCard'
import ValidationIssues from '../components/ValidationIssues'
import { Alert, Button, Loading, PageHeader, StatTile } from '../components/ui'
import { useToast } from '../hooks/useToast'
import StatusPill from '../components/ui/StatusPill'
import useApi from '../hooks/useApi'
import { api, downloadBlob, downloadJson, getErrorMessage } from '../services/api'
import { fmtDate, fmtNum, fmtP, fmtPct, shortId } from '../utils/format'

const TEST_SHORT = { 'Kolmogorov-Smirnov': 'KS', 'Chi-square': 'χ²' }

function FeatureTable({ features }) {
  const [open, setOpen] = useState(null)
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead className="text-xs text-muted">
          <tr>{['Feature', 'Type', 'Test', 'Statistic', 'p-value', 'Adjusted p', 'PSI', 'Status', ''].map((h) => <th key={h} className="whitespace-nowrap px-3 py-2 font-medium">{h}</th>)}</tr>
        </thead>
        <tbody>
          {features.map((f) => (
            <Fragment key={f.feature}>
              <tr className="cursor-pointer border-t border-line/60 hover:bg-surface-2" onClick={() => setOpen(open === f.feature ? null : f.feature)}>
                <td className="px-3 py-2 font-mono text-xs">{f.feature}</td>
                <td className="px-3 py-2 capitalize text-muted">{f.feature_type}</td>
                <td className="px-3 py-2 text-muted" title={f.test}>{TEST_SHORT[f.test] ?? f.test}</td>
                <td className="whitespace-nowrap px-3 py-2 font-mono">{fmtNum(f.statistic, 3)}</td>
                <td className="whitespace-nowrap px-3 py-2 font-mono">{fmtP(f.p_value)}</td>
                <td className="whitespace-nowrap px-3 py-2 font-mono">{fmtP(f.adjusted_p_value)}</td>
                <td className="whitespace-nowrap px-3 py-2 font-mono">{fmtNum(f.psi, 3)}</td>
                <td className="px-3 py-2"><StatusPill status={f.status} /></td>
                <td className="px-3 py-2"><ChevronDown className={`h-4 w-4 text-muted transition-transform ${open === f.feature ? 'rotate-180' : ''}`} aria-label="details" /></td>
              </tr>
              {open === f.feature && (
                <tr className="bg-canvas/40">
                  <td colSpan={9} className="px-3 py-4">
                    <div className="grid gap-4 lg:grid-cols-2">
                      <DistributionChart chart={f.chart} height={220} />
                      <div className="space-y-2 text-sm">
                        <p>{f.explanation}</p>
                        {f.notes?.map((n) => <p key={n} className="text-xs text-muted">Note: {n}</p>)}
                        <p className="text-xs text-muted">Values analysed: {f.n_reference} reference, {f.n_new} new · missing {fmtPct(f.missing_rate_reference)} → {fmtPct(f.missing_rate_new)}</p>
                      </div>
                    </div>
                  </td>
                </tr>
              )}
            </Fragment>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-muted">KS = Kolmogorov–Smirnov test (numeric), χ² = Chi-square test (categorical). Click a feature to see its distribution. “Drift Detected” requires both a significant Holm-adjusted p-value and PSI ≥ the moderate threshold.</p>
    </div>
  )
}

export default function AnalysisResultsPage() {
  const { id } = useParams()
  const toast = useToast()
  const { data: a, error, loading } = useApi(() => api.analyses.get(id), [id])
  const [dl, setDl] = useState(null)        // 'pdf' | 'json' while downloading

  if (error) return <Alert variant="error">{error}</Alert>
  if (loading && !a) return <Loading label="Loading analysis…" />
  const r = a.result ?? {}
  const { drift, predictions: pred, performance: perf, recommendation: rec } = r

  const downloadReport = async (kind) => {
    setDl(kind)
    try {
      if (kind === 'pdf') downloadBlob(await api.analyses.reportPdf(a.id), `driftguard_report_${shortId(a.id)}.pdf`)
      else downloadJson(await api.analyses.report(a.id), `driftguard_report_${shortId(a.id)}.json`)
    } catch (e) { toast(getErrorMessage(e), 'error') } finally { setDl(null) }
  }

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <Link to="/history" className="inline-flex items-center gap-1 text-sm text-muted hover:text-ink"><ArrowLeft className="h-4 w-4" />History</Link>
      <PageHeader
        title={`Analysis ${shortId(a.id)}`}
        description={<>Model <Link to={`/models/${a.model_id}`} className="text-accent hover:underline">{a.model_name}</Link> · {fmtDate(a.created_at)} · {a.duration_seconds}s · target: {a.target ?? 'none (no labels)'}</>}
        actions={<>
          <Button variant="secondary" busy={dl === 'pdf'} disabled={!!dl} onClick={() => downloadReport('pdf')}><FileText className="h-4 w-4" />Report (PDF)</Button>
          <Button variant="secondary" busy={dl === 'json'} disabled={!!dl} onClick={() => downloadReport('json')}><FileJson className="h-4 w-4" />Report (JSON)</Button>
          {a.status === 'completed' && <a href={api.analyses.predictionsUrl(a.id)} download><Button variant="secondary"><Download className="h-4 w-4" />Predictions CSV</Button></a>}
          {a.status === 'completed' && a.labels_available && (
            <Link to={`/retraining?analysis=${a.id}`}><Button variant={a.recommendation === 'Retraining Recommended' ? 'primary' : 'secondary'}><RefreshCw className="h-4 w-4" />Retraining Center</Button></Link>
          )}
        </>}
      />

      {a.status !== 'completed' && (
        <Card title="The analysis did not complete" icon={ListChecks}>
          <Alert variant="error" title={a.status === 'invalid' ? 'Inputs failed validation' : 'Analysis failed'}>
            {a.status === 'invalid' ? 'Fix the errors listed below (for example by choosing a dataset that matches the model), then run a new analysis.' : a.error_message}
          </Alert>
          {r.validation && <div className="mt-4"><ValidationIssues sections={r.validation.sections} hideInfo /></div>}
        </Card>
      )}

      {a.status === 'completed' && (
        <>
          <RecommendationCard rec={rec} />

          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <StatTile label="Input drift" value={<StatusPill status={drift.status} size="lg" />} hint={`${drift.n_drifted} of ${drift.n_tested} features drifted`} />
            <StatTile label="Prediction shift" value={<StatusPill status={pred.status} size="lg" />} hint={`${pred.anomalies.length} anomaly signal(s)`} />
            <StatTile label="Performance" value={<StatusPill status={perf.status} size="lg" />} hint={perf.labels_available ? `primary metric: ${perf.primary_metric?.toUpperCase()}` : 'no labels supplied'} />
            <StatTile label="Multivariate check (AUC)" value={drift.multivariate.performed ? fmtNum(drift.multivariate.auc, 3) : '—'}
              hint={drift.multivariate.performed ? (drift.multivariate.distinguishable ? 'datasets distinguishable' : '0.5 = indistinguishable') : 'not performed'} />
          </div>

          <Card title="Data drift" icon={BarChart3}>
            <p className="text-sm">{drift.explanation}</p>
            <div className="mt-4 max-w-3xl"><FeatureDriftChart chart={drift.chart} /></div>
            <div className="mt-6"><FeatureTable features={drift.features} /></div>
            {drift.multivariate.performed && <p className="mt-4 text-xs text-muted">{drift.multivariate.explanation}</p>}
          </Card>

          <Card title="Predictions" icon={Sigma}>
            <p className="text-sm">{pred.explanation}</p>
            {pred.anomalies.map((x) => <div key={x.code} className="mt-3"><Alert variant="warning" title={x.code.replaceAll('_', ' ')}>{x.message}</Alert></div>)}
            <div className="mt-4 grid gap-6 lg:grid-cols-2">
              {Object.entries(pred.charts).map(([name, chart]) => (
                <div key={name}>
                  <p className="mb-1 text-xs font-medium text-muted">{name.replaceAll('_', ' ')} — reference vs new ({pred.tests.find((t) => t.feature === name)?.status})</p>
                  <DistributionChart chart={chart} height={220} />
                </div>
              ))}
            </div>
            <p className="mt-3 text-xs text-muted">{pred.limitations[0]}</p>
          </Card>

          <Card title="Performance" icon={Gauge}>
            <p className="text-sm">{perf.explanation}</p>
            {!perf.labels_available && <div className="mt-3"><Alert variant="info" title="No labels — performance not calculated">Upload a new dataset that includes the actual outcomes and choose it as the target to measure accuracy.</Alert></div>}
            {perf.comparison.length > 0 && (
              <div className="mt-4 space-y-6">
                <MetricComparisonChart metrics={perf.charts.metrics} />
                {perf.degradation_test && (
                  <p className="text-xs text-muted">
                    Bootstrap ({perf.degradation_test.iterations}×): change in {perf.degradation_test.metric.toUpperCase()} {fmtNum(perf.degradation_test.observed_change)},
                    95% CI [{fmtNum(perf.degradation_test.ci_low)}, {fmtNum(perf.degradation_test.ci_high)}] · tolerance {fmtPct(perf.degradation_test.tolerance, 0)}
                  </p>
                )}
                {perf.charts.confusion_new && (
                  <div className="grid gap-6 md:grid-cols-2">
                    <ConfusionMatrix title="Reference" data={perf.charts.confusion_reference} />
                    <ConfusionMatrix title="New" data={perf.charts.confusion_new} />
                  </div>
                )}
                {perf.charts.predicted_vs_actual && <PredictedVsActualChart data={perf.charts.predicted_vs_actual} />}
              </div>
            )}
            {[...perf.indicators, ...perf.limitations].length > 0 && (
              <ul className="mt-4 space-y-1 text-sm">
                {perf.indicators.map((x) => <li key={x} className="text-warn">• {x}</li>)}
                {perf.limitations.map((x) => <li key={x} className="text-muted">• {x}</li>)}
              </ul>
            )}
          </Card>

          <details className="rounded-xl border border-line bg-surface p-5">
            <summary className="cursor-pointer text-sm font-semibold">Validation warnings and settings used</summary>
            <div className="mt-4 grid gap-6 lg:grid-cols-2">
              <ValidationIssues sections={r.validation.sections} hideInfo />
              <pre className="overflow-x-auto rounded-md bg-canvas/60 p-3 text-xs text-muted">{JSON.stringify(a.config, null, 2)}</pre>
            </div>
          </details>
        </>
      )}
    </div>
  )
}
