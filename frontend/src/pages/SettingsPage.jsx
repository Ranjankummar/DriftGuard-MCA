import { RotateCcw, Save, Settings } from 'lucide-react'
import { useState } from 'react'
import Card from '../components/Card'
import { Alert, Button, Field, Loading, PageHeader } from '../components/ui'
import { inputCls } from '../utils/styles'
import { useToast } from '../hooks/useToast'
import useApi from '../hooks/useApi'
import { api, getErrorMessage } from '../services/api'

// [key, label, type, hint, step]
const GROUPS = [
  ['Drift detection', [
    ['alpha', 'Significance level (α)', 'number', 'Accepted chance of any false alarm across all features (after Holm). Convention: 0.05.', 0.001],
    ['correction', 'Multiple-testing correction', ['holm', 'none'], '“none” only for comparison experiments — it inflates false alarms.'],
    ['psi_moderate', 'PSI: moderate shift', 'number', 'Rule of thumb from credit scoring: 0.10.', 0.01],
    ['psi_major', 'PSI: major shift', 'number', 'Rule of thumb: 0.25. Must be larger than the moderate threshold.', 0.01],
    ['min_samples', 'Minimum values per feature', 'number', 'Fewer non-missing values → “Insufficient Data”.', 1],
    ['dataset_drift_share', 'Dataset-drift share', 'number', 'Share of drifted features that makes it “Dataset Drift”.', 0.05],
    ['multivariate_check', 'Multivariate check', 'bool', 'Domain classifier that detects changes in feature combinations.'],
    ['multivariate_auc_threshold', 'Multivariate AUC threshold', 'number', 'AUC 0.5 = indistinguishable.', 0.01],
  ]],
  ['Persistence and recommendations', [
    ['persistence_windows', 'Drift persistence (consecutive analyses)', 'number', 'How many drifting analyses in a row make drift “persistent”.', 1],
    ['investigate_when_unlabelled', 'Investigate whenever labels are missing', 'bool', 'For high-stakes models: never “Monitor” without labels.'],
    ['min_labelled_rows_for_retraining', 'Labelled rows needed to retrain (total)', 'number', 'Reference + new labelled rows.', 10],
    ['min_new_labelled_rows_for_retraining', 'Labelled NEW rows needed to retrain', 'number', '', 10],
  ]],
  ['Performance and predictions', [
    ['classification_tolerance', 'Classification tolerance (relative F1 drop)', 'number', 'A drop of at least this much is “practically large”.', 0.01],
    ['regression_tolerance', 'Regression tolerance (relative RMSE rise)', 'number', '', 0.01],
    ['min_labelled_rows', 'Minimum labelled rows to judge performance', 'number', '', 1],
    ['low_confidence_threshold', 'Low-confidence threshold', 'number', 'Predictions below this probability count as low confidence.', 0.05],
  ]],
]

export default function SettingsPage() {
  const toast = useToast()
  const { data, error, loading, reload } = useApi(() => api.settings.get(), [])
  const [edits, setEdits] = useState({})
  const [busy, setBusy] = useState(false)
  const [saveError, setSaveError] = useState(null)

  if (error) return <Alert variant="error">{error}</Alert>
  if (loading && !data) return <Loading />
  const values = { ...data.values, ...edits }
  const changed = Object.keys(edits).length > 0

  const save = async () => {
    setBusy(true); setSaveError(null)
    try { await api.settings.update(values); toast('Settings saved. They apply to new analyses.'); setEdits({}); reload() }
    catch (e) { setSaveError(getErrorMessage(e)) } finally { setBusy(false) }
  }
  const reset = async () => {
    setBusy(true)
    try { await api.settings.reset(); toast('Settings reset to defaults.'); setEdits({}); reload() }
    catch (e) { setSaveError(getErrorMessage(e)) } finally { setBusy(false) }
  }
  const set = (k, v) => setEdits((e) => ({ ...e, [k]: v }))

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <PageHeader title="Settings" description="Default thresholds for new analyses. They are documented conventions, not laws — results depend on them, so every report records the values used."
        actions={<>
          <Button variant="secondary" busy={busy} onClick={reset}><RotateCcw className="h-4 w-4" />Reset to defaults</Button>
          <Button busy={busy} disabled={!changed} onClick={save}><Save className="h-4 w-4" />Save</Button>
        </>} />
      {saveError && <Alert variant="error" title="Not saved">{saveError}</Alert>}
      {GROUPS.map(([title, fields]) => (
        <Card key={title} title={title} icon={Settings}>
          <div className="grid gap-5 md:grid-cols-2">
            {fields.map(([key, label, type, hint, step]) => {
              const isDefault = values[key] === data.defaults[key]
              const fullHint = `${hint ?? ''}${isDefault ? '' : ` (default ${data.defaults[key]})`}`.trim()
              if (type === 'bool') {
                return (
                  <label key={key} className="flex items-start gap-2 text-sm">
                    <input type="checkbox" className="mt-1" checked={!!values[key]} onChange={(e) => set(key, e.target.checked)} />
                    <span>{label}<span className="block text-xs text-muted">{fullHint}</span></span>
                  </label>
                )
              }
              return (
                <Field key={key} label={label} hint={fullHint}>
                  {Array.isArray(type)
                    ? <select className={inputCls} value={values[key]} onChange={(e) => set(key, e.target.value)}>{type.map((o) => <option key={o}>{o}</option>)}</select>
                    : <input type="number" step={step} className={inputCls} value={values[key]} onChange={(e) => set(key, e.target.value === '' ? '' : Number(e.target.value))} />}
                </Field>
              )
            })}
          </div>
        </Card>
      ))}
    </div>
  )
}
