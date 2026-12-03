import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AXIS, SERIES, num } from '../../utils/chartTheme'
import ChartTooltip from '../drift/ChartTooltip'

const LABELS = {
  accuracy: 'Accuracy', balanced_accuracy: 'Balanced acc.', precision: 'Precision', recall: 'Recall',
  f1: 'F1 (macro)', roc_auc: 'ROC-AUC', mae: 'MAE', rmse: 'RMSE', r2: 'R²',
}

/**
 * Reference vs new metric values. Metrics on different scales are never mixed on one axis:
 * 0–1 scores share one chart; error metrics in target units (MAE, RMSE) get their own.
 */
export default function MetricComparisonChart({ metrics, height = 220 }) {
  if (!metrics?.length) return null
  const unit = metrics.filter((m) => ['mae', 'rmse'].includes(m.metric))
  const scores = metrics.filter((m) => !['mae', 'rmse'].includes(m.metric))
  const groups = [
    scores.length && { key: 'scores', rows: scores, domain: [0, 1], title: 'Scores (higher is better)' },
    unit.length && { key: 'errors', rows: unit, domain: [0, 'auto'], title: 'Errors in target units (lower is better)' },
  ].filter(Boolean)

  return (
    <div className={`grid gap-4 ${groups.length > 1 ? 'md:grid-cols-[2fr_1fr]' : ''}`}>
      {groups.map((g) => (
        <div key={g.key}>
          <p className="mb-1 text-xs text-muted">{g.title}</p>
          <div style={{ height }}>
            <ResponsiveContainer>
              <BarChart data={g.rows.map((r) => ({ ...r, label: LABELS[r.metric] ?? r.metric }))} barGap={2} barCategoryGap="25%" maxBarSize={44} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                <CartesianGrid vertical={false} stroke={AXIS.grid} />
                <XAxis dataKey="label" tick={AXIS.tick} stroke={AXIS.stroke} tickLine={false} interval={0} />
                <YAxis domain={g.domain} tickFormatter={num} tick={AXIS.tick} stroke={AXIS.stroke} tickLine={false} axisLine={false} width={44} />
                <Tooltip cursor={{ fill: '#ffffff0d' }} content={<ChartTooltip format={(v) => v.toFixed(4)} />} />
                <Bar name="Reference" dataKey="reference" fill={SERIES.reference} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar name="New" dataKey="new" fill={SERIES.new} radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      ))}
      <ul className="flex justify-center gap-4 text-xs text-muted md:col-span-full">
        <li className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: SERIES.reference }} />Reference</li>
        <li className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: SERIES.new }} />New</li>
      </ul>
    </div>
  )
}
