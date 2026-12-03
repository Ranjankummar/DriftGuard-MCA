import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AXIS, STATUS_COLORS, num } from '../../utils/chartTheme'
import ChartTooltip from './ChartTooltip'

/**
 * PSI per feature, coloured by drift status, with the PSI threshold lines.
 * `chart` is DatasetDriftResult.chart: { features: [{feature, psi, adjusted_p_value, status}], thresholds }
 * Colour is never the only cue: the status name is in the legend and the tooltip.
 */
export default function FeatureDriftChart({ chart }) {
  const rows = (chart?.features ?? []).map((f) => ({ ...f, psi: f.psi ?? 0, fill: STATUS_COLORS[f.status] }))
  if (!rows.length) return <p className="text-sm text-muted">No features analysed.</p>
  const { psi_moderate: mod = 0.1, psi_major: maj = 0.25 } = chart.thresholds ?? {}
  const max = Math.max(maj * 1.2, ...rows.map((r) => r.psi))
  const statuses = [...new Set(rows.map((r) => r.status))]
  // When the two threshold lines sit close together on a wide scale, one combined label avoids overlap.
  const crowded = (maj - mod) / max < 0.15
  const lbl = (value) => ({ value, fill: '#8b98b0', fontSize: 10, position: 'top' })

  return (
    <div>
      <div style={{ height: Math.max(170, rows.length * 34 + 56) }} role="img" aria-label="Population Stability Index by feature">
        <ResponsiveContainer>
          <BarChart data={rows} layout="vertical" barCategoryGap="30%" margin={{ top: 20, right: 24, left: 8, bottom: 4 }}>
            <CartesianGrid horizontal={false} stroke={AXIS.grid} />
            <XAxis type="number" domain={[0, Number(max.toFixed(2))]} tickFormatter={num} tick={AXIS.tick} stroke={AXIS.stroke} tickLine={false} />
            <YAxis type="category" dataKey="feature" tick={{ ...AXIS.tick, fill: '#e2e8f0' }} stroke={AXIS.stroke} tickLine={false} width={120} />
            <ReferenceLine x={mod} stroke="#8b98b0" strokeDasharray="4 4" label={crowded ? undefined : lbl(`moderate ${mod}`)} />
            <ReferenceLine x={maj} stroke="#8b98b0" strokeDasharray="4 4" label={lbl(crowded ? `PSI ${mod} / ${maj}` : `major ${maj}`)} />
            <Tooltip
              cursor={{ fill: '#ffffff0d' }}
              content={
                <ChartTooltip
                  title={(d) => `${d.feature} — ${d.status}`}
                  format={(v, p) => `${v.toFixed(3)}${p.payload.adjusted_p_value != null ? `  (adj. p ${p.payload.adjusted_p_value < 0.001 ? '< 0.001' : p.payload.adjusted_p_value.toFixed(3)})` : ''}`}
                />
              }
            />
            <Bar name="PSI" dataKey="psi" radius={[0, 4, 4, 0]} isAnimationActive={false}>
              {rows.map((r) => <Cell key={r.feature} fill={r.fill} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <ul className="mt-2 flex flex-wrap gap-4 text-xs text-muted">
        {statuses.map((s) => (
          <li key={s} className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm" style={{ background: STATUS_COLORS[s] }} />
            {s}
          </li>
        ))}
      </ul>
    </div>
  )
}
