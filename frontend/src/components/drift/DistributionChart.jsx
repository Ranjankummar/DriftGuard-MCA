import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AXIS, SERIES, num, pct } from '../../utils/chartTheme'
import ChartTooltip from './ChartTooltip'

/**
 * Reference vs new distribution for one feature.
 * `chart` is the backend's FeatureDriftResult.chart:
 *   numeric     -> { type: 'histogram', bins: [{label, x0, x1, reference, new}] }
 *   categorical -> { type: 'bar', categories: [{category, reference, new}] }
 * Values are shares (0..1) so datasets of different sizes are comparable.
 */
export default function DistributionChart({ chart, height = 240 }) {
  if (!chart?.type) return <p className="text-sm text-muted">No distribution data.</p>
  const isHist = chart.type === 'histogram'
  const data = isHist ? chart.bins.map((b) => ({ ...b, mid: (b.x0 + b.x1) / 2 })) : chart.categories
  const xKey = isHist ? 'mid' : 'category'
  const fmtRange = (d) => (isHist ? `${num(d.x0)} – ${num(d.x1)}` : d.category)

  return (
    <div>
    <div style={{ height }} role="img" aria-label="Reference versus new distribution">
      <ResponsiveContainer>
        <BarChart data={data} barGap={2} barCategoryGap={isHist ? '12%' : '28%'} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke={AXIS.grid} />
          <XAxis dataKey={xKey} tickFormatter={isHist ? num : undefined} tick={AXIS.tick} stroke={AXIS.stroke} tickLine={false} interval="preserveStartEnd" minTickGap={16} />
          <YAxis tickFormatter={pct} tick={AXIS.tick} stroke={AXIS.stroke} tickLine={false} axisLine={false} width={48} />
          <Tooltip cursor={{ fill: '#ffffff0d' }} content={<ChartTooltip title={fmtRange} format={pct} />} />
          <Bar name="Reference" dataKey="reference" fill={SERIES.reference} radius={[4, 4, 0, 0]} isAnimationActive={false} />
          <Bar name="New" dataKey="new" fill={SERIES.new} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
      <ul className="mt-1 flex justify-center gap-4 text-xs text-muted">
        <li className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: SERIES.reference }} />Reference</li>
        <li className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: SERIES.new }} />New</li>
      </ul>
    </div>
  )
}
