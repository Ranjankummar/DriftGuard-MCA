import { CartesianGrid, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { AXIS, SERIES, num } from '../../utils/chartTheme'
import ChartTooltip from '../drift/ChartTooltip'

/** Regression only: predicted vs actual (sample of points). The dashed diagonal is a perfect prediction. */
export default function PredictedVsActualChart({ data, height = 300 }) {
  if (!data?.reference?.length) return null
  const all = [...data.reference, ...data.new]
  const lo = Math.min(...all.map((p) => Math.min(p.actual, p.predicted)))
  const hi = Math.max(...all.map((p) => Math.max(p.actual, p.predicted)))
  const domain = [Math.floor(lo), Math.ceil(hi)]

  return (
    <div>
      <div style={{ height }} role="img" aria-label="Predicted versus actual values">
        <ResponsiveContainer>
          <ScatterChart margin={{ top: 8, right: 12, left: 8, bottom: 8 }}>
            <CartesianGrid stroke={AXIS.grid} />
            <XAxis type="number" dataKey="actual" name="Actual" domain={domain} tickFormatter={num} tick={AXIS.tick} stroke={AXIS.stroke}
              label={{ value: 'Actual', position: 'insideBottom', offset: -4, fill: '#8b98b0', fontSize: 11 }} />
            <YAxis type="number" dataKey="predicted" name="Predicted" domain={domain} tickFormatter={num} tick={AXIS.tick} stroke={AXIS.stroke} width={48}
              label={{ value: 'Predicted', angle: -90, position: 'left', offset: -2, fill: '#8b98b0', fontSize: 11 }} />
            <ReferenceLine segment={[{ x: domain[0], y: domain[0] }, { x: domain[1], y: domain[1] }]} stroke="#8b98b0" strokeDasharray="4 4" />
            <Tooltip cursor={false} content={<ChartTooltip title={(d) => `actual ${num(d.actual)}`} format={(v, p) => num(p.payload.predicted)} />} />
            <Scatter name="Reference" data={data.reference} fill={SERIES.reference} fillOpacity={0.55} shape="circle" isAnimationActive={false} />
            <Scatter name="New" data={data.new} fill={SERIES.new} fillOpacity={0.55} shape="circle" isAnimationActive={false} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <ul className="mt-1 flex justify-center gap-4 text-xs text-muted">
        <li className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: SERIES.reference }} />Reference</li>
        <li className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: SERIES.new }} />New</li>
        <li className="flex items-center gap-1.5"><span className="w-4 border-t border-dashed border-muted" />Perfect prediction</li>
      </ul>
    </div>
  )
}
