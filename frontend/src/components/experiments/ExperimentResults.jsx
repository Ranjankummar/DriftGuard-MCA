import { useMemo, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AXIS, num } from '../../utils/chartTheme'
import { inputCls } from '../../utils/styles'
import ChartTooltip from '../drift/ChartTooltip'
import { STRATEGY_STYLE } from '../../utils/strategyStyle'


const ci = (x, d = 3) => {
  if (!x || x.mean === null || x.mean === undefined) return '—'
  return x.std === null || x.std === undefined ? x.mean.toFixed(d) : `${x.mean.toFixed(d)} ± ${x.std.toFixed(d)}`
}
const signed = (v, d) => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`
const interval = (x, d) => (x.ci_low === null || x.ci_low === undefined ? `${signed(x.mean, d)} (no CI)` : `${signed(x.mean, d)} [${x.ci_low.toFixed(d)}, ${x.ci_high.toFixed(d)}]`)
const pct = (x) => (x === null || x === undefined ? '—' : `${Math.round(x * 100)}%`)

function Legend({ rows }) {
  return (
    <ul className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted">
      {rows.map((r) => (
        <li key={r.strategy} className="flex items-center gap-2">
          <svg width="22" height="8" aria-hidden><line x1="0" y1="4" x2="22" y2="4" stroke={STRATEGY_STYLE[r.strategy]?.color} strokeWidth="2" strokeDasharray={STRATEGY_STYLE[r.strategy]?.dash} /></svg>
          {r.strategy_name}
        </li>
      ))}
    </ul>
  )
}

/** Viewer for one experiment's results: { experiment_type, summary: [...rows], comparisons: [...] }. */
export default function ExperimentResults({ result }) {
  const streams = useMemo(() => [...new Set((result?.summary ?? []).map((r) => r.stream))], [result])
  const [stream, setStream] = useState(null)
  const current = stream && streams.includes(stream) ? stream : streams[0]
  if (!result?.summary?.length) return <p className="text-sm text-muted">No results.</p>

  const rows = result.summary.filter((r) => r.stream === current)
  const metric = rows[0].primary_metric
  const higher = rows[0].higher_is_better
  const driftStart = rows[0].drift_start ?? (result.experiment_type?.startsWith('synthetic') && !current.includes('stable') ? 10 : null)
  const curve = rows[0].mean_curve.map((p, i) => Object.fromEntries([['window', p.window], ...rows.map((r) => [r.strategy, r.mean_curve[i]?.mean])]))
  const bars = rows.map((r) => ({ strategy: r.strategy, label: r.strategy, updates: r.retraining_events.mean, unnecessary: r.unnecessary_updates?.mean ?? 0 }))
  const comps = (result.comparisons ?? []).filter((c) => c.stream === current)

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        <label className="text-xs text-muted" htmlFor="stream-select">Stream</label>
        <select id="stream-select" className={`${inputCls} w-auto`} value={current} onChange={(e) => setStream(e.target.value)}>
          {streams.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
        <span className={`rounded-full border px-2 py-0.5 text-xs ${result.experiment_type?.startsWith('real') ? 'border-accent/40 text-accent' : 'border-line text-muted'}`}>
          {result.experiment_type}
        </span>
        <span className="text-xs text-muted">{rows[0].seeds} seed(s) · primary metric {metric.toUpperCase()} ({higher ? 'higher' : 'lower'} is better)</span>
      </div>

      <div>
        <p className="mb-1 text-xs font-medium text-muted">{metric.toUpperCase()} per window (mean over seeds){driftStart != null ? ' — dashed line = drift onset' : ''}</p>
        <div style={{ height: 300 }} role="img" aria-label="Primary metric per window for each strategy">
          <ResponsiveContainer>
            <LineChart data={curve} margin={{ top: 20, right: 16, left: 0, bottom: 4 }}>
              <CartesianGrid stroke={AXIS.grid} />
              <XAxis dataKey="window" tick={AXIS.tick} stroke={AXIS.stroke} label={{ value: 'window', position: 'insideBottomRight', offset: -2, fill: '#8b98b0', fontSize: 11 }} />
              <YAxis domain={['auto', 'auto']} tickFormatter={num} tick={AXIS.tick} stroke={AXIS.stroke} width={52} />
              {driftStart != null && <ReferenceLine x={driftStart} stroke="#8b98b0" strokeDasharray="4 4" label={{ value: 'drift', fill: '#8b98b0', fontSize: 10, position: 'top' }} />}
              <Tooltip content={<ChartTooltip title={(d) => `window ${d.window}`} format={(v) => v.toFixed(4)} />} />
              {rows.map((r) => (
                <Line key={r.strategy} type="monotone" dataKey={r.strategy} name={r.strategy_name} stroke={STRATEGY_STYLE[r.strategy]?.color}
                  strokeDasharray={STRATEGY_STYLE[r.strategy]?.dash} strokeWidth={2} dot={false} isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
        <Legend rows={rows} />
      </div>

      <div className="flex flex-col-reverse gap-6">
        <div className="lg:w-1/2">
          <p className="mb-1 text-xs font-medium text-muted">Model updates per run (mean): all vs before any drift</p>
          <div style={{ height: 220 }} role="img" aria-label="Retraining events per strategy">
            <ResponsiveContainer>
              <BarChart data={bars} barGap={2} margin={{ top: 8, right: 8, left: -16, bottom: 0 }} maxBarSize={36}>
                <CartesianGrid vertical={false} stroke={AXIS.grid} />
                <XAxis dataKey="label" tick={AXIS.tick} stroke={AXIS.stroke} />
                <YAxis allowDecimals={false} tick={AXIS.tick} stroke={AXIS.stroke} />
                <Tooltip cursor={{ fill: '#ffffff0d' }} content={<ChartTooltip format={(v) => v.toFixed(1)} />} />
                <Bar dataKey="updates" name="All updates" fill="#338ced" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="unnecessary" name="Before drift (unnecessary)" fill="#e76624" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <ul className="mt-1 flex gap-4 text-xs text-muted">
            <li className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[#338ced]" />All updates</li>
            <li className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-[#e76624]" />Before drift (unnecessary)</li>
          </ul>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-muted">
              <tr>{['Strategy', `${metric.toUpperCase()} overall`, 'Post-drift', 'Updates', 'Unnecessary', 'Delay (windows)', 'Detected', 'FA rate', 'Train s', 'Stability (std)'].map((h) => <th key={h} className="whitespace-nowrap px-2 py-2 font-medium">{h}</th>)}</tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.strategy} className="border-t border-line/60">
                  <td className="whitespace-nowrap px-2 py-2 font-medium" title={r.strategy_name}>
                    <span className="mr-1.5 inline-block h-2 w-2 rounded-full" style={{ background: STRATEGY_STYLE[r.strategy]?.color }} />{r.strategy}
                  </td>
                  <td className="whitespace-nowrap px-2 py-2 font-mono">{ci(r.primary_overall)}</td>
                  <td className="whitespace-nowrap px-2 py-2 font-mono">{ci(r.primary_post_drift)}</td>
                  <td className="whitespace-nowrap px-2 py-2 font-mono">{ci(r.retraining_events, 1)}</td>
                  <td className="whitespace-nowrap px-2 py-2 font-mono">{ci(r.unnecessary_updates, 1)}</td>
                  <td className="whitespace-nowrap px-2 py-2 font-mono">{ci(r.detection_delay_windows, 1)}</td>
                  <td className="px-2 py-2 font-mono">{pct(r.detection_rate)}</td>
                  <td className="whitespace-nowrap px-2 py-2 font-mono">{ci(r.false_alarm_rate, 2)}</td>
                  <td className="whitespace-nowrap px-2 py-2 font-mono">{ci(r.training_seconds, 2)}</td>
                  <td className="whitespace-nowrap px-2 py-2 font-mono">{ci(r.performance_stability_std)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-muted">Mean ± std over seeds. Delay, detection and false-alarm (FA) rate apply to drift-triggered strategies on synthetic streams, where the true drift onset is known.</p>
        </div>
      </div>

      {comps.length > 0 && (
        <div className="overflow-x-auto">
          <p className="mb-1 text-xs font-medium text-muted">Strategy C compared with each baseline (paired by seed, 95% CI). Gain &gt; 0 = C better; update difference &lt; 0 = C retrained less.</p>
          <table className="w-full text-left text-xs">
            <thead className="text-muted"><tr><th className="px-2 py-2 font-medium">vs</th><th className="px-2 py-2 font-medium">Performance gain</th><th className="px-2 py-2 font-medium">Update difference</th><th className="px-2 py-2 font-medium">Reading</th></tr></thead>
            <tbody>
              {comps.map((c) => {
                const g = c.performance_gain
                const verdict = g.ci_low === null || g.ci_low === undefined ? 'needs ≥ 2 seeds to judge'
                  : g.ci_low > 0 ? 'C better' : g.ci_high < 0 ? 'C worse' : 'no clear difference'
                return (
                  <tr key={c.baseline} className="border-t border-line/60">
                    <td className="px-2 py-2 font-medium">{c.baseline}</td>
                    <td className="whitespace-nowrap px-2 py-2 font-mono">{interval(g, 4)}</td>
                    <td className="whitespace-nowrap px-2 py-2 font-mono">{interval(c.update_difference, 1)}</td>
                    <td className="px-2 py-2">{verdict}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
