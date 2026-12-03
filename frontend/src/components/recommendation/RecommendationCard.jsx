import { useState } from 'react'
import { ChevronDown, CircleAlert, Eye, ListChecks, RefreshCw, ShieldAlert } from 'lucide-react'

// Each recommendation has its own icon AND label, so colour is never the only cue.
const STYLE = {
  Monitor: { icon: Eye, ring: 'border-ok/40', chip: 'bg-ok/10 text-ok border-ok/30' },
  Investigate: { icon: CircleAlert, ring: 'border-warn/40', chip: 'bg-warn/10 text-warn border-warn/30' },
  'Retraining Recommended': { icon: RefreshCw, ring: 'border-bad/40', chip: 'bg-bad/10 text-bad border-bad/30' },
}
const PRIORITY = { low: 'text-muted', medium: 'text-warn', high: 'text-bad' }

function Section({ title, icon: Icon, items }) {
  if (!items?.length) return null
  return (
    <div>
      <h3 className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-muted">
        <Icon className="h-3.5 w-3.5" aria-hidden />
        {title}
      </h3>
      <ul className="space-y-1 text-sm">
        {items.map((t) => (
          <li key={t} className="flex gap-2">
            <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-muted" />
            <span>{t}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

/** `rec` is the backend Recommendation object. */
export default function RecommendationCard({ rec }) {
  const [showRules, setShowRules] = useState(false)
  if (!rec) return null
  const s = STYLE[rec.status] ?? STYLE.Investigate
  const Icon = s.icon

  return (
    <section className={`rounded-xl border bg-surface p-5 ${s.ring}`} aria-label="Recommendation">
      <header className="flex flex-wrap items-center gap-3">
        <span className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-sm font-semibold ${s.chip}`}>
          <Icon className="h-4 w-4" aria-hidden />
          {rec.status}
        </span>
        <span className="text-xs text-muted">
          Priority: <span className={`font-semibold capitalize ${PRIORITY[rec.priority]}`}>{rec.priority}</span>
        </span>
      </header>
      <p className="mt-3 text-base font-medium">{rec.headline}</p>

      <div className="mt-4 grid gap-5 md:grid-cols-2">
        <Section title="Why" icon={ListChecks} items={rec.reasons} />
        <Section title="Next actions" icon={RefreshCw} items={rec.next_actions} />
      </div>
      <div className="mt-5">
        <Section title="Risks and limitations" icon={ShieldAlert} items={rec.risks} />
      </div>

      <button
        type="button"
        onClick={() => setShowRules((v) => !v)}
        aria-expanded={showRules}
        className="mt-5 inline-flex items-center gap-1 text-xs text-muted hover:text-ink"
      >
        <ChevronDown className={`h-3.5 w-3.5 transition-transform ${showRules ? 'rotate-180' : ''}`} aria-hidden />
        {showRules ? 'Hide' : 'Show'} decision rules ({rec.rules.filter((r) => r.result).length} of {rec.rules.length} answered yes)
      </button>
      {showRules && (
        <table className="mt-2 w-full text-left text-xs">
          <tbody>
            {rec.rules.map((r) => (
              <tr key={r.id} className="border-t border-line/60 align-top">
                <td className="py-1.5 pr-2 font-mono text-muted">{r.id}</td>
                <td className={`py-1.5 pr-3 font-semibold ${r.result ? 'text-ink' : 'text-muted'}`}>{r.result ? 'Yes' : 'No'}</td>
                <td className="py-1.5 pr-3">{r.question}</td>
                <td className="py-1.5 text-muted">{r.detail}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}
