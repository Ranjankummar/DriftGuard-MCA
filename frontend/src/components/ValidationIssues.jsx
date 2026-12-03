import StatusPill from './ui/StatusPill'

const ORDER = { error: 0, warning: 1, info: 2 }
const SEV = {
  error: 'border-bad/30 bg-bad/5',
  warning: 'border-warn/30 bg-warn/5',
  info: 'border-line bg-surface-2/40',
}

/** Shows ValidationReport issues (one report, or the `sections` of an InputValidationResult). */
export default function ValidationIssues({ report, sections, hideInfo = false }) {
  const groups = sections ? Object.entries(sections) : [[report?.subject ?? 'validation', report]]
  const all = groups.flatMap(([name, r]) => (r?.issues ?? []).map((i) => ({ ...i, section: r?.subject ?? name })))
    .filter((i) => !(hideInfo && i.severity === 'info'))
    .sort((a, b) => ORDER[a.severity] - ORDER[b.severity])
  if (!all.length) return <p className="text-sm text-ok">No problems found.</p>
  return (
    <ul className="space-y-2">
      {all.map((i, k) => (
        <li key={k} className={`rounded-md border px-3 py-2 text-sm ${SEV[i.severity]}`}>
          <div className="flex flex-wrap items-center gap-2">
            <span className={`text-xs font-semibold uppercase ${i.severity === 'error' ? 'text-bad' : i.severity === 'warning' ? 'text-warn' : 'text-muted'}`}>
              {i.severity}
            </span>
            <span className="font-mono text-xs text-muted">{i.code}</span>
            <span className="text-xs text-muted">· {i.section}</span>
          </div>
          <p className="mt-1">{i.message}</p>
        </li>
      ))}
    </ul>
  )
}

export function ValidationStatus({ status }) {
  return <StatusPill status={status} />
}
