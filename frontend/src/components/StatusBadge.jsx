import { CircleCheck, CircleX, LoaderCircle, TriangleAlert } from 'lucide-react'

const STYLES = {
  ok: { icon: CircleCheck, cls: 'text-ok bg-ok/10 border-ok/30', label: 'Healthy' },
  degraded: { icon: TriangleAlert, cls: 'text-warn bg-warn/10 border-warn/30', label: 'Degraded' },
  error: { icon: CircleX, cls: 'text-bad bg-bad/10 border-bad/30', label: 'Error' },
  offline: { icon: CircleX, cls: 'text-bad bg-bad/10 border-bad/30', label: 'Offline' },
  loading: { icon: LoaderCircle, cls: 'text-muted bg-surface-2 border-line', label: 'Checking' },
}

export default function StatusBadge({ status, label }) {
  const s = STYLES[status] ?? STYLES.error
  const Icon = s.icon
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${s.cls}`}>
      <Icon className={`h-3.5 w-3.5 ${status === 'loading' ? 'animate-spin' : ''}`} aria-hidden />
      {label ?? s.label}
    </span>
  )
}
