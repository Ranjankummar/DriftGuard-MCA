import { CircleCheck, CircleDashed, CircleX, Eye, Info, Loader, RefreshCw, TriangleAlert } from 'lucide-react'

// Every status shows an icon AND its text, so meaning never depends on colour alone.
const TONES = {
  good: { cls: 'text-ok bg-ok/10 border-ok/30', icon: CircleCheck },
  warn: { cls: 'text-warn bg-warn/10 border-warn/30', icon: TriangleAlert },
  bad: { cls: 'text-bad bg-bad/10 border-bad/30', icon: CircleX },
  info: { cls: 'text-accent bg-accent/10 border-accent/30', icon: Info },
  neutral: { cls: 'text-muted bg-surface-2 border-line', icon: CircleDashed },
}

const STATUS_TONE = {
  // drift / prediction
  'No Significant Drift': 'good', 'Drift Detected': 'bad', 'Dataset Drift': 'bad', 'Partial Drift': 'warn',
  Inconclusive: 'warn', 'Insufficient Data': 'neutral',
  // performance
  'No Significant Degradation': 'good', Improved: 'good', 'Degradation Confirmed': 'bad', 'Minor Degradation': 'warn',
  'Possible Degradation': 'warn', 'Not Evaluated': 'neutral', 'Insufficient Labels': 'neutral', 'Baseline Unavailable': 'neutral',
  // recommendation
  Monitor: 'good', Investigate: 'warn', 'Retraining Recommended': 'bad',
  // comparison
  'Recommend Replacement': 'good', 'Do Not Replace': 'bad',
  // records
  completed: 'good', invalid: 'bad', failed: 'bad', running: 'info',
  active: 'good', candidate: 'info', archived: 'neutral', rejected: 'bad',
  valid: 'good', valid_with_warnings: 'warn',
  // priority
  high: 'bad', medium: 'warn', low: 'neutral',
}
const ICON_OVERRIDE = { Monitor: Eye, Investigate: TriangleAlert, 'Retraining Recommended': RefreshCw, running: Loader }
const LABEL = { valid_with_warnings: 'valid (warnings)' }

export default function StatusPill({ status, label, size = 'sm' }) {
  if (!status) return <span className="text-muted">—</span>
  const tone = TONES[STATUS_TONE[status] ?? 'neutral']
  const Icon = ICON_OVERRIDE[status] ?? tone.icon
  const pad = size === 'lg' ? 'px-3 py-1 text-sm' : 'px-2 py-0.5 text-xs'
  return (
    <span className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border font-medium ${pad} ${tone.cls}`}>
      <Icon className={size === 'lg' ? 'h-4 w-4' : 'h-3.5 w-3.5'} aria-hidden />
      {label ?? LABEL[status] ?? status}
    </span>
  )
}
