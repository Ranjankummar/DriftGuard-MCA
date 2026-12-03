// Chart colours for the dark DriftGuard surface (#111a2e).
// Reference/new pair validated for colour-blind separation and >= 3:1 contrast.
export const SERIES = {
  reference: '#338ced', // blue
  new: '#e76624', // orange
}

// Status colours are reserved for drift status and always shown with a text label.
export const STATUS_COLORS = {
  'Drift Detected': '#dc3c3d',
  Inconclusive: '#fbb315',
  'No Significant Drift': '#0aac23',
  'Insufficient Data': '#6b7894',
}

export const AXIS = {
  stroke: '#2a3756',
  tick: { fill: '#8b98b0', fontSize: 11 },
  grid: '#1f2b45',
}

export const pct = (v) => `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`

const compact = new Intl.NumberFormat(undefined, { notation: 'compact', maximumSignificantDigits: 3 })
export const num = (v) => (Math.abs(v) >= 1000 ? compact.format(v) : Number(v.toPrecision(3)).toString())
