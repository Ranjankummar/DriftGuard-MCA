// Shared tooltip: values in text colours, a coloured swatch carries series identity.
export default function ChartTooltip({ active, payload, label, title, format = (v) => v }) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-lg border border-line bg-canvas/95 px-3 py-2 text-xs shadow-lg shadow-black/40">
      <p className="mb-1 font-medium text-ink">{title ? title(payload[0].payload) : label}</p>
      {payload.map((p) => (
        <div key={p.dataKey} className="flex items-center gap-2 text-muted">
          <span className="h-2 w-2 rounded-sm" style={{ background: p.color || p.payload.fill }} />
          <span>{p.name}</span>
          <span className="ml-auto pl-4 font-mono text-ink">{format(p.value, p)}</span>
        </div>
      ))}
    </div>
  )
}
