// Confusion matrix as a heat-table: rows = actual, columns = predicted.
// Shading is a single-hue (blue) sequential scale of the row share; every cell also shows
// its count and percentage as text, so colour is never the only cue.
export default function ConfusionMatrix({ data, title }) {
  if (!data?.matrix?.length) return null
  const { labels, matrix } = data
  const rowTotals = matrix.map((r) => r.reduce((a, b) => a + b, 0))

  return (
    <figure>
      {title && <figcaption className="mb-2 text-xs font-medium text-muted">{title}</figcaption>}
      <table className="w-full table-fixed border-separate border-spacing-0.5 text-xs">
        <thead>
          <tr>
            <th className="w-20 p-1 text-left font-normal text-muted" title="rows: actual class, columns: predicted class">actual \ pred</th>
            {labels.map((l) => <th key={l} className="p-1 font-medium text-ink">{l}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i]}>
              <th className="p-1 text-left font-medium text-ink">{labels[i]}</th>
              {row.map((v, j) => {
                const share = rowTotals[i] ? v / rowTotals[i] : 0
                const strong = share >= 0.5
                return (
                  <td
                    key={j}
                    className="rounded-md p-2 text-center"
                    style={{ background: `rgba(51, 140, 237, ${0.08 + share * 0.72})` }}
                    title={`actual ${labels[i]}, predicted ${labels[j]}: ${v} (${(share * 100).toFixed(1)}% of row)`}
                  >
                    <div className={`font-mono ${strong ? 'text-white' : 'text-ink'}`}>{v.toLocaleString()}</div>
                    <div className={strong ? 'text-white/80' : 'text-muted'}>{(share * 100).toFixed(1)}%</div>
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  )
}
