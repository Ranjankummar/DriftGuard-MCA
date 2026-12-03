export default function Card({ title, icon: Icon, action, children, className = '' }) {
  return (
    <section className={`rounded-xl border border-line bg-surface p-5 shadow-sm shadow-black/20 ${className}`}>
      {(title || action) && (
        <header className="mb-4 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            {Icon && <Icon className="h-4 w-4 text-muted" aria-hidden />}
            <h2 className="text-sm font-semibold tracking-wide text-ink">{title}</h2>
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  )
}
