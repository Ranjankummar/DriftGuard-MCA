import { CircleAlert, CircleCheck, Info, LoaderCircle, TriangleAlert, Upload, X } from 'lucide-react'
import { useCallback, useRef, useState } from 'react'
import { ToastCtx } from '../../hooks/useToast'

/* ---------------------------------------------------------------- layout */
export function PageHeader({ title, description, actions }) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-4">
      <div className="min-w-0">
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        {description && <p className="mt-1 max-w-3xl text-sm text-muted">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
    </div>
  )
}

/* ---------------------------------------------------------------- feedback */
const ALERT = {
  error: { cls: 'border-bad/40 bg-bad/10 text-bad', icon: CircleAlert },
  warning: { cls: 'border-warn/40 bg-warn/10 text-warn', icon: TriangleAlert },
  info: { cls: 'border-accent/30 bg-accent/5 text-ink', icon: Info },
  success: { cls: 'border-ok/40 bg-ok/10 text-ok', icon: CircleCheck },
}

export function Alert({ variant = 'info', title, children }) {
  const a = ALERT[variant]
  const Icon = a.icon
  return (
    <div role={variant === 'error' ? 'alert' : 'status'} className={`flex gap-3 rounded-lg border px-4 py-3 text-sm ${a.cls}`}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <div className="min-w-0">
        {title && <p className="font-semibold">{title}</p>}
        <div className={title ? 'mt-0.5 text-ink/90' : ''}>{children}</div>
      </div>
    </div>
  )
}

export function Loading({ label = 'Loading…' }) {
  return (
    <div className="flex items-center gap-2 py-8 text-sm text-muted" role="status">
      <LoaderCircle className="h-4 w-4 animate-spin" aria-hidden /> {label}
    </div>
  )
}

export function EmptyState({ icon: Icon = Info, title, children, action }) {
  return (
    <div className="flex flex-col items-center rounded-xl border border-dashed border-line px-6 py-10 text-center">
      <Icon className="h-6 w-6 text-muted" aria-hidden />
      <p className="mt-3 font-medium">{title}</p>
      {children && <p className="mt-1 max-w-md text-sm text-muted">{children}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

/* ---------------------------------------------------------------- form controls */

export function Field({ label, hint, children, htmlFor }) {
  return (
    <label className="block text-sm" htmlFor={htmlFor}>
      <span className="mb-1 block text-xs font-medium text-muted">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-muted/80">{hint}</span>}
    </label>
  )
}

export function Button({ variant = 'primary', busy = false, children, className = '', ...props }) {
  const v = {
    primary: 'bg-accent text-canvas hover:bg-accent/90',
    secondary: 'border border-line text-ink hover:bg-surface-2',
    danger: 'border border-bad/40 text-bad hover:bg-bad/10',
    ghost: 'text-muted hover:text-ink',
  }[variant]
  return (
    <button
      type="button"
      {...props}
      disabled={busy || props.disabled}
      className={`inline-flex items-center justify-center gap-2 rounded-md px-3.5 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${v} ${className}`}
    >
      {busy && <LoaderCircle className="h-4 w-4 animate-spin" aria-hidden />}
      {children}
    </button>
  )
}

export function FileInput({ accept, file, onChange, label = 'Choose a file or drop it here', disabled = false }) {
  const ref = useRef(null)
  const [over, setOver] = useState(false)
  return (
    <div
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-disabled={disabled}
      onClick={() => !disabled && ref.current?.click()}
      onKeyDown={(e) => !disabled && (e.key === 'Enter' || e.key === ' ') && ref.current?.click()}
      onDragOver={(e) => { e.preventDefault(); if (!disabled) setOver(true) }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); if (!disabled && e.dataTransfer.files[0]) onChange(e.dataTransfer.files[0]) }}
      className={`flex items-center gap-3 rounded-lg border border-dashed px-4 py-4 text-sm transition-colors ${disabled ? 'cursor-not-allowed opacity-50' : 'cursor-pointer'} ${over ? 'border-accent bg-accent/5' : 'border-line hover:border-muted'}`}
    >
      <Upload className="h-4 w-4 shrink-0 text-muted" aria-hidden />
      <span className={file ? 'text-ink' : 'text-muted'}>{file ? `${file.name} (${(file.size / 1024).toFixed(0)} KB)` : label}</span>
      <span className="ml-auto text-xs text-muted">{accept}</span>
      <input ref={ref} type="file" accept={accept} className="hidden" aria-label={label} disabled={disabled}
        onChange={(e) => { if (e.target.files[0]) onChange(e.target.files[0]); e.target.value = '' }} />
    </div>
  )
}

/* ---------------------------------------------------------------- table */
export function Table({ columns, rows, rowKey = 'id', empty = 'Nothing here yet.', onRowClick }) {
  if (!rows?.length) return <p className="py-6 text-center text-sm text-muted">{empty}</p>
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead className="text-xs text-muted">
          <tr>{columns.map((c) => <th key={c.key} className={`whitespace-nowrap px-3 py-2 font-medium ${c.className ?? ''}`}>{c.label}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r[rowKey]} onClick={onRowClick ? () => onRowClick(r) : undefined}
              className={`border-t border-line/60 ${onRowClick ? 'cursor-pointer hover:bg-surface-2' : ''}`}>
              {columns.map((c) => <td key={c.key} className={`px-3 py-2.5 align-top ${c.className ?? ''}`}>{c.render ? c.render(r) : r[c.key]}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/* ---------------------------------------------------------------- toasts */

export function ToastProvider({ children }) {
  const [items, setItems] = useState([])
  const push = useCallback((message, variant = 'success') => {
    const id = Math.random().toString(36).slice(2)
    setItems((xs) => [...xs, { id, message, variant }])
    setTimeout(() => setItems((xs) => xs.filter((x) => x.id !== id)), 5000)
  }, [])
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="fixed bottom-4 right-4 z-50 flex w-80 flex-col gap-2" aria-live="polite">
        {items.map((t) => (
          <div key={t.id} className="relative">
            <Alert variant={t.variant}>{t.message}</Alert>
            <button type="button" aria-label="Dismiss" className="absolute right-2 top-2 text-muted hover:text-ink"
              onClick={() => setItems((xs) => xs.filter((x) => x.id !== t.id))}>
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  )
}

/* ---------------------------------------------------------------- stat tile */
export function StatTile({ label, value, hint, tone }) {
  const color = { bad: 'text-bad', warn: 'text-warn', good: 'text-ok' }[tone] ?? 'text-ink'
  return (
    <div className="rounded-xl border border-line bg-surface p-4">
      <p className="text-xs font-medium text-muted">{label}</p>
      <p className={`mt-1 text-3xl font-semibold tabular-nums ${color}`}>{value}</p>
      {hint && <p className="mt-1 text-xs text-muted">{hint}</p>}
    </div>
  )
}
