import { Activity, Menu, X } from 'lucide-react'
import { useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import StatusBadge from '../components/StatusBadge'
import useHealth from '../hooks/useHealth'
import { NAV_ITEMS } from '../utils/navigation'

function NavItems({ onNavigate }) {
  return NAV_ITEMS.map(({ to, label, icon: Icon }) => (
    <NavLink key={to} to={to} end={to === '/'} onClick={onNavigate}
      className={({ isActive }) => `flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors ${
        isActive ? 'bg-accent/10 text-accent' : 'text-muted hover:bg-surface-2 hover:text-ink'}`}>
      <Icon className="h-4 w-4" aria-hidden />
      {label}
    </NavLink>
  ))
}

function Brand() {
  return (
    <div className="flex items-center gap-2.5">
      <div className="grid h-9 w-9 place-items-center rounded-lg bg-accent/15 text-accent">
        <Activity className="h-5 w-5" aria-hidden />
      </div>
      <div>
        <p className="text-base font-semibold leading-tight">DriftGuard</p>
        <p className="text-xs text-muted">Model drift monitoring</p>
      </div>
    </div>
  )
}

export default function AppLayout() {
  const { data, error, loading } = useHealth()
  const [open, setOpen] = useState(false)
  const apiStatus = error ? 'offline' : !data && loading ? 'loading' : data?.status ?? 'loading'

  return (
    <div className="flex h-full">
      <aside className="hidden w-64 shrink-0 flex-col border-r border-line bg-surface/60 md:flex">
        <div className="px-5 py-5"><Brand /></div>
        <nav className="flex-1 space-y-0.5 px-3" aria-label="Main"><NavItems /></nav>
        <div className="border-t border-line px-5 py-4 text-xs text-muted">
          DriftGuard {data?.version ? `v${data.version}` : ''} · <a href="/docs" className="hover:text-ink" target="_blank" rel="noreferrer">API docs</a>
        </div>
      </aside>

      {open && (
        <div className="fixed inset-0 z-40 md:hidden">
          <button type="button" aria-label="Close menu" className="absolute inset-0 bg-black/60" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 flex w-64 flex-col border-r border-line bg-surface p-3">
            <div className="flex items-center justify-between px-2 py-2">
              <Brand />
              <button type="button" aria-label="Close menu" onClick={() => setOpen(false)}><X className="h-5 w-5 text-muted" /></button>
            </div>
            <nav className="mt-3 space-y-0.5" aria-label="Main"><NavItems onNavigate={() => setOpen(false)} /></nav>
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center gap-3 border-b border-line px-4 py-3 md:px-6">
          <button type="button" className="md:hidden" aria-label="Open menu" onClick={() => setOpen(true)}>
            <Menu className="h-5 w-5 text-muted" />
          </button>
          <p className="hidden truncate text-sm text-muted sm:block">
            An Explainable Framework for ML Model Drift Detection and Adaptive Retraining
          </p>
          <div className="ml-auto flex items-center gap-2 text-xs text-muted">
            API <StatusBadge status={apiStatus} />
          </div>
        </header>
        <main className="flex-1 overflow-y-auto px-4 py-6 md:px-6">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
