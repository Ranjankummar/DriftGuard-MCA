import {
  Boxes, Database, FileSearch, FlaskConical, History, LayoutDashboard, RefreshCw, Settings,
} from 'lucide-react'

// Sidebar pages, in the order a user normally works through them.
export const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/models', label: 'Models', icon: Boxes },
  { to: '/datasets', label: 'Datasets', icon: Database },
  { to: '/analysis/new', label: 'New Analysis', icon: FileSearch },
  { to: '/retraining', label: 'Retraining Center', icon: RefreshCw },
  { to: '/experiments', label: 'Research Experiments', icon: FlaskConical },
  { to: '/history', label: 'Analysis History', icon: History },
  { to: '/settings', label: 'Settings', icon: Settings },
]

