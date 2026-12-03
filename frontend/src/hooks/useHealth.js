import { useCallback, useEffect, useState } from 'react'
import { getErrorMessage, healthService } from '../services/api'

// Fetches /api/health on mount and every `intervalMs`. Exposes a manual refresh().
export default function useHealth(intervalMs = 15000) {
  const [state, setState] = useState({ data: null, error: null, loading: true })
  const [tick, setTick] = useState(0) // bumping this triggers a manual re-fetch

  useEffect(() => {
    let active = true // prevents state updates after unmount

    const fetchHealth = () =>
      healthService
        .get()
        .then((data) => active && setState({ data, error: null, loading: false }))
        .catch((err) => active && setState({ data: null, error: getErrorMessage(err), loading: false }))

    fetchHealth()
    const id = setInterval(fetchHealth, intervalMs)
    return () => {
      active = false
      clearInterval(id)
    }
  }, [intervalMs, tick])

  const refresh = useCallback(() => {
    setState((s) => ({ ...s, loading: true }))
    setTick((t) => t + 1)
  }, [])

  return { ...state, refresh }
}
