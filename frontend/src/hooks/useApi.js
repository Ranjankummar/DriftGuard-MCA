import { useCallback, useEffect, useState } from 'react'
import { getErrorMessage } from '../services/api'

/**
 * Load data from the API: `const { data, error, loading, reload } = useApi(() => api.models.list(), [])`.
 * Ignores responses that arrive after the component is gone or after `deps` changed.
 */
export default function useApi(fetcher, deps = []) {
  const [state, setState] = useState({ data: null, error: null, loading: true })
  const [tick, setTick] = useState(0)

  useEffect(() => {
    let active = true
    Promise.resolve()
      .then(fetcher)
      .then((data) => active && setState({ data, error: null, loading: false }))
      .catch((err) => active && setState({ data: null, error: getErrorMessage(err), loading: false }))
    return () => {
      active = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick])

  const reload = useCallback(() => {
    setState((s) => ({ ...s, loading: true }))
    setTick((t) => t + 1)
  }, [])

  return { ...state, reload }
}
