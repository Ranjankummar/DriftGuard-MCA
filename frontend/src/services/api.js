import axios from 'axios'

// One shared Axios instance. In development, Vite proxies /api to FastAPI (see vite.config.js).
// For a separate deployment, set VITE_API_BASE_URL (e.g. http://localhost:8000).
const http = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || '',
  timeout: 180000, // analyses and retraining can take several seconds
})

// Turn any Axios error into a short, human-readable message.
export function getErrorMessage(error) {
  const d = error?.response?.data
  if (d?.detail) return typeof d.detail === 'string' ? d.detail : d.detail.map?.((x) => x.msg).join('; ') ?? JSON.stringify(d.detail)
  if (error?.response) return `Request failed (HTTP ${error.response.status}).`
  if (error?.request) return 'Cannot reach the DriftGuard backend. Is it running on port 8000?'
  return error?.message || 'Unexpected error'
}

const data = (p) => p.then((r) => r.data)
const form = (fields) => {
  const f = new FormData()
  Object.entries(fields).forEach(([k, v]) => v !== undefined && v !== null && v !== '' && f.append(k, v))
  return f
}

export const healthService = { get: () => data(http.get('/api/health')) }

export const api = {
  dashboard: () => data(http.get('/api/dashboard/summary')),

  models: {
    list: () => data(http.get('/api/models')),
    get: (id) => data(http.get(`/api/models/${id}`)),
    upload: ({ file, name, description, referenceDatasetId, modelId }) =>
      data(http.post('/api/models/upload', form({ file, name, description, reference_dataset_id: referenceDatasetId, model_id: modelId }))),
    associateReference: (id, datasetId) => data(http.put(`/api/models/${id}/reference-dataset`, { dataset_id: datasetId })),
    approve: (id, versionId, body) => data(http.post(`/api/models/${id}/versions/${versionId}/approve`, body)),
    reject: (id, versionId, body) => data(http.post(`/api/models/${id}/versions/${versionId}/reject`, body)),
    rollback: (id, versionId, body) => data(http.post(`/api/models/${id}/versions/${versionId}/rollback`, body)),
    comparisons: (id, includeResults = true) => data(http.get(`/api/models/${id}/comparison`, { params: { include_results: includeResults } })),
  },

  datasets: {
    list: (params = {}) => data(http.get('/api/datasets', { params })),
    get: (id) => data(http.get(`/api/datasets/${id}`)),
    upload: (kind, { file, name, modelId }) => data(http.post(`/api/datasets/${kind}`, form({ file, name, model_id: modelId }))),
  },

  analyses: {
    list: (params = {}) => data(http.get('/api/analyses', { params })),
    get: (id) => data(http.get(`/api/analyses/${id}`)),
    // Invalid inputs return 422 with the saved analysis; surface it instead of throwing it away.
    create: (body) =>
      http.post('/api/analyses', body).then((r) => r.data).catch((e) => {
        if (e?.response?.status === 422 && e.response.data?.analysis) return e.response.data.analysis
        throw e
      }),
    report: (id) => data(http.get(`/api/analyses/${id}/report`)),
    // The PDF comes back as a Blob; on error the JSON body is a Blob too, so decode it for the message.
    reportPdf: (id) =>
      http.get(`/api/analyses/${id}/report`, { params: { format: 'pdf' }, responseType: 'blob', timeout: 120000 })
        .then((r) => r.data)
        .catch(async (e) => {
          const body = e?.response?.data
          if (body instanceof Blob) {
            try { e.response.data = JSON.parse(await body.text()) } catch { /* not JSON: keep the generic message */ }
          }
          throw e
        }),
    predictionsUrl: (id) => `${http.defaults.baseURL}/api/analyses/${id}/predictions`,
    retrain: (id, body) => data(http.post(`/api/analyses/${id}/retrain`, body)),
  },

  retraining: { get: (id) => data(http.get(`/api/retraining/${id}`)) },

  settings: {
    get: () => data(http.get('/api/settings')),
    update: (values) => data(http.put('/api/settings', { values })),
    reset: () => data(http.delete('/api/settings')),
  },

  experiments: {
    list: () => data(http.get('/api/experiments/results')),
    get: (id) => data(http.get(`/api/experiments/results/${id}`)),
    run: (body) => data(http.post('/api/experiments/run', body)),
    options: () => data(http.get('/api/experiments/options')),
    bundled: () => data(http.get('/api/experiments/bundled')),
  },
}

// Save a JS object as a downloaded JSON file.
export function downloadJson(obj, filename) {
  downloadBlob(new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' }), filename)
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob)
  const a = Object.assign(document.createElement('a'), { href: url, download: filename })
  document.body.appendChild(a)
  a.click()
  a.remove()
  URL.revokeObjectURL(url)
}

export default http
