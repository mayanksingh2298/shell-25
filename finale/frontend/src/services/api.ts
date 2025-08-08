const API_BASE = (import.meta as any).env?.VITE_API_BASE || 'http://localhost:8000'

export const api = {
  health: () => fetch(`${API_BASE}/health`).then((r) => r.json()),
  models: () => fetch(`${API_BASE}/models`).then((r) => r.json()),
  explain: (data: any) => fetch(`${API_BASE}/explain`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }).then((r) => r.json()),
  startInference: (file: File) => { const fd = new FormData(); fd.append('file', file); return fetch(`${API_BASE}/inference/start`, { method: 'POST', body: fd }).then((r) => r.json()) },
  startTraining: (cfg: any) => fetch(`${API_BASE}/train/start`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(cfg) }).then((r) => r.json()),
  dataAnalysisDefault: () => fetch(`${API_BASE}/data-analysis/default`).then((r) => r.json()),
  dataAnalysisUpload: (file: File) => { const fd = new FormData(); fd.append('file', file); return fetch(`${API_BASE}/data-analysis/upload`, { method: 'POST', body: fd }).then((r) => r.json()) },
}

export { API_BASE }

