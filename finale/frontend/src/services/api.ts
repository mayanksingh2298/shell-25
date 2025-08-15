const API_BASE = (import.meta as any).env?.VITE_API_BASE || 'http://localhost:8000'

export const api = {
  health: () => fetch(`${API_BASE}/health`).then((r) => r.json()),
  models: () => fetch(`${API_BASE}/models`).then((r) => r.json()),
  explain: (data: any) => fetch(`${API_BASE}/explain`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }).then((r) => r.json()),
  startInference: (file: File) => { const fd = new FormData(); fd.append('file', file); return fetch(`${API_BASE}/inference/start`, { method: 'POST', body: fd }).then((r) => r.json()) },
  startTraining: (cfg: any) => fetch(`${API_BASE}/train/start`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(cfg) }).then((r) => r.json()),
  dataAnalysisDefault: () => fetch(`${API_BASE}/data-analysis/default`).then((r) => r.json()),
  dataAnalysisUpload: (file: File) => { const fd = new FormData(); fd.append('file', file); return fetch(`${API_BASE}/data-analysis/upload`, { method: 'POST', body: fd }).then((r) => r.json()) },
  dataAnalysisChat: (payload: any) => fetch(`${API_BASE}/data-analysis/chat`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }).then((r) => r.json()),
  liveBlendChat: (payload: any) => fetch(`${API_BASE}/live-blend/chat`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }).then((r) => r.json()),
  modelStatus: (modelId: string, kind?: 'training'|'inference', tail: number = 200) => {
    const q = new URLSearchParams(); if (kind) q.set('kind', kind); if (tail) q.set('tail', String(tail));
    return fetch(`${API_BASE}/models/${modelId}/status?${q.toString()}`).then((r) => r.json())
  },
  trainModel: (modelId: string, mode: 'edge'|'fast'|'deep') => fetch(`${API_BASE}/models/${modelId}/train/start?mode=${mode}`, { method: 'POST' }).then((r) => r.json()),
  inferModel: (modelId: string, mode: 'edge'|'fast'|'deep', file: File) => { const fd = new FormData(); fd.append('file', file); return fetch(`${API_BASE}/models/${modelId}/infer/start?mode=${mode}`, { method: 'POST', body: fd }).then((r) => r.json()) },
  downloadResultsUrl: (modelId: string) => `${API_BASE}/models/${modelId}/results.csv`,
  detailedGuideUrl: () => `${API_BASE}/ShellShowdown2025_DetailedGuide.pdf`,
  cancelTraining: (modelId: string, del: boolean = true) => fetch(`${API_BASE}/models/${modelId}/train/cancel?delete=${del ? 'true' : 'false'}`, { method: 'POST' }).then((r) => r.json()),
  liveSamples: () => fetch(`${API_BASE}/live-samples`).then((r)=>r.json()),
  inferSingle: (modelId: string, mode: 'edge'|'fast'|'deep', row: Record<string, any>) => fetch(`${API_BASE}/models/${modelId}/infer/single?mode=${mode}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(row) }).then((r)=>r.json()),
}

export { API_BASE }

