import React, { useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { Card, Progress, Button, Label } from '../components/ui'
import { ProgressLive } from '../components/ProgressLive'
import { api } from '../services/api'

interface TrainingPageProps { startTraining: (cfg: any) => Promise<any> }

export const TrainingPage: React.FC<TrainingPageProps> = ({ startTraining }) => {
  const [modelId, setModelId] = useState('')
  const [mode, setMode] = useState<'edge'|'fast'|'deep'|''>('')
  const [modeTouched, setModeTouched] = useState(false)
  const models = useQuery({ queryKey: ['models'], queryFn: api.models, refetchInterval: 5000 })
  const status = useQuery({ queryKey: ['model-status', modelId], queryFn: () => api.modelStatus(modelId), enabled: !!modelId, refetchInterval: 2000 })
  const start = useMutation({ mutationFn: (vars: { modelId: string, mode: 'edge'|'fast'|'deep' }) => api.trainModel(vars.modelId, vars.mode) })
  const cancel = useMutation({ mutationFn: (modelId: string) => api.cancelTraining(modelId) })
  const existingModelIds = (models.data?.models || []).map((m:any)=>m.id)
  return (
    <div className="space-y-6">
      <div><h1 className="text-2xl font-bold">Training</h1><p className="text-gray-500">Train new models</p></div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card className="p-6 space-y-4">
          <h3 className="text-lg font-semibold">Train a model</h3>
          <div>
            <Label>Model name</Label>
            <input className="w-full border border-black/20 rounded px-3 py-2" placeholder="e.g., best" value={modelId} onChange={(e) => setModelId(e.target.value)} />
          </div>
          <div>
            <Label>Mode</Label>
            <div className={`flex gap-2 mt-2 flex-wrap ${modeTouched && !mode ? 'ring-2 ring-red-500 rounded' : ''}`}>
              {(['edge','fast','deep'] as const).map((m) => (
                <Button
                  key={m}
                  className={`${mode===m ? '!bg-black !text-white !border-black' : 'bg-white text-black border border-black/20'} rounded`}
                  onClick={() => { setMode(m); setModeTouched(true) }}
                >
                  {m}
                </Button>
              ))}
            </div>
            {modeTouched && !mode && (<div className="text-xs text-red-600 mt-1">Please select a mode</div>)}
          </div>
          <Button onClick={() => { setModeTouched(true); if (!modelId) return; if (existingModelIds.includes(modelId)) { alert('A model with this name already exists. Please choose a different name.'); return; } if (modelId && mode) start.mutate({ modelId, mode: mode as any }) }} disabled={!modelId || start.isPending}>{start.isPending ? 'Queued…' : 'Start Training'}</Button>
        </Card>
        <Card className="p-6">
          <h3 className="text-lg font-semibold mb-4">Training Logs</h3>
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-sm text-gray-500">Model status: {status.data?.status || '—'}</span>
              {status.data?.status === 'TRAINING' && (<Button onClick={() => modelId && cancel.mutate(modelId)} disabled={!modelId || cancel.isPending}>Cancel Training</Button>)}
            </div>
            <ProgressLive lines={status.data?.logs?.training} busy={status.data?.status === 'TRAINING'} className="mb-2" idleText="Preparing training…" />
            <div className="text-xs font-mono whitespace-pre-wrap bg-gray-50 p-3 rounded h-96 overflow-auto">{[...(status.data?.logs?.training || [])].join('\n') || 'No logs yet'}</div>
          </div>
        </Card>
      </div>
    </div>
  )
}

