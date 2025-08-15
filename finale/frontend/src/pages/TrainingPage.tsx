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
  const [isLoading, setIsLoading] = useState(false)
  const [isCancelLoading, setIsCancelLoading] = useState(false)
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
          <Button 
            onClick={async () => { 
              setModeTouched(true); 
              if (!modelId) return; 
              if (existingModelIds.includes(modelId)) { 
                alert('A model with this name already exists. Please choose a different name.'); 
                return; 
              } 
              if (modelId && mode) {
                setIsLoading(true);
                start.mutate({ modelId, mode: mode as any });
                setTimeout(() => setIsLoading(false), 3000);
              }
            }} 
            disabled={!modelId || start.isPending || isLoading}
            className="flex items-center gap-2"
          >
            {(start.isPending || isLoading) && (
              <div className="w-4 h-4 border-2 border-gray-400 border-t-transparent rounded-full animate-spin"></div>
            )}
            {start.isPending ? 'Queued…' : isLoading ? 'Starting…' : 'Start Training'}
          </Button>
        </Card>
        <Card className="p-6">
          <h3 className="text-lg font-semibold mb-4">Training Logs</h3>
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-sm text-gray-500">Model status: {status.data?.status || '—'}</span>
              {status.data?.status === 'TRAINING' && (
                <Button 
                  onClick={() => {
                    if (modelId) {
                      setIsCancelLoading(true);
                      cancel.mutate(modelId);
                      setTimeout(() => setIsCancelLoading(false), 3000);
                    }
                  }} 
                  disabled={!modelId || cancel.isPending || isCancelLoading}
                  className="flex items-center gap-2"
                >
                  {(cancel.isPending || isCancelLoading) && (
                    <div className="w-4 h-4 border-2 border-gray-400 border-t-transparent rounded-full animate-spin"></div>
                  )}
                  Cancel Training
                </Button>
              )}
            </div>
            <ProgressLive lines={status.data?.logs?.training} busy={status.data?.status === 'TRAINING'} className="mb-2" idleText="Preparing training…" />
            <div className="text-xs font-mono whitespace-pre-wrap bg-gray-50 p-3 rounded h-96 overflow-auto">{[...(status.data?.logs?.training || [])].join('\n') || 'No logs yet'}</div>
          </div>
        </Card>
      </div>
      <Card className="p-4">
        <h3 className="font-semibold mb-2">About modes</h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-sm">
          <div className="space-y-1">
            <div className="font-medium">edge</div>
            <p className="text-gray-600">Fastest CPU‑only path. Runs a lightweight MLP; ideal for edge sensors or constrained devices.</p>
          </div>
          <div className="space-y-1">
            <div className="font-medium">fast</div>
            <p className="text-gray-600">Requires GPU. Trains MLP + TabPFN and blends with CatBoost using fewer iterations for quicker turnaround.</p>
          </div>
          <div className="space-y-1">
            <div className="font-medium">deep</div>
            <p className="text-gray-600">Requires GPU. Trains full MLP + TabPFN and CatBoost at higher compute for best accuracy, trading off latency.</p>
          </div>
        </div>
      </Card>
    </div>
  )
}

