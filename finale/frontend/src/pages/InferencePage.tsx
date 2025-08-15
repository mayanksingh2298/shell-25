import React, { useEffect, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { Card, Button, Input, Label, Table, TableBody, TableCell, TableHead, TableHeader, TableRow, Badge } from '../components/ui'
import { ProgressLive } from '../components/ProgressLive'
import { PredictionsTable } from './shared/PredictionsTable'
import { api } from '../services/api'

interface InferencePageProps { startInference: (file: File) => Promise<any> }

export const InferencePage: React.FC<InferencePageProps> = ({ startInference }) => {
  const [file, setFile] = useState<File | null>(null)
  const [modelId, setModelId] = useState<string>('')
  const [mode, setMode] = useState<'edge'|'fast'|'deep'|''>('')
  const [modeTouched, setModeTouched] = useState(false)
  const [errorMsg, setErrorMsg] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const models = useQuery({ queryKey: ['models'], queryFn: api.models, refetchInterval: 5000 })
  const status = useQuery({ queryKey: ['model-status', modelId], queryFn: () => api.modelStatus(modelId), enabled: !!modelId, refetchInterval: 2000 })
  const start = useMutation({ mutationFn: (vars: { modelId: string, mode: 'edge'|'fast'|'deep', file: File }) => api.inferModel(vars.modelId, vars.mode, vars.file) })
  const cancel = useMutation({ mutationFn: (modelId: string) => api.cancelTraining(modelId) })
  return (
    <div className="space-y-6">
      <div><h1 className="text-2xl font-bold">Inference</h1><p className="text-gray-500">Run predictions</p></div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card className="p-6">
          <h3 className="text-lg font-semibold mb-4">Upload Data</h3>
          <div className="space-y-4">
            <div>
              <Label>Model</Label>
              <select className="w-full border border-black/20 rounded px-3 py-2" value={modelId} onChange={(e) => setModelId(e.target.value)}>
                <option value="" disabled>Select a model</option>
                {(models.data?.models || []).map((m: any) => (<option key={m.id} value={m.id}>{m.id} ({m.status})</option>))}
              </select>
            </div>
            {modelId && (
              <div>
                <Label>Modes</Label>
                <div className={`flex gap-2 mt-2 flex-wrap ${modeTouched && !mode ? 'ring-2 ring-red-500 rounded border-2 border-red-500 p-1' : ''}`}>
                  {(() => {
                    const model = (models.data?.models || []).find((m:any)=>m.id===modelId)
                    const modes = ([...(model?.modes_supported || [])] as Array<'edge'|'fast'|'deep'>).sort((a,b)=> ['edge','fast','deep'].indexOf(a) - ['edge','fast','deep'].indexOf(b))
                    return modes.length ? modes.map((m) => (
                      <Button
                        key={m}
                        className={`${mode===m ? '!bg-black !text-white !border-black' : 'bg-white text-black border border-black/20'} rounded`}
                        onClick={() => { setMode(m); setModeTouched(true) }}
                      >
                        {m}
                      </Button>
                    )) : <div className="text-xs muted">No supported modes detected</div>
                  })()}
                </div>
                {modeTouched && !mode && (<div className="text-xs text-red-600 mt-1">Please select a mode</div>)}
              </div>
            )}
            <div><Label>Select file</Label><Input type="file" onChange={(e) => setFile(e.target.files?.[0] || null)} accept=".csv" /></div>
            <Button 
              onClick={async () => { 
                setModeTouched(true); 
                if (!mode) { 
                  setErrorMsg('Please select a mode'); 
                  return; 
                } 
                setErrorMsg(''); 
                if (file && modelId && mode) {
                  setIsLoading(true);
                  start.mutate({ modelId, mode: mode as any, file });
                  setTimeout(() => setIsLoading(false), 3000);
                }
              }} 
              disabled={!file || !modelId || start.isPending || isLoading} 
              className="w-full flex items-center justify-center gap-2"
            >
              {(start.isPending || isLoading) && (
                <div className="w-4 h-4 border-2 border-gray-400 border-t-transparent rounded-full animate-spin"></div>
              )}
              {start.isPending ? 'Queued…' : isLoading ? 'Starting…' : 'Start Inference'}
            </Button>
            {errorMsg && (<div className="text-xs text-red-600 mt-2">{errorMsg}</div>)}
          </div>
        </Card>
        <Card className="p-6">
          <h3 className="text-lg font-semibold mb-4">Status & Logs</h3>
          {modelId ? (
            <>
              <div className="flex items-center gap-2 mb-2">
                <div className="text-sm">Status:</div>
                {status.data?.status === 'READY' ? (
                  <span className="inline-block px-2 py-1 rounded text-xs bg-green-600 text-white">READY</span>
                ) : (
                  <>
                    <span className="inline-block px-2 py-1 rounded text-xs bg-yellow-500 text-black">{status.data?.status || 'unknown'}</span>
                    {status.data?.status === 'TRAINING' && (
                      <Button onClick={() => modelId && cancel.mutate(modelId)} disabled={!modelId || cancel.isPending}>Cancel Training</Button>
                    )}
                  </>
                )}
                {status.data?.status === 'READY' && (
                  <a className="text-sm underline" href={api.downloadResultsUrl(modelId)} target="_blank" rel="noreferrer">Download results.csv</a>
                )}
              </div>
              <ProgressLive lines={status.data?.logs?.inference} busy={status.data?.status !== 'READY'} className="mb-2" idleText="Waiting for inference…" />
              <div className="text-xs font-mono whitespace-pre-wrap bg-gray-50 p-3 rounded h-64 overflow-auto">{[...(status.data?.logs?.inference || [])].join('\n') || 'No logs yet'}</div>
              <div className="text-xs font-mono whitespace-pre-wrap bg-gray-50 p-3 rounded h-64 overflow-auto mt-3">{[...(status.data?.logs?.training || [])].join('\n') || 'Training logs'}</div>
            </>
          ) : <div className="text-sm muted">Select a model to view status</div>}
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

