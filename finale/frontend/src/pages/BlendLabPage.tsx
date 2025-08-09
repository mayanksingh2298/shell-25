import React, { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Card, Button, Input, Label } from '../components/ui'
import { api } from '../services/api'

export const BlendLabPage: React.FC = () => {
  const [columns, setColumns] = useState<string[]>([])
  const [samples, setSamples] = useState<any[]>([])
  const [modelId, setModelId] = useState('')
  const [mode, setMode] = useState<'edge'|'fast'|'deep'|''>('')
  const [row, setRow] = useState<Record<string, any>>({})
  const [modeTouched, setModeTouched] = useState(false)
  const [errorMsg, setErrorMsg] = useState('')
  const modelsQuery = useQuery({ queryKey: ['models'], queryFn: api.models, refetchInterval: 5000 })

  useEffect(() => {
    api.liveSamples().then((d)=>{ setColumns(d.columns||[]); setSamples(d.rows||[]) })
  }, [])

  const fractionKeys = useMemo(() => columns.filter(c=>c.endsWith('_fraction')), [columns])
  const propertyKeys = useMemo(() => columns.filter(c=>c.includes('_Property')), [columns])

  // initialize with first sample
  useEffect(() => {
    if (columns.length && samples.length && Object.keys(row).length===0){
      const base = { ...samples[0] }
      base['ID'] = 0
      setRow(base)
    }
  }, [columns, samples])

  const normalizeFractions = (changedKey: string, value: number) => {
    if (fractionKeys.length < 5) return
    const fifthKey = fractionKeys[4]
    const capped = Math.max(0, Math.min(1, value))
    if (changedKey === fifthKey) {
      // Recompute fifth as 1 - sum(first four)
      const sumFirst4 = fractionKeys.slice(0,4).reduce((s,k)=> s + (Number(row[k])||0), 0)
      const remaining = Math.max(0, 1 - sumFirst4)
      setRow(prev => ({ ...prev, [fifthKey]: remaining }))
    } else {
      const newRow = { ...row, [changedKey]: capped }
      const sumFirst4 = fractionKeys.slice(0,4).reduce((s,k)=> s + (Number(newRow[k])||0), 0)
      const remaining = Math.max(0, 1 - sumFirst4)
      newRow[fifthKey] = remaining
      setRow(newRow)
    }
  }

  const randomizeFromSamples = () => {
    if (!samples.length) return
    const idx = Math.floor(Math.random()*Math.min(50, samples.length))
    const base = { ...samples[idx] }
    base['ID'] = 0
    setRow(base)
  }

  const allFilled = useMemo(()=> {
    return [...fractionKeys, ...propertyKeys].every(k => row[k] !== undefined && row[k] !== null && row[k] !== '')
  }, [row, fractionKeys, propertyKeys])

  const [status, setStatus] = useState<any>(null)
  const [preds, setPreds] = useState<Record<string, any> | null>(null)
  useEffect(() => {
    let t: any
    if (modelId){
      const poll = async () => { setStatus(await api.modelStatus(modelId)); t = setTimeout(poll, 2000) }
      poll()
    }
    return () => t && clearTimeout(t)
  }, [modelId])

  useEffect(() => {
    const load = async () => {
      if (status?.status === 'READY' && modelId){
        try {
          const txt = await fetch(api.downloadResultsUrl(modelId)).then(r=>r.text())
          const [headerLine, dataLine] = txt.trim().split(/\r?\n/)
          const headers = headerLine.split(',')
          const values = dataLine?.split(',') || []
          const obj: Record<string, any> = {}
          headers.forEach((h, i) => obj[h] = values[i])
          const bp: Record<string, any> = {}
          Object.keys(obj).forEach(k => { if (k.startsWith('BlendProperty')) bp[k] = obj[k] })
          setPreds(bp)
        } catch(e){ /* ignore */ }
      }
    }
    load()
  }, [status, modelId])

  return (
    <div className="space-y-6">
      <div><h1 className="text-2xl font-bold">Live Blend</h1><p className="text-gray-500">Single-row inference with manual inputs</p></div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card className="p-6 space-y-4">
          <div className="flex items-center justify-between"><h3 className="text-lg font-semibold">Fractions</h3><Button onClick={randomizeFromSamples}>Randomize</Button></div>
          {fractionKeys.map((k, idx) => (
            <div key={k} className="space-y-1">
              <Label>{k}</Label>
              <input type="range" min={0} max={1} step={0.01} value={row[k] ?? 0} onChange={(e)=> normalizeFractions(k, parseFloat(e.target.value))} />
              <div className="text-xs muted">{Number(row[k]||0).toFixed(2)}</div>
            </div>
          ))}
          <h3 className="text-lg font-semibold mt-4">Component Properties</h3>
          <div className="grid grid-cols-2 gap-3">
            {propertyKeys.map((k) => (
              <div key={k} className="space-y-1">
                <Label>{k}</Label>
                <Input type="number" value={row[k] ?? ''} onChange={(e)=> setRow(prev=>({...prev, [k]: e.target.value}))} />
              </div>
            ))}
          </div>
        </Card>
        <Card className="p-6 space-y-4">
          <h3 className="text-lg font-semibold">Run</h3>
          <div className="space-y-3">
            <div>
              <Label>Model</Label>
              <select className="w-full border border-black/20 rounded px-3 py-2" value={modelId} onChange={(e)=> { setModelId(e.target.value); setMode('') }}>
                <option value="" disabled>Select a model</option>
                {(modelsQuery.data?.models || []).map((m:any)=> (<option key={m.id} value={m.id}>{m.id} ({m.status})</option>))}
              </select>
            </div>
            {modelId && (
              <div>
                <Label>Modes</Label>
                <div className={`flex gap-2 mt-2 flex-wrap ${modeTouched && !mode ? 'ring-2 ring-red-500 rounded border-2 border-red-500 p-1' : ''}`}>
                  {(() => {
                    const m = (modelsQuery.data?.models || []).find((x:any)=> x.id===modelId)
                    const modes = (m?.modes_supported || []) as Array<'edge'|'fast'|'deep'>
                    return modes.length ? modes.map((mm) => (
                      <Button key={mm} className={`${mode===mm ? '!bg-black !text-white !border-black' : 'bg-white text-black border border-black/20'} rounded`} onClick={() => { setMode(mm); setModeTouched(true) }}>{mm}</Button>
                    )) : <div className="text-xs muted">No supported modes detected</div>
                  })()}
                </div>
              </div>
            )}
            <div className="flex items-center gap-2">
              <Button onClick={async ()=>{ setModeTouched(true); if (!allFilled || !modelId || !mode) { setErrorMsg('Fill all inputs, pick model and mode'); return; } setErrorMsg(''); await api.inferSingle(modelId, mode as any, row) }}>Run</Button>
              {errorMsg && <span className="text-xs text-red-600">{errorMsg}</span>}
            </div>
            <div className="flex items-center gap-2">
              <div className="text-sm">Status:</div>
              {status?.status === 'READY' ? (<span className="inline-block px-2 py-1 rounded text-xs bg-green-600 text-white">READY</span>) : (<span className="inline-block px-2 py-1 rounded text-xs bg-yellow-500 text-black">{status?.status||'unknown'}</span>)}
            </div>
            <div className="text-xs font-mono whitespace-pre-wrap bg-gray-50 p-3 rounded h-64 overflow-auto">{[...(status?.logs?.inference || [])].join('\n') || 'No logs yet'}</div>
            {preds && (
              <div className="pt-4">
                <h4 className="font-semibold mb-2">Predicted Blend Properties</h4>
                <div className="grid grid-cols-2 gap-2 text-sm">
                  {Object.entries(preds).map(([k,v]) => (<div key={k} className="flex items-center justify-between p-2 border border-black/10 rounded"><span>{k}</span><span>{Number(v).toFixed(6)}</span></div>))}
                </div>
              </div>
            )}
          </div>
        </Card>
      </div>
    </div>
  )
}

