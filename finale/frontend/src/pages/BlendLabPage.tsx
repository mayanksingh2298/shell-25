import React, { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Card, Button, Input, Label } from '../components/ui'
import { api, API_BASE } from '../services/api'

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
  const [shap, setShap] = useState<Record<string, any> | null>(null)
  const [mlpGxi, setMlpGxi] = useState<any|null>(null)
  // Single-open accordion: only one target expanded at a time
  const [openTarget, setOpenTarget] = useState<string | null>(null)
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
        try {
          const sp = await fetch(`${API_BASE}/models/${modelId}/shap_single.json`).then(r=> r.ok ? r.json() : null)
          if (sp) setShap(sp)
        } catch(e){}
        try {
          const mg = await fetch(`${API_BASE}/models/${modelId}/mlp_gxi_single.json`).then(r=> r.ok ? r.json() : null)
          if (mg) setMlpGxi(mg)
        } catch(e){}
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
            {shap && (
              <div className="pt-4">
                <div className="flex items-center gap-4 text-xs mb-2">
                  <div className="flex items-center gap-1"><span className="inline-block w-4 h-2 bg-black"/> MLP</div>
                  <div className="flex items-center gap-1"><span className="inline-block w-4 h-2 bg-gray-500"/> TabPFN</div>
                  <div className="text-gray-500">Right = push up, Left = push down</div>
                </div>
                {(() => {
                  const entries = Object.keys(shap).filter(k=>k.startsWith('BlendProperty')).map((k) => {
                    const s = shap![k]
                    if (!s || s.shap_unavailable) return null
                    const mlp = Number(s.shap?.mlp || 0)
                    const pfn = Number(s.shap?.tabpfn || 0)
                    const mag = Math.abs(mlp) + Math.abs(pfn)
                    return { key: k, mlp, pfn, mag }
                  }).filter(Boolean) as Array<{key:string, mlp:number, pfn:number, mag:number}>
                  if (!entries.length) return <div className="text-xs text-gray-500">No SHAP available</div>
                  const R = Math.max(...entries.map(e=>e.mag)) || 1
                  // Sort BlendProperty1..10 in numeric order
                  const sorted = entries.sort((a,b)=> {
                    const ai = Number(a.key.replace('BlendProperty','')) || 0
                    const bi = Number(b.key.replace('BlendProperty','')) || 0
                    return ai - bi
                  })
                  return (
                    <div className="space-y-3">
                      {sorted.map(({key, mlp, pfn}) => {
                        const mlpW = Math.abs(mlp)/R
                        const pfnW = Math.abs(pfn)/R
                        const rowH = 14
                        return (
                          <div key={key} className="space-y-1">
                            <div className="flex items-center justify-between text-xs"><span>{key}</span><span>{(mlp>=0?'+':'')+mlp.toFixed(3)} / {(pfn>=0?'+':'')+pfn.toFixed(3)}</span></div>
                            <div className="relative w-full" style={{height: rowH}}>
                              {/* zero line */}
                              <div className="absolute left-1/2 top-0 bottom-0 w-px bg-gray-300" />
                              {/* MLP bar */}
                              <div className={`absolute top-0 h-1/2 ${mlp>=0? 'bg-black':'bg-black/30'}`} style={{left: mlp>=0? '50%': `${50 - mlpW*50}%`, width: `${mlpW*50}%`}} title={`MLP ${mlp.toFixed(3)}`}/>
                              {/* TabPFN bar */}
                              <div className={`absolute bottom-0 h-1/2 ${pfn>=0? 'bg-gray-500':'bg-gray-200'}`} style={{left: pfn>=0? '50%': `${50 - pfnW*50}%`, width: `${pfnW*50}%`}} title={`TabPFN ${pfn.toFixed(3)}`}/>
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  )
                })()}
              </div>
            )}
            {mlpGxi && (
              <div className="pt-6">
                <h4 className="font-semibold mb-2">Prediction sensitivity</h4>
                <div className="text-xs text-gray-500 mb-4">Expand a target to see all fractions and top properties impacts</div>
                <div className="space-y-3">
                  {Array.from({length:10}).map((_,i)=>{
                    const tn = `BlendProperty${i+1}`
                    const isOpen = openTarget === tn
                    const toggle = () => setOpenTarget(prev => prev === tn ? null : tn)
                    // Fractions map (5 entries)
                    const frMap = (mlpGxi?.summary?.fractions?.[tn]) || (mlpGxi?.fractions?.[tn]) || {}
                    const frEntries = Object.entries(frMap as Record<string, number>) as Array<[string, number]>
                    const frMax = Math.max(1e-9, ...frEntries.map(([,v])=> Math.abs(Number(v)||0)))
                    // Properties list (derive best-5 from any available structure)
                    let propList: Array<{feature:string, value:number}> = []
                    const maybeArr = (mlpGxi?.summary?.properties?.[tn]) || (mlpGxi?.summary?.top_props?.[tn]) || []
                    if (Array.isArray(maybeArr)) {
                      propList = (maybeArr as Array<any>).map((o)=> ({ feature: String(o.feature ?? o[0] ?? ''), value: Number(o.value ?? o[1] ?? 0)}))
                    } else if (maybeArr && typeof maybeArr === 'object') {
                      propList = Object.entries(maybeArr as Record<string, number>).map(([f,v])=> ({feature:f, value:Number(v)}))
                    }
                    propList = propList.sort((a,b)=> Math.abs(b.value) - Math.abs(a.value)).slice(0,5)
                    const propMax = Math.max(1e-9, ...propList.map(p=> Math.abs(p.value)))
                    return (
                      <div key={tn} className="border border-black/10 rounded">
                        <button type="button" onClick={toggle} className="w-full flex items-center justify-between px-4 py-3 text-left">
                          <span className="font-medium">{tn}</span>
                          <span className="text-sm text-gray-500">{isOpen? 'Hide' : 'Show'}</span>
                        </button>
                        <div className={`transition-all duration-300 ease-in-out overflow-hidden ${isOpen ? 'max-h-[1200px] opacity-100' : 'max-h-0 opacity-0'}`}>
                          <div className="px-4 pb-4 space-y-6">
                            <div>
                              <div className="font-medium mb-2">Fractions impact</div>
                              <div className="space-y-2">
                                {frEntries.length ? frEntries.map(([name,val])=>{
                                  const w = (Math.abs(Number(val)||0) / frMax) * 100
                                  return (
                                    <div key={name} className="space-y-1">
                                      <div className="flex items-center justify-between text-xs"><span>{name}</span><span className="text-gray-500">{(Number(val)>=0?'+':'')+Number(val).toFixed(3)}</span></div>
                                      <div className="w-full h-2 bg-gray-100 rounded overflow-hidden"><div className="h-2 bg-black" style={{width: w+'%'}}/></div>
                                    </div>
                                  )
                                }) : <div className="text-xs text-gray-500">No fractions attribution available</div>}
                              </div>
                            </div>
                            <div>
                              <div className="font-medium mb-2">Top properties impact</div>
                              <div className="space-y-2">
                                {propList.length ? propList.map(({feature,value})=>{
                                  const w = (Math.abs(value) / propMax) * 100
                                  return (
                                    <div key={feature} className="space-y-1">
                                      <div className="flex items-center justify-between text-xs"><span>{feature}</span><span className="text-gray-500">{(value>=0?'+':'')+value.toFixed(3)}</span></div>
                                      <div className="w-full h-2 bg-gray-100 rounded overflow-hidden"><div className="h-2 bg-black" style={{width: w+'%'}}/></div>
                                    </div>
                                  )
                                }) : <div className="text-xs text-gray-500">No property attribution available</div>}
                              </div>
                            </div>
                          </div>
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            )}
          </div>
        </Card>
      </div>
    </div>
  )
}

