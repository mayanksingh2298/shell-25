import React, { useEffect, useMemo, useState, useRef } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Card, Button, Input, Label } from '../components/ui'
import { ProgressLive } from '../components/ProgressLive'
import { InfoTip } from '../components/InfoTip'
import { api, API_BASE } from '../services/api'

export const BlendLabPage: React.FC = () => {
  const [columns, setColumns] = useState<string[]>([])
  const [samples, setSamples] = useState<any[]>([])
  const [modelId, setModelId] = useState('')
  const [mode, setMode] = useState<'edge'|'fast'|'deep'|''>('')
  const [row, setRow] = useState<Record<string, any>>({})
  const [modeTouched, setModeTouched] = useState(false)
  const [errorMsg, setErrorMsg] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const modelsQuery = useQuery({ queryKey: ['models'], queryFn: api.models, refetchInterval: 5000 })

  useEffect(() => {
    api.liveSamples().then((d)=>{ setColumns(d.columns||[]); setSamples(d.rows||[]) })
  }, [])

  const fractionKeys = useMemo(() => columns.filter(c=>c.endsWith('_fraction')), [columns])
  const propertyKeys = useMemo(() => columns.filter(c=>c.includes('_Property')), [columns])
  const propertiesByComponent = useMemo(() => {
    const by: Record<number, string[]> = {1:[],2:[],3:[],4:[],5:[]}
    propertyKeys.forEach((k) => {
      const m = k.match(/^Component(\d+)_Property(\d+)$/)
      if (m) {
        const comp = Number(m[1]) as 1|2|3|4|5
        by[comp].push(k)
      }
    })
    ;([1,2,3,4,5] as const).forEach((comp)=>{
      by[comp] = by[comp].sort((a,b)=> Number(a.split('_Property')[1]) - Number(b.split('_Property')[1]))
    })
    return by
  }, [propertyKeys])

  // initialize with first sample
  useEffect(() => {
    if (columns.length && samples.length && Object.keys(row).length===0){
      const base = { ...samples[0] }
      base['ID'] = 0
      // Round all numeric inputs to 3 decimals initially
      columns.forEach((k) => {
        if (k === 'ID') return
        const v: any = (base as any)[k]
        if (typeof v === 'number') {
          ;(base as any)[k] = Number(v.toFixed(3))
        } else if (v !== undefined && v !== null && v !== '' && !Number.isNaN(Number(v))) {
          ;(base as any)[k] = Number(Number(v).toFixed(3))
        }
      })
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
    // Round to 3 decimals for display
    columns.forEach((k) => {
      if (k === 'ID') return
      const v: any = (base as any)[k]
      if (typeof v === 'number') {
        ;(base as any)[k] = Number(v.toFixed(3))
      } else if (v !== undefined && v !== null && v !== '' && !Number.isNaN(Number(v))) {
        ;(base as any)[k] = Number(Number(v).toFixed(3))
      }
    })
    setRow(base)
  }

  const allFilled = useMemo(()=> {
    return [...fractionKeys, ...propertyKeys].every(k => row[k] !== undefined && row[k] !== null && row[k] !== '')
  }, [row, fractionKeys, propertyKeys])

  const [status, setStatus] = useState<any>(null)
  const [preds, setPreds] = useState<Record<string, any> | null>(null)
  const [shap, setShap] = useState<Record<string, any> | null>(null)
  const [mlpGxi, setMlpGxi] = useState<any|null>(null)
  const messagesEndRef = useRef<HTMLDivElement | null>(null)
  // Chat state (only active once predictions arrive)
  const [chatInput, setChatInput] = useState('')
  const [chatPending, setChatPending] = useState(false)
  const [chatMessages, setChatMessages] = useState<Array<{ role: 'user' | 'assistant'; content: string; timestamp?: Date }>>([
    { role: 'assistant', content: 'Hello! I\'m your live blend assistant. Once you run predictions, I can help explain what drives your targets and suggest how to adjust inputs for better results.', timestamp: new Date() },
  ])

  const canChat = Boolean(preds)

  const handleChatSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!canChat) return
    const text = chatInput.trim()
    if (!text || text.length > 300) return
    const outgoingHistory: Array<{ role: 'user' | 'assistant'; content: string; timestamp?: Date }> = [...chatMessages, { role: 'user' as const, content: text, timestamp: new Date() }]
    setChatMessages(outgoingHistory)
    setChatInput('')
    setChatPending(true)
    try {
      const payload = {
        row,
        predictions: preds,
        shap,
        mlp_gxi: mlpGxi,
        messages: outgoingHistory.map((m) => ({ role: m.role, content: m.content })),
      }
      const res = await api.liveBlendChat(payload)
      const reply: string = res?.message?.content || 'I could not generate a response right now.'
      setChatMessages((m) => [...m, { role: 'assistant', content: reply, timestamp: new Date() }])
    } catch (_err) {
      setChatMessages((m) => [
        ...m,
        { role: 'assistant', content: 'I\'m sorry, I\'m having trouble connecting right now. Please try again in a moment, or refresh the page if the issue persists.', timestamp: new Date() },
      ])
    } finally {
      setChatPending(false)
    }
  }

  // Auto-scroll to bottom when new messages arrive
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatMessages, chatPending])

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
    <div className="space-y-6 xl:pr-[380px]">
      <div><h1 className="text-2xl font-bold">Live Blend</h1><p className="text-gray-500">Single-row inference with manual inputs</p></div>
      <div className="grid grid-cols-1 gap-6">
        <Card className="p-6 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2"><h3 className="text-lg font-semibold">Manual Inputs</h3><InfoTip text={'Set the 5 component fractions (sum=1) and 10 properties for each component. Use Randomize to load a sample from test data.'} /></div>
            <Button onClick={randomizeFromSamples}>Randomize</Button>
          </div>
          <div className="grid grid-cols-1 gap-4">
            <div>
              <div className="font-medium mb-2 flex items-center gap-2">Component Fractions <InfoTip text={'Slide to set the mixture fractions. The 5th adjusts so total remains 1. Values are normalized.'} /></div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
                {fractionKeys.map((k) => (
                  <div key={k} className="space-y-1">
                    <Label>{k}</Label>
                    <input type="range" min={0} max={1} step={0.01} value={row[k] ?? 0} onChange={(e)=> normalizeFractions(k, parseFloat(e.target.value))} />
                    <div className="text-xs muted">{Number(row[k]||0).toFixed(3)}</div>
                  </div>
                ))}
              </div>
            </div>
            <div>
              <div className="font-medium mb-2 flex items-center gap-2">Component Properties <InfoTip text={'Enter the ten normalized properties for each component. Inputs snap to 3 decimals.'} /></div>
              <div className="space-y-4">
                {([1,2,3,4,5] as const).map((comp)=> (
                  <div key={comp} className="space-y-2">
                    <div className="text-sm font-medium">Component {comp}</div>
                    <div className="grid grid-cols-2 sm:grid-cols-5 lg:grid-cols-10 gap-3">
                      {propertiesByComponent[comp].map((k, idx) => (
                        <div key={k} className="space-y-1">
                          <Label className="truncate" title={k}>{`Property ${idx+1}`}</Label>
                          <Input type="number" step={0.001} value={row[k] ?? ''} onChange={(e)=> setRow(prev=>({...prev, [k]: e.target.value}))} onBlur={(e)=> setRow(prev=>({...prev, [k]: Number(Number(e.target.value||0).toFixed(3))}))} />
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </Card>
        <Card className="p-6 space-y-4">
          <div className="flex items-center gap-2"><h3 className="text-lg font-semibold">Create Blend</h3><InfoTip text={'Pick a trained model and mode, then run inference for this single row. Status and logs stream below.'} /></div>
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
                    const modes = ([...(m?.modes_supported || [])] as Array<'edge'|'fast'|'deep'>).sort((a,b)=> ['edge','fast','deep'].indexOf(a) - ['edge','fast','deep'].indexOf(b))
                    return modes.length ? modes.map((mm) => (
                      <Button key={mm} className={`${mode===mm ? '!bg-black !text-white !border-black' : 'bg-white text-black border border-black/20'} rounded`} onClick={() => { setMode(mm); setModeTouched(true) }}>{mm}</Button>
                    )) : <div className="text-xs muted">No supported modes detected</div>
                  })()}
                </div>
              </div>
            )}
            <div className="flex items-center gap-2">
              <Button 
                onClick={async () => { 
                  setModeTouched(true); 
                  if (!allFilled || !modelId || !mode) { 
                    setErrorMsg('Fill all inputs, pick model and mode'); 
                    return; 
                  } 
                  setErrorMsg(''); 
                  setIsLoading(true);
                  await api.inferSingle(modelId, mode as any, row);
                  setTimeout(() => setIsLoading(false), 3000);
                }}
                disabled={isLoading}
                className="flex items-center gap-2"
              >
                {isLoading && (
                  <div className="w-4 h-4 border-2 border-gray-400 border-t-transparent rounded-full animate-spin"></div>
                )}
                {isLoading ? 'Running…' : 'Run'}
              </Button>
              {errorMsg && <span className="text-xs text-red-600">{errorMsg}</span>}
            </div>
            <div className="flex items-center gap-2">
              <div className="text-sm">Status:</div>
              {status?.status === 'READY' ? (<span className="inline-block px-2 py-1 rounded text-xs bg-green-600 text-white">READY</span>) : (<span className="inline-block px-2 py-1 rounded text-xs bg-yellow-500 text-black">{status?.status||'unknown'}</span>)}
            </div>
            <ProgressLive lines={status?.logs?.inference} busy={isLoading || (status?.status !== 'READY' && status?.status !== undefined && status?.status !== 'unknown')} className="mb-2" idleText="Running single-row inference…" />
            <div className="text-xs font-mono whitespace-pre-wrap bg-gray-50 p-3 rounded h-64 overflow-auto">{[...(status?.logs?.inference || [])].join('\n') || 'No logs yet'}</div>
            {preds && (
              <div className="pt-4">
                <div className="flex items-center gap-2 mb-2"><h4 className="font-semibold">Predicted Blend Properties</h4><InfoTip text={'Model outputs for BlendProperty1–10. Values are shown to 3 decimals.'} /></div>
                <div className="grid grid-cols-2 md:grid-cols-5 gap-2 text-sm">
                  {Object.entries(preds)
                    .sort((a,b)=> Number(a[0].replace('BlendProperty','')) - Number(b[0].replace('BlendProperty','')))
                    .map(([k,v]) => (
                      <div key={k} className="flex items-center justify-between p-2 border border-black/10 rounded"><span>{k}</span><span>{Number(v).toFixed(3)}</span></div>
                    ))}
                </div>
              </div>
            )}
            {(shap || mlpGxi) && (
              <div className="pt-6 grid grid-cols-1 lg:grid-cols-2 gap-6">
                {shap && (
                  <div>
                    <div className="flex items-center gap-2 mb-2"><h4 className="font-semibold">CatBoost contributions</h4><InfoTip text={'For each target, see how MLP (black) and TabPFN (gray) meta-features push the CatBoost ensemble prediction up or down.'} /></div>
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
                      if (!entries.length) return <div className="text-xs text-gray-500">Only available for fast and deep modes</div>
                      const R = Math.max(...entries.map(e=>e.mag)) || 1
                      const sorted = entries.sort((a,b)=> Number(a.key.replace('BlendProperty','')) - Number(b.key.replace('BlendProperty','')))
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
                                  <div className="absolute left-1/2 top-0 bottom-0 w-px bg-gray-300" />
                                  <div className={`absolute top-0 h-1/2 ${mlp>=0? 'bg-black':'bg-black/30'}`} style={{left: mlp>=0? '50%': `${50 - mlpW*50}%`, width: `${mlpW*50}%`}} title={`MLP ${mlp.toFixed(3)}`}/>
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
                  <div>
                    <div className="flex items-center gap-2 mb-2"><h4 className="font-semibold">Prediction sensitivity</h4><InfoTip text={'Gradient × Input reveals which fractions and properties most affect each target for this row.'} /></div>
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
            )}
          </div>
        </Card>
      </div>
      {/* Right-side floating chat panel - Live Blend Assistant */}
      <div className="hidden xl:block fixed right-4 top-20 bottom-4 w-[380px] z-30">
        <Card className="h-full flex flex-col shadow-xl border-gray-200">
          {/* Header */}
          <div className="p-4 border-b bg-gradient-to-r from-gray-50 to-white">
            <div className="flex items-center gap-2 mb-1">
              <div className={`w-2 h-2 rounded-full ${canChat ? 'bg-green-500 animate-pulse' : 'bg-gray-400'}`}></div>
              <div className="text-base font-semibold text-gray-800">Live Blend Assistant</div>
            </div>
            <div className="text-xs text-gray-600">
              {canChat ? 'Ask about predictions, drivers, and optimization tips' : 'Run predictions to start chatting'}
            </div>
          </div>
          
          {/* Messages area */}
          <div className="flex-1 overflow-auto p-4 space-y-3 bg-gray-50/30">
            {chatMessages.map((m, i) => (
              <div key={i} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                <div className={`flex flex-col max-w-[85%]`}>
                  <div
                    className={`px-4 py-2.5 rounded-2xl text-xs leading-relaxed shadow-sm ${
                      m.role === 'user' 
                        ? 'bg-black text-white rounded-br-md' 
                        : 'bg-white text-gray-800 border border-gray-200 rounded-bl-md'
                    }`}
                  >
                    {m.content}
                  </div>
                  {m.timestamp && (
                    <div className={`text-[10px] text-gray-400 mt-1 px-1 ${
                      m.role === 'user' ? 'text-right' : 'text-left'
                    }`}>
                      {m.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </div>
                  )}
                </div>
              </div>
            ))}
            {chatPending && (
              <div className="flex justify-start">
                <div className="bg-white border border-gray-200 rounded-2xl rounded-bl-md px-4 py-2.5 shadow-sm">
                  <div className="flex items-center gap-1 text-xs text-gray-500">
                    <div className="flex space-x-1">
                      <div className="w-1 h-1 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '0ms' }}></div>
                      <div className="w-1 h-1 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '150ms' }}></div>
                      <div className="w-1 h-1 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '300ms' }}></div>
                    </div>
                    <span className="ml-2">Analyzing...</span>
                  </div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
          
          {/* Input area */}
          <div className="p-4 bg-white border-t">
            <form onSubmit={handleChatSubmit} className="space-y-3">
              <div className="relative">
                <Input
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  placeholder={canChat ? 'Ask about targets, drivers, optimization...' : 'Run model to enable chat'}
                  className="text-sm pr-20 py-3 px-4 rounded-xl border-gray-300 focus:border-black min-h-[44px] w-full focus:outline-none"
                  disabled={!canChat || chatPending}
                  maxLength={300}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault()
                      handleChatSubmit(e)
                    }
                  }}
                />
                <Button 
                  type="submit" 
                  disabled={!canChat || !chatInput.trim() || chatPending}
                  className="absolute right-2 top-2 h-10 w-10 p-0 rounded-lg !bg-black hover:!bg-gray-800 !text-white disabled:!bg-gray-300 disabled:!text-gray-500 shadow-sm !border-0"
                >
                  {chatPending ? (
                    <div className="w-4 h-4 border border-white border-t-transparent rounded-full animate-spin"></div>
                  ) : (
                    <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
                      <path d="M10.894 2.553a1 1 0 00-1.788 0l-7 14a1 1 0 001.169 1.409l5-1.429A1 1 0 009 15.571V11a1 1 0 112 0v4.571a1 1 0 00.725.962l5 1.428a1 1 0 001.17-1.408l-7-14z" />
                    </svg>
                  )}
                </Button>
              </div>
              <div className="flex items-center justify-between text-[10px] text-gray-500">
                <span>Press Enter to send, Shift+Enter for new line</span>
                <span className={`${chatInput.length > 250 ? 'text-orange-500' : chatInput.length > 200 ? 'text-yellow-600' : ''}`}>{chatInput.length}/300</span>
              </div>
            </form>
          </div>
        </Card>
      </div>
    </div>
  )
}

