import React, { useRef, useState, useEffect } from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import { api } from '../services/api'
import { Card, Button, Input, Label, Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '../components/ui'
import { InfoTip } from '../components/InfoTip'

// Minimal chart blocks using plain SVG for a clean black & white look
const Histogram: React.FC<{ data?: { bins: number[]; counts: number[] } }> = ({ data }) => {
  const bins = data?.bins || []
  const counts = data?.counts || []
  const max = Math.max(1, ...counts)
  return (
    <svg viewBox="0 0 100 40" className="w-full h-28 bg-white">
      {counts.map((c, i) => (
        <rect key={i} x={(i * 100) / counts.length} y={40 - (c / max) * 38} width={100 / counts.length - 0.5} height={(c / max) * 38} fill="#000" />
      ))}
    </svg>
  )
}

export const DataAnalysisPage: React.FC = () => {
  const { data, isLoading, refetch } = useQuery({ queryKey: ['da-default'], queryFn: api.dataAnalysisDefault })
  const [file, setFile] = useState<File | null>(null)
  const upload = useMutation({ mutationFn: api.dataAnalysisUpload, onSuccess: () => {} })
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const messagesEndRef = useRef<HTMLDivElement | null>(null)

  // Chat state for data analysis assistant
  const [chatInput, setChatInput] = useState('')
  const [chatPending, setChatPending] = useState(false)
  const [chatMessages, setChatMessages] = useState<Array<{ role: 'user' | 'assistant'; content: string; timestamp?: Date }>>([
    { role: 'assistant', content: 'Hello! I\'m your data analysis assistant. I can help you understand correlations, difficulty metrics, distributions, and insights from your dataset. What would you like to know?', timestamp: new Date() },
  ])

  const handleChatSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    const text = chatInput.trim()
    if (!text || text.length > 300) return
    // Build the outgoing history deterministically from current state
    const outgoingHistory: Array<{ role: 'user' | 'assistant'; content: string; timestamp?: Date }> = [
      ...chatMessages,
      { role: 'user', content: text, timestamp: new Date() },
    ]
    // Optimistically reflect on UI
    setChatMessages(outgoingHistory)
    setChatInput('')
    setChatPending(true)
    try {
      const payload: any = { analysis, messages: outgoingHistory }
      const res = await api.dataAnalysisChat(payload)
      const reply: string = res?.message?.content || 'I could not generate a response right now.'
      setChatMessages((m) => [...m, { role: 'assistant', content: reply, timestamp: new Date() }])
    } catch (_err) {
      // Fallback response
      setChatMessages((m) => [
        ...m,
        {
          role: 'assistant',
          content: 'I\'m sorry, I\'m having trouble connecting right now. Please try again in a moment, or refresh the page if the issue persists.',
          timestamp: new Date()
        },
      ])
    } finally {
      setChatPending(false)
    }
  }

  // Prefer uploaded analysis if present; fall back to default
  const analysis: any = upload.data ?? data
  const stats = analysis?.stats || {}
  const fractions: string[] = stats.fractions || []
  const targets: string[] = stats.targets || []
  const usingUpload = Boolean(upload.data)

  const short = (t: string) => t.replace('BlendProperty', 'Prop')

  // Auto-scroll to bottom when new messages arrive
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatMessages, chatPending])

  return (
    <div className="space-y-8 xl:pr-[380px]">
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold">Data Analysis</h1>
          <p className="muted">Source: {usingUpload ? 'Uploaded file' : 'finale/data/train.csv'}</p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <Label className="sr-only">Upload CSV</Label>
          <input
            ref={fileInputRef as any}
            type="file"
            accept=".csv"
            className="hidden"
            onChange={(e) => setFile(e.target.files?.[0] || null)}
          />
          <Button
            className="whitespace-nowrap"
            onClick={() => (fileInputRef as any).current?.click()}
          >
            Choose CSV
          </Button>
          <span
            className="text-sm text-gray-600 italic cursor-default max-w-[40ch] truncate"
            title={file?.name || 'No file selected'}
            aria-live="polite"
          >
            {file?.name || 'No file selected'}
          </span>
          <Button className="whitespace-nowrap" onClick={() => file && upload.mutate(file)} disabled={!file || upload.isPending}>
            {upload.isPending ? 'Analyzing…' : 'Analyze file'}
          </Button>
          <Button className="whitespace-nowrap" onClick={() => { upload.reset(); refetch(); }}>
            Use default dataset
          </Button>
        </div>
      </div>

      {/* Summary (1/4) + Correlation matrix (3/4) */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 items-start">
        {/* Left: stacked 4x1 summary */}
        <div className="grid grid-cols-1 gap-3 lg:col-span-1">
          <Card className="p-4"><div className="text-xs muted mb-1">Rows</div><div className="text-2xl font-bold">{stats.num_rows ?? '—'}</div></Card>
          <Card className="p-4"><div className="text-xs muted mb-1">Columns</div><div className="text-2xl font-bold">{stats.num_columns ?? '—'}</div></Card>
          <Card className="p-4"><div className="text-xs muted mb-1">Missing %</div><div className="text-2xl font-bold">{typeof stats.missing_pct === 'number' ? (stats.missing_pct * 100).toFixed(2) : '—'}%</div></Card>
          <Card className="p-4"><div className="text-xs muted mb-1">Targets</div><div className="text-2xl font-bold">{targets?.length ?? '—'}</div></Card>
        </div>
        {/* Right: Target correlation matrix with labels */}
        <Card className="p-6 lg:col-span-3">
          <div className="flex items-center gap-2 mb-4">
            <h3 className="text-lg font-semibold">Target Correlation Matrix</h3>
            <InfoTip text={'Correlation between targets reveals shared structure.\nHigh correlation may benefit from multi-target modeling or stacked features.'} />
          </div>
          <div className="overflow-auto">
            <table className="w-full text-[11px] border-collapse">
              <thead>
                <tr>
                  <th className="p-1.5 text-left">Target</th>
                  {targets.map((t) => (<th key={t} className="p-1.5 text-center" style={{minWidth: 56}}>{short(t)}</th>))}
                </tr>
              </thead>
              <tbody>
                {targets.map((ri) => (
                  <tr key={ri}>
                    <td className="p-1.5 font-medium" style={{minWidth: 72}}>{short(ri)}</td>
                    {targets.map((cj) => {
                      const cell = (analysis?.targets_corr || []).find((x: any) => x.row === ri && x.col === cj)
                      const v = cell ? cell.value : 0
                      const shade = Math.round((1 - Math.abs(v)) * 255)
                      const bg = `rgb(${shade},${shade},${shade})`
                      const color = shade < 100 ? '#fff' : '#000'
                      return <td key={cj} style={{ background: bg, color, minWidth: 56 }} className="p-1.5 text-center">{v.toFixed(2)}</td>
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      {/* Fractions histograms */}
      <Card className="p-6">
        <div className="flex items-center gap-2 mb-4">
          <h3 className="text-lg font-semibold">Component Fractions (distributions)</h3>
          <InfoTip text={'Shows how each component fraction is distributed across blends.\nUniform or balanced distributions ease learning; skewed ones signal limited coverage.'} />
        </div>
        <div className="grid grid-cols-1 md:grid-cols-5 gap-4">
          {fractions.map((f) => (
            <div key={f} className="space-y-2"><div className="text-xs font-medium">{f}</div><Histogram data={analysis?.fraction_hist?.[f]} /></div>
          ))}
        </div>
      </Card>

      {/* Targets histograms */}
      <Card className="p-6">
        <div className="flex items-center gap-2 mb-4">
          <h3 className="text-lg font-semibold">Targets (distributions)</h3>
          <InfoTip text={'Target distribution helps identify class-imbalance-like issues in regression.\nStrong mass near zero or heavy tails may require special losses or clamping.'} />
        </div>
        <div className="grid grid-cols-1 md:grid-cols-5 gap-4">
          {targets.map((t) => (
            <div key={t} className="space-y-2"><div className="text-xs font-medium">{short(t)}</div><Histogram data={analysis?.target_hist?.[t]} /></div>
          ))}
        </div>
      </Card>

      {/* Target difficulty via Ridge baseline */}
      <Card className="p-6">
        <div className="flex items-center gap-2 mb-4">
          <h3 className="text-lg font-semibold">Target Difficulty (Ridge 3-fold baseline MAPE)</h3>
          <InfoTip text={'Quick baseline metric: lower MAPE => easier target.\nUseful for prioritizing modeling effort (e.g., targets 6/7/8 may be hardest).'} />
        </div>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Target</TableHead>
              <TableHead>Baseline MAPE</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {targets.map((t) => (
              <TableRow key={t}><TableCell className="font-medium">{short(t)}</TableCell><TableCell>{(analysis?.baseline_mape?.[t] ?? 0).toFixed(4)}</TableCell></TableRow>
            ))}
          </TableBody>
        </Table>
      </Card>

      {/* Top correlated features per target */}
      <Card className="p-6">
        <div className="flex items-center gap-2 mb-4">
          <h3 className="text-lg font-semibold">Top correlated features per target</h3>
          <InfoTip text={'Pearson correlation (|r|) of features to each target.\nHelps identify physics-driven levers and potential leakage; good starting point for SHAP.'} />
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4 text-sm">
          {targets.map((t) => (
            <Card key={t} className="p-4">
              <div className="font-medium mb-2">{short(t)}</div>
              {(analysis?.top_feature_corr?.[t] || []).map((row: any, idx: number) => (
                <div key={idx} className="flex justify-between"><span className="truncate mr-2">{row.feature}</span><span>{row.corr.toFixed(3)}</span></div>
              ))}
            </Card>
          ))}
        </div>
      </Card>

      {/* Removed clamping impact per request */}

      {/* Correlation matrix moved to the top row */}

      {/* Drift vs default train (only when upload used) */}
      {upload.data?.drift && (
        <Card className="p-6">
          <h3 className="text-lg font-semibold mb-4">Drift vs Default Train (KS top 15)</h3>
          <Table>
            <TableHeader><TableRow><TableHead>Feature</TableHead><TableHead>KS Statistic</TableHead></TableRow></TableHeader>
            <TableBody>
              {upload.data.drift.map((d: any, i: number) => (<TableRow key={i}><TableCell>{d.feature}</TableCell><TableCell>{d.ks.toFixed(4)}</TableCell></TableRow>))}
            </TableBody>
          </Table>
        </Card>
      )}
      {/* Right-side floating chat panel - Data Analysis Assistant */}
      <div className="hidden xl:block fixed right-4 top-20 bottom-4 w-[380px] z-30">
        <Card className="h-full flex flex-col shadow-xl border-gray-200">
          {/* Header */}
          <div className="p-4 border-b bg-gradient-to-r from-gray-50 to-white">
            <div className="flex items-center gap-2 mb-1">
              <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse"></div>
              <div className="text-base font-semibold text-gray-800">Data Analysis Assistant</div>
            </div>
            <div className="text-xs text-gray-600">Ask questions about patterns, correlations, and insights</div>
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
                  placeholder="Ask about correlations, difficulty, patterns..."
                  className="text-sm pr-20 py-3 px-4 rounded-xl border-gray-300 focus:border-black min-h-[44px] w-full focus:outline-none"
                  disabled={chatPending}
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
                  disabled={!chatInput.trim() || chatPending}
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

