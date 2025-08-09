import React from 'react'
import { useQuery } from '@tanstack/react-query'
import { Badge, Card } from '../components/ui'

interface ModelsPageProps {
  modelsFetcher: () => Promise<any>
  explainFetcher: (data: any) => Promise<any>
}

export const ModelsPage: React.FC<ModelsPageProps> = ({ modelsFetcher }) => {
  const { data, refetch } = useQuery({ queryKey: ['models'], queryFn: modelsFetcher, refetchInterval: 5000 })
  return (
    <div className="space-y-8">
      <div className="flex items-center justify-between"><div><h1 className="text-2xl font-bold">Models</h1><p className="text-gray-500">List of trained models and their supported modes</p></div></div>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {(data?.models || []).map((m: any, i: number) => (
          <Card key={i} className="p-4">
            <div className="space-y-2">
              <h3 className="font-semibold">{m.id || `Model ${i+1}`}</h3>
              <div className="text-sm text-gray-500">Supported modes:</div>
              <div className="flex items-center gap-2 flex-wrap">
                {[...(m.modes_supported || [])].sort((a:string,b:string)=> ['edge','fast','deep'].indexOf(a) - ['edge','fast','deep'].indexOf(b)).map((mode: string) => (<Badge key={mode}>{mode}</Badge>))}
                {(!m.modes_supported || m.modes_supported.length === 0) && (<span className="text-xs text-gray-500">none</span>)}
              </div>
              <div className="pt-2">
                {m.status === 'READY' && (<span className="inline-block px-2 py-1 rounded text-xs bg-green-600 text-white">READY</span>)}
                {m.status !== 'READY' && m.status && m.status.starts_with && m.status.starts_with('FAILED') && (
                  <span className="inline-block px-2 py-1 rounded text-xs bg-red-600 text-white">{m.status}</span>
                )}
                {m.status !== 'READY' && (!(m.status && m.status.starts_with && m.status.starts_with('FAILED'))) && (
                  <span className="inline-block px-2 py-1 rounded text-xs bg-yellow-500 text-black">{m.status}</span>
                )}
              </div>
            </div>
          </Card>
        ))}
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

