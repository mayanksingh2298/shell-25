import React from 'react'
import { useMutation } from '@tanstack/react-query'
import { Card, Progress } from '../components/ui'
import { FractionSliders } from './shared/FractionSliders'

interface TrainingPageProps {
  startTraining: (cfg: any) => Promise<any>
}

export const TrainingPage: React.FC<TrainingPageProps> = ({ startTraining }) => {
  const start = useMutation({ mutationFn: startTraining })
  return (
    <div className="space-y-6">
      <div><h1 className="text-2xl font-bold">Training</h1><p className="text-gray-500">Train new models</p></div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <FractionSliders />
        <Card className="p-6"><h3 className="text-lg font-semibold mb-4">Training Progress</h3><div className="space-y-4"><Progress value={start.isPending ? 35 : 0} /><div className="flex items-center justify-between"><span className="text-sm text-gray-500">{start.isPending ? 'running…' : 'idle'}</span><button className="inline-flex items-center px-3 py-2 rounded border border-gray-300 text-sm bg-white hover:bg-gray-50" onClick={() => start.mutate({})} disabled={start.isPending}>{start.isPending ? 'Starting…' : 'Start Training'}</button></div></div></Card>
      </div>
    </div>
  )
}

