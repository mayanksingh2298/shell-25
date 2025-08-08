import React, { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Card, Button, Input, Label } from '../components/ui'
import { PredictionsTable } from './shared/PredictionsTable'
import { ExplainDrawer } from '../components/ExplainDrawer'

interface InferencePageProps {
  startInference: (file: File) => Promise<any>
  explainFetcher: (data: any) => Promise<any>
}

export const InferencePage: React.FC<InferencePageProps> = ({ startInference, explainFetcher }) => {
  const [file, setFile] = useState<File | null>(null)
  const start = useMutation({ mutationFn: startInference })
  return (
    <div className="space-y-6">
      <div><h1 className="text-2xl font-bold">Inference</h1><p className="text-gray-500">Run predictions</p></div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Card className="p-6">
          <h3 className="text-lg font-semibold mb-4">Upload Data</h3>
          <div className="space-y-4">
            <div><Label>Select file</Label><Input type="file" onChange={(e) => setFile(e.target.files?.[0] || null)} accept=".csv" /></div>
            <Button onClick={() => file && start.mutate(file)} disabled={!file || start.isPending} className="w-full">{start.isPending ? 'Processing…' : 'Start Inference'}</Button>
            <ExplainDrawer explainFetcher={explainFetcher} />
          </div>
        </Card>
        <PredictionsTable />
      </div>
    </div>
  )
}

