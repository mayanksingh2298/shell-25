import React from 'react'
import { useQuery } from '@tanstack/react-query'
import { Button, Badge, Card } from '../components/ui'
import { Upload } from 'lucide-react'
import { ExplainDrawer } from '../components/ExplainDrawer'

interface ModelsPageProps {
  modelsFetcher: () => Promise<any>
  explainFetcher: (data: any) => Promise<any>
}

export const ModelsPage: React.FC<ModelsPageProps> = ({ modelsFetcher, explainFetcher }) => {
  const { data } = useQuery({ queryKey: ['models'], queryFn: modelsFetcher })
  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between"><div><h1 className="text-2xl font-bold">Models</h1><p className="text-gray-500">Manage models</p></div><Button><Upload className="w-4 h-4 mr-2" />Upload Model</Button></div>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {(data?.models || [1,2,3]).map((m: any, i: number) => (
          <Card key={i} className="p-4">
            <div className="space-y-2">
              <h3 className="font-semibold">{m.id || `Model ${i+1}`}</h3>
              <p className="text-sm text-gray-500">{m.device || 'Saved artifact'}</p>
              <div className="flex items-center justify-between"><Badge>Active</Badge><ExplainDrawer explainFetcher={explainFetcher} /></div>
            </div>
          </Card>
        ))}
      </div>
    </div>
  )
}

