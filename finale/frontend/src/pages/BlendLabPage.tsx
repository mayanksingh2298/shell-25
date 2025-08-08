import React, { useState } from 'react'
import { Card } from '../components/ui'
import { PropertiesCardGrid } from './shared/PropertiesCardGrid'
import { ExplainDrawer } from '../components/ExplainDrawer'
import { FractionSliders } from './shared/FractionSliders'

interface BlendLabPageProps {
  explainFetcher: (data: any) => Promise<any>
}

export const BlendLabPage: React.FC<BlendLabPageProps> = ({ explainFetcher }) => {
  const [fractions, setFractions] = useState<Record<string, number>>({
    component1: 0.2,
    component2: 0.2,
    component3: 0.2,
    component4: 0.2,
    component5: 0.2,
  })
  return (
    <div className="space-y-6">
      <div><h1 className="text-2xl font-bold">Blend Lab</h1><p className="text-gray-500">Interactively explore blends</p></div>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <FractionSliders fractions={fractions} onChange={setFractions} />
        <Card className="p-6 space-y-4">
          <h3 className="text-lg font-semibold">Predicted Properties (mock)</h3>
          <PropertiesCardGrid />
          <div className="pt-2"><ExplainDrawer explainFetcher={explainFetcher} /></div>
        </Card>
      </div>
    </div>
  )
}

