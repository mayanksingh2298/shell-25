import React from 'react'
import { Card } from '../../components/ui'
import { TrendingUp } from 'lucide-react'

export const PropertiesCardGrid: React.FC<{ properties?: Array<{ name: string; value: string; description: string }> }> = ({ properties }) => {
  const items = properties || [
    { name: 'Overall Score', value: '96.8', description: 'Validation score (MAPE ↑)' },
    { name: 'Train Time', value: '2.3h', description: '5-fold + ensemble' },
    { name: 'Default Mode', value: 'Ensemble', description: 'CatBoost of MLP + TabPFN' },
  ]
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
      {items.map((p, i) => (
        <Card key={i} className="p-4">
          <div className="space-y-2">
            <div className="flex items-center justify-between"><h4 className="font-semibold text-sm">{p.name}</h4><TrendingUp className="w-4 h-4 text-gray-400" /></div>
            <div className="text-2xl font-bold">{p.value}</div>
            <p className="text-xs text-gray-500">{p.description}</p>
          </div>
        </Card>
      ))}
    </div>
  )
}

