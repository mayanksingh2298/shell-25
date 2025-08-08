import React, { useState } from 'react'
import { Card, Button } from '../../components/ui'
import { Pause, Play } from 'lucide-react'

export const LiveCharts: React.FC = () => {
  const [isLive, setIsLive] = useState(false)
  return (
    <Card className="p-6">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-lg font-semibold">Live Metrics</h3>
        <div className="flex items-center gap-2">
          <Button onClick={() => setIsLive(!isLive)}>{isLive ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}<span className="ml-2">{isLive ? 'Pause' : 'Start'} Live</span></Button>
          <div className={`w-2 h-2 rounded-full ${isLive ? 'bg-green-500' : 'bg-gray-400'}`} />
        </div>
      </div>
      <div className="h-48 bg-gray-50 rounded flex items-center justify-center text-sm text-gray-500">
        {isLive ? 'Streaming (mock)…' : 'Click Start Live to begin monitoring'}
      </div>
    </Card>
  )
}

