import React, { useState } from 'react'
import { Button, Card, Textarea } from '../components/ui'

export const CopilotPage: React.FC = () => {
  const [q, setQ] = useState('')
  return (
    <div className="space-y-6">
      <div><h1 className="text-2xl font-bold">AI Copilot</h1><p className="text-gray-500">Ask questions</p></div>
      <Card className="p-6"><div className="space-y-4"><div className="flex gap-2"><Textarea placeholder="Ask…" value={q} onChange={(e) => setQ(e.target.value)} /><Button>Ask</Button></div><div className="bg-gray-50 p-4 rounded text-sm">Mocked reply…</div></div></Card>
    </div>
  )
}

