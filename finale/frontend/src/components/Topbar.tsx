import React from 'react'
import { useQuery } from '@tanstack/react-query'
import { Menu } from 'lucide-react'
import { Button } from './ui'

interface TopbarProps {
  onOpenSidebar: () => void
  healthFetcher: () => Promise<any>
}

export const Topbar: React.FC<TopbarProps> = ({ onOpenSidebar, healthFetcher }) => {
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: healthFetcher, refetchInterval: 30000 })
  const up = health?.status === 'healthy' || health?.status === 'ok'
  return (
    <header className="h-16 bg-white border-b soft-border flex items-center justify-between px-6">
      <div className="flex items-center"><Button className="lg:hidden mr-2" onClick={onOpenSidebar}><Menu className="w-4 h-4" /></Button><h2 className="text-lg font-semibold">Machine Learning Platform</h2></div>
      <div className="flex items-center gap-2"><div className={`w-2 h-2 rounded-full ${up ? 'bg-black' : 'bg-gray-400'}`} /><span className="text-sm muted">{health?.status || 'unknown'}</span></div>
    </header>
  )
}

