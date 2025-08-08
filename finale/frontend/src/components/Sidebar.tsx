import React from 'react'
import { Link, useLocation } from 'react-router-dom'
import { Home as HomeIcon, BarChart3, Settings as SettingsIcon, Upload, Brain, FileText, MessageSquare, X, Activity } from 'lucide-react'
import { Button } from './ui'

interface SidebarProps {
  sidebarOpen: boolean
  setSidebarOpen: (open: boolean) => void
}

export const Sidebar: React.FC<SidebarProps> = ({ sidebarOpen, setSidebarOpen }) => {
  const location = useLocation()
  const nav = [
    { name: 'Home', href: '/', icon: HomeIcon },
    { name: 'Data Analysis', href: '/data', icon: BarChart3 },
    { name: 'Inference', href: '/inference', icon: Upload },
    { name: 'Blend Lab', href: '/blend', icon: Activity },
    { name: 'Models', href: '/models', icon: Brain },
    { name: 'Training', href: '/training', icon: BarChart3 },
  ]
  return (
    <>
      {sidebarOpen && <div className="fixed inset-0 bg-black/40 z-40 lg:hidden" onClick={() => setSidebarOpen(false)} />}
      <div className={`fixed inset-y-0 left-0 z-50 w-64 bg-white border-r transform transition-transform ${sidebarOpen ? 'translate-x-0' : '-translate-x-full'} lg:translate-x-0`}>
        <div className="flex items-center justify-between h-16 px-6 border-b soft-border"><h1 className="text-xl font-bold">Blend Lab</h1><Button onClick={() => setSidebarOpen(false)} className="lg:hidden"><X className="w-4 h-4" /></Button></div>
        <nav className="mt-4 px-3 space-y-1">
          {nav.map((it) => {
            const Icon = it.icon
            const active = location.pathname === it.href
            return (
              <Link key={it.name} to={it.href} onClick={() => setSidebarOpen(false)} className={`flex items-center px-3 py-2 text-sm rounded ${active ? 'bg-black text-white' : 'text-black hover:bg-gray-100'}`}>
                <Icon className="w-5 h-5 mr-3" />{it.name}
              </Link>
            )
          })}
        </nav>
      </div>
    </>
  )
}

