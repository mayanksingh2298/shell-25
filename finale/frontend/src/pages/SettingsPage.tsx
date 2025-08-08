import React from 'react'
import { Button, Card, Input, Label } from '../components/ui'

interface SettingsPageProps {
  apiBase: string
}

export const SettingsPage: React.FC<SettingsPageProps> = ({ apiBase }) => (
  <div className="space-y-6">
    <div><h1 className="text-2xl font-bold">Settings</h1><p className="text-gray-500">Configure</p></div>
    <Card className="p-6"><div className="space-y-4"><div><Label>API Endpoint</Label><Input defaultValue={apiBase} /></div><div><Label>Default Model</Label><Input defaultValue="best" /></div><Button>Save</Button></div></Card>
  </div>
)

