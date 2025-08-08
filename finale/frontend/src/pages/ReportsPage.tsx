import React from 'react'
import { Button, Card } from '../components/ui'
import { FileText, Download } from 'lucide-react'

export const ReportsPage: React.FC = () => (
  <div className="space-y-6">
    <div className="flex items-center justify-between"><div><h1 className="text-2xl font-bold">Reports</h1><p className="text-gray-500">Generate and download</p></div><Button><FileText className="w-4 h-4 mr-2" />Generate Report</Button></div>
    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">{[1,2,3].map((i) => (<Card key={i} className="p-4"><div className="space-y-2"><h3 className="font-semibold">Report {i}</h3><p className="text-sm text-gray-500">Generated</p><Button className="w-full"><Download className="w-4 h-4 mr-2" />Download PDF</Button></div></Card>))}</div>
  </div>
)

