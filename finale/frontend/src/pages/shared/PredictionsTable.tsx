import React from 'react'
import { Badge, Card, Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '../../components/ui'

export const PredictionsTable: React.FC<{ predictions?: Array<{ id: string; input: string; prediction: number; confidence: number; timestamp: string }> }> = ({ predictions = [] }) => {
  const rows = predictions.length ? predictions : [
    { id: '1', input: 'Sample input 1', prediction: 0.85, confidence: 0.92, timestamp: '2025-07-15 10:30:00' },
    { id: '2', input: 'Sample input 2', prediction: 0.73, confidence: 0.88, timestamp: '2025-07-15 10:31:00' },
  ]
  return (
    <Card className="p-6">
      <h3 className="text-lg font-semibold mb-4">Recent Predictions</h3>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Input</TableHead>
            <TableHead>Prediction</TableHead>
            <TableHead>Confidence</TableHead>
            <TableHead>Timestamp</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((r) => (
            <TableRow key={r.id}>
              <TableCell className="font-medium">{r.input}</TableCell>
              <TableCell><Badge variant={r.prediction > 0.8 ? 'default' : 'secondary'}>{r.prediction.toFixed(3)}</Badge></TableCell>
              <TableCell>{(r.confidence * 100).toFixed(1)}%</TableCell>
              <TableCell className="text-gray-500">{r.timestamp}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </Card>
  )
}

