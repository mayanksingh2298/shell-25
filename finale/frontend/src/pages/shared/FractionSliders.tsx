import React, { useState } from 'react'
import { Card, Label, Slider } from '../../components/ui'

export const FractionSliders: React.FC<{ fractions?: Record<string, number>; onChange?: (v: Record<string, number>) => void }> = ({ fractions = { train: 0.7, validation: 0.2, test: 0.1 }, onChange }) => {
  const [values, setValues] = useState(fractions)
  const handleChange = (key: string, v: number[]) => {
    const newValues = { ...values, [key]: v[0] / 100 }
    const total = Object.values(newValues).reduce((s, x) => s + x, 0)
    if (total <= 1.0) {
      setValues(newValues)
      onChange?.(newValues)
    }
  }
  return (
    <Card className="p-6">
      <h3 className="text-lg font-semibold mb-4">Data Split Configuration</h3>
      <div className="space-y-4">
        {Object.entries(values).map(([k, v]) => (
          <div key={k} className="space-y-2">
            <Label className="capitalize">{k}: {(v * 100).toFixed(1)}%</Label>
            <Slider value={[v * 100]} onValueChange={(val) => handleChange(k, val)} max={100} step={1} />
          </div>
        ))}
      </div>
    </Card>
  )
}

