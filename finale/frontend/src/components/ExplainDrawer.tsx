import React, { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { HelpCircle } from 'lucide-react'
import { Button, DrawerContent, DrawerHeader, DrawerTitle, Textarea } from './ui'

interface ExplainDrawerProps {
  explainFetcher: (data: any) => Promise<any>
}

export const ExplainDrawer: React.FC<ExplainDrawerProps> = ({ explainFetcher }) => {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const explain = useMutation({ mutationFn: explainFetcher })
  return (
    <>
      <Button onClick={() => setOpen(true)} className="border-gray-300"><HelpCircle className="w-4 h-4 mr-2" /> Explain</Button>
      {open && (
        <DrawerContent>
          <DrawerHeader><DrawerTitle>Model Explanation</DrawerTitle></DrawerHeader>
          <div className="p-6 space-y-4">
            <div className="flex gap-2">
              <Textarea placeholder="Why did the model make this prediction?" value={query} onChange={(e) => setQuery(e.target.value)} />
              <Button onClick={() => explain.mutate({ query })}>{explain.isPending ? 'Explaining…' : 'Ask'}</Button>
              <Button onClick={() => setOpen(false)} className="ml-auto">Close</Button>
            </div>
            <div className="bg-gray-50 p-4 rounded">
              <h4 className="font-semibold mb-2">Explanation</h4>
              <pre className="text-xs whitespace-pre-wrap">{JSON.stringify(explain.data || { note: 'Mocked explanation (CatBoost SHAP / TabPFN perm / MLP saliency).' }, null, 2)}</pre>
            </div>
          </div>
        </DrawerContent>
      )}
    </>
  )
}

