import React from 'react'
import { HelpCircle } from 'lucide-react'

export const InfoTip: React.FC<{ text: string; className?: string }> = ({ text, className = '' }) => {
  return (
    <span className={`relative inline-flex items-center group ${className}`}>
      <HelpCircle className="w-4 h-4 text-black/60" />
      <span className="pointer-events-none absolute left-1/2 -translate-x-1/2 top-full mt-2 hidden group-hover:block whitespace-pre-wrap text-xs text-white bg-black px-3 py-2 rounded shadow-lg w-72 max-w-md text-left leading-relaxed z-50">
        {text}
      </span>
    </span>
  )
}

