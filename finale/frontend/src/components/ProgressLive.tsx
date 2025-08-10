import React from 'react'

type ProgressEvent = { title?: string; progress?: number; total?: number; ts?: string; [k: string]: any }

function extractProgress(lines?: string[]): { title: string; progress: number; total: number } | null {
  if (!lines || !lines.length) return null
  for (let i = lines.length - 1; i >= 0; i--) {
    const ln = lines[i]
    try {
      const obj: ProgressEvent = JSON.parse(ln)
      const hasKeys = obj && typeof obj.title === 'string' && typeof obj.progress === 'number' && typeof obj.total === 'number'
      if (hasKeys) {
        const title = obj.title as string
        const progress = Number(obj.progress) || 0
        const total = Math.max(1, Number(obj.total) || 1)
        return { title, progress, total }
      }
    } catch (_e) {
      // ignore
    }
  }
  return null
}

export const ProgressLive: React.FC<{ lines?: string[]; busy?: boolean; className?: string; idleText?: string }> = ({ lines, busy, className = '', idleText = 'Working…' }) => {
  const evt = extractProgress(lines)
  const pct = evt ? Math.max(0, Math.min(100, Math.round((evt.progress / Math.max(1, evt.total)) * 100))) : undefined
  const showSpinner = busy && (!evt || (pct !== undefined && pct < 100))
  return (
    <div className={`w-full ${className}`}>
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2 min-w-0">
          {showSpinner && (
            <div className="h-4 w-4 rounded-full border-2 border-gray-300 border-t-black animate-spin" aria-hidden />
          )}
          <div className="truncate text-sm text-gray-700">{evt?.title || (busy ? idleText : 'Idle')}</div>
        </div>
        {pct !== undefined && (
          <div className="text-xs text-gray-500 tabular-nums">{pct}%</div>
        )}
      </div>
      <div className="w-full h-2 bg-gray-200 rounded overflow-hidden">
        <div className="h-2 bg-black transition-all duration-300" style={{ width: `${pct ?? 0}%` }} />
      </div>
    </div>
  )
}

