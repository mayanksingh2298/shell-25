import React from 'react'

export const Button: React.FC<React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: string; size?: string; className?: string }> = ({ children, className = '', ...props }) => (
  <button className={`inline-flex items-center px-3 py-2 rounded border border-black/20 text-sm bg-white hover:bg-black hover:text-white transition-colors ${className}`} {...props}>{children}</button>
)

export const Card: React.FC<React.HTMLAttributes<HTMLDivElement>> = ({ children, className = '', ...props }) => (
  <div className={`rounded border border-black/10 bg-white ${className}`} {...props}>{children}</div>
)

export const Input: React.FC<React.InputHTMLAttributes<HTMLInputElement>> = (props) => (
  <input className="w-full border border-gray-300 rounded px-3 py-2" {...props} />
)

export const Label: React.FC<React.LabelHTMLAttributes<HTMLLabelElement>> = ({ children, className = '', ...props }) => (
  <label className={`block text-sm font-medium ${className}`} {...props}>{children}</label>
)

export const Table: React.FC<React.TableHTMLAttributes<HTMLTableElement>> = ({ children, ...props }) => (<table className="w-full text-sm" {...props}>{children}</table>)
export const TableHeader: React.FC<React.HTMLAttributes<HTMLTableSectionElement>> = ({ children, ...props }) => (<thead className="text-left text-gray-600" {...props}>{children}</thead>)
export const TableBody: React.FC<React.HTMLAttributes<HTMLTableSectionElement>> = ({ children, ...props }) => (<tbody {...props}>{children}</tbody>)
export const TableRow: React.FC<React.HTMLAttributes<HTMLTableRowElement>> = ({ children, ...props }) => (<tr className="border-t" {...props}>{children}</tr>)
export const TableHead: React.FC<React.ThHTMLAttributes<HTMLTableCellElement>> = ({ children, ...props }) => (<th className="py-2" {...props}>{children}</th>)
export const TableCell: React.FC<React.TdHTMLAttributes<HTMLTableCellElement>> = ({ children, ...props }) => (<td className="py-2" {...props}>{children}</td>)

export const Textarea: React.FC<React.TextareaHTMLAttributes<HTMLTextAreaElement>> = (props) => (<textarea className="w-full border border-gray-300 rounded px-3 py-2" {...props} />)

export const Badge: React.FC<React.HTMLAttributes<HTMLSpanElement> & { variant?: string }> = ({ children, variant }) => (
  <span className={`inline-flex items-center px-2 py-1 rounded text-xs ${variant === 'default' ? 'bg-black text-white' : 'bg-gray-100 text-black'}`}>{children}</span>
)

export const Progress: React.FC<{ value?: number; className?: string }> = ({ value = 0, className = '' }) => (
  <div className={`h-2 bg-gray-200 rounded ${className}`}><div className="h-2 bg-black rounded" style={{ width: `${value}%` }} /></div>
)

export const Slider: React.FC<{ value: number[]; onValueChange: (v: number[]) => void; max?: number; step?: number; className?: string }> = ({ value, onValueChange, max = 100, step = 1, className }) => (
  <input type="range" min={0} max={max} step={step} value={value[0]} onChange={(e) => onValueChange([Number(e.target.value)])} className={`w-full ${className || ''}`} />
)

export const Drawer: React.FC<{ children: React.ReactNode }> = ({ children }) => <>{children}</>
export const DrawerTrigger: React.FC<{ asChild?: boolean; children: React.ReactNode }> = ({ children }) => <>{children}</>
export const DrawerContent: React.FC<{ className?: string; children: React.ReactNode }> = ({ children }) => (
  <div className="fixed inset-0 bg-black/30">
    <div className="fixed right-0 top-0 h-full w-full max-w-xl bg-white shadow-lg overflow-auto">{children}</div>
  </div>
)
export const DrawerHeader: React.FC<{ children: React.ReactNode }> = ({ children }) => (<div className="p-4 border-b">{children}</div>)
export const DrawerTitle: React.FC<{ children: React.ReactNode }> = ({ children }) => (<h3 className="text-lg font-semibold">{children}</h3>)

