import React from 'react'
import { Card, Button } from '../components/ui'

// Rename Dashboard to Home and replace content per request

export const DashboardPage: React.FC = () => (
  <div className="space-y-8">
    <div>
      <h1 className="text-2xl font-bold">Home</h1>
      <p className="muted">Welcome to Blend Lab</p>
    </div>

    {/* Product video placeholder */}
    <Card className="p-0 overflow-hidden">
      <div className="w-full h-64 bg-gray-100 flex items-center justify-center">
        <div className="text-center p-6">
          <div className="text-sm uppercase tracking-widest mb-2">Product Demo</div>
          <div className="text-xs muted">Video placeholder — embed demo here</div>
        </div>
      </div>
    </Card>

    {/* Architecture diagram and description */}
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <Card className="p-0 overflow-hidden">
        <div className="h-64 w-full bg-gray-100 flex items-center justify-center">
          <div className="text-center p-6">
            <div className="text-sm uppercase tracking-widest mb-2">Architecture Diagram</div>
            <div className="text-xs muted">Diagram placeholder — two-stage TabPFN + MLP → CatBoost ensemble + clamp</div>
          </div>
        </div>
      </Card>
      <Card className="p-6 space-y-3">
        <h3 className="text-lg font-semibold">How it works</h3>
        <ul className="list-disc pl-5 space-y-1 text-sm">
          <li>Stage 1: Per-target models learn on engineered physics features.</li>
          <li>TabPFN two-stage: Stage 1 predictions are appended as features and re-modeled.</li>
          <li>MLP per-target: independent regressors trained with weighted MSE.</li>
          <li>Meta-ensemble: CatBoost combines TabPFN and MLP predictions per target.</li>
          <li>Clamping: thresholding near-0 regions for stability per target config.</li>
        </ul>
        <div>
          <Button className="mt-2">View Detailed Guide</Button>
        </div>
      </Card>
    </div>

    {/* Left menu help */}
    <Card className="p-6">
      <h3 className="text-lg font-semibold mb-3">What you can do</h3>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-sm">
        <div>
          <div className="font-medium">Blend Lab</div>
          <p className="muted">Interactively tweak component fractions; see properties, uncertainty, and explanations.</p>
        </div>
        <div>
          <div className="font-medium">Inference</div>
          <p className="muted">Upload CSV, run predictions with Fast/Edge/Ensemble modes; export results and PDFs.</p>
        </div>
        <div>
          <div className="font-medium">Training</div>
          <p className="muted">Launch training jobs; watch live metrics and logs; manage artifacts.</p>
        </div>
        <div>
          <div className="font-medium">Models & Reports</div>
          <p className="muted">Browse saved models; generate and download explainability reports.</p>
        </div>
      </div>
    </Card>
  </div>
)

