import React from 'react'
import { Card, Button } from '../components/ui'
import architectureImg from '../assets/img/architecture_horizontal.png'

// Rename Dashboard to Home and replace content per request

export const DashboardPage: React.FC = () => (
  <div className="space-y-8">
    <div>
      <h1 className="text-2xl font-bold">Home</h1>
      <p className="muted">Welcome to Blend Lab</p>
    </div>

    {/* Product video placeholder */}
    {/* <Card className="p-0 overflow-hidden">
      <div className="w-full h-64 bg-gray-100 flex items-center justify-center">
        <div className="text-center p-6">
          <div className="text-sm uppercase tracking-widest mb-2">Product Demo</div>
          <div className="text-xs muted">Video placeholder — embed demo here</div>
        </div>
      </div>
    </Card> */}

    {/* Architecture diagram and description */}
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <Card className="p-0 overflow-hidden">
        <div className="w-full bg-white flex items-center justify-center">
          <img src={architectureImg} alt="Blend Lab architecture" className="w-full h-96 object-contain" />
        </div>
      </Card>
      <Card className="p-6 space-y-3">
        <h3 className="text-lg font-semibold">How it works</h3>
        <div className="space-y-4 text-sm">
          <div>
            <div className="font-medium">Advanced fuel-blend feature engineering</div>
            <ul className="list-disc pl-5 mt-1 space-y-1">
              <li>Fraction‑weighted statistics (means, variances) per property.</li>
              <li>Property re‑weighting and normalization tuned for mixing physics.</li>
              <li>Cleaner signals that better reflect real blend behavior.</li>
            </ul>
          </div>
          <div>
            <div className="font-medium">Transformer power with TabPFN</div>
            <ul className="list-disc pl-5 mt-1 space-y-1">
              <li>Attention models rich cross‑feature interactions and nonlinearities.</li>
              <li><span className="font-medium">Two‑stage</span>: Stage 1 builds strong per‑target priors.</li>
              <li>Stage 2 reuses those priors as meta‑features to stabilize accuracy.</li>
            </ul>
          </div>
          <div>
            <div className="font-medium">MLP neural layer</div>
            <ul className="list-disc pl-5 mt-1 space-y-1">
              <li>Lightweight per‑target regressors with a weighted objective.</li>
              <li>Emphasizes small‑magnitude regions that matter operationally.</li>
              <li>Runs fast on CPU and is deployable on edge sensor devices.</li>
            </ul>
          </div>
          <div>
            <div className="font-medium">Best of both worlds via CatBoost meta‑ensemble</div>
            <ul className="list-disc pl-5 mt-1 space-y-1">
              <li>TabPFN and MLP make different kinds of errors.</li>
              <li>Per‑target CatBoost learns when to trust each model.</li>
              <li>Blends strengths for lower error and more robust predictions.</li>
            </ul>
          </div>
        </div>
        <div>
          <Button className="mt-2">View Detailed Guide</Button>
        </div>
      </Card>
    </div>

    {/* Left menu help */}
    <Card className="p-6">
      <h3 className="text-lg font-semibold mb-3">What you can do</h3>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4 text-sm">
        <div>
          <div className="font-medium">Blend Lab</div>
          <p className="mt-1 text-gray-700">Drag fractions and watch targets respond instantly—with live explanations that show exactly what to tweak to hit spec.</p>
        </div>
        <div>
          <div className="font-medium">Inference</div>
          <p className="mt-1 text-gray-700">Upload a CSV and choose Edge, Fast, or Ensemble modes to balance speed and accuracy. Download results in one click.</p>
        </div>
        <div>
          <div className="font-medium">Training</div>
          <p className="mt-1 text-gray-700">Launch jobs and watch live progress bars evolve across folds, targets, and epochs—cancel or iterate whenever you need.</p>
        </div>
        <div>
          <div className="font-medium">Data Analysis</div>
          <p className="mt-1 text-gray-700">Explore your dataset with histograms, correlations, drift checks, and baseline difficulty—get instant intuition before modeling.</p>
        </div>
        <div>
          <div className="font-medium">Models</div>
          <p className="mt-1 text-gray-700">Browse saved models, see status and supported modes, and inspect key artifacts for a clear view of what’s ready to run.</p>
        </div>
      </div>
    </Card>
  </div>
)

