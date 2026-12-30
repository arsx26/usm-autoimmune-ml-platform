/**
 * ModelingStepsNav — horizontal step tabs for the Modeling pages, styled to match
 * the Data Preparation workflow stepper (underline tabs, numbered circle + icon
 * + label). Scaled at 0.78 zoom to match the ML Queue / page content size; the
 * step tabs are spread edge-to-edge (justify-between) across the content width.
 * Shows: Training Jobs → Registry → Feature Importance → Explainability
 * (mirrors the sidebar's "Modeling" group exactly. Model comparison now lives as
 * the "Compare" tab inside Registry; Patient Scoring is clinical.)
 */
import { useNavigate, useLocation } from 'react-router-dom';
import { Zap, Layers, TrendingUp, Eye } from 'lucide-react';

const STEPS = [
  { label: 'Training Jobs',      path: '/training',       icon: Zap        },
  { label: 'Registry',           path: '/models',         icon: Layers     },
  { label: 'Feature Importance', path: '/features',       icon: TrendingUp },
  { label: 'Explainability',     path: '/explainability', icon: Eye        },
];

export default function ModelingStepsNav() {
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const currentIdx = STEPS.findIndex((step) => pathname.startsWith(step.path));

  return (
    <div className="bg-white" style={{ zoom: 0.78 }}>
      <div className="px-6 py-5">
        <div className="flex items-center justify-between border-b border-gray-200">
          {STEPS.map((step, idx) => {
            const Icon = step.icon;
            const isActive = idx === currentIdx;
            const isPast = idx < currentIdx;

            return (
              <button
                key={step.path}
                onClick={() => navigate(step.path)}
                className={`px-5 py-3 text-base font-semibold border-b-2 transition-colors ${
                  isActive
                    ? 'border-purple-primary text-purple-primary'
                    : 'border-transparent text-gray-muted hover:text-black-text'
                }`}
              >
                <div className="flex items-center gap-2.5">
                  <span className={`text-sm w-7 h-7 rounded-full flex items-center justify-center font-bold transition-all ${
                    isPast ? 'bg-green-600 text-white' :
                    isActive ? 'bg-purple-primary text-white' :
                    'bg-gray-200 text-gray-700'
                  }`}>
                    {idx + 1}
                  </span>
                  <Icon className="w-5 h-5" />
                  {step.label}
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
