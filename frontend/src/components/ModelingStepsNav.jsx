/**
 * ModelingStepsNav — horizontal step tabs for the Modeling pages, styled to match
 * the Data Preparation workflow stepper exactly (same underline tabs, numbered
 * w-5 h-5 circle + w-4 h-4 icon + text-sm label, same 0.75 page zoom).
 * Shows: Training Jobs → Registry → Comparison → Explainability
 */
import { useNavigate, useLocation } from 'react-router-dom';
import { Zap, Layers, BarChart3, Eye } from 'lucide-react';

const STEPS = [
  { label: 'Training Jobs',  path: '/training',         icon: Zap      },
  { label: 'Registry',       path: '/models',           icon: Layers   },
  { label: 'Comparison',     path: '/model-comparison', icon: BarChart3 },
  { label: 'Explainability', path: '/explainability',   icon: Eye      },
];

export default function ModelingStepsNav() {
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const currentIdx = STEPS.findIndex((step) => pathname.startsWith(step.path));

  return (
    <div className="bg-white/60 backdrop-blur-sm border-b border-white/40" style={{ zoom: 0.75 }}>
      <div className="px-6 py-5">
        <div className="flex items-center gap-2 border-b border-white/40">
          {STEPS.map((step, idx) => {
            const Icon = step.icon;
            const isActive = idx === currentIdx;
            const isPast = idx < currentIdx;

            return (
              <button
                key={step.path}
                onClick={() => navigate(step.path)}
                className={`px-4 py-2.5 text-sm font-medium border-b-2 transition-colors ${
                  isActive
                    ? 'border-purple-primary text-purple-primary'
                    : 'border-transparent text-gray-muted hover:text-black-text'
                }`}
              >
                <div className="flex items-center gap-2">
                  <span className={`text-xs w-5 h-5 rounded-full flex items-center justify-center font-bold transition-all ${
                    isPast ? 'bg-green-600 text-white' :
                    isActive ? 'bg-purple-primary text-white' :
                    'bg-gray-200 text-gray-700'
                  }`}>
                    {idx + 1}
                  </span>
                  <Icon className="w-4 h-4" />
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
