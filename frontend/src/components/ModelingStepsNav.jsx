/**
 * ModelingStepsNav — horizontal tab bar for Modeling pages, styled to match the
 * boxed stepper on the Data Preparation page (rounded icon tiles, title +
 * "Step N" subtitle, connector lines between steps).
 * Shows: Training Jobs → Registry → Comparison → Explainability
 */
import { useNavigate, useLocation } from 'react-router-dom';
import { Zap, Layers, BarChart3, Eye } from 'lucide-react';

const STEPS = [
  { label: 'Training Jobs', path: '/training',         icon: Zap      },
  { label: 'Registry',      path: '/models',           icon: Layers   },
  { label: 'Comparison',    path: '/model-comparison', icon: BarChart3 },
  { label: 'Explainability',path: '/explainability',   icon: Eye      },
];

export default function ModelingStepsNav() {
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const currentIdx = STEPS.findIndex((step) => pathname.startsWith(step.path));

  return (
    <div className="px-6 pt-4 pb-2" style={{ zoom: 0.78 }}>
      <div className="bg-white rounded-xl py-3 px-5 border border-gray-200 shadow-sm">
        <div className="flex items-center justify-between">
          {STEPS.map((step, idx) => {
            const Icon = step.icon;
            const isActive = idx === currentIdx;
            const isPast = idx < currentIdx;

            return (
              <div key={step.path} className="flex items-center flex-1">
                <button
                  onClick={() => navigate(step.path)}
                  className="flex items-center gap-2.5 text-left"
                >
                  <div className={`flex items-center justify-center w-8 h-8 rounded-lg transition-all ${
                    isActive ? 'bg-[#1a0a2e] text-white' :
                    isPast ? 'bg-gray-100 text-gray-700' :
                    'bg-gray-50 text-gray-400'
                  }`}>
                    <Icon className="w-4 h-4" />
                  </div>
                  <div>
                    <p className={`text-sm font-semibold leading-tight ${
                      isActive ? 'text-[#1a0a2e]' :
                      isPast ? 'text-gray-700' :
                      'text-gray-500'
                    }`}>
                      {step.label}
                    </p>
                    <p className="text-xs text-gray-500 leading-tight">Step {idx + 1}</p>
                  </div>
                </button>
                {idx < STEPS.length - 1 && (
                  <div className="flex-1 mx-4">
                    <div className={`h-[2px] rounded-full transition-all ${
                      idx < currentIdx ? 'bg-gray-300' : 'bg-gray-200'
                    }`} />
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
