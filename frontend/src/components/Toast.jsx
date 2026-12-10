/**
 * Lightweight auto-dismissing toast, extracted from the useState+setTimeout
 * banner pattern already used (as an explicit alert() replacement) in
 * ClinicalScorecardPage.jsx, LabelAssignmentPage.jsx, and LoginPage.jsx.
 */
import { useState, useCallback, useEffect } from 'react';
import { CheckCircle2, AlertTriangle, X } from 'lucide-react';

const VARIANTS = {
  success: { icon: CheckCircle2, className: 'border-emerald-200 bg-emerald-50 text-emerald-700' },
  warning: { icon: AlertTriangle, className: 'border-amber-200 bg-amber-50 text-amber-700' },
};

export function useToast(autoDismissMs = 4000) {
  const [toast, setToast] = useState(null);

  useEffect(() => {
    if (!toast) return;
    const timer = setTimeout(() => setToast(null), autoDismissMs);
    return () => clearTimeout(timer);
  }, [toast, autoDismissMs]);

  const showToast = useCallback((type, message) => setToast({ type, message, key: Date.now() }), []);
  const dismissToast = useCallback(() => setToast(null), []);

  return { toast, showToast, dismissToast };
}

export default function Toast({ toast, onDismiss }) {
  if (!toast) return null;
  const variant = VARIANTS[toast.type] || VARIANTS.success;
  const Icon = variant.icon;
  return (
    <div className="fixed top-4 right-4 z-50 max-w-sm">
      <div className={`flex items-center gap-3 rounded-lg border p-4 shadow-lg ${variant.className}`}>
        <Icon className="w-5 h-5 shrink-0" />
        <p className="text-sm font-medium">{toast.message}</p>
        <button onClick={onDismiss} className="ml-auto opacity-70 hover:opacity-100">
          <X className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
}
