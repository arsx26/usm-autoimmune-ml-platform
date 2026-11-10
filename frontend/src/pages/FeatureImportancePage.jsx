import { useState, useEffect, useMemo, useCallback } from 'react';
import {
  BarChart3,
  Layers,
  AlertCircle,
  Info,
  Download,
  RefreshCw,
  ChevronRight,
  CheckCircle2
} from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import { mlAPI } from '../services/api';

function timeAgo(isoString) {
  if (!isoString) return 'Unknown';
  const diffMs = Date.now() - new Date(isoString).getTime();
  const mins = Math.round(diffMs / 60000);
  if (mins < 1) return 'Just now';
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.round(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.round(hours / 24);
  return `${days}d ago`;
}

export default function FeatureImportancePage() {
  // Experiments = the current user's own completed training jobs (own-data
  // scoping is already enforced server-side by /ml/training-history).
  const [experiments, setExperiments] = useState([]);
  const [experimentsLoading, setExperimentsLoading] = useState(true);
  const [experimentsError, setExperimentsError] = useState(null);

  const [selectedJobId, setSelectedJobId] = useState(null);
  const [importance, setImportance] = useState(null); // API response for selected job
  const [importanceLoading, setImportanceLoading] = useState(false);
  const [importanceError, setImportanceError] = useState(null);

  // Load the user's own completed experiments on mount
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        setExperimentsLoading(true);
        setExperimentsError(null);
        const data = await mlAPI.getTrainingHistory(100);
        const completed = (data?.jobs || []).filter(j => j.status === 'completed');
        if (cancelled) return;
        setExperiments(completed);
        if (completed.length > 0) {
          setSelectedJobId(completed[0].job_id);
        }
      } catch (err) {
        if (!cancelled) {
          setExperimentsError(err?.response?.data?.detail || 'Failed to load your training experiments.');
        }
      } finally {
        if (!cancelled) setExperimentsLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  const loadImportance = useCallback(async (jobId) => {
    if (!jobId) return;
    try {
      setImportanceLoading(true);
      setImportanceError(null);
      const data = await mlAPI.getFeatureImportanceByJob(jobId, 15);
      setImportance(data);
    } catch (err) {
      setImportance(null);
      setImportanceError(
        err?.response?.data?.detail ||
        'Feature importance is not available for this model.'
      );
    } finally {
      setImportanceLoading(false);
    }
  }, []);

  // Fetch importance whenever the selected experiment changes
  useEffect(() => {
    if (selectedJobId) loadImportance(selectedJobId);
  }, [selectedJobId, loadImportance]);

  const selectedExperiment = useMemo(
    () => experiments.find(e => e.job_id === selectedJobId) || null,
    [experiments, selectedJobId]
  );

  const handleExportCsv = () => {
    if (!importance?.features?.length) return;
    const rows = [
      ['feature', 'importance', 'importance_pct'],
      ...importance.features.map(f => [f.feature, f.importance, f.importance_pct])
    ];
    const csv = rows.map(r => r.join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `feature_importance_${importance.job_id}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <DashboardLayout>
      <div className="min-h-screen flex flex-col" style={{ background: 'linear-gradient(135deg, #EBEBEE 0%, #E8E5F5 50%, #F0EDF8 100%)' }}>
        {/* Header */}
        <div className="bg-white/60 backdrop-blur-sm border-b border-white/40">
          <div className="px-6 py-5">
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-lg bg-gradient-to-br from-purple-primary to-purple-primary/80 flex items-center justify-center">
                  <BarChart3 className="w-5 h-5 text-white" />
                </div>
                <div>
                  <h1 className="font-syne text-2xl font-bold text-black-text">Feature Importance</h1>
                  <p className="text-xs text-gray-muted">Browse real feature importance from your own completed training runs</p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => selectedJobId && loadImportance(selectedJobId)}
                  disabled={!selectedJobId || importanceLoading}
                  className="flex items-center gap-2 px-4 py-2.5 rounded-lg border border-white/40 bg-white/80 hover:bg-white text-gray-muted hover:text-black-text text-sm transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  <RefreshCw className={`w-4 h-4 ${importanceLoading ? 'animate-spin' : ''}`} />
                  Recalculate
                </button>
                <button
                  onClick={handleExportCsv}
                  disabled={!importance?.features?.length}
                  className="flex items-center gap-2 px-4 py-2.5 rounded-lg bg-gradient-to-r from-purple-primary to-purple-primary/90 text-white hover:shadow-lg transition-all text-sm font-medium disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  <Download className="w-4 h-4" />
                  Export Report
                </button>
              </div>
            </div>

            {/* Experiment Selection — real completed jobs, clickable */}
            {experimentsLoading ? (
              <div className="text-sm text-gray-muted py-4">Loading your experiments…</div>
            ) : experimentsError ? (
              <div className="bg-red-50 border border-red-200 rounded-lg p-3 flex items-start gap-3">
                <AlertCircle className="w-4 h-4 text-red-600 flex-shrink-0 mt-0.5" />
                <p className="text-xs text-red-600">{experimentsError}</p>
              </div>
            ) : experiments.length === 0 ? (
              <div className="bg-blue-50 border border-blue-200 rounded-lg p-3 flex items-start gap-3">
                <Info className="w-4 h-4 text-blue-600 flex-shrink-0 mt-0.5" />
                <p className="text-xs text-blue-600">
                  No completed training runs yet. Train a model first, then come back here to see which features drove its predictions.
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-3 gap-3">
                {experiments.slice(0, 6).map((exp) => (
                  <button
                    key={exp.job_id}
                    onClick={() => setSelectedJobId(exp.job_id)}
                    className={`p-4 rounded-xl border-2 transition-all text-left ${
                      selectedJobId === exp.job_id
                        ? 'border-purple-primary bg-purple-dim'
                        : 'border-white/40 bg-white/80 hover:border-purple-primary/40'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <span className="text-xs font-semibold text-gray-muted uppercase truncate">
                        {exp.model_name || exp.job_type}
                      </span>
                      <Layers className={`w-4 h-4 flex-shrink-0 ${selectedJobId === exp.job_id ? 'text-purple-primary' : 'text-gray-muted'}`} />
                    </div>
                    <div className="grid grid-cols-2 gap-2 text-xs">
                      <div>
                        <span className="text-gray-muted">Test AUC</span>
                        <div className="font-bold text-black-text">{exp.test_auc != null ? exp.test_auc.toFixed(3) : '—'}</div>
                      </div>
                      <div>
                        <span className="text-gray-muted">Test F1</span>
                        <div className="font-bold text-black-text">{exp.test_f1 != null ? exp.test_f1.toFixed(3) : '—'}</div>
                      </div>
                    </div>
                    <div className="text-[10px] text-gray-muted mt-1">{timeAgo(exp.completed_at || exp.created_at)}</div>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Main Content */}
        <div className="flex-1 p-6">
          <div className="max-w-7xl mx-auto space-y-6">
            <div className="bg-blue-50 border border-blue-200 rounded-lg p-3 flex items-start gap-3">
              <Info className="w-4 h-4 text-blue-600 flex-shrink-0 mt-0.5" />
              <p className="text-xs text-blue-600">
                Importance is read directly from the trained model (<code>feature_importances_</code> / <code>coef_</code>), scoped to your own training jobs.
                Ensemble models don't expose per-biomarker importance — for those, the weight each base model contributes to the final prediction is shown instead.
              </p>
            </div>

            {/* Feature Importance List */}
            <div className="bg-white/80 backdrop-blur-sm border border-white/40 rounded-2xl overflow-hidden">
              <div className="px-5 py-4 border-b border-white/40 bg-white/60">
                <div className="flex items-center justify-between">
                  <h3 className="font-syne text-base font-bold text-black-text">
                    {selectedExperiment ? `Feature Rankings — ${selectedExperiment.model_name || selectedExperiment.job_type}` : 'Feature Rankings'}
                  </h3>
                  {importance?.source === 'ensemble_meta_weights' && (
                    <span className="px-2 py-1 rounded text-[10px] font-medium bg-amber-dim text-amber">
                      Base-model weights (ensemble)
                    </span>
                  )}
                </div>
              </div>

              <div className="p-5 space-y-4">
                {importanceLoading ? (
                  <div className="text-sm text-gray-muted py-8 text-center">Loading feature importance…</div>
                ) : importanceError ? (
                  <div className="bg-amber-dim border border-amber/30 rounded-lg p-4 flex items-start gap-3">
                    <AlertCircle className="w-4 h-4 text-amber flex-shrink-0 mt-0.5" />
                    <p className="text-xs text-amber">{importanceError}</p>
                  </div>
                ) : !importance?.features?.length ? (
                  <div className="text-sm text-gray-muted py-8 text-center">
                    Select one of your completed experiments above to see its feature importance.
                  </div>
                ) : (
                  importance.features.map((feature, idx) => (
                    <div key={feature.feature} className="group">
                      <div className="flex items-center justify-between mb-2">
                        <div className="flex items-center gap-3 flex-1">
                          <div className="flex items-center justify-center w-8 h-8 rounded-lg bg-purple-dim">
                            <span className="text-xs font-bold text-purple-primary">#{idx + 1}</span>
                          </div>
                          <h4 className="font-semibold text-sm text-black-text flex-1">
                            {feature.feature.replace(/_/g, ' ')}
                          </h4>
                        </div>
                        <div className="flex items-center gap-4">
                          <div className="font-syne text-lg font-bold text-purple-primary">
                            {feature.importance_pct.toFixed(1)}%
                          </div>
                          <ChevronRight className="w-4 h-4 text-gray-muted group-hover:text-purple-primary transition-colors" />
                        </div>
                      </div>

                      {/* Importance Bar */}
                      <div className="relative h-2 bg-gray-200 rounded-full overflow-hidden">
                        <div
                          className="absolute inset-y-0 left-0 bg-gradient-to-r from-purple-primary to-purple-primary/80 rounded-full transition-all duration-500"
                          style={{ width: `${Math.min(feature.importance_pct, 100)}%` }}
                        />
                      </div>
                    </div>
                  ))
                )}
              </div>

              {importance?.features?.length > 0 && (
                <div className="px-5 py-3 border-t border-white/40 bg-white/60 flex items-center gap-2 text-xs text-gray-muted">
                  <CheckCircle2 className="w-3.5 h-3.5 text-green" />
                  Job {importance.job_id.slice(0, 8)} · trained {timeAgo(importance.trained_at)}
                  {importance.test_auc != null && <> · test AUC {importance.test_auc.toFixed(3)}</>}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}
