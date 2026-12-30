/**
 * Model Comparison Page
 * Compare multiple trained models side-by-side
 * Author: Syarifah Fajriyah
 * Date: April 12, 2026
 */

import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  BarChart3,
  TrendingUp,
  CheckCircle,
  XCircle,
  Download,
  Eye,
  Sparkles,
  ArrowLeft,
  RefreshCw,
  Target,
  Zap,
  Brain,
  AlertCircle,
  ChevronLeft,
  ChevronRight,
  AlertTriangle
} from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, Legend, ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, LineChart, Line } from 'recharts';
import Toast, { useToast } from '../components/Toast';
import { trainingAPI } from '../services/api-complete';
import { authAPI } from '../services/api';
import { useLocation } from 'react-router-dom';

// An AUC this close to perfect is more often a sign of data leakage than a
// genuinely excellent model — flag it instead of letting it quietly "win".
const AUC_LEAKAGE_THRESHOLD = 99;
const isAucSuspicious = (aucPctStr) => {
  if (aucPctStr == null || aucPctStr === 'N/A') return false;
  const v = parseFloat(aucPctStr);
  return !isNaN(v) && v >= AUC_LEAKAGE_THRESHOLD;
};

function AucWarningBadge() {
  return (
    <span title="Suspiciously high — check for data leakage" className="inline-flex items-center ml-1 align-middle">
      <AlertTriangle className="w-3.5 h-3.5 text-amber-500" />
    </span>
  );
}

// 95% margin of error for a proportion metric, in percentage points (normal
// approximation: 1.96 * sqrt(p(1-p)/n)). With a small test set the margin is
// wide — e.g. at n≈38 and p≈0.68 it's ~±15 points — so a 2-point gap between
// two models is well inside the noise and shouldn't crown a "winner".
function proportionMoE(valuePct, nTest) {
  const p = parseFloat(valuePct) / 100;
  if (isNaN(p) || !nTest || nTest <= 0) return null;
  return 1.96 * Math.sqrt(Math.max(p * (1 - p), 0) / nTest) * 100;
}

// Colors for distinct training datasets, so researchers can see at a glance
// which models share an evaluation basis without parsing raw UUIDs. Labels are
// generated per dataset (A, B, …, Z, then AA, AB…) so every distinct dataset
// gets a UNIQUE label even when there are more datasets than colors — colors
// may repeat, labels never do.
const BASIS_COLORS = [
  { dot: 'bg-indigo-500', chip: 'bg-indigo-50 text-indigo-700 border-indigo-200' },
  { dot: 'bg-teal-500', chip: 'bg-teal-50 text-teal-700 border-teal-200' },
  { dot: 'bg-amber-500', chip: 'bg-amber-50 text-amber-700 border-amber-200' },
  { dot: 'bg-pink-500', chip: 'bg-pink-50 text-pink-700 border-pink-200' },
  { dot: 'bg-sky-500', chip: 'bg-sky-50 text-sky-700 border-sky-200' },
  { dot: 'bg-lime-600', chip: 'bg-lime-50 text-lime-700 border-lime-200' },
];
// 0→A, 25→Z, 26→AA, 27→AB, …
const basisLabel = (i) => {
  let s = '', n = i;
  do { s = String.fromCharCode(65 + (n % 26)) + s; n = Math.floor(n / 26) - 1; } while (n >= 0);
  return s;
};

// Derives per-class precision/recall/F1 from an NxN confusion matrix
// (rows = actual, cols = predicted).
function computePerClassMetrics(matrix, labels) {
  return labels.map((label, i) => {
    const tp = matrix[i][i];
    const predictedTotal = matrix.reduce((sum, row) => sum + row[i], 0);
    const actualTotal = matrix[i].reduce((sum, v) => sum + v, 0);
    const precision = predictedTotal > 0 ? tp / predictedTotal : null;
    const recall = actualTotal > 0 ? tp / actualTotal : null;
    const f1 = precision != null && recall != null && (precision + recall) > 0
      ? (2 * precision * recall) / (precision + recall)
      : null;
    return { label, precision, recall, f1, support: actualTotal };
  });
}

// The comparison UI without page chrome (no DashboardLayout / PageHeader /
// ModelingStepsNav), so it can be embedded as the "Compare" tab inside the
// Model Registry. `preselectedIds` seeds the comparison (e.g. models ticked in
// Registry); `embedded` is reserved for minor density tweaks.
export function ModelComparisonView({ preselectedIds = null, embedded = false, onBack = null }) {
  const { toast, showToast, dismissToast } = useToast();
  const navigate = useNavigate();
  const location = useLocation();
  const [user, setUser] = useState(null);
  
  const [models, setModels] = useState([]);
  const [selectedModels, setSelectedModels] = useState([]);
  const [comparisonData, setComparisonData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [bestModelId, setBestModelId] = useState(null);
  const [currentPage, setCurrentPage] = useState(0);
  // Per-model detail (Brier score, confusion matrix) fetched only for the
  // models actually being compared — keyed by model id.
  const [detailedMetrics, setDetailedMetrics] = useState({});
  const [detailsLoading, setDetailsLoading] = useState(false);
  const [chartType, setChartType] = useState('bar'); // 'bar', 'radar', 'line'
  const [modelScope, setModelScope] = useState('mine'); // 'mine' | 'all' (all researchers)
  const modelsPerPage = 4;

  // Load user data
  useEffect(() => {
    const loadUser = async () => {
      try {
        const userData = await authAPI.getCurrentUser();
        setUser(userData);
      } catch (error) {
        console.error('Failed to load user:', error);
      }
    };
    loadUser();
  }, []);
  
  // Pre-select models from the Registry "Compare N →" action (prop, when
  // embedded) or legacy route navigation / sessionStorage.
  useEffect(() => {
    const preselected = preselectedIds ?? location.state?.preselected;
    if (preselected?.length >= 2) {
      setSelectedModels(preselected);
      // User already chose and confirmed these in Registry — go straight to
      // results instead of making them pick again here.
      runComparison(preselected);
      return;
    }
    const savedModelIds = sessionStorage.getItem('trained_model_ids');
    if (savedModelIds) {
      try {
        const modelIds = JSON.parse(savedModelIds);
        setSelectedModels(modelIds.slice(0, 4));
      } catch (err) { /* ignore */ }
    }
  }, [location.state, preselectedIds]);

  // Fetch all trained models (re-fetch when switching between own / all researchers)
  useEffect(() => {
    fetchModels();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelScope]);

  const fetchModels = async () => {
    try {
      console.log('[Comparison] Fetching trained models...', { scope: modelScope });
      const data = await trainingAPI.getModels(1000, modelScope);
      console.log('[Comparison] Got models:', data.models?.length || 0);
      
      // Include both base learners AND ensemble/meta-learner models
      const allModels = (data.models || [])
        .map(model => ({
          id: model.model_id,
          name: model.model_name || model.algorithm,
          algorithm: model.algorithm || extractAlgorithm(model.model_name),
          isEnsemble: model.model_type === 'ensemble',
          modelType: model.model_type || 'base_model',
          // Use test_auc if available, otherwise oof_auc
          auc: model.test_auc ? (model.test_auc * 100).toFixed(2) :
               model.oof_auc ? (model.oof_auc * 100).toFixed(2) : 'N/A',
          oof_auc: model.oof_auc ? (model.oof_auc * 100).toFixed(2) : 'N/A',
          test_auc: model.test_auc ? (model.test_auc * 100).toFixed(2) : 'N/A',
          // Real classification accuracy — distinct from AUC above.
          accuracy: model.test_accuracy != null ? (model.test_accuracy * 100).toFixed(2) : 'N/A',
          precision: model.test_precision != null ? (model.test_precision * 100).toFixed(1) : 'N/A',
          recall: model.test_recall != null ? (model.test_recall * 100).toFixed(1) : 'N/A',
          f1Score: model.test_f1 != null ? (model.test_f1 * 100).toFixed(1) : 'N/A',
          trainedDate: model.trained_at ? new Date(model.trained_at).toLocaleDateString() : 'N/A',
          features: model.feature_count || 0,
          owner: model.user_full_name || model.username || null,
          // Evaluation basis — the dataset a model was trained on and the size
          // of its held-out test set. Comparing models across different
          // datasets/splits is apples-to-oranges, so we track both.
          datasetId: model.dataset_id || null,
          testSamples: model.test_samples || 0,
          trainSamples: model.train_samples || 0,
        }));
      
      console.log('[Comparison] Processed models:', allModels.length, '(base + ensemble)');
      setModels(allModels);
    } catch (err) {
      console.error('Error fetching models:', err);
      setError('Failed to fetch models: ' + err.message);
    }
  };

  const extractAlgorithm = (modelName) => {
    const parts = modelName.split(' ');
    return parts.slice(0, -1).join(' ') || modelName;
  };

  const renderModelCard = (model, isSelected) => (
    <div
      key={model.id}
      onClick={() => toggleModelSelection(model.id)}
      className={`p-4 rounded-xl border-2 cursor-pointer transition-all ${
        isSelected ? 'border-purple-primary bg-purple-50' : 'border-gray-200 bg-white hover:border-purple-primary/40'
      }`}
    >
      <div className="flex items-start justify-between mb-3">
        <div className="flex-1">
          <div className="flex items-center gap-2 mb-1">
            <h4 className="font-semibold text-black-text">{model.name}</h4>
            {model.isEnsemble && (
              <span className="text-[11px] font-bold px-1.5 py-0.5 rounded-full bg-purple-100 text-purple-700 border border-purple-200">
                Ensemble
              </span>
            )}
          </div>
          <p className="text-sm text-gray-muted">{model.algorithm}</p>
          <p className="text-[11px] text-gray-400 font-mono">{model.trainedDate} · {model.id?.slice(0, 8)}</p>
          <div className="flex items-center gap-1.5 mt-1">
            <span
              title={`Trained on dataset ${model.datasetId ? model.datasetId.slice(0, 8) + '…' : 'unknown'}${model.testSamples ? ` · ${model.testSamples} test patients` : ''}. Only models on the same data set are directly comparable.`}
              className={`inline-flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border ${badgeOf(model).chip}`}
            >
              <span className={`w-1.5 h-1.5 rounded-full ${badgeOf(model).dot}`} />
              Set {badgeOf(model).label}
            </span>
          </div>
          {modelScope === 'all' && model.owner && (
            <p className="text-[11px] text-gray-500 mt-0.5">by {model.owner}</p>
          )}
        </div>
        {isSelected && <CheckCircle className="w-5 h-5 text-purple-primary flex-shrink-0" />}
      </div>
      <div className="grid grid-cols-5 gap-2">
        <div className="text-center">
          <div className="text-sm text-gray-muted">Accuracy</div>
          <div className="font-bold text-sm text-purple-primary">{model.accuracy}%</div>
        </div>
        <div className="text-center">
          <div className="text-sm text-gray-muted flex items-center justify-center">
            AUC
            {isAucSuspicious(model.auc) && <AucWarningBadge />}
          </div>
          <div className="font-bold text-sm text-purple-primary">{model.auc}%</div>
        </div>
        <div className="text-center">
          <div className="text-sm text-gray-muted">Precision</div>
          <div className="font-bold text-sm">{model.precision}%</div>
        </div>
        <div className="text-center">
          <div className="text-sm text-gray-muted">Recall</div>
          <div className="font-bold text-sm">{model.recall}%</div>
        </div>
        <div className="text-center">
          <div className="text-sm text-gray-muted">F1</div>
          <div className="font-bold text-sm">{model.f1Score}%</div>
        </div>
      </div>
    </div>
  );

  // Toggle model selection (NO LIMIT)
  const toggleModelSelection = (modelId) => {
    if (selectedModels.includes(modelId)) {
      setSelectedModels(selectedModels.filter(id => id !== modelId));
    } else {
      setSelectedModels([...selectedModels, modelId]);
    }
  };

  // Run comparison. Accepts an explicit id list so the auto-compare-on-arrival
  // effect below can call it without waiting on the setSelectedModels state update.
  const runComparison = async (idsOverride) => {
    const ids = idsOverride || selectedModels;
    if (ids.length < 2) {
      showToast('warning', 'Select at least 2 models to compare');
      return;
    }

    setLoading(true);
    setDetailsLoading(true);
    setError(null);

    try {
      console.log('[Comparison] Comparing models:', ids);
      const data = await trainingAPI.compareModels(ids);
      console.log('[Comparison] Comparison result:', data);
      setComparisonData(data);

      if (data.best_model_id) {
        setBestModelId(data.best_model_id);
        console.log('[Comparison] Best model by AUC:', data.best_model_id);
      }
    } catch (err) {
      console.error('Error comparing models:', err);
      setError(err.message || 'Failed to compare models');
    } finally {
      setLoading(false);
    }

    // Fetch per-model detail (Brier score, confusion matrix) separately so a
    // slow/failing detail fetch for one model never blocks the core comparison
    // above from rendering.
    try {
      const details = await Promise.all(
        ids.map(id => trainingAPI.getModelMetrics(id).catch(() => null))
      );
      const byId = {};
      ids.forEach((id, idx) => { if (details[idx]) byId[id] = details[idx]; });
      setDetailedMetrics(byId);
    } catch (err) {
      console.error('[Comparison] Failed to fetch per-model detail metrics:', err);
    } finally {
      setDetailsLoading(false);
    }
  };

  // Navigate to scorecard with selected model
  const proceedToScorecard = () => {
    if (!bestModelId) {
      showToast('warning', 'Please select a model for scorecard generation');
      return;
    }
    
    sessionStorage.setItem('selected_model_id', bestModelId);
    sessionStorage.setItem('workflow_stage', 'scorecard');
    console.log('[Comparison] Proceeding to scorecard with model:', bestModelId);
    navigate('/scorecard');
  };

  // Get selected model objects
  const selectedModelObjects = models.filter(m => selectedModels.includes(m.id));

  // Test-set size for a model. Prefer the stored count; older runs didn't
  // persist it, so fall back to summing the confusion matrix (loaded per
  // comparison), which always reflects the true held-out set.
  const testNOf = (m) => {
    if (m.testSamples && m.testSamples > 0) return m.testSamples;
    const matrix = detailedMetrics[m.id]?.confusion_matrix_values;
    if (matrix?.length) return matrix.reduce((s, row) => s + row.reduce((a, b) => a + (b || 0), 0), 0);
    return 0;
  };

  // ---- Comparability basis (dataset + test split) ----------------------------
  // Round the split fraction to the nearest 5% so trivial rounding differences
  // don't register as "different splits".
  const splitBucket = (m) => {
    const total = (m.testSamples || 0) + (m.trainSamples || 0);
    if (!total) return null;
    return Math.round((m.testSamples / total) * 20) / 20; // e.g. 0.35
  };
  const basisKey = (m) => `${m.datasetId || 'unknown'}|${splitBucket(m) ?? '?'}`;

  // Assign each distinct dataset a stable Set A/B/C… label + color, in the order
  // datasets first appear in the (date-sorted) model list.
  const datasetBadgeMap = (() => {
    const map = {};
    let i = 0;
    models.forEach(m => {
      const key = m.datasetId || 'unknown';
      if (!(key in map)) {
        map[key] = { ...BASIS_COLORS[i % BASIS_COLORS.length], label: basisLabel(i) };
        i += 1;
      }
    });
    return map;
  })();
  const badgeOf = (m) => datasetBadgeMap[m.datasetId || 'unknown'] || { ...BASIS_COLORS[0], label: 'A' };

  // How many distinct datasets / split-bases are in the current selection?
  const selectedDatasetIds = [...new Set(selectedModelObjects.map(m => m.datasetId || 'unknown'))];
  const selectedBasisKeys = [...new Set(selectedModelObjects.map(basisKey))];
  const mixesDatasets = selectedDatasetIds.length > 1;
  const mixesSplits = !mixesDatasets && selectedBasisKeys.length > 1; // same dataset, different split
  const notComparable = mixesDatasets || mixesSplits;

  // Representative test-set size for the margin note (smallest among selected —
  // the most conservative / widest margin).
  const minTestN = (() => {
    const ns = selectedModelObjects.map(testNOf).filter(n => n > 0);
    return ns.length ? Math.min(...ns) : 0;
  })();

  // ---- Statistical verdict per metric ----------------------------------------
  // Returns the leading model AND whether its lead over the runner-up is within
  // the 95% margin of error (i.e. effectively a tie given the test-set size).
  const metricVerdict = (metric, { lowerIsBetter = false } = {}) => {
    const vals = selectedModelObjects
      .map(m => ({ id: m.id, v: parseFloat(m[metric]), n: testNOf(m) }))
      .filter(x => !isNaN(x.v));
    if (!vals.length) return { bestId: null, withinMargin: false };
    vals.sort((a, b) => (lowerIsBetter ? a.v - b.v : b.v - a.v));
    const best = vals[0];
    if (vals.length === 1) return { bestId: best.id, withinMargin: false };
    const runner = vals[1];
    const m1 = proportionMoE(best.v, best.n);
    const m2 = proportionMoE(runner.v, runner.n);
    // Combined 95% margin for the difference of two proportions.
    const combined = (m1 != null && m2 != null)
      ? Math.sqrt(m1 * m1 + m2 * m2)
      : null;
    const gap = Math.abs(best.v - runner.v);
    const withinMargin = combined != null && gap < combined;
    return { bestId: best.id, withinMargin, gap, margin: combined };
  };

  // Pagination for viewing models
  const totalPages = Math.ceil(selectedModelObjects.length / modelsPerPage);
  const startIdx = currentPage * modelsPerPage;
  const endIdx = startIdx + modelsPerPage;
  const visibleModels = selectedModelObjects.slice(startIdx, endIdx);

  // Brier score per model (0-1, lower = better calibrated) — fetched
  // separately via detailedMetrics since it's not in the base model list.
  const getBrier = (modelId) => detailedMetrics[modelId]?.brier_score;
  const brierBestId = (() => {
    const withBrier = selectedModelObjects.filter(m => getBrier(m.id) != null);
    if (!withBrier.length) return null;
    return withBrier.reduce((best, m) => getBrier(m.id) < getBrier(best.id) ? m : best).id;
  })();
  
  // Prepare data for recharts
  const prepareChartData = () => {
    const metrics = ['accuracy', 'precision', 'recall', 'f1Score', 'auc'];
    return metrics.map(metric => {
      const dataPoint = {
        metric: metric === 'f1Score' ? 'F1 Score' : 
                metric === 'auc' ? 'AUC-ROC' :
                metric.charAt(0).toUpperCase() + metric.slice(1)
      };
      
      visibleModels.forEach(model => {
        const value = parseFloat(model[metric]);
        dataPoint[model.name] = isNaN(value) ? 0 : value;
      });
      
      return dataPoint;
    });
  };
  
  // Prepare data for radar chart
  const prepareRadarData = () => {
    const metrics = ['accuracy', 'precision', 'recall', 'f1Score'];
    return metrics.map(metric => {
      const dataPoint = {
        metric: metric === 'f1Score' ? 'F1' : metric.charAt(0).toUpperCase() + metric.slice(1),
        fullMark: 100
      };
      
      visibleModels.forEach(model => {
        const value = parseFloat(model[metric]);
        dataPoint[model.name] = isNaN(value) ? 0 : value;
      });
      
      return dataPoint;
    });
  };
  
  const chartData = prepareChartData();
  const radarData = prepareRadarData();

  // Colors for different models
  const colors = [
    '#8B5CF6', // purple
    '#3B82F6', // blue
    '#10B981', // green
    '#F59E0B', // amber
    '#EF4444', // red
    '#EC4899', // pink
    '#6366F1', // indigo
    '#14B8A6'  // teal
  ];

  return (
    <>
      <Toast toast={toast} onDismiss={dismissToast} />
      <div className="min-h-screen" style={{ background: embedded ? 'transparent' : '#FAFBFC', zoom: embedded ? 1 : 0.78 }}>
        <div className="px-4 pt-4 pb-2">
          <div className="max-w-7xl mx-auto">
            <div className="flex items-center justify-between">
              {onBack ? (
                <button
                  onClick={onBack}
                  className="flex items-center gap-2 px-4 py-2.5 rounded-lg border border-gray-300 text-gray-700 hover:bg-gray-50 text-sm font-medium"
                >
                  <ArrowLeft className="w-4 h-4" />
                  Back to models
                </button>
              ) : <span />}
              <div className="flex items-center gap-3">
                  <button
                  onClick={fetchModels}
                  className="flex items-center gap-2 px-4 py-2.5 rounded-lg border border-purple-primary/20 bg-white/80 text-purple-primary hover:bg-purple-dim transition-colors text-sm font-medium"
                >
                  <RefreshCw className="w-4 h-4" />
                  Refresh
                </button>
                <button
                  onClick={() => runComparison()}
                  disabled={selectedModels.length < 2 || loading}
                  className="flex items-center gap-2 px-6 py-2.5 rounded-lg bg-purple-primary text-white hover:shadow-lg transition-all text-sm font-medium disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {loading ? (
                    <>
                      <RefreshCw className="w-4 h-4 animate-spin" />
                      Comparing...
                    </>
                  ) : (
                    <>
                      <BarChart3 className="w-4 h-4" />
                      Compare Selected ({selectedModels.length})
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Selection Info */}
            <div className="bg-purple-50 border border-purple-200 rounded-lg p-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Target className="w-5 h-5 text-purple-primary" />
                <span className="text-sm font-medium text-purple-primary">
                  {selectedModels.length === 0 && 'Select at least 2 models to compare (unlimited)'}
                  {selectedModels.length === 1 && 'Select at least 1 more model'}
                  {selectedModels.length >= 2 && `${selectedModels.length} models selected - Ready to compare!`}
                </span>
              </div>
              {selectedModels.length > 0 && (
                <button
                  onClick={() => setSelectedModels([])}
                  className="text-sm text-purple-primary hover:text-purple-primary/80 font-medium"
                >
                  Clear Selection
                </button>
              )}
            </div>

            {/* Comparability guard — warn when the selection mixes evaluation
                bases (different datasets or different test splits). */}
            {selectedModels.length >= 2 && notComparable && (
              <div className="mt-3 bg-amber-50 border border-amber-200 rounded-lg p-3 flex items-start gap-2.5">
                <AlertTriangle className="w-4 h-4 text-amber-600 flex-shrink-0 mt-0.5" />
                <div className="text-sm text-amber-800">
                  <span className="font-semibold">
                    {mixesDatasets
                      ? `These models come from ${selectedDatasetIds.length} different data sets`
                      : 'These models used different test splits'}
                  </span>{' '}
                  — their scores were measured on different patients, so comparing them isn't apples-to-apples.
                  For a fair result, pick models that share the same <span className="font-semibold">Set</span> badge.
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Content */}
        <div className="p-6">
          <div className="max-w-7xl mx-auto space-y-6">
            {/* Model Selection Grid */}
            {!comparisonData && (
              <div className="bg-white border border-gray-200 shadow-sm rounded-2xl p-6">
                <div className="flex items-center justify-between mb-4 gap-4 flex-wrap">
                  <div>
                    <h3 className="font-syne text-lg font-bold text-black-text">
                      Select Models to Compare — Base Learners & Ensembles
                    </h3>
                    <p className="text-[12px] text-gray-muted mt-0.5">
                      The <span className="font-semibold">Set</span> tag groups models by the dataset they were trained on — only compare models within the same Set.
                    </p>
                  </div>
                  {/* Cross-researcher: browse your own models or everyone's */}
                  <div className="inline-flex rounded-lg border border-gray-300 overflow-hidden text-xs font-medium">
                    <button
                      onClick={() => setModelScope('mine')}
                      className={`px-3 py-1.5 transition-colors ${modelScope === 'mine' ? 'bg-purple-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'}`}
                    >
                      My models
                    </button>
                    <button
                      onClick={() => setModelScope('all')}
                      className={`px-3 py-1.5 border-l border-gray-300 transition-colors ${modelScope === 'all' ? 'bg-purple-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'}`}
                    >
                      All researchers
                    </button>
                  </div>
                </div>

                {models.length === 0 ? (
                  <div className="text-center py-12">
                    <Brain className="w-16 h-16 text-gray-300 mx-auto mb-4" />
                    <p className="text-gray-muted">No trained models available</p>
                    <button
                      onClick={() => navigate('/training')}
                      className="mt-4 px-6 py-2.5 rounded-lg bg-purple-primary text-white hover:shadow-lg transition-all"
                    >
                      Train Models
                    </button>
                  </div>
                ) : (
                  <div className="space-y-4">
                    {/* Base Models */}
                    {models.some(m => !m.isEnsemble) && (
                      <div>
                        <p className="text-sm font-semibold text-gray-muted uppercase tracking-widest mb-2">Base Learners</p>
                        <div className="grid grid-cols-2 gap-4">
                          {models.filter(m => !m.isEnsemble).map((model) => {
                            const isSelected = selectedModels.includes(model.id);
                            return renderModelCard(model, isSelected);
                          })}
                        </div>
                      </div>
                    )}
                    {/* Ensemble Models */}
                    {models.some(m => m.isEnsemble) && (
                      <div>
                        <p className="text-sm font-semibold text-purple-700 uppercase tracking-widest mb-2">Stacking Ensembles (Meta-Learners)</p>
                        <div className="grid grid-cols-2 gap-4">
                          {models.filter(m => m.isEnsemble).map((model) => {
                            const isSelected = selectedModels.includes(model.id);
                            return renderModelCard(model, isSelected);
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* Comparison Results */}
            {comparisonData && selectedModelObjects.length > 0 && (
              <>
                {/* Results header + Back to the model list */}
                <div className="flex items-center justify-between">
                  <h2 className="font-syne text-xl font-bold text-black-text">
                    Comparison Results ({selectedModelObjects.length} models)
                  </h2>
                  {onBack && (
                    <button
                      onClick={onBack}
                      className="flex items-center gap-2 px-4 py-2 rounded-lg border border-gray-300 text-gray-700 hover:bg-gray-50 text-sm font-medium"
                    >
                      <ArrowLeft className="w-4 h-4" />
                      Back to models
                    </button>
                  )}
                </div>

                {/* Comparability warning carried into the results view */}
                {notComparable && (
                  <div className="bg-amber-50 border border-amber-200 rounded-xl p-3 flex items-start gap-2.5">
                    <AlertTriangle className="w-4 h-4 text-amber-600 flex-shrink-0 mt-0.5" />
                    <div className="text-sm text-amber-800">
                      <span className="font-semibold">Comparing across different {mixesDatasets ? 'data sets' : 'test splits'}.</span>{' '}
                      These models were scored on different patients — read the numbers below as context, not a fair head-to-head. A clean comparison uses models that share the same data set and split.
                    </div>
                  </div>
                )}

                {/* Chart Type Selector */}
                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium text-gray-700">Chart Type:</span>
                  <div className="flex gap-1 bg-white rounded-lg border border-gray-200 p-1">
                    <button
                      onClick={() => setChartType('bar')}
                      className={`px-3 py-1.5 rounded text-sm font-medium transition-colors ${
                        chartType === 'bar' 
                          ? 'bg-purple-primary text-white' 
                          : 'text-gray-600 hover:bg-gray-100'
                      }`}
                    >
                      Bar Chart
                    </button>
                    <button
                      onClick={() => setChartType('radar')}
                      className={`px-3 py-1.5 rounded text-sm font-medium transition-colors ${
                        chartType === 'radar' 
                          ? 'bg-purple-primary text-white' 
                          : 'text-gray-600 hover:bg-gray-100'
                      }`}
                    >
                      Radar Chart
                    </button>
                    <button
                      onClick={() => setChartType('line')}
                      className={`px-3 py-1.5 rounded text-sm font-medium transition-colors ${
                        chartType === 'line' 
                          ? 'bg-purple-primary text-white' 
                          : 'text-gray-600 hover:bg-gray-100'
                      }`}
                    >
                      Line Chart
                    </button>
                  </div>
                </div>

                {/* Pagination Controls for Viewing Models */}
                {selectedModelObjects.length > modelsPerPage && (
                  <div className="bg-white border border-purple-200 shadow-sm rounded-lg p-4">
                    <div className="flex items-center justify-between">
                      <div className="text-sm text-gray-600">
                        Viewing models {startIdx + 1}-{Math.min(endIdx, selectedModelObjects.length)} of {selectedModelObjects.length}
                      </div>
                      <div className="flex items-center gap-2">
                        <button
                          onClick={() => setCurrentPage(Math.max(0, currentPage - 1))}
                          disabled={currentPage === 0}
                          className="p-2 rounded-lg border border-gray-300 hover:bg-gray-50 disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          <ChevronLeft className="w-4 h-4" />
                        </button>
                        <span className="text-sm font-medium px-3">
                          Page {currentPage + 1} of {totalPages}
                        </span>
                        <button
                          onClick={() => setCurrentPage(Math.min(totalPages - 1, currentPage + 1))}
                          disabled={currentPage === totalPages - 1}
                          className="p-2 rounded-lg border border-gray-300 hover:bg-gray-50 disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          <ChevronRight className="w-4 h-4" />
                        </button>
                      </div>
                    </div>
                  </div>
                )}

                {/* Chart Visualization */}
                <div className="bg-white border border-gray-200 shadow-sm rounded-2xl p-6">
                  <h3 className="font-syne text-lg font-bold text-black-text mb-4">
                    Performance Comparison - {chartType === 'bar' ? 'Bar Chart' : chartType === 'radar' ? 'Radar Chart' : 'Line Chart'}
                  </h3>
                  <ResponsiveContainer width="100%" height={400}>
                    {chartType === 'bar' ? (
                      <BarChart data={chartData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="metric" />
                        <YAxis domain={[0, 100]} />
                        <RechartsTooltip />
                        <Legend />
                        {visibleModels.map((model, idx) => (
                          <Bar 
                            key={model.id} 
                            dataKey={model.name} 
                            fill={colors[idx % colors.length]} 
                          />
                        ))}
                      </BarChart>
                    ) : chartType === 'radar' ? (
                      <RadarChart data={radarData}>
                        <PolarGrid />
                        <PolarAngleAxis dataKey="metric" />
                        <PolarRadiusAxis angle={90} domain={[0, 100]} />
                        <RechartsTooltip />
                        <Legend />
                        {visibleModels.map((model, idx) => (
                          <Radar
                            key={model.id}
                            name={model.name}
                            dataKey={model.name}
                            stroke={colors[idx % colors.length]}
                            fill={colors[idx % colors.length]}
                            fillOpacity={0.3}
                          />
                        ))}
                      </RadarChart>
                    ) : (
                      <LineChart data={chartData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="metric" />
                        <YAxis domain={[0, 100]} />
                        <RechartsTooltip />
                        <Legend />
                        {visibleModels.map((model, idx) => (
                          <Line
                            key={model.id}
                            type="monotone"
                            dataKey={model.name}
                            stroke={colors[idx % colors.length]}
                            strokeWidth={2}
                            dot={{ r: 4 }}
                          />
                        ))}
                      </LineChart>
                    )}
                  </ResponsiveContainer>
                </div>

                {/* Metrics Comparison Table */}
                <div className="bg-white border border-gray-200 shadow-sm rounded-2xl overflow-hidden">
                  <div className="overflow-x-auto">
                    <table className="w-full">
                      <thead>
                        <tr className="bg-gray-50 border-b border-gray-200">
                          <th className="px-6 py-4 text-left text-sm font-semibold text-gray-700">Metric</th>
                          {visibleModels.map((model) => (
                            <th key={model.id} className="px-6 py-4 text-center text-sm font-semibold text-gray-700">
                              <div className="mb-1">{model.name}</div>
                              <div className="text-sm font-normal text-gray-500">{model.algorithm}</div>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-gray-100">
                        {['accuracy', 'precision', 'recall', 'f1Score', 'auc'].map((metric) => {
                          const verdict = metricVerdict(metric);
                          const metricLabel = metric === 'f1Score' ? 'F1 Score' :
                                            metric === 'auc' ? 'AUC-ROC' :
                                            metric.charAt(0).toUpperCase() + metric.slice(1);

                          return (
                            <tr key={metric} className="hover:bg-gray-50">
                              <td className="px-6 py-4 font-medium text-gray-900">
                                {metricLabel}
                                {verdict.withinMargin && (
                                  <span className="block text-[11px] font-normal text-gray-400">too close to call</span>
                                )}
                              </td>
                              {visibleModels.map((model) => {
                                // Only crown a clear winner when the lead beats the
                                // margin of error; otherwise it's a statistical tie.
                                const isTop = verdict.bestId && model.id === verdict.bestId;
                                const isClearBest = isTop && !verdict.withinMargin;
                                const isTopButTie = isTop && verdict.withinMargin;
                                const value = model[metric];

                                return (
                                  <td key={model.id} className="px-6 py-4 text-center">
                                    <div className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg ${
                                      isClearBest
                                        ? 'bg-green-50 border border-green-200'
                                        : isTopButTie
                                        ? 'bg-gray-50 border border-dashed border-gray-300'
                                        : 'bg-gray-50'
                                    }`}>
                                      <span className={`font-bold ${
                                        isClearBest ? 'text-green-700' : 'text-gray-700'
                                      }`}>
                                        {value}{metric !== 'auc' && '%'}
                                      </span>
                                      {metric === 'auc' && isAucSuspicious(value) && <AucWarningBadge />}
                                      {isClearBest && <CheckCircle className="w-4 h-4 text-green-600" />}
                                      {isTopButTie && (
                                        <span title={`Leads by ${verdict.gap?.toFixed(1)} pts, but the 95% margin of error is ±${verdict.margin?.toFixed(1)} pts for this test-set size — not a reliable difference.`} className="text-[10px] font-semibold text-gray-500">≈ tie</span>
                                      )}
                                    </div>
                                  </td>
                                );
                              })}
                            </tr>
                          );
                        })}
                        {/* Calibration (Brier score) — lower is better, loaded separately
                            from per-model detail metrics, so shows a spinner briefly */}
                        <tr className="hover:bg-gray-50">
                          <td className="px-6 py-4 font-medium text-gray-900">Brier Score (↓ better)</td>
                          {visibleModels.map((model) => {
                            const brier = getBrier(model.id);
                            const isBest = brierBestId === model.id;
                            return (
                              <td key={model.id} className="px-6 py-4 text-center">
                                {detailsLoading && brier == null ? (
                                  <RefreshCw className="w-3.5 h-3.5 text-gray-300 animate-spin inline" />
                                ) : (
                                  <div className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg ${
                                    isBest ? 'bg-green-50 border border-green-200' : 'bg-gray-50'
                                  }`}>
                                    <span className={`font-bold ${isBest ? 'text-green-700' : 'text-gray-700'}`}>
                                      {brier != null ? brier.toFixed(3) : 'N/A'}
                                    </span>
                                    {isBest && <CheckCircle className="w-4 h-4 text-green-600" />}
                                  </div>
                                )}
                              </td>
                            );
                          })}
                        </tr>
                      </tbody>
                    </table>
                  </div>
                  {minTestN > 0 && (
                    <div className="px-6 py-3 border-t border-gray-100 bg-gray-50/60 flex items-start gap-2">
                      <AlertCircle className="w-3.5 h-3.5 text-gray-400 flex-shrink-0 mt-0.5" />
                      <p className="text-[12px] text-gray-500">
                        Scored on about <span className="font-semibold text-gray-600">{minTestN} test {minTestN === 1 ? 'patient' : 'patients'}</span>. With a sample this small, gaps inside the 95% margin of error are marked <span className="font-semibold text-gray-600">≈ tie</span> — they're not reliable differences, so we don't crown a winner for them.
                      </p>
                    </div>
                  )}
                </div>

                {/* Winner Summary */}
                <div className="bg-gradient-to-br from-purple-50 to-purple-50/50 border border-purple-200 rounded-2xl p-6">
                  <div className="flex items-center gap-3 mb-4">
                    <Sparkles className="w-6 h-6 text-purple-primary" />
                    <h3 className="font-syne text-lg font-bold text-purple-primary">Best Performing Models</h3>
                  </div>
                  
                  <div className="grid grid-cols-3 gap-4">
                    {['accuracy', 'recall', 'f1Score'].map((metric) => {
                      const verdict = metricVerdict(metric);
                      const bestModel = selectedModelObjects.find(m => m.id === verdict.bestId);
                      const metricLabel = metric === 'f1Score' ? 'F1 Score' : metric === 'recall' ? 'Recall (Sensitivity)' : 'Accuracy';

                      return bestModel ? (
                        <div key={metric} className="bg-white rounded-lg p-4 border border-purple-100">
                          <div className="text-sm text-gray-600 mb-1">{verdict.withinMargin ? `${metricLabel} — too close to call` : `Best ${metricLabel}`}</div>
                          <div className="font-bold text-lg text-purple-primary mb-1">
                            {bestModel.name}
                            {verdict.withinMargin && <span className="text-xs font-medium text-gray-400"> (≈ tie)</span>}
                          </div>
                          <div className="text-2xl font-syne font-bold text-black-text">
                            {bestModel[metric]}%
                          </div>
                          {verdict.withinMargin && (
                            <div className="text-[11px] text-gray-500 mt-1">
                              Leads by only {verdict.gap?.toFixed(1)} pts (margin ±{verdict.margin?.toFixed(1)}) — treat as a tie.
                            </div>
                          )}
                        </div>
                      ) : null;
                    })}
                  </div>
                  <p className="text-xs text-gray-500 mt-3">
                    For disease detection, recall (catching true cases) often matters more clinically than overall accuracy — don't default to the accuracy winner without checking it.
                  </p>
                </div>

                {/* Confusion Matrices & Per-Class Breakdown — side by side per model,
                    loaded from the same per-model detail fetch as Brier score above */}
                <div className="bg-white border border-gray-200 shadow-sm rounded-2xl p-6">
                  <h3 className="font-syne text-lg font-bold text-black-text mb-4">Confusion Matrices & Per-Class Breakdown</h3>
                  {detailsLoading && Object.keys(detailedMetrics).length === 0 ? (
                    <div className="flex items-center gap-2 text-sm text-gray-500 py-4">
                      <RefreshCw className="w-4 h-4 animate-spin" />
                      Loading per-model detail...
                    </div>
                  ) : (
                    <div className="grid grid-cols-2 gap-6">
                      {visibleModels.map((model) => {
                        const detail = detailedMetrics[model.id];
                        const matrix = detail?.confusion_matrix_values;
                        const labels = detail?.confusion_matrix_labels || (matrix ? matrix.map((_, i) => String(i)) : []);
                        if (!matrix?.length) {
                          return (
                            <div key={model.id} className="border border-gray-100 rounded-lg p-4">
                              <div className="font-semibold text-sm text-black-text mb-2">{model.name}</div>
                              <p className="text-sm text-gray-400">Not available for this model — retrain to see this.</p>
                            </div>
                          );
                        }
                        const maxVal = Math.max(1, ...matrix.flat());
                        const perClass = computePerClassMetrics(matrix, labels);
                        return (
                          <div key={model.id} className="border border-gray-100 rounded-lg p-4">
                            <div className="font-semibold text-sm text-black-text mb-3">{model.name}</div>
                            <div className="overflow-x-auto mb-3">
                              <table className="border-collapse">
                                <thead>
                                  <tr>
                                    <th className="p-1"></th>
                                    {labels.map(l => (
                                      <th key={l} className="px-2 py-1 text-[11px] font-semibold text-gray-500 text-center">{l}</th>
                                    ))}
                                  </tr>
                                </thead>
                                <tbody>
                                  {matrix.map((row, i) => (
                                    <tr key={i}>
                                      {row.map((val, j) => {
                                        const intensity = val / maxVal;
                                        return (
                                          <td
                                            key={j}
                                            className="w-11 h-9 text-center text-xs font-bold border border-white"
                                            style={{
                                              background: `rgba(124, 58, 237, ${0.08 + intensity * 0.72})`,
                                              color: intensity > 0.5 ? '#fff' : '#1a1a1a'
                                            }}
                                            title={`Actual ${labels[i]}, Predicted ${labels[j]}: ${val}`}
                                          >
                                            {val}
                                          </td>
                                        );
                                      })}
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                            <table className="w-full text-xs">
                              <thead>
                                <tr className="text-[10px] font-semibold text-gray-400 uppercase tracking-wide text-left">
                                  <th className="pb-1">Class</th>
                                  <th className="pb-1 text-right">Precision</th>
                                  <th className="pb-1 text-right">Recall</th>
                                  <th className="pb-1 text-right">F1</th>
                                </tr>
                              </thead>
                              <tbody className="divide-y divide-gray-50">
                                {perClass.map(c => (
                                  <tr key={c.label}>
                                    <td className="py-1 font-medium text-black-text">{c.label}</td>
                                    <td className="py-1 text-right">{c.precision != null ? `${(c.precision * 100).toFixed(0)}%` : 'N/A'}</td>
                                    <td className="py-1 text-right">{c.recall != null ? `${(c.recall * 100).toFixed(0)}%` : 'N/A'}</td>
                                    <td className="py-1 text-right">{c.f1 != null ? `${(c.f1 * 100).toFixed(0)}%` : 'N/A'}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Actions */}
                <div className="flex gap-3">
                  {onBack && (
                    <button
                      onClick={onBack}
                      className="flex-1 px-6 py-3 rounded-lg border-2 border-gray-300 bg-white text-gray-700 hover:bg-gray-50 transition-colors font-medium"
                    >
                      <ArrowLeft className="w-5 h-5 inline mr-2" />
                      Back to models
                    </button>
                  )}
                  {/* Linked flow: Explain Best Model → Explainability */}
                  {bestModelId && (
                    <button
                      onClick={() => navigate('/explainability', { state: { preselectedModel: bestModelId } })}
                      className="flex-1 px-6 py-3 rounded-lg bg-blue-600 text-white hover:shadow-lg transition-all font-medium"
                    >
                      <Eye className="w-5 h-5 inline mr-2" />
                      Explain Best Model →
                    </button>
                  )}
                  <button
                    onClick={proceedToScorecard}
                    disabled={!bestModelId}
                    className="flex-1 px-6 py-3 rounded-lg bg-purple-primary text-white hover:shadow-lg transition-all font-medium disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    <Sparkles className="w-5 h-5 inline mr-2" />
                    Generate Scorecard (Best Model)
                  </button>
                </div>
              </>
            )}

            {/* Error State */}
            {error && (
              <div className="bg-red-50 border border-red-200 rounded-lg p-4 flex items-start gap-3">
                <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
                <div>
                  <div className="font-semibold text-red-900">Error</div>
                  <div className="text-sm text-red-700">{error}</div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
