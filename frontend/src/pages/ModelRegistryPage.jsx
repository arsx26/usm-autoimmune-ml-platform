import { useState, useEffect, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import * as Dialog from '@radix-ui/react-dialog';
import * as Tooltip from '@radix-ui/react-tooltip';
import {
  Layers,
  Brain,
  Zap,
  CheckCircle,
  AlertCircle,
  RefreshCw,
  Eye,
  BarChart3,
  Sparkles,
  Search,
  Filter,
  ArrowDown,
  X,
  HelpCircle,
  Loader2,
  ChevronDown,
  XCircle,
  AlertTriangle
} from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import Toast, { useToast } from '../components/Toast';
import ModelingStepsNav from '../components/ModelingStepsNav';
import { ModelComparisonView } from './ModelComparisonPage';
import PageHeader from '../components/PageHeader';
import { mlAPI, authAPI } from '../services/api';
import { trainingAPI } from '../services/api-complete';
import {
  ComposedChart, LineChart, ScatterChart, BarChart, Line, Scatter, Bar, Area,
  XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, Legend, ReferenceLine, ResponsiveContainer
} from 'recharts';
import {
  normalizePredictions, oneVsRest, defaultClassIndex, computeROC, computePR,
  bootstrapAUC, confusionAtThreshold, calibrationBins, scoreHistogram, decisionCurve
} from '../utils/modelMetrics';

// An AUC this close to perfect is more often a sign of data leakage
// (e.g. a near-duplicate of the target leaking into features) than a
// genuinely excellent model — flag it instead of presenting it like any
// other strong score.
const AUC_LEAKAGE_THRESHOLD = 99;
const isAucSuspicious = (aucPctStr) => {
  if (aucPctStr == null || aucPctStr === 'N/A') return false;
  const v = parseFloat(aucPctStr);
  return !isNaN(v) && v >= AUC_LEAKAGE_THRESHOLD;
};

// Derives per-class precision/recall/F1 from an NxN confusion matrix
// (rows = actual, cols = predicted) — surfaces whether a rare class
// (e.g. "Severe") is actually being caught, which a single macro-averaged
// F1 score can hide completely.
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

function AucWarningBadge() {
  return (
    <span title="Suspiciously high — check for data leakage" className="inline-flex items-center ml-1 align-middle">
      <AlertTriangle className="w-3.5 h-3.5 text-amber" />
    </span>
  );
}

const META_LEARNER_LABELS = {
  logistic_regression: 'Logistic Regression',
  xgboost: 'XGBoost',
  lightgbm: 'LightGBM',
  random_forest: 'Random Forest',
  mlp: 'Neural Network (MLP)',
  ridge: 'Ridge',
  elastic_net: 'Elastic Net'
};

export default function ModelRegistryPage() {
  const { toast, showToast, dismissToast } = useToast();
  const navigate = useNavigate();
  const [user, setUser] = useState(null);
  
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [filterStatus, setFilterStatus] = useState('all');
  const [activeTab, setActiveTab] = useState('all'); // 'all' | 'ensemble' | 'base_model'
  const [sortBy, setSortBy] = useState('date'); // 'date' | 'auc'
  const [sortDir, setSortDir] = useState('desc'); // 'asc' | 'desc'
  const [expandedModels, setExpandedModels] = useState(new Set());
  const [selectedModel, setSelectedModel] = useState(null);
  const [modelMetrics, setModelMetrics] = useState(null);

  // Training progress state
  const [activeTrainingRun, setActiveTrainingRun] = useState(null);

  // Top-level view: the model list ('models') or the embedded comparison tool
  // ('compare'). Separate from `activeTab` (the category pills within the list).
  const [view, setView] = useState('models');
  // Compare selection state
  const [compareSelection, setCompareSelection] = useState(new Set());
  const toggleCompare = (id) => setCompareSelection(prev => {
    const next = new Set(prev);
    next.has(id) ? next.delete(id) : next.add(id);
    return next;
  });
  // Stable array identity: only changes when the selection actually changes, so
  // unrelated re-renders of the Compare tab don't re-trigger ModelComparisonView's
  // preselect effect (which would re-fetch metrics and reset pagination).
  const compareIds = useMemo(() => Array.from(compareSelection), [compareSelection]);

  // Fetch models from API and load user
  useEffect(() => {
    fetchModels();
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
  
  // Load active training run from sessionStorage
  useEffect(() => {
    const loadActiveTrainingRun = () => {
      const savedRun = sessionStorage.getItem('active_training_run');
      if (savedRun) {
        try {
          const run = JSON.parse(savedRun);
          setActiveTrainingRun(run);
        } catch (error) {
          console.error('[ModelRegistry] Failed to parse active training run:', error);
        }
      } else {
        setActiveTrainingRun(null);
      }
    };

    loadActiveTrainingRun();
    
    // Poll every 3 seconds
    const interval = setInterval(loadActiveTrainingRun, 3000);
    
    return () => clearInterval(interval);
  }, []);

  const fetchModels = async () => {
    setLoading(true);
    setError(null);
    try {
      // Reconcile the registry against MinIO storage first, silently — a
      // background consistency step, not a user-facing action.
      try {
        await mlAPI.syncModelsFromMinIO();
      } catch (syncErr) {
        console.error('[ModelRegistry] Background MinIO sync failed:', syncErr);
      }

      const data = await mlAPI.getModels();
      
      // Map API response to UI format
      const mappedModels = (data.models || []).map(model => ({
        id: model.model_id,
        name: model.model_name,
        version: model.version || 'v1.0',
        algorithm: model.algorithm || extractAlgorithm(model.model_name),
        modelType: model.model_type, // 'base_model' or 'ensemble'
        status: model.is_promoted ? 'promoted' : 'draft',
        isPromoted: model.is_promoted || false,
        promotedAt: model.promoted_at || null,
        // Use test_auc if available, otherwise oof_auc
        accuracy: model.test_auc ? (model.test_auc * 100).toFixed(1) : 
                  model.oof_auc ? (model.oof_auc * 100).toFixed(1) : 'N/A',
        oof_auc: model.oof_auc ? (model.oof_auc * 100).toFixed(1) : 'N/A',
        test_auc: model.test_auc ? (model.test_auc * 100).toFixed(1) : 'N/A',
        // True classification accuracy — distinct from `accuracy` above, which
        // is actually an AUC value used for sorting/stats, not accuracy
        testAccuracy: model.test_accuracy != null ? (model.test_accuracy * 100).toFixed(1) : 'N/A',
        precision: model.test_precision != null ? (model.test_precision * 100).toFixed(1) : 'N/A',
        recall: model.test_recall != null ? (model.test_recall * 100).toFixed(1) : 'N/A',
        f1Score: model.test_f1 != null ? (model.test_f1 * 100).toFixed(1) : 'N/A',
        trainedAtRaw: model.trained_at || null,
        trainedDate: model.trained_at ? new Date(model.trained_at).toLocaleDateString() : 'N/A',
        samples: model.train_samples || 0,
        features: model.feature_count || 0,
        inEnsemble: model.in_ensemble || false,
        baseModelIds: model.base_model_ids || [],
        metaLearnerType: model.meta_learner_type || null,
        hyperparameters: model.hyperparameters || {},
        feature_names: model.feature_names || []
      }));
      
      setModels(mappedModels);
    } catch (err) {
      console.error('Error fetching models:', err);
      setError(err.message || 'Failed to fetch models');
    } finally {
      setLoading(false);
    }
  };

  // Extract algorithm name from model name
  const extractAlgorithm = (modelName) => {
    const parts = modelName.split(' ');
    return parts.slice(0, -1).join(' ') || modelName;
  };
  
  // Find training job for a model by algorithm name
  const findTrainingJob = (modelAlgorithm) => {
    if (!activeTrainingRun) return null;
    const normalizedAlgorithm = modelAlgorithm.toLowerCase().replace(/\s+/g, '_');
    const job = activeTrainingRun.jobs[normalizedAlgorithm];
    return job || null;
  };

  const toggleModel = (modelId) => setExpandedModels(prev => {
    const next = new Set(prev);
    next.has(modelId) ? next.delete(modelId) : next.add(modelId);
    return next;
  });

  // Fetch detailed metrics for a specific model
  const fetchModelMetrics = async (modelId) => {
    try {
      const data = await mlAPI.getModelMetrics(modelId);
      setModelMetrics(data);
      setSelectedModel(modelId);
    } catch (err) {
      console.error('Error fetching model metrics:', err);
      showToast('warning', `Failed to load detailed metrics: ${err.message}`);
    }
  };

  // Promote/demote — gates whether this model is selectable in
  // Batch Prediction / Patient Scoring, not just a catalog label
  const handleTogglePromotion = async (model) => {
    try {
      if (model.isPromoted) {
        await mlAPI.demoteModel(model.id);
      } else {
        await mlAPI.promoteModel(model.id);
      }
      setModels(prev => prev.map(m => m.id === model.id
        ? { ...m, isPromoted: !m.isPromoted, status: !m.isPromoted ? 'promoted' : 'draft' }
        : m
      ));
    } catch (err) {
      console.error('Error toggling promotion:', err);
      showToast('warning', `Failed to update promotion status: ${err.message}`);
    }
  };

  // Separate base learners from ensemble
  const baseLearners = models.filter(m => m.modelType === 'base_model');
  const ensembleModels = models.filter(m => m.modelType === 'ensemble');

  const toggleSort = (field) => {
    if (sortBy === field) {
      setSortDir(d => d === 'desc' ? 'asc' : 'desc');
    } else {
      setSortBy(field);
      setSortDir('desc');
    }
  };

  // Tab -> search/status -> sort, in that order
  const filteredModels = models
    .filter(model => activeTab === 'all' || model.modelType === activeTab)
    .filter(model => {
      const matchesSearch = model.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
                           model.algorithm.toLowerCase().includes(searchQuery.toLowerCase());
      const matchesStatus = filterStatus === 'all' || model.status === filterStatus;
      return matchesSearch && matchesStatus;
    })
    .sort((a, b) => {
      if (sortBy === 'auc') {
        const av = a.accuracy === 'N/A' ? -Infinity : parseFloat(a.accuracy);
        const bv = b.accuracy === 'N/A' ? -Infinity : parseFloat(b.accuracy);
        return sortDir === 'desc' ? bv - av : av - bv;
      }
      const at = a.trainedAtRaw ? new Date(a.trainedAtRaw).getTime() : 0;
      const bt = b.trainedAtRaw ? new Date(b.trainedAtRaw).getTime() : 0;
      return sortDir === 'desc' ? bt - at : at - bt;
    });

  const promotedCount = models.filter(m => m.status === 'promoted').length;
  const validAucValues = models.filter(m => m.accuracy !== 'N/A').map(m => parseFloat(m.accuracy));
  const avgAuc = validAucValues.length > 0
    ? (validAucValues.reduce((sum, v) => sum + v, 0) / validAucValues.length).toFixed(1)
    : 'N/A';

  // Loading state
  if (loading) {
    return (
      <DashboardLayout>
      <Toast toast={toast} onDismiss={dismissToast} />
        <div className="h-screen flex items-center justify-center" style={{ background: '#FAFBFC' }}>
          <div className="text-center">
            <RefreshCw className="w-12 h-12 text-purple-primary animate-spin mx-auto mb-4" />
            <p className="text-sm text-gray-muted">Loading models from API...</p>
          </div>
        </div>
      </DashboardLayout>
    );
  }

  // Error state
  if (error) {
    return (
      <DashboardLayout>
        <div className="h-screen flex items-center justify-center" style={{ background: '#FAFBFC' }}>
          <div className="bg-white border border-red-200 shadow-sm rounded-2xl p-8 max-w-md">
            <AlertCircle className="w-12 h-12 text-red-600 mx-auto mb-4" />
            <h3 className="font-syne text-lg font-bold text-black-text mb-2 text-center">Failed to Load Models</h3>
            <p className="text-sm text-gray-muted mb-4 text-center">{error}</p>
            <button 
              onClick={fetchModels}
              className="w-full px-4 py-2 rounded-lg bg-purple-primary text-white hover:shadow-lg transition-all font-medium"
            >
              <RefreshCw className="w-4 h-4 inline mr-2" />
              Retry
            </button>
          </div>
        </div>
      </DashboardLayout>
    );
  }

  return (
    <DashboardLayout>
      <div className="flex-1 flex flex-col" style={{ background: '#FAFBFC' }}>
      <PageHeader title="Model Registry" subtitle="Registry" user={user} />
      <ModelingStepsNav />
      <div className="min-h-screen flex flex-col" style={{ background: '#FAFBFC', zoom: 0.78 }}>
        {/* Action Bar */}
        <div className="px-6 py-4 border-b border-gray-200">
          <div>
            <div className="flex items-center justify-between">
              <div className="flex flex-col gap-2">
                {/* View switch: browse models, or compare them side-by-side */}
                <div className="inline-flex self-start rounded-lg border border-gray-200 bg-white p-0.5 text-sm font-medium">
                  <button
                    onClick={() => setView('models')}
                    className={`flex items-center gap-2 px-4 py-1.5 rounded-md transition-colors ${view === 'models' ? 'bg-purple-primary text-white shadow-sm' : 'text-gray-500 hover:bg-gray-100'}`}
                  >
                    <Layers className="w-4 h-4" /> Models
                  </button>
                  <button
                    onClick={() => setView('compare')}
                    className={`flex items-center gap-2 px-4 py-1.5 rounded-md transition-colors ${view === 'compare' ? 'bg-purple-primary text-white shadow-sm' : 'text-gray-500 hover:bg-gray-100'}`}
                  >
                    <BarChart3 className="w-4 h-4" /> Compare
                  </button>
                </div>
                <p className="text-sm text-gray-muted">{models.length} model{models.length !== 1 ? 's' : ''} · {promotedCount} promoted</p>
              </div>
              <div className="flex items-center gap-3">
                {/* Compare Selected — jumps to the Compare tab with the ticked models */}
                {view === 'models' && compareSelection.size >= 2 && (
                  <button
                    onClick={() => setView('compare')}
                    className="flex items-center gap-2 px-4 py-2.5 rounded-lg bg-purple-primary text-white hover:shadow-lg transition-all text-sm font-medium"
                  >
                    <BarChart3 className="w-4 h-4" />
                    Compare {compareSelection.size} →
                  </button>
                )}
                {view === 'models' && (
                <button
                  onClick={fetchModels}
                  className="flex items-center gap-2 px-4 py-2.5 rounded-lg border border-purple-primary/20 bg-white/80 text-purple-primary hover:bg-purple-dim transition-colors text-sm font-medium"
                >
                  <RefreshCw className="w-4 h-4" />
                  Refresh
                </button>
                )}
              </div>
            </div>

            {/* Stats */}
            <div className="grid grid-cols-4 gap-4">
              <StatCard
                icon={Layers}
                label="Total Models"
                value={models.length}
                color="purple"
              />
              <StatCard
                icon={CheckCircle}
                label="Base Learners"
                value={baseLearners.length}
                color="blue"
              />
              <StatCard
                icon={Sparkles}
                label="Ensemble Models"
                value={ensembleModels.length}
                color="green"
              />
              <StatCard
                icon={BarChart3}
                label="Avg AUC"
                value={avgAuc === 'N/A' ? 'N/A' : `${avgAuc}%`}
                color="amber"
              />
            </div>
          </div>
        </div>

        {view === 'models' && (
        <>
        {/* Search — the primary way to find a model, so it gets the most visual weight */}
        <div className="px-6 pt-5 pb-3">
          <div className="flex items-center gap-3">
            <div className="flex-1 relative">
              <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-purple-primary" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search models by name or algorithm..."
                className="w-full pl-12 pr-4 py-3.5 rounded-xl border-2 border-gray-200 bg-white focus:outline-none focus:border-purple-primary focus:ring-4 focus:ring-purple-primary/10 text-base font-medium shadow-sm placeholder:text-gray-400 placeholder:font-normal"
              />
            </div>
            <select
              value={filterStatus}
              onChange={(e) => setFilterStatus(e.target.value)}
              className="px-4 py-3.5 rounded-xl border-2 border-gray-200 bg-white focus:outline-none focus:border-purple-primary focus:ring-4 focus:ring-purple-primary/10 text-sm font-medium min-w-[140px]"
            >
              <option value="all">All Status</option>
              <option value="promoted">Promoted</option>
              <option value="draft">Draft</option>
            </select>
          </div>
        </div>

        {/* Category tabs — one list at a time instead of two stacked sections */}
        <div className="px-6 pb-4 border-b border-gray-200">
          <div className="flex items-center gap-2">
            {[
              { key: 'all', label: 'All Models', count: models.length },
              { key: 'ensemble', label: 'Ensemble', count: ensembleModels.length },
              { key: 'base_model', label: 'Base Learners', count: baseLearners.length },
            ].map(tab => (
              <button
                key={tab.key}
                onClick={() => setActiveTab(tab.key)}
                className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold transition-colors ${
                  activeTab === tab.key ? 'bg-purple-primary text-white shadow-sm' : 'text-gray-500 hover:bg-gray-100'
                }`}
              >
                {tab.label}
                <span className={`px-1.5 py-0.5 rounded text-[11px] font-bold ${activeTab === tab.key ? 'bg-white/20' : 'bg-gray-200 text-gray-600'}`}>
                  {tab.count}
                </span>
              </button>
            ))}
          </div>
        </div>

        {/* Content */}
        <div className="flex-1 p-6">
          <div className="w-full space-y-6">
            {filteredModels.length > 0 && (
              <div className="bg-white rounded-2xl border border-gray-200 shadow-sm overflow-hidden">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-gray-200 bg-gray-50/80">
                      <th className="text-left px-4 py-3.5 font-bold text-gray-700 text-xs uppercase tracking-wider">Model</th>
                      <th className="text-left px-4 py-3.5 font-bold text-gray-700 text-xs uppercase tracking-wider">Composition</th>
                      <th
                        className="text-left px-4 py-3.5 font-bold text-gray-700 text-xs uppercase tracking-wider cursor-pointer select-none hover:text-purple-primary"
                        onClick={() => toggleSort('date')}
                      >
                        Date {sortBy === 'date' && (sortDir === 'desc' ? '↓' : '↑')}
                      </th>
                      <th
                        className="text-left px-4 py-3.5 font-bold text-gray-700 text-xs uppercase tracking-wider cursor-pointer select-none hover:text-purple-primary"
                        onClick={() => toggleSort('auc')}
                      >
                        AUC {sortBy === 'auc' && (sortDir === 'desc' ? '↓' : '↑')}
                      </th>
                      <th className="text-left px-4 py-3.5 font-bold text-gray-700 text-xs uppercase tracking-wider">Status</th>
                      <th className="px-4 py-3"></th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredModels.map(model => (
                      <ModelRow
                        key={model.id}
                        model={model}
                        allModels={models}
                        onViewMetrics={fetchModelMetrics}
                        onTogglePromotion={handleTogglePromotion}
                        trainingJob={findTrainingJob(model.algorithm)}
                        onClickTraining={() => navigate('/training')}
                        isExpanded={expandedModels.has(model.id)}
                        onToggle={() => toggleModel(model.id)}
                        isCompareSelected={compareSelection.has(model.id)}
                        onToggleCompare={() => toggleCompare(model.id)}
                      />
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {/* Empty State */}
            {models.length === 0 && (
              <div className="bg-white border border-gray-200 shadow-sm rounded-2xl p-12 text-center">
                <Layers className="w-16 h-16 text-gray-300 mx-auto mb-4" />
                <h3 className="font-syne text-lg font-bold text-black-text mb-2">No Models Found</h3>
                <p className="text-sm text-gray-muted mb-6">Train your first model to get started</p>
                <button
                  onClick={() => navigate('/training')}
                  className="px-6 py-3 rounded-lg bg-purple-primary text-white hover:shadow-lg transition-all font-medium"
                >
                  <Zap className="w-5 h-5 inline mr-2" />
                  Start Training
                </button>
              </div>
            )}

            {/* No Results from Filter */}
            {models.length > 0 && filteredModels.length === 0 && (
              <div className="bg-white border border-gray-200 shadow-sm rounded-2xl p-8 text-center">
                <Search className="w-12 h-12 text-gray-300 mx-auto mb-3" />
                <h3 className="font-syne text-base font-bold text-black-text mb-1">No matching models</h3>
                <p className="text-sm text-gray-muted">Try adjusting your search or filters</p>
              </div>
            )}
          </div>
        </div>
        </>
        )}

        {/* Compare tab — the former Model Comparison page, embedded */}
        {view === 'compare' && (
          <div className="flex-1">
            <ModelComparisonView embedded preselectedIds={compareIds} onBack={() => setView('models')} />
          </div>
        )}
      </div>

      {/* Model Details Modal */}
      {selectedModel && modelMetrics && (
        <ModelMetricsModal
          model={models.find(m => m.id === selectedModel)}
          metrics={modelMetrics}
          onTogglePromotion={handleTogglePromotion}
          onClose={() => {
            setSelectedModel(null);
            setModelMetrics(null);
          }}
        />
      )}
      </div>
    </DashboardLayout>
  );
}

// Stat Card Component — matches the Dashboard's top-accent-bar metric card style
function StatCard({ icon: Icon, label, value, color }) {
  const colorMap = {
    purple: '#7B5CF0',
    blue: '#3B82F6',
    green: '#10B981',
    amber: '#F59E0B'
  };
  const c = colorMap[color] || '#7B5CF0';

  return (
    <div
      className="bg-white rounded-xl border border-gray-200 px-4 py-3.5 shadow-sm hover:shadow-lg hover:-translate-y-0.5 transition-all"
      style={{ borderTop: `3px solid ${c}` }}
    >
      <div className="w-9 h-9 rounded-lg flex items-center justify-center mb-2.5" style={{ backgroundColor: `${c}15` }}>
        <Icon className="w-4 h-4" style={{ color: c }} />
      </div>
      <div className="font-syne text-2xl font-bold text-black-text leading-none">{value}</div>
      <div className="text-[11px] text-gray-400 font-medium mt-1.5 uppercase tracking-wide">{label}</div>
    </div>
  );
}

// Algorithm descriptions
const algorithmInfo = {
  'Random Forest': 'Ensemble of decision trees. Best for: High accuracy, handling missing data, feature importance analysis. Works well with complex medical datasets.',
  'random_forest': 'Ensemble of decision trees. Best for: High accuracy, handling missing data, feature importance analysis. Works well with complex medical datasets.',
  'XGBoost': 'Gradient boosting framework. Best for: Speed, efficiency, handling imbalanced data. Excellent for structured clinical data.',
  'xgboost': 'Gradient boosting framework. Best for: Speed, efficiency, handling imbalanced data. Excellent for structured clinical data.',
  'Gradient Boosting': 'Sequential tree boosting. Best for: High performance, reduced overfitting. Good for biomarker prediction.',
  'gradient_boosting': 'Sequential tree boosting. Best for: High performance, reduced overfitting. Good for biomarker prediction.',
  'SVM': 'Support Vector Machine. Best for: High-dimensional data, clear margin classification. Ideal for gene expression analysis.',
  'svm': 'Support Vector Machine. Best for: High-dimensional data, clear margin classification. Ideal for gene expression analysis.',
  'Logistic Regression': 'Linear classification. Best for: Interpretability, baseline models. Good for binary disease classification.',
  'logistic_regression': 'Linear classification. Best for: Interpretability, baseline models. Good for binary disease classification.',
  'Ridge Classifier': 'Regularized linear model. Best for: Preventing overfitting, multicollinearity. Suitable for correlated biomarkers.',
  'ridge_classifier': 'Regularized linear model. Best for: Preventing overfitting, multicollinearity. Suitable for correlated biomarkers.',
  'LightGBM': 'Fast gradient boosting. Best for: Large datasets, speed, memory efficiency. Great for high-volume clinical records.',
  'lightgbm': 'Fast gradient boosting. Best for: Large datasets, speed, memory efficiency. Great for high-volume clinical records.',
  'K-Nearest Neighbors': 'Instance-based learning. Best for: Pattern recognition, small datasets. Good for patient similarity matching.',
  'knn': 'Instance-based learning. Best for: Pattern recognition, small datasets. Good for patient similarity matching.',
  'Decision Tree': 'Tree-based classifier. Best for: Interpretability, feature selection. Useful for clinical decision rules.',
  'decision_tree': 'Tree-based classifier. Best for: Interpretability, feature selection. Useful for clinical decision rules.',
  'Discriminant Analysis': 'Linear discriminant. Best for: Dimensionality reduction, multiclass problems. Good for subtype classification.',
  'discriminant_analysis': 'Linear discriminant. Best for: Dimensionality reduction, multiclass problems. Good for subtype classification.',
  'ANN (MLP)': 'Neural network. Best for: Complex patterns, non-linear relationships. Powerful for multi-modal medical data.',
  'ann': 'Neural network. Best for: Complex patterns, non-linear relationships. Powerful for multi-modal medical data.',
  'mlp': 'Neural network. Best for: Complex patterns, non-linear relationships. Powerful for multi-modal medical data.',
  'Ensemble': 'Combines multiple models. Best for: Maximum accuracy, robust predictions. Meta-learner for final diagnosis.',
  'ensemble': 'Combines multiple models. Best for: Maximum accuracy, robust predictions. Meta-learner for final diagnosis.',
  'default': 'Machine learning algorithm for classification tasks.'
};

// Model Row Component — one table row, expands into a detail row on click
function ModelRow({ model, allModels, onViewMetrics, onTogglePromotion, trainingJob, onClickTraining, isExpanded, onToggle, isCompareSelected, onToggleCompare }) {
  const isEnsemble = model.modelType === 'ensemble';
  const isTraining = trainingJob && (trainingJob.status === 'queued' || trainingJob.status === 'running');
  const statusConfig = {
    promoted: { color: 'text-green', bg: 'bg-green-dim', label: 'Promoted' },
    draft:    { color: 'text-amber', bg: 'bg-amber-dim', label: 'Draft' }
  };
  const status = statusConfig[model.status] || statusConfig.draft;

  // For an ensemble, resolve which base learners it was stacked from and
  // which meta-learner combined them — otherwise every ensemble row reads
  // as the same generic "stacking_ensemble" with nothing to tell them apart.
  const baseModelNames = isEnsemble
    ? (model.baseModelIds || [])
        .map(id => (allModels || []).find(m => m.id === id))
        .filter(Boolean)
        .map(m => m.algorithm)
    : [];
  const metaLearnerLabel = isEnsemble && model.metaLearnerType
    ? (META_LEARNER_LABELS[model.metaLearnerType] || model.metaLearnerType)
    : null;
  const displayName = isEnsemble ? 'Stacking Ensemble' : model.name;
  const compositionText = isEnsemble
    ? (baseModelNames.length > 0 ? baseModelNames.join(' + ') : 'Composition unavailable for this run')
    : model.algorithm;

  return (
    <>
      <tr
        onClick={isTraining ? onClickTraining : onToggle}
        className="border-b border-gray-100 last:border-0 hover:bg-gray-50/80 cursor-pointer transition-colors"
      >
        <td className="px-4 py-3">
          <div className="flex items-center gap-2.5">
            <div className={`w-8 h-8 rounded-lg flex items-center justify-center flex-shrink-0 ${isEnsemble ? 'bg-gradient-to-br from-purple-primary to-purple-primary/80' : 'bg-gradient-to-br from-blue-500 to-blue-600'}`}>
              {isTraining ? (
                <Loader2 className="w-4 h-4 text-white animate-spin" />
              ) : isEnsemble ? (
                <Sparkles className="w-4 h-4 text-white" />
              ) : (
                <Brain className="w-4 h-4 text-white" />
              )}
            </div>
            <span className="font-syne text-sm font-bold text-black-text truncate max-w-[180px]">{displayName}</span>
          </div>
        </td>
        <td className="px-4 py-3 max-w-[280px]">
          <div className="truncate text-gray-600" title={compositionText}>{compositionText}</div>
          {metaLearnerLabel && (
            <div className="text-[11px] text-purple-primary mt-0.5">→ {metaLearnerLabel} meta</div>
          )}
        </td>
        <td className="px-4 py-3 text-gray-500 whitespace-nowrap">{model.trainedDate}</td>
        <td className="px-4 py-3 font-bold text-purple-primary whitespace-nowrap">
          {model.oof_auc !== 'N/A' ? `${model.oof_auc}%` : model.accuracy !== 'N/A' ? `${model.accuracy}%` : 'N/A'}
          {isAucSuspicious(model.oof_auc !== 'N/A' ? model.oof_auc : model.accuracy) && <AucWarningBadge />}
        </td>
        <td className="px-4 py-3">
          {isTraining ? (
            <span className="px-2 py-0.5 rounded text-[11px] font-semibold bg-amber-dim text-amber inline-flex items-center gap-1 w-fit">
              <Loader2 className="w-2.5 h-2.5 animate-spin" />
              {trainingJob.status === 'queued' ? 'Queued' : 'Training'}
            </span>
          ) : (
            <span className={`px-2 py-0.5 rounded text-[11px] font-semibold ${status.bg} ${status.color} inline-block w-fit`}>
              {status.label}
            </span>
          )}
        </td>
        <td className="px-4 py-3">
          <div className="flex items-center gap-3 justify-end">
            <button
              onClick={e => { e.stopPropagation(); onToggleCompare?.(); }}
              title={isCompareSelected ? 'Remove from comparison' : 'Add to comparison'}
              className={`flex-shrink-0 w-5 h-5 rounded border-2 flex items-center justify-center transition-all ${isCompareSelected ? 'border-purple-primary bg-purple-primary' : 'border-gray-300 hover:border-purple-primary/60'}`}
            >
              {isCompareSelected && <svg className="w-2.5 h-2.5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={3} d="M5 13l4 4L19 7" /></svg>}
            </button>
            <ChevronDown className={`w-4 h-4 text-gray-400 flex-shrink-0 transition-transform duration-200 ${isExpanded ? 'rotate-180' : ''}`} />
          </div>
        </td>
      </tr>

      {/* Expanded detail row */}
      {isExpanded && !isTraining && (
        <tr className="border-b border-gray-100 last:border-0 bg-gray-50/50">
          <td colSpan={6} className="px-4 py-3">
            {/* Performance chart — same fixed-category bar pattern used on Training Jobs */}
            {(() => {
              const metrics = [
                { label: 'OOF AUC (CV)', value: model.oof_auc !== 'N/A' ? parseFloat(model.oof_auc) : null, color: '#7C3AED' },
                { label: 'Test AUC', value: model.test_auc !== 'N/A' ? parseFloat(model.test_auc) : null, color: '#3B82F6' },
                { label: 'Accuracy', value: model.testAccuracy !== 'N/A' ? parseFloat(model.testAccuracy) : null, color: '#0D9488' },
              ].filter(m => m.value != null);
              if (metrics.length === 0) return null;
              return (
                <div className="mb-3 space-y-1.5">
                  <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wide">Performance</div>
                  {metrics.map(m => (
                    <div key={m.label} className="flex items-center gap-3">
                      <div className="w-24 flex-shrink-0 text-[11px] text-gray-500 flex items-center">
                        {m.label}
                        {m.label !== 'Accuracy' && isAucSuspicious(m.value) && <AucWarningBadge />}
                      </div>
                      <div className="flex-1 h-2 rounded-full bg-gray-200/70 overflow-hidden">
                        <div
                          className="h-full rounded-full"
                          style={{ width: `${Math.min(100, Math.max(0, m.value))}%`, background: m.color }}
                        />
                      </div>
                      <div className="w-12 flex-shrink-0 text-right text-[11px] font-bold text-gray-700">{m.value.toFixed(1)}%</div>
                    </div>
                  ))}
                </div>
              );
            })()}
            <div className="flex items-center justify-between text-sm text-gray-400">
              <span>{model.samples || '—'} samples · {model.features || '—'} features</span>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => onTogglePromotion(model)}
                  className={`flex items-center gap-1 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${
                    model.isPromoted
                      ? 'border border-gray-200 bg-white text-gray-500 hover:bg-gray-50'
                      : 'bg-green text-white hover:shadow-lg'
                  }`}
                >
                  <CheckCircle className="w-3 h-3" />
                  {model.isPromoted ? 'Demote' : 'Promote'}
                </button>
                <button
                  onClick={() => onViewMetrics(model.id)}
                  className="flex items-center gap-1 px-3 py-1.5 rounded-lg bg-purple-primary text-white text-sm hover:bg-purple-primary/90 transition-colors"
                >
                  <Eye className="w-3 h-3" />
                  Full Metrics
                </button>
              </div>
            </div>
          </td>
        </tr>
      )}
    </>
  );
}

// Model Metrics Modal
const MODAL_TABS = ['Performance', 'Calibration', 'Stability', 'Features', 'Reproducibility'];

function ModelMetricsModal({ model, metrics, onTogglePromotion, onClose }) {
  const [activeTab, setActiveTab] = useState('Performance');
  const [threshold, setThreshold] = useState(0.5);
  const [classIdx, setClassIdx] = useState(null);

  const testNorm = useMemo(
    () => normalizePredictions(metrics?.test_y_true, metrics?.test_y_proba, metrics?.test_proba_classes),
    [metrics]
  );
  const oofNorm = useMemo(
    () => normalizePredictions(metrics?.oof_y_true, metrics?.oof_y_proba, metrics?.oof_proba_classes),
    [metrics]
  );
  const norm = testNorm || oofNorm;
  const effectiveClassIdx = classIdx != null ? classIdx : (norm ? defaultClassIndex(norm) : 0);
  const selectedClass = norm?.classes?.[effectiveClassIdx];

  const testOvr = testNorm ? oneVsRest(testNorm, effectiveClassIdx) : null;
  const oofOvr = oofNorm ? oneVsRest(oofNorm, effectiveClassIdx) : null;
  const testRoc = testOvr ? computeROC(testOvr.yBin, testOvr.scores) : null;
  const oofRoc = oofOvr ? computeROC(oofOvr.yBin, oofOvr.scores) : null;
  const testPr = testOvr ? computePR(testOvr.yBin, testOvr.scores) : null;
  const testCI = useMemo(() => (testOvr ? bootstrapAUC(testOvr.yBin, testOvr.scores, 400) : null), [testOvr]);
  const liveConfusion = testOvr ? confusionAtThreshold(testOvr.yBin, testOvr.scores, threshold) : null;
  const calibration = testOvr ? calibrationBins(testOvr.yBin, testOvr.scores) : null;
  const histogram = testOvr ? scoreHistogram(testOvr.yBin, testOvr.scores) : null;
  const dca = useMemo(() => {
    if (!testOvr) return null;
    const thresholds = Array.from({ length: 19 }, (_, i) => 0.05 + i * 0.05);
    const model_ = decisionCurve(testOvr.yBin, testOvr.scores, thresholds);
    const prevalence = testOvr.yBin.reduce((a, b) => a + b, 0) / testOvr.yBin.length;
    return model_.map(pt => ({
      ...pt,
      treatAll: prevalence - (1 - prevalence) * (pt.threshold / (1 - pt.threshold)),
      treatNone: 0
    }));
  }, [testOvr]);

  const hasPerformanceData = !!(testRoc?.points.length || oofRoc?.points.length);
  const belowClinicalThreshold = model?.test_auc !== 'N/A' && parseFloat(model?.test_auc) < 70;

  if (!model || !metrics) return null;

  return (
    <Dialog.Root open={true} onOpenChange={onClose}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 bg-black/50 backdrop-blur-sm z-50" />
        <Dialog.Content className="fixed left-[50%] top-[50%] translate-x-[-50%] translate-y-[-50%] bg-white rounded-2xl max-w-5xl w-full max-h-[92vh] overflow-y-auto shadow-xl z-50">
          <div className="px-6 py-5 border-b border-gray-200">
            <div className="flex items-center justify-between">
              <div>
                <Dialog.Title className="font-syne text-xl font-bold text-black-text">{model.name}</Dialog.Title>
                <Dialog.Description className="text-sm text-gray-muted mt-1">Detailed Metrics & Performance</Dialog.Description>
              </div>
              <Dialog.Close asChild>
                <button className="w-8 h-8 rounded-lg hover:bg-gray-100 flex items-center justify-center transition-colors">
                  <X className="w-5 h-5 text-gray-muted" />
                </button>
              </Dialog.Close>
            </div>

            {/* Headline row */}
            <div className="flex items-center gap-4 mt-4 flex-wrap">
              <HeadlineStat
                label="Test AUC"
                value={model.test_auc !== 'N/A' ? `${model.test_auc}%` : 'N/A'}
                sub={testCI?.lo != null ? `95% CI (${selectedClass}): ${(testCI.lo * 100).toFixed(0)}–${(testCI.hi * 100).toFixed(0)}%` : null}
                warn={isAucSuspicious(model.test_auc)}
              />
              <HeadlineStat
                label="Sensitivity"
                value={liveConfusion?.sensitivity != null ? `${(liveConfusion.sensitivity * 100).toFixed(1)}%` : (metrics.recall != null ? `${(metrics.recall * 100).toFixed(1)}%` : 'N/A')}
              />
              <HeadlineStat
                label="Specificity"
                value={liveConfusion?.specificity != null ? `${(liveConfusion.specificity * 100).toFixed(1)}%` : (metrics.specificity != null ? `${(metrics.specificity * 100).toFixed(1)}%` : 'N/A')}
              />
              <HeadlineStat
                label="PPV"
                value={liveConfusion?.ppv != null ? `${(liveConfusion.ppv * 100).toFixed(1)}%` : 'N/A'}
              />
              <span className={`px-2.5 py-1 rounded-full text-[11px] font-semibold ${model.isPromoted ? 'bg-green-dim text-green' : 'bg-amber-dim text-amber'}`}>
                {model.isPromoted ? 'Champion (Promoted)' : 'Candidate (Draft)'}
              </span>
            </div>
            {belowClinicalThreshold && (
              <div className="mt-2 text-[11px] text-amber flex items-center gap-1.5">
                <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0" />
                AUC below 70% — below a commonly used threshold for clinical-use-worthy discrimination. Treat as a research candidate, not a deployment-ready model.
              </div>
            )}

            {/* Tabs */}
            <div className="flex gap-1 mt-4 border-b border-gray-100 -mb-5">
              {MODAL_TABS.map(tab => (
                <button
                  key={tab}
                  onClick={() => setActiveTab(tab)}
                  className={`px-3 py-2 text-sm font-medium border-b-2 transition-colors ${
                    activeTab === tab ? 'border-purple-primary text-purple-primary' : 'border-transparent text-gray-500 hover:text-gray-700'
                  }`}
                >
                  {tab}
                </button>
              ))}
            </div>
          </div>

          <div className="p-6 space-y-6">
            {activeTab === 'Performance' && (
              <PerformanceTab
                model={model}
                metrics={metrics}
                norm={norm}
                effectiveClassIdx={effectiveClassIdx}
                selectedClass={selectedClass}
                setClassIdx={setClassIdx}
                testRoc={testRoc}
                oofRoc={oofRoc}
                testPr={testPr}
                hasPerformanceData={hasPerformanceData}
                threshold={threshold}
                setThreshold={setThreshold}
                liveConfusion={liveConfusion}
                histogram={histogram}
                dca={dca}
              />
            )}
            {activeTab === 'Calibration' && (
              <CalibrationTab metrics={metrics} calibration={calibration} hasData={!!testOvr} />
            )}
            {activeTab === 'Stability' && (
              <StabilityTab model={model} metrics={metrics} />
            )}
            {activeTab === 'Features' && (
              <FeaturesTab model={model} />
            )}
            {activeTab === 'Reproducibility' && (
              <ReproducibilityTab model={model} />
            )}

            {/* Actions */}
            <Tooltip.Provider delayDuration={300}>
              <div className="flex gap-3 pt-4 border-t">
                <Tooltip.Root>
                  <Tooltip.Trigger asChild>
                    <button
                      onClick={() => onTogglePromotion(model)}
                      className={`flex-1 px-4 py-2.5 rounded-lg font-medium transition-all ${
                        model.isPromoted
                          ? 'border border-gray-200 bg-white text-gray-600 hover:bg-gray-50'
                          : 'bg-green text-white hover:shadow-lg'
                      }`}
                    >
                      <CheckCircle className="w-4 h-4 inline mr-2" />
                      {model.isPromoted ? 'Demote' : 'Promote'}
                    </button>
                  </Tooltip.Trigger>
                  <Tooltip.Portal>
                    <Tooltip.Content className="px-2.5 py-1.5 bg-gray-900 text-white text-sm rounded shadow-lg" sideOffset={5}>
                      {model.isPromoted
                        ? 'Remove from Batch Prediction / Patient Scoring selection'
                        : 'Make selectable in Batch Prediction / Patient Scoring'}
                      <Tooltip.Arrow className="fill-gray-900" />
                    </Tooltip.Content>
                  </Tooltip.Portal>
                </Tooltip.Root>
              </div>
            </Tooltip.Provider>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function HeadlineStat({ label, value, sub, warn }) {
  return (
    <div className="pr-4 border-r border-gray-100 last:border-0">
      <div className="text-[10px] text-gray-400 uppercase tracking-wide">{label}</div>
      <div className="text-sm font-bold text-black-text flex items-center">
        {value}
        {warn && <AucWarningBadge />}
      </div>
      {sub && <div className="text-[10px] text-gray-400">{sub}</div>}
    </div>
  );
}

// ───────────────────────── Performance tab ─────────────────────────
function PerformanceTab({
  model, metrics, norm, effectiveClassIdx, selectedClass, setClassIdx,
  testRoc, oofRoc, testPr, hasPerformanceData, threshold, setThreshold,
  liveConfusion, histogram, dca
}) {
  if (!hasPerformanceData) {
    return (
      <>
        <StaticConfusionMatrix metrics={metrics} />
        <PerClassBreakdown metrics={metrics} />
        <p className="text-sm text-gray-400">
          ROC, PR, the threshold slider, score distributions and the decision curve need raw per-sample
          predictions, which are only stored for models trained after this feature shipped — retrain to see them.
        </p>
      </>
    );
  }

  return (
    <div className="space-y-6">
      {norm.classes.length > 2 && (
        <div className="flex items-center gap-2">
          <span className="text-xs text-gray-500">Condition of interest (one-vs-rest):</span>
          <select
            value={effectiveClassIdx}
            onChange={e => setClassIdx(Number(e.target.value))}
            className="text-xs border border-gray-200 rounded-lg px-2 py-1"
          >
            {norm.classes.map((c, i) => <option key={c} value={i}>{c}</option>)}
          </select>
        </div>
      )}

      {/* ROC */}
      <div>
        <h3 className="font-semibold text-sm text-black-text mb-2">
          ROC Curve{norm.classes.length > 2 ? ` — ${selectedClass} vs. rest` : ''}
          {testRoc?.auc != null && <span className="text-gray-400 font-normal"> · test AUC {(testRoc.auc * 100).toFixed(1)}%</span>}
          {oofRoc?.auc != null && <span className="text-gray-400 font-normal"> · OOF AUC {(oofRoc.auc * 100).toFixed(1)}%</span>}
        </h3>
        <ResponsiveContainer width="100%" height={240}>
          <ComposedChart margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
            <XAxis dataKey="fpr" type="number" domain={[0, 1]} tickFormatter={v => v.toFixed(1)} fontSize={11} label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -5, fontSize: 11 }} />
            <YAxis dataKey="tpr" type="number" domain={[0, 1]} tickFormatter={v => v.toFixed(1)} fontSize={11} label={{ value: 'True Positive Rate', angle: -90, position: 'insideLeft', fontSize: 11 }} />
            <RechartsTooltip formatter={(v) => v.toFixed(3)} />
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#d1d5db" strokeDasharray="4 4" />
            {oofRoc?.points.length > 0 && <Line data={oofRoc.points} dataKey="tpr" stroke="#7C3AED" strokeWidth={2} dot={false} name="OOF" isAnimationActive={false} />}
            {testRoc?.points.length > 0 && <Line data={testRoc.points} dataKey="tpr" stroke="#3B82F6" strokeWidth={2} dot={false} name="Test" isAnimationActive={false} />}
            <Legend />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* PR */}
      {testPr?.points.length > 0 && (
        <div>
          <h3 className="font-semibold text-sm text-black-text mb-2">
            Precision-Recall Curve <span className="text-gray-400 font-normal">· prevalence {(testPr.prevalence * 100).toFixed(1)}%</span>
          </h3>
          <ResponsiveContainer width="100%" height={220}>
            <ComposedChart data={testPr.points} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
              <XAxis dataKey="recall" type="number" domain={[0, 1]} tickFormatter={v => v.toFixed(1)} fontSize={11} />
              <YAxis dataKey="precision" type="number" domain={[0, 1]} tickFormatter={v => v.toFixed(1)} fontSize={11} />
              <RechartsTooltip formatter={(v) => v.toFixed(3)} />
              <ReferenceLine y={testPr.prevalence} stroke="#d1d5db" strokeDasharray="4 4" label={{ value: 'no-skill baseline', fontSize: 10, fill: '#9ca3af' }} />
              <Line type="monotone" dataKey="precision" stroke="#0D9488" strokeWidth={2} dot={false} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Threshold slider + confusion matrix */}
      {liveConfusion && (
        <div>
          <h3 className="font-semibold text-sm text-black-text mb-2">Confusion Matrix at Threshold</h3>
          <input
            type="range" min={0.05} max={0.95} step={0.01} value={threshold}
            onChange={e => setThreshold(Number(e.target.value))}
            className="w-full"
          />
          <div className="text-xs text-gray-500 mb-3">Threshold: {threshold.toFixed(2)}</div>
          <div className="grid grid-cols-2 gap-2 mb-3 max-w-xs">
            <ConfusionCell label="True Positive" value={liveConfusion.tp} color="#0D9488" />
            <ConfusionCell label="False Positive" value={liveConfusion.fp} color="#F59E0B" />
            <ConfusionCell label="False Negative" value={liveConfusion.fn} color="#F59E0B" />
            <ConfusionCell label="True Negative" value={liveConfusion.tn} color="#0D9488" />
          </div>
          <div className="grid grid-cols-4 gap-3 text-xs">
            <div><span className="text-gray-400">Sensitivity</span><div className="font-bold">{liveConfusion.sensitivity != null ? `${(liveConfusion.sensitivity * 100).toFixed(1)}%` : 'N/A'}</div></div>
            <div><span className="text-gray-400">Specificity</span><div className="font-bold">{liveConfusion.specificity != null ? `${(liveConfusion.specificity * 100).toFixed(1)}%` : 'N/A'}</div></div>
            <div><span className="text-gray-400">PPV</span><div className="font-bold">{liveConfusion.ppv != null ? `${(liveConfusion.ppv * 100).toFixed(1)}%` : 'N/A'}</div></div>
            <div><span className="text-gray-400">NPV</span><div className="font-bold">{liveConfusion.npv != null ? `${(liveConfusion.npv * 100).toFixed(1)}%` : 'N/A'}</div></div>
          </div>
        </div>
      )}

      {/* Score distribution */}
      {histogram?.length > 0 && (
        <div>
          <h3 className="font-semibold text-sm text-black-text mb-2">Score Distribution by Class</h3>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={histogram} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
              <XAxis dataKey="bin" fontSize={10} interval={3} />
              <YAxis fontSize={11} />
              <RechartsTooltip />
              <Legend />
              <Bar dataKey="negative" name="Rest" fill="#D1D5DB" />
              <Bar dataKey="positive" name={selectedClass} fill="#7C3AED" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Decision curve */}
      {dca?.length > 0 && (
        <div>
          <h3 className="font-semibold text-sm text-black-text mb-2">Decision Curve (Net Benefit)</h3>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={dca} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
              <XAxis dataKey="threshold" tickFormatter={v => v.toFixed(2)} fontSize={11} />
              <YAxis fontSize={11} />
              <RechartsTooltip formatter={(v) => v.toFixed(3)} />
              <Legend />
              <Line type="monotone" dataKey="netBenefit" name="Model" stroke="#7C3AED" strokeWidth={2} dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="treatAll" name="Treat all" stroke="#D1D5DB" strokeWidth={1.5} strokeDasharray="4 4" dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="treatNone" name="Treat none" stroke="#9CA3AF" strokeWidth={1.5} strokeDasharray="2 2" dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
          <p className="text-[11px] text-gray-400 mt-1">Net benefit at each "treat if risk &gt; threshold" cutoff vs. treating everyone or no one.</p>
        </div>
      )}

      <StaticConfusionMatrix metrics={metrics} />
      <PerClassBreakdown metrics={metrics} />
    </div>
  );
}

function ConfusionCell({ label, value, color }) {
  return (
    <div className="rounded-lg p-3 text-center" style={{ background: `${color}15` }}>
      <div className="text-xl font-bold" style={{ color }}>{value}</div>
      <div className="text-[10px] text-gray-500">{label}</div>
    </div>
  );
}

function StaticConfusionMatrix({ metrics }) {
  return (
    <div>
      <h3 className="font-semibold text-sm text-black-text mb-3">Confusion Matrix (at training threshold)</h3>
      {metrics.confusion_matrix_values?.length > 0 ? (() => {
        const labels = metrics.confusion_matrix_labels || metrics.confusion_matrix_values.map((_, i) => String(i));
        const maxVal = Math.max(1, ...metrics.confusion_matrix_values.flat());
        return (
          <div className="overflow-x-auto">
            <table className="border-collapse">
              <thead>
                <tr>
                  <th className="p-2"></th>
                  <th colSpan={labels.length} className="text-[11px] font-semibold text-gray-400 uppercase tracking-wide pb-1">Predicted</th>
                </tr>
                <tr>
                  <th className="p-2"></th>
                  {labels.map(l => (
                    <th key={l} className="px-3 py-1.5 text-xs font-semibold text-gray-600 text-center">{l}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {metrics.confusion_matrix_values.map((row, i) => (
                  <tr key={i}>
                    {i === 0 && (
                      <th rowSpan={metrics.confusion_matrix_values.length} className="pr-2 text-[11px] font-semibold text-gray-400 uppercase tracking-wide [writing-mode:vertical-rl] rotate-180">Actual</th>
                    )}
                    {row.map((val, j) => {
                      const intensity = val / maxVal;
                      return (
                        <td
                          key={j}
                          className="w-16 h-14 text-center text-sm font-bold border border-white"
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
        );
      })() : (
        <p className="text-sm text-gray-400">Not available for this model — retrain to see this.</p>
      )}
    </div>
  );
}

function PerClassBreakdown({ metrics }) {
  if (!(metrics.confusion_matrix_values?.length > 1)) return null;
  return (
    <div>
      <h3 className="font-semibold text-sm text-black-text mb-3">Per-Class Breakdown</h3>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-[11px] font-semibold text-gray-400 uppercase tracking-wide">
              <th className="pb-2 pr-3">Class</th>
              <th className="pb-2 pr-3 text-right">Precision</th>
              <th className="pb-2 pr-3 text-right">Recall</th>
              <th className="pb-2 pr-3 text-right">F1</th>
              <th className="pb-2 text-right">Support</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-100">
            {computePerClassMetrics(
              metrics.confusion_matrix_values,
              metrics.confusion_matrix_labels || metrics.confusion_matrix_values.map((_, i) => String(i))
            ).map(c => (
              <tr key={c.label}>
                <td className="py-1.5 pr-3 font-medium text-black-text">{c.label}</td>
                <td className="py-1.5 pr-3 text-right">{c.precision != null ? `${(c.precision * 100).toFixed(1)}%` : 'N/A'}</td>
                <td className="py-1.5 pr-3 text-right">{c.recall != null ? `${(c.recall * 100).toFixed(1)}%` : 'N/A'}</td>
                <td className="py-1.5 pr-3 text-right">{c.f1 != null ? `${(c.f1 * 100).toFixed(1)}%` : 'N/A'}</td>
                <td className="py-1.5 text-right text-gray-500">{c.support}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ───────────────────────── Calibration tab ─────────────────────────
function CalibrationTab({ metrics, calibration, hasData }) {
  // Correct, class-count-aware "no-skill" baseline: always predicting the
  // class priors scores 1 - Σp_k², not a hardcoded 0.25 — that constant only
  // holds for a 2-class problem under the binary Brier definition.
  const baseline = metrics.test_brier_baseline ?? (
    metrics.confusion_matrix_values?.length > 0
      ? (() => {
          const totals = metrics.confusion_matrix_values.map(row => row.reduce((a, b) => a + b, 0));
          const n = totals.reduce((a, b) => a + b, 0);
          if (!n) return null;
          const priors = totals.map(t => t / n);
          return 1 - priors.reduce((a, p) => a + p * p, 0);
        })()
      : null
  );

  return (
    <div className="space-y-6">
      <div>
        <h3 className="font-semibold text-sm text-black-text mb-3">Brier Score</h3>
        <div className="bg-gray-50 rounded-lg p-4 flex items-center gap-6 text-sm">
          <div>
            <div className="text-gray-400 text-[11px] uppercase tracking-wide">Model</div>
            <div className="font-bold text-lg text-black-text">{metrics.brier_score != null ? metrics.brier_score.toFixed(3) : 'N/A'}</div>
          </div>
          <div>
            <div className="text-gray-400 text-[11px] uppercase tracking-wide">No-skill baseline</div>
            <div className="font-bold text-lg text-gray-500">{baseline != null ? baseline.toFixed(3) : 'N/A'}</div>
          </div>
          {metrics.brier_score != null && baseline != null && (
            <div className={`text-xs font-semibold ${metrics.brier_score < baseline ? 'text-green' : 'text-amber'}`}>
              {metrics.brier_score < baseline ? 'Better than no-skill' : 'At or worse than no-skill'}
            </div>
          )}
        </div>
        <p className="text-[11px] text-gray-400 mt-1">Lower is better calibrated. Baseline = always predicting the class priors (1 − Σ prior²) — not the binary 0.25 constant, which only applies to a 2-class problem.</p>
      </div>

      <div>
        <h3 className="font-semibold text-sm text-black-text mb-2">Reliability Diagram{calibration ? '' : ' — not available'}</h3>
        {hasData && calibration?.length > 0 ? (
          <ResponsiveContainer width="100%" height={240}>
            <ComposedChart margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
              <XAxis dataKey="meanPredicted" type="number" domain={[0, 1]} tickFormatter={v => v.toFixed(1)} fontSize={11} label={{ value: 'Mean Predicted Probability', position: 'insideBottom', offset: -5, fontSize: 11 }} />
              <YAxis dataKey="observedFrequency" type="number" domain={[0, 1]} tickFormatter={v => v.toFixed(1)} fontSize={11} label={{ value: 'Observed Frequency', angle: -90, position: 'insideLeft', fontSize: 11 }} />
              <RechartsTooltip formatter={(v) => v.toFixed(3)} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#d1d5db" strokeDasharray="4 4" />
              <Line data={calibration} dataKey="observedFrequency" stroke="#0D9488" strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        ) : (
          <p className="text-sm text-gray-400">Needs raw per-sample test predictions — retrain to see this.</p>
        )}
      </div>
    </div>
  );
}

// ───────────────────────── Stability tab ─────────────────────────
function StabilityTab({ model, metrics }) {
  const foldAucs = metrics.fold_aucs;
  const foldData = foldAucs?.length > 0 ? foldAucs.map((auc, i) => ({ fold: `Fold ${i + 1}`, auc })) : null;
  const meanFoldAuc = foldData ? foldData.reduce((a, d) => a + d.auc, 0) / foldData.length : null;

  return (
    <div className="space-y-6">
      <div>
        <h3 className="font-semibold text-sm text-black-text mb-2">Per-Fold AUC</h3>
        {foldData ? (
          <>
            <ResponsiveContainer width="100%" height={200}>
              <ScatterChart margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                <XAxis dataKey="fold" type="category" fontSize={11} />
                <YAxis dataKey="auc" type="number" domain={[0, 1]} tickFormatter={v => v.toFixed(1)} fontSize={11} />
                <RechartsTooltip formatter={(v) => v.toFixed(3)} />
                <ReferenceLine y={meanFoldAuc} stroke="#7C3AED" strokeDasharray="4 4" label={{ value: `mean ${meanFoldAuc.toFixed(2)}`, fontSize: 10, fill: '#7C3AED' }} />
                <Scatter data={foldData} fill="#7C3AED" />
              </ScatterChart>
            </ResponsiveContainer>
            <p className="text-[11px] text-gray-400 mt-1">
              Range: {Math.min(...foldAucs).toFixed(3)}–{Math.max(...foldAucs).toFixed(3)}. A single OOF AUC hides this spread — a wide range means performance is unstable across folds.
            </p>
          </>
        ) : (
          <p className="text-sm text-gray-400">Not available for this model (ensembles, and a few base-model types, don't track per-fold AUC) — retrain a tree/linear base model to see this.</p>
        )}
      </div>

      <div>
        <h3 className="font-semibold text-sm text-black-text mb-3">OOF vs. Test AUC</h3>
        <div className="bg-gray-50 rounded-lg p-4 space-y-2 text-sm">
          <div className="flex justify-between">
            <span className="text-gray-muted">OOF AUC (cross-validated):</span>
            <span className="font-medium text-black-text flex items-center">
              {model.oof_auc !== 'N/A' ? `${model.oof_auc}%` : 'N/A'}
              {isAucSuspicious(model.oof_auc) && <AucWarningBadge />}
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-muted">Test AUC (held-out):</span>
            <span className="font-medium text-black-text flex items-center">
              {model.test_auc !== 'N/A' ? `${model.test_auc}%` : 'N/A'}
              {isAucSuspicious(model.test_auc) && <AucWarningBadge />}
            </span>
          </div>
          {model.oof_auc !== 'N/A' && model.test_auc !== 'N/A' && Math.abs(parseFloat(model.test_auc) - parseFloat(model.oof_auc)) >= 10 && (
            <div className="text-[11px] text-amber flex items-center gap-1.5 pt-1">
              <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0" />
              Test and OOF AUC differ by {Math.abs(parseFloat(model.test_auc) - parseFloat(model.oof_auc)).toFixed(1)} points — worth double-checking for overfitting.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ───────────────────────── Features tab ─────────────────────────
function FeaturesTab({ model }) {
  const navigate = useNavigate();
  const featureNames = model.feature_names || [];
  return (
    <div className="space-y-4">
      <div className="bg-gray-50 rounded-lg p-4 flex items-center justify-between">
        <div>
          <div className="text-sm font-medium text-black-text">{model.features} features used</div>
          <div className="text-xs text-gray-500 mt-0.5">Feature importance (SHAP) is computed on demand in Explainability, not cached per model.</div>
        </div>
        <button
          onClick={() => navigate('/explainability', { state: { preselectedModel: model.id } })}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-purple-primary text-white text-sm font-medium hover:shadow-lg transition-all flex-shrink-0"
        >
          <Eye className="w-4 h-4" />
          View Full Explainability →
        </button>
      </div>
      {featureNames.length > 0 && (
        <div>
          <h3 className="font-semibold text-sm text-black-text mb-2">Feature Names</h3>
          <div className="flex flex-wrap gap-1.5">
            {featureNames.map(f => (
              <span key={f} className="px-2 py-1 rounded-md bg-gray-100 text-xs text-gray-600">{f}</span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ───────────────────────── Reproducibility tab ─────────────────────────
function ReproducibilityTab({ model }) {
  const [copied, setCopied] = useState(false);
  const roundedParams = Object.fromEntries(
    Object.entries(model.hyperparameters || {}).map(([k, v]) => [k, typeof v === 'number' ? Math.round(v * 10000) / 10000 : v])
  );
  const copyJson = () => {
    navigator.clipboard?.writeText(JSON.stringify(roundedParams, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="space-y-6">
      <div>
        <h3 className="font-semibold text-sm text-black-text mb-3">Training Information</h3>
        <div className="bg-gray-50 rounded-lg p-4 space-y-2 text-sm">
          <div className="flex justify-between">
            <span className="text-gray-muted">Training Samples:</span>
            <span className="font-medium text-black-text">{model.samples}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-muted">Features:</span>
            <span className="font-medium text-black-text">{model.features}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-muted">Algorithm:</span>
            <span className="font-medium text-black-text">{model.algorithm}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-muted">Version:</span>
            <span className="font-medium text-black-text">{model.version}</span>
          </div>
        </div>
      </div>

      {Object.keys(roundedParams).length > 0 && (
        <div>
          <div className="flex items-center justify-between mb-3">
            <h3 className="font-semibold text-sm text-black-text">Hyperparameters</h3>
            <button onClick={copyJson} className="text-xs text-purple-primary font-medium hover:underline">
              {copied ? 'Copied!' : 'Copy as JSON'}
            </button>
          </div>
          <div className="bg-gray-50 rounded-lg p-4 grid grid-cols-2 gap-2 text-sm">
            {Object.entries(roundedParams).map(([key, value]) => (
              <div key={key} className="flex justify-between gap-2">
                <span className="text-gray-muted truncate" title={key}>{key}:</span>
                <span className="font-medium text-black-text text-right truncate" title={String(value)}>{String(value)}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
