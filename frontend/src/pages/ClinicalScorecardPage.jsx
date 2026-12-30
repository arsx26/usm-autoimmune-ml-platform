import { useState, useEffect, Fragment } from 'react';
import { Link } from 'react-router-dom';
import { ChevronRight, Target, Download, CheckCircle2, Sparkles, Info, AlertCircle, Loader2, X } from 'lucide-react';
import { BarChart, Bar, CartesianGrid, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';
import DashboardLayout from '../components/DashboardLayout';
import PageHeader from '../components/PageHeader';
import CommentThread from '../components/CommentThread';
import { scorecardAPI, trainingAPI } from '../services/api-complete';
import { authAPI } from '../services/api';

export default function ClinicalScorecardPage({ embedded = false }) {
  const [user, setUser] = useState(null);
  
  // === STATE MANAGEMENT ===
  const [models, setModels] = useState([]);
  const [selectedModelId, setSelectedModelId] = useState(null);
  const [scorecardId, setScorecardId] = useState(null);
  const [scorecardGenerated, setScorecardGenerated] = useState(false);
  
  // Generation config
  const [binningMethod, setBinningMethod] = useState('rolling_mean');
  const [numBins, setNumBins] = useState(4);
  const [minBinSize, setMinBinSize] = useState(5);
  const [thresholdStrategy, setThresholdStrategy] = useState('youden');
  const [minSensitivity, setMinSensitivity] = useState(0.9);
  const [minSpecificity, setMinSpecificity] = useState(0.9);
  const [manualThreshold, setManualThreshold] = useState('');
  
  // Data from backend
  const [binTables, setBinTables] = useState([]);
  const [riskStratification, setRiskStratification] = useState(null);
  const [selectedFeature, setSelectedFeature] = useState(null);
  
  // UI state
  const [tab, setTab] = useState('generate');
  const [generating, setGenerating] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [successMessage, setSuccessMessage] = useState(null);

  // Patient calculator
  const [patientData, setPatientData] = useState({});
  const [calculatedScore, setCalculatedScore] = useState(null);
  const [autoFilling, setAutoFilling] = useState(false);
  const [sampleTrueLabel, setSampleTrueLabel] = useState(null);

  // === LOAD ON MOUNT ===
  useEffect(() => {
    loadModels();
    const loadUserData = async () => {
      try {
        const userData = await authAPI.getCurrentUser();
        setUser(userData);
      } catch (error) {
        console.error('Failed to load user:', error);
      }
    };
    loadUserData();
    
    // Check if we have a pre-selected model from comparison page
    const selectedModelFromComparison = sessionStorage.getItem('selected_model_id');
    if (selectedModelFromComparison) {
      console.log('[Scorecard] Loaded model from comparison:', selectedModelFromComparison);
      setSelectedModelId(selectedModelFromComparison);
    }
    
    // Check if scorecard already exists
    const existingScorecardId = sessionStorage.getItem('scorecard_id');
    if (existingScorecardId) {
      console.log('[Scorecard] Found existing scorecard:', existingScorecardId);
      setScorecardId(existingScorecardId);
      setScorecardGenerated(true);
      loadScorecardData(existingScorecardId);
    }
  }, []);

  // Auto-dismiss the success banner instead of blocking the page with alert()
  useEffect(() => {
    if (!successMessage) return;
    const timer = setTimeout(() => setSuccessMessage(null), 4000);
    return () => clearTimeout(timer);
  }, [successMessage]);

  // === LOAD MODELS ===
  const loadModels = async () => {
    setLoading(true);
    try {
      const modelList = await trainingAPI.getModels(100);
      // Only promoted models can be used for patient-facing scoring — a
      // model still being evaluated in Registry/Comparison isn't ready
      // for clinical use yet.
      const normalized = (modelList.models || [])
        .filter(m => m.is_promoted)
        .map(m => ({
          id: m.model_id,
          name: m.model_name,
          auc: m.test_auc ?? m.oof_auc,
          trainedAt: m.trained_at
        }));
      setModels(normalized);
    } catch (err) {
      console.error('Failed to load models:', err);
      setError('Failed to load models');
    } finally {
      setLoading(false);
    }
  };

  // === GENERATE SCORECARD ===
  const handleGenerateScorecard = async () => {
    if (!selectedModelId) {
      setError('Please select a model first');
      return;
    }

    setGenerating(true);
    setError(null);
    
    try {
      const result = await scorecardAPI.generateScorecard(selectedModelId, {
        binningMethod: binningMethod,
        numBins: numBins,
        minBinSize: minBinSize,
        thresholdStrategy: thresholdStrategy,
        minSensitivity: minSensitivity,
        minSpecificity: minSpecificity,
        manualThreshold: thresholdStrategy === 'manual' && manualThreshold !== '' ? parseFloat(manualThreshold) : null
      });
      
      setScorecardId(result.scorecard_id);
      sessionStorage.setItem('scorecard_id', result.scorecard_id);
      // Persist the model too - otherwise a page refresh restores the
      // generated scorecard (tabs unlocked) but not which model it's for,
      // leaving model-dependent buttons like Auto-fill stuck disabled.
      sessionStorage.setItem('selected_model_id', selectedModelId);
      setScorecardGenerated(true);
      
      // Load scorecard data
      await loadScorecardData(result.scorecard_id);
      
      setSuccessMessage('Scorecard generated successfully!');
      // Stay on the generator and show a bin-score preview inline (below), rather
      // than yanking the user to another tab. The full tables stay one click away.

    } catch (err) {
      console.error('Scorecard generation failed:', err);
      setError(err.response?.data?.detail || 'Scorecard generation failed');
    } finally {
      setGenerating(false);
    }
  };

  // === LOAD SCORECARD DATA ===
  const loadScorecardData = async (scorecardId) => {
    setLoading(true);
    try {
      // Load bin tables
      const tables = await scorecardAPI.getBinScoreTables(scorecardId);
      setBinTables(tables);
      
      // Set first feature as selected if none selected
      if (!selectedFeature && tables.length > 0) {
        setSelectedFeature(tables[0].feature);
      }
      
      // Load risk stratification
      const stratification = await scorecardAPI.getRiskStratification(scorecardId);
      setRiskStratification(stratification);
      
    } catch (err) {
      console.error('Failed to load scorecard data:', err);
      setError('Failed to load scorecard data');
    } finally {
      setLoading(false);
    }
  };

  // === CALCULATE PATIENT SCORE ===
  const handleCalculatePatientScore = async () => {
    if (!scorecardId) {
      setError('Please generate scorecard first');
      return;
    }

    // Number inputs hand back strings via e.target.value - cast to numbers
    // here so the backend's bin lookups never compare a float to a string.
    const numericPatientData = Object.fromEntries(
      Object.entries(patientData).map(([feature, value]) => [
        feature,
        value === '' || value === null || value === undefined ? null : Number(value)
      ])
    );

    try {
      const result = await scorecardAPI.calculatePatientScore(scorecardId, numericPatientData);
      setCalculatedScore(result);
      setError(null);
    } catch (err) {
      console.error('Score calculation failed:', err);
      setError(err.response?.data?.detail || 'Score calculation failed');
    }
  };

  // === AUTO-FILL FROM A REAL TEST-SET PATIENT ===
  const handleAutoFillPatient = async () => {
    if (!selectedModelId) {
      setError('Please select a model first');
      return;
    }
    setAutoFilling(true);
    try {
      const result = await scorecardAPI.getSamplePatient(selectedModelId);
      const relevantFeatures = binTables.map(t => t.feature);
      const filled = Object.fromEntries(
        relevantFeatures
          .filter(feat => result.patient_data[feat] !== undefined)
          .map(feat => [feat, result.patient_data[feat]])
      );
      setPatientData(filled);
      setSampleTrueLabel(result.true_label);
      setCalculatedScore(null);
      setError(null);
    } catch (err) {
      console.error('Auto-fill failed:', err);
      setError(err.response?.data?.detail || 'Could not load a sample patient for this model');
    } finally {
      setAutoFilling(false);
    }
  };

  // === EXPORT CSV ===
  const handleExportCSV = async (exportType) => {
    if (!scorecardId) {
      setError('Please generate scorecard first');
      return;
    }

    try {
      const blob = await scorecardAPI.exportScorecardCSV(scorecardId, exportType);
      
      // Trigger download
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `scorecard_${exportType}_${new Date().toISOString().split('T')[0]}.csv`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      window.URL.revokeObjectURL(url);
      
      setSuccessMessage(`${exportType} exported successfully!`);
      
    } catch (err) {
      console.error('Export failed:', err);
      setError('Export failed');
    }
  };

  // === RENDER HELPERS ===
  const getCurrentBinTable = () => {
    if (!selectedFeature || !binTables.length) return null;
    return binTables.find(t => t.feature === selectedFeature);
  };

  const selectedBinTable = getCurrentBinTable();
  const selectedModel = models.find(m => m.id === selectedModelId);

  // When embedded in the unified Patient Scoring hub, drop our own chrome
  // (sidebar + page header) so the hub provides a single frame.
  const Wrapper = embedded ? Fragment : DashboardLayout;
  return (
    <Wrapper>
      {!embedded && <PageHeader title="Clinical Scorecard" subtitle="Patient Scoring" user={user} />}

      <main className="flex-1 overflow-y-auto p-6" style={{ zoom: 0.78, background: '#FAFBFC' }}>
        <div className="max-w-7xl mx-auto space-y-6">
          
          {/* Error Display */}
          {error && (
            <div className="rounded-lg border border-red-200 bg-red-50 p-4">
              <div className="flex items-center gap-3">
                <AlertCircle className="w-5 h-5 text-red-600" />
                <p className="text-sm text-red-700">{error}</p>
                <button
                  onClick={() => setError(null)}
                  className="ml-auto text-red-600 hover:text-red-800"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>
          )}

          {/* Success Display - non-blocking, auto-dismisses (was a blocking alert()) */}
          {successMessage && (
            <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-4">
              <div className="flex items-center gap-3">
                <CheckCircle2 className="w-5 h-5 text-emerald-600" />
                <p className="text-sm text-emerald-700">{successMessage}</p>
                <button
                  onClick={() => setSuccessMessage(null)}
                  className="ml-auto text-emerald-600 hover:text-emerald-800"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>
          )}

          {/* Model Selection */}
          <section className="rounded-2xl border border-indigo-100 bg-white p-5">
            <h3 className="text-sm font-bold text-gray-900 mb-3">Model Selection</h3>
            <div className="grid grid-cols-3 gap-4 items-end">
              <div className="col-span-2">
                <label className="text-sm font-semibold text-gray-700">Select Model for Scorecard Generation</label>
                <select
                  value={selectedModelId || ''}
                  onChange={(e) => {
                    setSelectedModelId(e.target.value);
                    sessionStorage.setItem('selected_model_id', e.target.value);
                  }}
                  className="w-full mt-1 rounded-lg border border-gray-300 px-3 py-2 text-sm"
                  disabled={loading || models.length === 0}
                >
                  <option value="">-- Select a trained model --</option>
                  {models.map(model => (
                    <option key={model.id} value={model.id}>
                      {model.name} (AUC: {model.auc != null ? model.auc.toFixed(4) : 'N/A'}) - {model.trainedAt ? new Date(model.trainedAt).toLocaleDateString() : 'N/A'}
                    </option>
                  ))}
                </select>
                {!loading && models.length === 0 && (
                  <p className="text-sm text-amber-600 mt-1.5">
                    No promoted models yet — promote one in the <Link to="/models" className="underline font-medium">Model Registry</Link> first.
                  </p>
                )}
              </div>
              <div>
                {scorecardGenerated ? (
                  <div className="flex items-center gap-2 text-sm">
                    <CheckCircle2 className="w-5 h-5 text-emerald-600" />
                    <span className="text-gray-700">Scorecard Generated</span>
                  </div>
                ) : (
                  <div className="flex items-center gap-2 text-sm text-gray-500">
                    <div className="w-5 h-5 border-2 border-gray-300 rounded-full" />
                    Not generated yet
                  </div>
                )}
              </div>
            </div>
          </section>

          {/* Tabs */}
          <section className="rounded-2xl border border-indigo-100 bg-white overflow-hidden">
            <div className="flex border-b border-indigo-100">
              {[
                { id: 'generate', label: 'Generate Scorecard' },
                { id: 'bin-score', label: 'Bin-Score Tables', disabled: !scorecardGenerated },
                { id: 'stratification', label: 'Risk Stratification', disabled: !scorecardGenerated },
                { id: 'calculator', label: 'Patient Calculator', disabled: !scorecardGenerated },
                { id: 'export', label: 'Export Reports', disabled: !scorecardGenerated },
              ].map((t) => (
                <button
                  key={t.id}
                  onClick={() => !t.disabled && setTab(t.id)}
                  disabled={t.disabled}
                  className={`px-5 py-3 text-sm font-semibold transition-all ${
                    tab === t.id
                      ? 'text-indigo-700 border-b-2 border-indigo-600 bg-indigo-50/70'
                      : t.disabled
                      ? 'text-gray-400 cursor-not-allowed'
                      : 'text-gray-500 hover:text-indigo-700'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            <div className="p-6">
              {/* TAB: GENERATE */}
              {tab === 'generate' && (
                <div className="space-y-5">
                  <h3 className="text-lg font-bold text-gray-900">Scorecard Generation Settings</h3>

                  <div>
                    <label className="block text-sm font-semibold text-gray-700 mb-1">Binning Method</label>
                    <select
                      value={binningMethod}
                      onChange={(e) => setBinningMethod(e.target.value)}
                      className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm"
                    >
                      <option value="rolling_mean">Rolling Mean (Research Study)</option>
                      <option value="quantile">Quantile (equal frequency)</option>
                      <option value="equal_width">Equal Width (equal intervals)</option>
                      <option value="target_based">Target-Based (maximize separation)</option>
                      <option value="tree_based">Tree-Based (decision tree splits)</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-sm font-semibold text-gray-700 mb-1">
                      Number of Bins per Feature: <span className="text-indigo-600">{numBins}</span>
                    </label>
                    <input
                      type="range"
                      min="4"
                      max="10"
                      value={numBins}
                      onChange={(e) => setNumBins(parseInt(e.target.value))}
                      className="w-full"
                    />
                  </div>

                  <div>
                    <label className="block text-sm font-semibold text-gray-700 mb-1">
                      Minimum Samples per Bin: <span className="text-indigo-600">{minBinSize}</span>
                    </label>
                    <input
                      type="range"
                      min="3"
                      max="15"
                      value={minBinSize}
                      onChange={(e) => setMinBinSize(parseInt(e.target.value))}
                      className="w-full"
                    />
                    <p className="text-sm text-gray-500 mt-1 flex items-start gap-1.5">
                      <Info className="w-4 h-4 flex-shrink-0 mt-0.5" />
                      Bins with fewer samples than this will be flagged as low-confidence in the Bin-Score Tables tab —
                      the source study itself cautioned that a 4-patient bin produced an unstable, inflated score.
                    </p>
                  </div>

                  <div>
                    <label className="block text-sm font-semibold text-gray-700 mb-1">Threshold Strategy</label>
                    <select
                      value={thresholdStrategy}
                      onChange={(e) => setThresholdStrategy(e.target.value)}
                      className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm"
                    >
                      <option value="youden">Youden Index (balanced sensitivity + specificity)</option>
                      <option value="sensitivity_first">Prioritize Sensitivity (catch more true cases)</option>
                      <option value="specificity_first">Prioritize Specificity (fewer false alarms)</option>
                      <option value="manual">Manual Threshold</option>
                    </select>

                    {thresholdStrategy === 'sensitivity_first' && (
                      <div className="mt-2">
                        <label className="block text-sm text-gray-700 mb-1">
                          Minimum Sensitivity Floor: <span className="text-indigo-600">{(minSensitivity * 100).toFixed(0)}%</span>
                        </label>
                        <input
                          type="range" min="0.5" max="0.99" step="0.01"
                          value={minSensitivity}
                          onChange={(e) => setMinSensitivity(parseFloat(e.target.value))}
                          className="w-full"
                        />
                        <p className="text-sm text-gray-500 mt-1">Among thresholds meeting this sensitivity, the one with the best specificity is picked.</p>
                      </div>
                    )}

                    {thresholdStrategy === 'specificity_first' && (
                      <div className="mt-2">
                        <label className="block text-sm text-gray-700 mb-1">
                          Minimum Specificity Floor: <span className="text-indigo-600">{(minSpecificity * 100).toFixed(0)}%</span>
                        </label>
                        <input
                          type="range" min="0.5" max="0.99" step="0.01"
                          value={minSpecificity}
                          onChange={(e) => setMinSpecificity(parseFloat(e.target.value))}
                          className="w-full"
                        />
                        <p className="text-sm text-gray-500 mt-1">Among thresholds meeting this specificity, the one with the best sensitivity is picked — avoids false-positive-driven overtreatment.</p>
                      </div>
                    )}

                    {thresholdStrategy === 'manual' && (
                      <div className="mt-2">
                        <label className="block text-sm text-gray-700 mb-1">Score Cutoff</label>
                        <input
                          type="number"
                          step="0.1"
                          placeholder="e.g. 50"
                          value={manualThreshold}
                          onChange={(e) => setManualThreshold(e.target.value)}
                          className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm"
                        />
                        <p className="text-sm text-gray-500 mt-1 flex items-start gap-1.5">
                          <Info className="w-4 h-4 flex-shrink-0 mt-0.5" />
                          Patients scoring at or above this value are classified High Risk. Leave blank to use the median training score.
                        </p>
                      </div>
                    )}
                  </div>

                  <button
                    onClick={handleGenerateScorecard}
                    disabled={generating || !selectedModelId}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-gradient-to-r from-indigo-600 to-blue-600 text-white text-sm font-semibold shadow-lg hover:from-indigo-700 hover:to-blue-700 transition-all disabled:opacity-50"
                  >
                    {generating ? (
                      <>
                        <Loader2 className="w-5 h-5 animate-spin" />
                        Generating Scorecard...
                      </>
                    ) : (
                      <>
                        <Sparkles className="w-5 h-5" />
                        Generate Clinical Scorecard
                      </>
                    )}
                  </button>

                  {generating && (
                    <div className="mt-4 p-4 bg-indigo-50 rounded-lg">
                      <p className="text-sm text-indigo-700">
                        Generating scorecard with research-grade binning and Youden optimization...
                      </p>
                    </div>
                  )}

                  {/* Inline bin-score preview — so the generator isn't a dead end;
                      the first feature's bins show here, full tables one click away. */}
                  {!generating && binTables.length > 0 && (
                    <div className="mt-6 border-t border-gray-200 pt-5">
                      <div className="flex items-center justify-between gap-3 mb-3">
                        <div>
                          <h4 className="text-sm font-bold text-gray-900 flex items-center gap-1.5">
                            <CheckCircle2 className="w-4 h-4 text-emerald-600" /> Scorecard ready — preview
                          </h4>
                          <p className="text-xs text-gray-500 mt-0.5">
                            {binTables.length} feature{binTables.length === 1 ? '' : 's'} scored. Showing the first below.
                          </p>
                        </div>
                        <button
                          onClick={() => setTab('bin-score')}
                          className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-600 hover:text-indigo-800 flex-shrink-0"
                        >
                          View all {binTables.length} features <ChevronRight className="w-3.5 h-3.5" />
                        </button>
                      </div>
                      <div className="rounded-xl border border-gray-200 overflow-hidden">
                        <div className="px-3 py-2 bg-gray-50 border-b border-gray-200 text-xs font-semibold text-gray-700">
                          {binTables[0].feature}
                        </div>
                        <table className="w-full text-xs">
                          <thead className="text-gray-500">
                            <tr>
                              <th className="px-3 py-1.5 text-left font-medium">Bin range</th>
                              <th className="px-3 py-1.5 text-right font-medium">Score</th>
                              <th className="px-3 py-1.5 text-right font-medium">Count</th>
                            </tr>
                          </thead>
                          <tbody>
                            {binTables[0].bins.map((b, i) => (
                              <tr key={i} className={`border-t border-gray-100 ${b.low_confidence ? 'bg-amber-50' : ''}`}>
                                <td className="px-3 py-1.5 text-gray-700">{b.range_label}</td>
                                <td className="px-3 py-1.5 text-right font-semibold text-indigo-600">{b.score.toFixed(2)}</td>
                                <td className="px-3 py-1.5 text-right text-gray-600">{b.count}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* TAB: BIN-SCORE TABLES */}
              {tab === 'bin-score' && (
                <div className="space-y-5">
                  <h3 className="text-lg font-bold text-gray-900">Bin-Score Transparency Tables</h3>

                  {loading ? (
                    <div className="flex items-center justify-center py-12">
                      <Loader2 className="w-8 h-8 animate-spin text-indigo-600" />
                    </div>
                  ) : binTables.length === 0 ? (
                    <div className="text-center py-12 text-gray-500">
                      <p>No bin tables available. Generate scorecard first.</p>
                    </div>
                  ) : (
                    <>
                      {/* Feature Selector */}
                      <div>
                        <label className="block text-sm font-semibold text-gray-700 mb-2">Select Feature</label>
                        <select
                          value={selectedFeature || ''}
                          onChange={(e) => setSelectedFeature(e.target.value)}
                          className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm"
                        >
                          {binTables.map(table => (
                            <option key={table.feature} value={table.feature}>
                              {table.feature}
                            </option>
                          ))}
                        </select>
                      </div>

                      {/* Bin Table */}
                      {selectedBinTable && (
                        <div className="overflow-x-auto">
                          <table className="w-full text-sm">
                            <thead className="bg-indigo-50 border-b border-indigo-200">
                              <tr>
                                <th className="px-4 py-2 text-left font-semibold text-gray-700">Bin Range</th>
                                <th className="px-4 py-2 text-right font-semibold text-gray-700">Score</th>
                                <th className="px-4 py-2 text-right font-semibold text-gray-700">Count</th>
                                <th className="px-4 py-2 text-right font-semibold text-gray-700">Proportion</th>
                              </tr>
                            </thead>
                            <tbody>
                              {selectedBinTable.bins.map((bin, idx) => (
                                <tr key={idx} className={`border-b border-gray-200 hover:bg-gray-50 ${bin.low_confidence ? 'bg-amber-50' : ''}`}>
                                  <td className="px-4 py-2">
                                    <div className="flex items-center gap-1.5">
                                      {bin.range_label}
                                      {bin.low_confidence && (
                                        <span
                                          title="Small sample — this bin's score may be unstable, interpret cautiously"
                                          className="inline-flex items-center gap-1 text-[11px] font-bold px-1.5 py-0.5 rounded-full bg-amber-100 text-amber-700"
                                        >
                                          <AlertCircle className="w-3 h-3" /> Low confidence
                                        </span>
                                      )}
                                    </div>
                                  </td>
                                  <td className="px-4 py-2 text-right font-semibold text-indigo-600">
                                    {bin.score.toFixed(2)}
                                  </td>
                                  <td className="px-4 py-2 text-right">{bin.count}</td>
                                  <td className="px-4 py-2 text-right">
                                    {(bin.proportion * 100).toFixed(1)}%
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}

              {/* TAB: RISK STRATIFICATION */}
              {tab === 'stratification' && (
                <div className="space-y-5">
                  <h3 className="text-lg font-bold text-gray-900">Risk Stratification</h3>

                  {loading ? (
                    <div className="flex items-center justify-center py-12">
                      <Loader2 className="w-8 h-8 animate-spin text-indigo-600" />
                    </div>
                  ) : !riskStratification ? (
                    <div className="text-center py-12 text-gray-500">
                      <p>No stratification data available.</p>
                    </div>
                  ) : (
                    <div className="grid grid-cols-2 gap-4">
                      <div className="col-span-2 flex items-center gap-2 text-sm text-gray-600">
                        Strategy used:
                        <span className="text-[11px] font-bold px-2 py-0.5 rounded-full bg-indigo-100 text-indigo-700">
                          {{
                            youden: 'Youden Index (balanced)',
                            sensitivity_first: 'Prioritize Sensitivity',
                            specificity_first: 'Prioritize Specificity',
                            manual: 'Manual Threshold',
                            median: 'Median (legacy)'
                          }[riskStratification.threshold_strategy] || riskStratification.threshold_strategy || 'Youden Index (balanced)'}
                        </span>
                      </div>
                      <div className="p-4 bg-indigo-50 rounded-lg">
                        <p className="text-sm text-gray-600">Optimal Threshold</p>
                        <p className="text-2xl font-bold text-indigo-600">
                          {riskStratification.threshold?.toFixed(2)}
                        </p>
                      </div>
                      <div className="p-4 bg-emerald-50 rounded-lg">
                        <p className="text-sm text-gray-600">Youden's J at this threshold</p>
                        <p className="text-2xl font-bold text-emerald-600">
                          {riskStratification.youden_index?.toFixed(4)}
                        </p>
                      </div>
                      <div className="p-4 bg-blue-50 rounded-lg">
                        <p className="text-sm text-gray-600">Sensitivity</p>
                        <p className="text-2xl font-bold text-blue-600">
                          {(riskStratification.sensitivity * 100)?.toFixed(1)}%
                        </p>
                      </div>
                      <div className="p-4 bg-purple-50 rounded-lg">
                        <p className="text-sm text-gray-600">Specificity</p>
                        <p className="text-2xl font-bold text-purple-600">
                          {(riskStratification.specificity * 100)?.toFixed(1)}%
                        </p>
                      </div>

                      {riskStratification.test_performance?.low_risk && riskStratification.test_performance?.high_risk && (
                        <div className="col-span-2 mt-2">
                          <p className="text-sm font-semibold text-gray-700 mb-2">
                            Risk group breakdown on the held-out test set
                          </p>
                          <table className="w-full text-sm border border-gray-200 rounded-lg overflow-hidden">
                            <thead className="bg-gray-50">
                              <tr>
                                <th className="text-left px-3 py-2 font-semibold text-gray-600">Risk group</th>
                                <th className="text-left px-3 py-2 font-semibold text-gray-600">Score range</th>
                                <th className="text-left px-3 py-2 font-semibold text-gray-600">Samples</th>
                                <th className="text-left px-3 py-2 font-semibold text-gray-600">% of cohort</th>
                                <th className="text-left px-3 py-2 font-semibold text-gray-600">High-risk ratio</th>
                              </tr>
                            </thead>
                            <tbody>
                              {[
                                { key: 'low_risk', label: 'Low Risk', color: 'text-emerald-600' },
                                { key: 'high_risk', label: 'High Risk', color: 'text-red-600' }
                              ].map(({ key, label, color }) => {
                                const g = riskStratification.test_performance[key];
                                return (
                                  <tr key={key} className="border-t border-gray-100">
                                    <td className={`px-3 py-2 font-semibold ${color}`}>{label}</td>
                                    <td className="px-3 py-2 text-gray-700">
                                      {g.score_range?.min?.toFixed(1)} – {g.score_range?.max?.toFixed(1)}
                                    </td>
                                    <td className="px-3 py-2 text-gray-700">{g.count}</td>
                                    <td className="px-3 py-2 text-gray-700">{g.percentage?.toFixed(1)}%</td>
                                    <td className="px-3 py-2 text-gray-700">
                                      {key === 'high_risk' && g.ratio != null ? g.ratio.toFixed(3) : '—'}
                                    </td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                          <p className="text-xs text-gray-400 mt-1">
                            Mirrors Table 3 of the reference scorecard study (score range, sample count, cohort
                            percentage, high-risk ratio per group).
                          </p>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}

              {/* TAB: PATIENT CALCULATOR */}
              {tab === 'calculator' && (
                <div className="space-y-5">
                  <div className="flex items-center justify-between">
                    <h3 className="text-lg font-bold text-gray-900">Patient Risk Calculator</h3>
                    <button
                      onClick={handleAutoFillPatient}
                      disabled={autoFilling || !selectedModelId}
                      className="flex items-center gap-2 px-3 py-1.5 rounded-lg border-2 border-indigo-200 text-indigo-700 text-sm font-semibold hover:bg-indigo-50 disabled:opacity-50 disabled:cursor-not-allowed"
                    >
                      {autoFilling ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
                      Auto-fill from test data
                    </button>
                  </div>

                  {!selectedModelId && (
                    <p className="text-xs text-amber-600 -mt-3">
                      Re-select the model above (the selection isn't restored on page reload) to enable auto-fill.
                    </p>
                  )}

                  {sampleTrueLabel !== null && (
                    <p className="text-xs text-gray-500 -mt-3">
                      Auto-filled from a held-out test patient (actual outcome: {sampleTrueLabel === 1 ? 'high disease activity' : 'low/moderate disease activity'}) — compare it against the calculated risk group below.
                    </p>
                  )}

                  <div className="grid grid-cols-2 gap-4">
                    {binTables.map(table => (
                      <div key={table.feature}>
                        <label className="block text-sm font-semibold text-gray-700 mb-1">
                          {table.feature}
                        </label>
                        <input
                          type="number"
                          step="0.01"
                          placeholder="Enter value"
                          value={patientData[table.feature] ?? ''}
                          onChange={(e) => setPatientData(prev => ({
                            ...prev,
                            [table.feature]: e.target.value
                          }))}
                          className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm"
                        />
                      </div>
                    ))}
                  </div>

                  <button
                    onClick={handleCalculatePatientScore}
                    className="px-5 py-2.5 rounded-lg bg-indigo-600 text-white text-sm font-semibold hover:bg-indigo-700"
                  >
                    <Target className="w-4 h-4 inline mr-2" />
                    Calculate Risk Score
                  </button>

                  {calculatedScore && (
                    <div className="mt-6 p-6 bg-gradient-to-br from-indigo-50 to-blue-50 rounded-lg border-2 border-indigo-200">
                      <h4 className="text-lg font-bold text-gray-900 mb-4">Risk Assessment Result</h4>
                      <div className="grid grid-cols-2 gap-4">
                        <div>
                          <p className="text-sm text-gray-600">Total Score</p>
                          <p className="text-3xl font-bold text-indigo-600">
                            {calculatedScore.total_score?.toFixed(1)}
                          </p>
                        </div>
                        <div>
                          <p className="text-sm text-gray-600">Risk Group</p>
                          <p className={`text-3xl font-bold ${
                            calculatedScore.risk_group === 'HIGH_RISK' ? 'text-red-600' : 'text-emerald-600'
                          }`}>
                            {calculatedScore.risk_group?.replace('_', ' ')}
                          </p>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* TAB: EXPORT */}
              {tab === 'export' && (
                <div className="space-y-5">
                  <h3 className="text-lg font-bold text-gray-900">Export Clinical Reports</h3>

                  <div className="grid grid-cols-2 gap-4">
                    <button
                      onClick={() => handleExportCSV('bin_tables')}
                      className="flex items-center gap-3 p-4 rounded-lg border-2 border-indigo-200 hover:bg-indigo-50 transition-all"
                    >
                      <Download className="w-5 h-5 text-indigo-600" />
                      <div className="text-left">
                        <p className="font-semibold text-gray-900">Bin-Score Tables</p>
                        <p className="text-sm text-gray-600">All feature lookup tables</p>
                      </div>
                    </button>

                    <button
                      onClick={() => handleExportCSV('threshold_report')}
                      className="flex items-center gap-3 p-4 rounded-lg border-2 border-indigo-200 hover:bg-indigo-50 transition-all"
                    >
                      <Download className="w-5 h-5 text-indigo-600" />
                      <div className="text-left">
                        <p className="font-semibold text-gray-900">Threshold Report</p>
                        <p className="text-sm text-gray-600">Youden index & metrics</p>
                      </div>
                    </button>

                    <button
                      onClick={() => handleExportCSV('patient_scores')}
                      className="flex items-center gap-3 p-4 rounded-lg border-2 border-indigo-200 hover:bg-indigo-50 transition-all"
                    >
                      <Download className="w-5 h-5 text-indigo-600" />
                      <div className="text-left">
                        <p className="font-semibold text-gray-900">Patient Scores</p>
                        <p className="text-sm text-gray-600">Individual risk scores</p>
                      </div>
                    </button>

                    <button
                      onClick={() => handleExportCSV('comprehensive')}
                      className="flex items-center gap-3 p-4 rounded-lg border-2 border-emerald-200 bg-emerald-50 hover:bg-emerald-100 transition-all"
                    >
                      <Download className="w-5 h-5 text-emerald-600" />
                      <div className="text-left">
                        <p className="font-semibold text-gray-900">Comprehensive Report</p>
                        <p className="text-sm text-gray-600">All data combined</p>
                      </div>
                    </button>
                  </div>
                </div>
              )}

              {scorecardId && (
                <div className="mt-6">
                  <CommentThread artifactType="scorecard" artifactId={scorecardId} label="Clinical Scorecard" />
                </div>
              )}
            </div>
          </section>
        </div>
      </main>
    </Wrapper>
  );
}
