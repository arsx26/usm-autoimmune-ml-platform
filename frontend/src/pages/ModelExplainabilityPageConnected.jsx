import { useState, useEffect, useMemo } from 'react';
import {
  Brain, Sparkles, Info, AlertCircle,
  Search, Trash2, Plus, Code2, ListChecks, Loader2,
  TrendingUp, TrendingDown, Send, Copy, Check, Save
} from 'lucide-react';
import {
  BarChart, Bar, Cell, ComposedChart, XAxis, YAxis, CartesianGrid,
  Tooltip as RechartsTooltip, ReferenceLine, ResponsiveContainer
} from 'recharts';
import DashboardLayout from '../components/DashboardLayout';
import ModelingStepsNav from '../components/ModelingStepsNav';
import PageHeader from '../components/PageHeader';
import { explainabilityAPI, scorecardAPI } from '../services/api-complete';
import { authAPI } from '../services/api';
import api from '../services/api';
import {
  buildWaterfallSteps, buildTornadoData, rankSharedFeatures, buildHeatmapMatrix,
  buildStripData, SHAP_POSITIVE_COLOR, SHAP_NEGATIVE_COLOR, featureValueColor, shapDivergingColor
} from '../utils/shapCharts';

const RESULT_TABS = [
  { id: 'visual', label: 'Insights & Explanation' },
  { id: 'chat', label: 'Chat with Dr. Myra' },
];

let scenarioCounter = 0;

const prettify = (name) => name.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());

// Minimal, safe Markdown renderer. The AI answer comes back as light Markdown —
// but the model sometimes uses **bold** and sometimes <strong> HTML — so we
// normalise both to Markdown, strip any other tags (no HTML injection), then
// render headings, bold, bullet lists and paragraphs line-by-line.
function MarkdownLite({ text }) {
  if (!text) return null;
  const normalized = String(text)
    .replace(/<\/?(strong|b)>/gi, '**')
    .replace(/<\/?(em|i)>/gi, '*')
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/<[^>]+>/g, '')
    .trim();

  const renderInline = (s) =>
    s.split(/(\*\*[^*]+\*\*)/g).map((p, i) =>
      /^\*\*[^*]+\*\*$/.test(p)
        ? <strong key={i} className="font-semibold text-gray-900">{p.slice(2, -2)}</strong>
        : <span key={i}>{p}</span>
    );

  const lines = normalized.split('\n');
  const out = [];
  let para = [];
  let bullets = [];
  const flushPara = () => { if (para.length) { out.push(<p key={`p${out.length}`} className="text-sm text-gray-700 leading-relaxed">{renderInline(para.join(' '))}</p>); para = []; } };
  const flushBullets = () => { if (bullets.length) { const b = bullets; out.push(<ul key={`u${out.length}`} className="list-disc ml-5 space-y-1 text-sm text-gray-700">{b.map((l, i) => <li key={i}>{renderInline(l)}</li>)}</ul>); bullets = []; } };

  lines.forEach((raw) => {
    const line = raw.trim();
    if (!line) { flushPara(); flushBullets(); return; }
    const mdHeading = line.match(/^#{1,6}\s+(.*)$/);
    const boldHeading = line.match(/^\*\*(.+?)\*\*:?$/); // a line that's ONLY bold = a heading
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    if (mdHeading || boldHeading) {
      flushPara(); flushBullets();
      out.push(<h4 key={`h${out.length}`} className="text-sm font-bold text-violet-800 mt-2">{(mdHeading ? mdHeading[1] : boldHeading[1])}</h4>);
    } else if (bullet) {
      flushPara();
      bullets.push(bullet[1]);
    } else {
      flushBullets();
      para.push(line);
    }
  });
  flushPara(); flushBullets();
  return <div className="space-y-2">{out}</div>;
}

export default function ModelExplainabilityPageConnected() {
  const [user, setUser] = useState(null);
  const [models, setModels] = useState([]);
  const [modelFilter, setModelFilter] = useState('');
  const [selectedModel, setSelectedModel] = useState(null);
  const [selectedModelFeatures, setSelectedModelFeatures] = useState([]);
  const [tab, setTab] = useState('visual');
  const [patientData, setPatientData] = useState({});
  const [inputMode, setInputMode] = useState('form'); // 'form' | 'json'
  const [jsonDraft, setJsonDraft] = useState('{}');
  const [analyzing, setAnalyzing] = useState(false);
  const [scenarios, setScenarios] = useState([]);
  const [activeScenarioId, setActiveScenarioId] = useState(null);
  const [error, setError] = useState(null);
  const [autoFilling, setAutoFilling] = useState(false);
  const [sampleTrueLabel, setSampleTrueLabel] = useState(null);
  const [chatMessages, setChatMessages] = useState([]);
  const [userMessage, setUserMessage] = useState('');
  const [chatLoading, setChatLoading] = useState(false);
  const [copiedExpl, setCopiedExpl] = useState(false);
  const [savedFlash, setSavedFlash] = useState(false);

  const activeScenario = scenarios.find(s => s.id === activeScenarioId) || null;
  const shapResult = activeScenario?.shapResult || null;

  useEffect(() => {
    loadModels();
    authAPI.getCurrentUser().then(setUser).catch(err => console.error('Failed to load user:', err));
  }, []);

  const loadModels = async () => {
    try {
      const response = await api.get('/ml/models/list');
      const data = response.data;
      const modelList = (data.models || []).map(m => ({
        id: m.model_id,
        type: m.model_name,
        version: m.version,
        modelType: m.model_type,
        auc: m.test_auc ?? null,
        featureNames: m.feature_names || [],
      })).sort((a, b) => (b.auc ?? -1) - (a.auc ?? -1));

      if (modelList.length === 0) {
        setError('No trained models found. Complete training first.');
        return;
      }
      setModels(modelList);
      selectModel(modelList[0].id, modelList);
    } catch (err) {
      console.error('Error loading models:', err);
      setError('Failed to load trained models. ' + (err.response?.data?.detail || err.message));
    }
  };

  const filteredModels = useMemo(() => {
    const q = modelFilter.trim().toLowerCase();
    if (!q) return models;
    return models.filter(m => m.type.toLowerCase().includes(q) || m.modelType?.toLowerCase().includes(q));
  }, [models, modelFilter]);

  function selectModel(modelId, modelListOverride) {
    setSelectedModel(modelId);
    setSampleTrueLabel(null);
    const m = (modelListOverride || models).find(x => x.id === modelId);
    if (m?.featureNames?.length > 0) {
      setPatientData(Object.fromEntries(m.featureNames.map(f => [f, 0])));
      setSelectedModelFeatures(m.featureNames);
    } else {
      setSelectedModelFeatures([]);
    }
  }

  function updatePatientField(feat, value) {
    setPatientData(prev => ({ ...prev, [feat]: value === '' ? '' : Number(value) }));
  }

  function switchToJsonMode() {
    setJsonDraft(JSON.stringify(patientData, null, 2));
    setInputMode('json');
  }

  function applyJsonDraft(text) {
    setJsonDraft(text);
    try {
      setPatientData(JSON.parse(text));
      setError(null);
    } catch {
      setError('Invalid JSON format');
    }
  }

  function newScenarioForm() {
    if (selectedModelFeatures.length > 0) {
      setPatientData(Object.fromEntries(selectedModelFeatures.map(f => [f, 0])));
    }
    setSampleTrueLabel(null);
    setError(null);
  }

  async function handleAutoFillPatient() {
    if (!selectedModel) {
      setError('Select a model first');
      return;
    }
    setAutoFilling(true);
    try {
      const result = await scorecardAPI.getSamplePatient(selectedModel);
      const relevantFeatures = selectedModelFeatures.length > 0
        ? selectedModelFeatures
        : Object.keys(result.patient_data);
      const filled = Object.fromEntries(
        relevantFeatures
          .filter(feat => result.patient_data[feat] !== undefined)
          .map(feat => [feat, result.patient_data[feat]])
      );
      setPatientData(filled);
      if (inputMode === 'json') setJsonDraft(JSON.stringify(filled, null, 2));
      setSampleTrueLabel(result.true_label);
      setError(null);
    } catch (err) {
      console.error('Auto-fill failed:', err);
      setError(err.response?.data?.detail || 'Could not load a sample patient for this model');
    } finally {
      setAutoFilling(false);
    }
  }

  function updateScenario(id, patch) {
    setScenarios(prev => prev.map(s => (s.id === id ? { ...s, ...patch } : s)));
  }

  function removeScenario(id) {
    setScenarios(prev => {
      const next = prev.filter(s => s.id !== id);
      if (activeScenarioId === id) {
        setActiveScenarioId(next.length > 0 ? next[next.length - 1].id : null);
      }
      return next;
    });
  }

  const handleAnalyzeSHAP = async () => {
    if (!selectedModel || Object.keys(patientData).length === 0) {
      setError('Please select a model and provide patient data');
      return;
    }

    setAnalyzing(true);
    setError(null);

    try {
      const result = await explainabilityAPI.getSHAPByJobId(selectedModel, patientData, 10);
      const model = models.find(m => m.id === selectedModel);
      scenarioCounter += 1;
      const newScenario = {
        id: scenarioCounter,
        label: `Scenario ${scenarioCounter}`,
        modelType: model?.type || selectedModel,
        patientData: { ...patientData },
        shapResult: result,
        aiExplanation: '',
      };
      setScenarios(prev => [...prev, newScenario]);
      setActiveScenarioId(newScenario.id);
      setAnalyzing(false);
      generateAIExplanation(newScenario.id, result);
    } catch (err) {
      console.error('Error generating SHAP explanation:', err);
      setError('Failed to generate explanation: ' + (err.response?.data?.detail || err.message));
      setAnalyzing(false);
    }
  };

  const generateAIExplanation = async (scenarioId, shapData) => {
    try {
      const response = await explainabilityAPI.generateLLMExplanation(shapData);
      updateScenario(scenarioId, { aiExplanation: response.response });
    } catch (err) {
      console.error('Error generating AI explanation:', err);
      updateScenario(scenarioId, { aiExplanation: 'AI explanation unavailable. The Visual Insights tab shows the underlying feature contributions.' });
    }
  };

  const handleCopyExplanation = async () => {
    if (!activeScenario?.aiExplanation) return;
    try { await navigator.clipboard.writeText(activeScenario.aiExplanation); } catch { /* clipboard blocked */ }
    setCopiedExpl(true);
    setTimeout(() => setCopiedExpl(false), 1600);
  };

  // Persist the explanation (+ the user's own note) so it can be referred back
  // to later — stored locally, keyed to the model.
  const handleSaveNote = () => {
    if (!activeScenario) return;
    const entry = {
      model: activeScenario.modelType,
      modelId: selectedModel,
      predicted_class: shapResult?.predicted_class || null,
      explanation: activeScenario.aiExplanation || '',
      note: activeScenario.note || '',
      savedAt: new Date().toISOString(),
    };
    try {
      const key = 'myria_explain_notes';
      const list = JSON.parse(localStorage.getItem(key) || '[]');
      list.unshift(entry);
      localStorage.setItem(key, JSON.stringify(list.slice(0, 100)));
    } catch { /* storage unavailable */ }
    setSavedFlash(true);
    setTimeout(() => setSavedFlash(false), 1800);
  };

  const handleChatWithDrMyra = async () => {
    if (!userMessage.trim() || chatLoading) return;

    const sent = userMessage;
    const newMessages = [...chatMessages, { role: 'user', content: sent }];
    setChatMessages(newMessages);
    setUserMessage('');
    setChatLoading(true);

    try {
      const context = shapResult ? {
        prediction: { predicted_class: shapResult.predicted_class, base_value: shapResult.base_value },
        shap: shapResult
      } : null;

      const response = await explainabilityAPI.chatWithDrMyra(sent, context);
      setChatMessages([...newMessages, { role: 'assistant', content: response.response }]);
    } catch (err) {
      console.error('Error chatting with Dr. Myra:', err);
      setChatMessages([...newMessages, { role: 'assistant', content: 'Sorry, I encountered an error. Please try again.' }]);
    } finally {
      setChatLoading(false);
    }
  };

  // ── Chart data for the active scenario + cross-scenario aggregates ──────
  const waterfallSteps = shapResult ? buildWaterfallSteps(shapResult.base_value, shapResult.top_features) : [];
  const tornadoData = shapResult ? buildTornadoData(shapResult.top_features) : [];
  const sharedFeatures = scenarios.length >= 2 ? rankSharedFeatures(scenarios, 8) : [];
  const heatmapMatrix = scenarios.length >= 2 ? buildHeatmapMatrix(scenarios, sharedFeatures) : [];
  const heatmapMaxAbs = Math.max(
    0.0001,
    ...heatmapMatrix.flatMap(r => r.cells.filter(Boolean).map(c => Math.abs(c.shapValue)))
  );
  const stripData = scenarios.length >= 3 ? buildStripData(scenarios, sharedFeatures) : [];

  // Plain-language interpretation of the active prediction, built from the SHAP
  // contributions — so the page leads with "what & why" before the charts.
  const plainSummary = useMemo(() => {
    const feats = shapResult?.top_features || [];
    if (!feats.length) return null;
    const totalAbs = feats.reduce((s, f) => s + Math.abs(f.shap_value), 0) || 1;
    const withShare = feats.map(f => ({ ...f, share: Math.abs(f.shap_value) / totalAbs }));
    const pos = withShare.filter(f => f.shap_value > 0).sort((a, b) => b.shap_value - a.shap_value);
    const neg = withShare.filter(f => f.shap_value < 0).sort((a, b) => a.shap_value - b.shap_value);
    const netPush = feats.reduce((s, f) => s + f.shap_value, 0);
    return { pos, neg, netPush, withShare };
  }, [shapResult]);

  return (
    <DashboardLayout>
      <div className="flex-1 flex flex-col" style={{ background: '#FAFBFC' }}>
      <PageHeader title="Model Explainability" subtitle="Patient-level predictions, visual insights, and AI-assisted interpretation" user={user} />
      <ModelingStepsNav />

      <main className="flex-1 overflow-y-auto p-6" style={{ zoom: 0.78, background: '#FAFBFC' }}>
        <div className="max-w-7xl mx-auto space-y-6">

          {error && (
            <div className="rounded-xl border border-red-200 bg-red-50 p-4 flex items-start gap-3">
              <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
              <div>
                <h3 className="font-semibold text-red-900">Error</h3>
                <p className="text-sm text-red-700">{error}</p>
              </div>
            </div>
          )}

          {/* Model & Data Input */}
          <section className="rounded-2xl border border-violet-100 bg-white p-5">
            <h2 className="text-lg font-bold text-gray-900 mb-4">Step 1: Select Model & Patient Data</h2>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              {/* Model selector */}
              <div>
                <label className="text-sm font-semibold text-gray-700">Trained Model</label>
                <div className="relative mt-1">
                  <Search className="w-4 h-4 text-gray-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={modelFilter}
                    onChange={(e) => setModelFilter(e.target.value)}
                    placeholder="Filter by algorithm or type..."
                    className="w-full rounded-lg border border-gray-300 pl-9 pr-3 py-2 text-sm"
                  />
                </div>
                <select
                  value={selectedModel || ''}
                  onChange={(e) => selectModel(e.target.value)}
                  className="w-full mt-2 rounded-lg border border-gray-300 px-3 py-2 text-sm"
                  size={Math.min(6, Math.max(3, filteredModels.length))}
                >
                  {filteredModels.map(model => (
                    <option key={model.id} value={model.id}>
                      {model.type} {model.modelType === 'ensemble' ? '· Ensemble' : '· Base'}
                      {model.auc != null ? ` · AUC ${(model.auc * 100).toFixed(1)}%` : ''}
                      {` · v${model.version}`}
                    </option>
                  ))}
                </select>
                {(() => {
                  const m = models.find(x => x.id === selectedModel);
                  if (!m) return null;
                  return (
                    <p className="text-xs text-violet-600 mt-1.5">
                      ✓ {m.featureNames.length} features loaded
                      {m.modelType === 'ensemble' && (
                        <span className="text-amber-600"> — ensemble artifacts occasionally fail to explain; if so, try a base model.</span>
                      )}
                    </p>
                  );
                })()}
              </div>

              {/* Scenario manager */}
              <div>
                <label className="text-sm font-semibold text-gray-700 flex items-center gap-1.5">
                  <ListChecks className="w-4 h-4 text-gray-400" />
                  Patient Scenarios (this session)
                </label>
                <div className="mt-2 flex flex-wrap gap-2">
                  {scenarios.length === 0 && (
                    <p className="text-xs text-gray-400">None yet — fill in patient data below and generate an explanation.</p>
                  )}
                  {scenarios.map(sc => (
                    <div
                      key={sc.id}
                      onClick={() => setActiveScenarioId(sc.id)}
                      className={`flex items-center gap-1.5 pl-3 pr-2 py-1.5 rounded-lg text-xs font-medium cursor-pointer transition-colors ${
                        activeScenarioId === sc.id
                          ? 'bg-violet-600 text-white'
                          : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
                      }`}
                    >
                      {sc.label}
                      <span className="opacity-70">({sc.shapResult?.predicted_class || sc.modelType})</span>
                      <button
                        onClick={(e) => { e.stopPropagation(); removeScenario(sc.id); }}
                        className="hover:text-red-300"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="mt-5">
              <div className="flex items-center justify-between">
                <label className="text-sm font-semibold text-gray-700">Patient Features</label>
                <div className="flex gap-1">
                  <button
                    onClick={handleAutoFillPatient}
                    disabled={autoFilling || !selectedModel}
                    className="text-xs px-2.5 py-1 rounded-md font-medium flex items-center gap-1 border border-violet-200 text-violet-700 hover:bg-violet-50 disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    {autoFilling ? <Loader2 className="w-3 h-3 animate-spin" /> : <Sparkles className="w-3 h-3" />}
                    Auto-fill from test data
                  </button>
                  <button
                    onClick={() => setInputMode('form')}
                    className={`text-xs px-2.5 py-1 rounded-md font-medium ${inputMode === 'form' ? 'bg-violet-600 text-white' : 'bg-gray-100 text-gray-600'}`}
                  >
                    Form
                  </button>
                  <button
                    onClick={switchToJsonMode}
                    className={`text-xs px-2.5 py-1 rounded-md font-medium flex items-center gap-1 ${inputMode === 'json' ? 'bg-violet-600 text-white' : 'bg-gray-100 text-gray-600'}`}
                  >
                    <Code2 className="w-3 h-3" /> Edit as JSON
                  </button>
                </div>
              </div>

              {sampleTrueLabel !== null && (
                <p className="text-xs text-violet-600 mt-1">
                  Auto-filled from a held-out test patient (actual outcome: {sampleTrueLabel === 1 ? 'high disease activity' : 'low/moderate disease activity'}) — see if the explanation below agrees.
                </p>
              )}

              {inputMode === 'form' ? (
                selectedModelFeatures.length > 0 ? (
                  <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3 mt-2 max-h-80 overflow-y-auto pr-1">
                    {selectedModelFeatures.map(feat => (
                      <div key={feat}>
                        <label className="text-[11px] text-gray-500 truncate block" title={feat}>{prettify(feat)}</label>
                        <input
                          type="number"
                          step="any"
                          value={patientData[feat] ?? ''}
                          onChange={(e) => updatePatientField(feat, e.target.value)}
                          className="w-full mt-0.5 rounded-lg border border-gray-300 px-2.5 py-1.5 text-sm"
                        />
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-gray-400 mt-2">Select a model above to load its feature list.</p>
                )
              ) : (
                <textarea
                  value={jsonDraft}
                  onChange={(e) => applyJsonDraft(e.target.value)}
                  className="w-full mt-2 rounded-lg border border-gray-300 px-3 py-2 text-sm font-mono h-40"
                />
              )}
              <p className="text-xs text-gray-500 mt-1">
                Feature names are auto-loaded from the selected model. Replace the 0 values with actual patient measurements.
              </p>
            </div>

            <div className="mt-4 flex gap-2">
              <button
                onClick={handleAnalyzeSHAP}
                disabled={analyzing}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-gradient-to-r from-violet-600 to-purple-600 text-white text-sm font-semibold shadow-lg hover:from-violet-700 hover:to-purple-700 transition-all disabled:opacity-50"
              >
                <Brain className="w-4 h-4" />
                {analyzing ? 'Analyzing...' : 'Generate Explanation'}
              </button>
              <button
                onClick={newScenarioForm}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg border border-gray-300 text-gray-700 text-sm font-semibold hover:bg-gray-50"
              >
                <Plus className="w-4 h-4" />
                New Scenario
              </button>
            </div>
          </section>

          {/* Results Tabs */}
          {activeScenario && shapResult && (
            <section className="rounded-2xl border border-violet-100 bg-white overflow-hidden">
              <div className="flex border-b border-violet-100">
                {RESULT_TABS.map((t) => (
                  <button
                    key={t.id}
                    onClick={() => setTab(t.id)}
                    className={`px-5 py-3 text-sm font-semibold transition-all ${
                      tab === t.id
                        ? 'text-violet-700 border-b-2 border-violet-600 bg-violet-50/70'
                        : 'text-gray-500 hover:text-violet-700'
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              <div className="p-6">
                {/* Visual Insights Tab */}
                {tab === 'visual' && (
                  <div className="space-y-6">
                    {/* Plain-language headline: what & why, before the charts */}
                    <div className="rounded-2xl border border-violet-200 bg-gradient-to-br from-violet-50 to-purple-50 p-5">
                      <div className="flex items-start justify-between gap-4 flex-wrap">
                        <div>
                          <div className="text-[11px] font-semibold uppercase tracking-wide text-violet-500">{activeScenario.label} · What the model predicted</div>
                          <div className="text-2xl font-extrabold text-gray-900 mt-1">{shapResult.predicted_class || 'Prediction'}</div>
                        </div>
                        {plainSummary && (
                          <div className={`flex items-center gap-2 px-3 py-2 rounded-xl border text-sm font-semibold ${plainSummary.netPush >= 0 ? 'bg-rose-50 border-rose-200 text-rose-700' : 'bg-emerald-50 border-emerald-200 text-emerald-700'}`}>
                            {plainSummary.netPush >= 0 ? <TrendingUp className="w-4 h-4" /> : <TrendingDown className="w-4 h-4" />}
                            {plainSummary.netPush >= 0 ? 'Evidence leans toward this outcome' : 'Evidence leans the other way'}
                          </div>
                        )}
                      </div>
                      {plainSummary && (
                        <p className="text-sm text-gray-700 mt-3 leading-relaxed">
                          For this patient, the strongest reasons the model landed on <strong>{shapResult.predicted_class}</strong> were{' '}
                          {plainSummary.pos.length > 0
                            ? plainSummary.pos.slice(0, 3).map((f, i) => (<span key={f.feature}>{i > 0 ? ', ' : ''}<strong className="text-rose-700">{prettify(f.feature)}</strong></span>))
                            : <span>no single strong driver</span>}.
                          {plainSummary.neg.length > 0 && <> The main measurement pushing <em>against</em> it was <strong className="text-emerald-700">{prettify(plainSummary.neg[0].feature)}</strong>.</>}
                        </p>
                      )}
                      <p className="text-[11px] text-gray-400 mt-2">
                        Starts from the average patient (baseline {shapResult.base_value.toFixed(3)}), then SHAP splits the rest of the prediction into one contribution per measurement — shown below.
                      </p>
                    </div>

                    {/* Top drivers at a glance — two plain columns */}
                    {plainSummary && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div className="rounded-xl border border-rose-100 bg-rose-50/40 p-4">
                          <div className="flex items-center gap-1.5 text-sm font-bold text-rose-700 mb-2"><TrendingUp className="w-4 h-4" /> Pushed toward {shapResult.predicted_class}</div>
                          {plainSummary.pos.length > 0 ? (
                            <ul className="space-y-1.5">
                              {plainSummary.pos.slice(0, 4).map(f => (
                                <li key={f.feature} className="flex items-center justify-between gap-2 text-sm">
                                  <span className="text-gray-700 truncate" title={f.feature}>{prettify(f.feature)}</span>
                                  <span className="text-[11px] font-semibold text-rose-600 flex-shrink-0">{Math.round(f.share * 100)}% of impact</span>
                                </li>
                              ))}
                            </ul>
                          ) : <p className="text-xs text-gray-400">None</p>}
                        </div>
                        <div className="rounded-xl border border-emerald-100 bg-emerald-50/40 p-4">
                          <div className="flex items-center gap-1.5 text-sm font-bold text-emerald-700 mb-2"><TrendingDown className="w-4 h-4" /> Pushed away from it</div>
                          {plainSummary.neg.length > 0 ? (
                            <ul className="space-y-1.5">
                              {plainSummary.neg.slice(0, 4).map(f => (
                                <li key={f.feature} className="flex items-center justify-between gap-2 text-sm">
                                  <span className="text-gray-700 truncate" title={f.feature}>{prettify(f.feature)}</span>
                                  <span className="text-[11px] font-semibold text-emerald-600 flex-shrink-0">{Math.round(f.share * 100)}% of impact</span>
                                </li>
                              ))}
                            </ul>
                          ) : <p className="text-xs text-gray-400">None</p>}
                        </div>
                      </div>
                    )}

                    {/* AI Clinical Explanation — the plain-language narrative, now
                        inline with the visuals rather than a separate tab */}
                    <div className="rounded-2xl border border-violet-100 overflow-hidden">
                      <div className="bg-gradient-to-r from-violet-600 to-purple-600 px-5 py-3 flex items-center gap-2">
                        <Sparkles className="w-5 h-5 text-white" />
                        <h3 className="text-base font-bold text-white">AI Clinical Explanation</h3>
                        <span className="ml-auto text-[11px] text-violet-100">by Dr. Myra</span>
                      </div>
                      <div className="p-5 bg-white">
                        {activeScenario.aiExplanation ? (
                          <>
                            <MarkdownLite text={activeScenario.aiExplanation} />
                            <div className="mt-4">
                              <label className="text-xs font-semibold text-gray-600">Your note (optional)</label>
                              <textarea
                                value={activeScenario.note || ''}
                                onChange={(e) => updateScenario(activeScenario.id, { note: e.target.value })}
                                placeholder="Add your own interpretation or follow-up to save with this explanation…"
                                className="w-full mt-1 rounded-lg border border-gray-300 px-3 py-2 text-sm h-20 focus:outline-none focus:ring-2 focus:ring-violet-400"
                              />
                            </div>
                            <div className="mt-3 flex flex-wrap items-center gap-2">
                              <button
                                onClick={handleSaveNote}
                                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-violet-600 text-white text-sm font-semibold hover:bg-violet-700"
                              >
                                {savedFlash ? <Check className="w-4 h-4" /> : <Save className="w-4 h-4" />}
                                {savedFlash ? 'Saved' : 'Save note'}
                              </button>
                              <button
                                onClick={handleCopyExplanation}
                                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-gray-300 text-gray-700 text-sm font-semibold hover:bg-gray-50"
                              >
                                {copiedExpl ? <Check className="w-4 h-4 text-emerald-600" /> : <Copy className="w-4 h-4" />}
                                {copiedExpl ? 'Copied' : 'Copy'}
                              </button>
                              <span className="text-[11px] text-gray-400 ml-1">A supporting summary from the SHAP contributions — not a clinical decision.</span>
                            </div>
                          </>
                        ) : (
                          <div className="py-2">
                            <div className="flex items-center gap-2 text-violet-700 text-sm font-medium mb-4">
                              <Loader2 className="w-4 h-4 animate-spin" />
                              Dr. Myra is writing the clinical summary…
                            </div>
                            <div className="space-y-2.5 animate-pulse">
                              <div className="h-3 bg-gray-100 rounded w-11/12" />
                              <div className="h-3 bg-gray-100 rounded w-full" />
                              <div className="h-3 bg-gray-100 rounded w-10/12" />
                              <div className="h-3 bg-gray-100 rounded w-9/12" />
                            </div>
                            <p className="text-[11px] text-gray-400 mt-4">The charts below already show the full breakdown while this writes.</p>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Waterfall */}
                    <div>
                      <h3 className="text-sm font-bold text-gray-900 mb-2">Prediction Waterfall</h3>
                      <p className="text-xs text-gray-500 mb-2">How each top feature moves the prediction from the base value to the final output.</p>
                      <ResponsiveContainer width="100%" height={300}>
                        <ComposedChart data={waterfallSteps} margin={{ top: 10, right: 20, left: 0, bottom: 70 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" vertical={false} />
                          <XAxis dataKey="label" angle={-35} textAnchor="end" height={80} fontSize={10} interval={0} />
                          <YAxis fontSize={11} />
                          <RechartsTooltip formatter={(v, name, props) => props.payload.display?.toFixed(3)} />
                          <ReferenceLine y={0} stroke="#9CA3AF" />
                          <Bar dataKey="base" stackId="wf" fill="transparent" isAnimationActive={false} />
                          <Bar dataKey="value" stackId="wf" isAnimationActive={false}>
                            {waterfallSteps.map((s, i) => (
                              <Cell key={i} fill={s.isTotal ? '#7C3AED' : (s.positive ? SHAP_POSITIVE_COLOR : SHAP_NEGATIVE_COLOR)} />
                            ))}
                          </Bar>
                        </ComposedChart>
                      </ResponsiveContainer>
                      <p className="text-[11px] text-gray-400 mt-1">Purple = base value / final prediction · Red = increases risk · Green = decreases risk</p>
                    </div>

                    {/* Tornado */}
                    <div>
                      <h3 className="text-sm font-bold text-gray-900 mb-2">Top Feature Contributions</h3>
                      <ResponsiveContainer width="100%" height={Math.max(220, tornadoData.length * 34)}>
                        <BarChart data={tornadoData} layout="vertical" margin={{ top: 5, right: 30, left: 130, bottom: 5 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" horizontal={false} />
                          <XAxis type="number" fontSize={11} />
                          <YAxis type="category" dataKey="feature" width={120} fontSize={11} tickFormatter={prettify} />
                          <RechartsTooltip formatter={(v) => v.toFixed(3)} />
                          <ReferenceLine x={0} stroke="#9CA3AF" />
                          <Bar dataKey="shapValue" isAnimationActive={false}>
                            {tornadoData.map((d, i) => (
                              <Cell key={i} fill={d.positive ? SHAP_POSITIVE_COLOR : SHAP_NEGATIVE_COLOR} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>

                    {/* Info Box */}
                    <div className="rounded-lg bg-blue-50 border border-blue-200 p-4">
                      <p className="text-sm font-semibold text-gray-900 mb-2 flex items-center gap-2">
                        <Info className="w-4 h-4 text-blue-600" />
                        Understanding these charts
                      </p>
                      <ul className="text-sm text-gray-700 space-y-1 ml-4">
                        <li>• Red bars push toward the predicted (higher-severity) class; green bars push away from it.</li>
                        <li>• Larger bars (further from zero) mean a stronger influence on this prediction.</li>
                        <li>• These values are specific to this patient's inputs — they are not clinical thresholds.</li>
                      </ul>
                    </div>

                    {/* Feature Table */}
                    <div className="rounded-xl border border-gray-200 bg-white p-4">
                      <h3 className="text-sm font-bold text-gray-900 mb-3">All Features (Ranked by Importance)</h3>
                      <div className="max-h-96 overflow-y-auto">
                        <table className="w-full text-sm">
                          <thead className="bg-violet-700 text-white sticky top-0">
                            <tr>
                              <th className="px-4 py-2 text-left font-semibold">#</th>
                              <th className="px-4 py-2 text-left font-semibold">Feature</th>
                              <th className="px-4 py-2 text-left font-semibold">Patient value</th>
                              <th className="px-4 py-2 text-left font-semibold">Relative impact</th>
                              <th className="px-4 py-2 text-left font-semibold">Direction</th>
                            </tr>
                          </thead>
                          <tbody className="bg-white">
                            {shapResult.top_features.map((feat, idx) => {
                              const share = plainSummary?.withShare?.[idx]?.share ?? 0;
                              return (
                              <tr key={idx} className="border-t hover:bg-violet-50/30">
                                <td className="px-4 py-2 text-gray-400">{idx + 1}</td>
                                <td className="px-4 py-2 font-medium">{prettify(feat.feature)}</td>
                                <td className="px-4 py-2 font-mono text-gray-600">{feat.feature_value.toFixed(3)}</td>
                                <td className="px-4 py-2">
                                  <div className="flex items-center gap-2">
                                    <div className="flex-1 h-2 rounded-full bg-gray-100 overflow-hidden min-w-[60px]">
                                      <div className="h-full rounded-full" style={{ width: `${Math.round(share * 100)}%`, background: feat.shap_value > 0 ? SHAP_POSITIVE_COLOR : SHAP_NEGATIVE_COLOR }} />
                                    </div>
                                    <span className="text-xs font-semibold text-gray-600 w-9 text-right">{Math.round(share * 100)}%</span>
                                  </div>
                                </td>
                                <td className="px-4 py-2">
                                  <span className={`text-xs px-2 py-1 rounded ${feat.contribution === 'positive' ? 'bg-rose-100 text-rose-700' : 'bg-emerald-100 text-emerald-700'}`}>
                                    {feat.contribution === 'positive' ? '↑ Toward' : '↓ Away'}
                                  </span>
                                </td>
                              </tr>
                            );})}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {/* Cross-scenario heatmap */}
                    {scenarios.length >= 2 && (
                      <div>
                        <h3 className="text-sm font-bold text-gray-900 mb-2">Scenario Comparison Heatmap</h3>
                        <p className="text-xs text-gray-500 mb-2">SHAP value per feature across every patient scenario analyzed this session. Red = increases risk, green = decreases; intensity = magnitude.</p>
                        <div className="overflow-x-auto">
                          <table className="border-collapse">
                            <thead>
                              <tr>
                                <th className="p-2"></th>
                                {sharedFeatures.map(f => (
                                  <th key={f} className="px-2 py-1 text-[10px] font-semibold text-gray-500" title={f}>{prettify(f)}</th>
                                ))}
                              </tr>
                            </thead>
                            <tbody>
                              {heatmapMatrix.map(row => (
                                <tr key={row.scenarioId}>
                                  <td className="pr-2 text-xs font-medium text-gray-700 whitespace-nowrap">{row.scenarioLabel}</td>
                                  {row.cells.map((c, i) => (
                                    <td
                                      key={i}
                                      className="w-16 h-10 text-center text-[11px] font-semibold border border-white"
                                      style={{
                                        background: c ? shapDivergingColor(c.shapValue, heatmapMaxAbs) : '#F9FAFB',
                                        color: c && Math.abs(c.shapValue) / heatmapMaxAbs > 0.5 ? '#fff' : '#1a1a1a'
                                      }}
                                      title={c ? `${row.scenarioLabel} · ${prettify(c.feature)}: ${c.shapValue.toFixed(3)}` : 'Not in this scenario\'s top features'}
                                    >
                                      {c ? `${c.shapValue > 0 ? '+' : ''}${c.shapValue.toFixed(2)}` : '—'}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    {/* Cross-scenario strip/beeswarm */}
                    {scenarios.length >= 3 && (
                      <div>
                        <h3 className="text-sm font-bold text-gray-900 mb-2">Feature Impact Summary (across scenarios)</h3>
                        <p className="text-xs text-gray-500 mb-3">Each dot is one patient scenario. Position = SHAP value for that feature; color = that scenario's raw feature value (light = low, dark = high).</p>
                        <div className="space-y-2">
                          {stripData.map(row => {
                            const vals = row.points.map(p => p.shapValue);
                            const min = Math.min(0, ...vals), max = Math.max(0, ...vals);
                            const range = max - min || 1;
                            return (
                              <div key={row.feature} className="flex items-center gap-2">
                                <div className="w-32 text-xs text-gray-600 truncate flex-shrink-0" title={row.feature}>{prettify(row.feature)}</div>
                                <div className="relative flex-1 h-6 bg-gray-50 rounded">
                                  <div
                                    className="absolute top-0 bottom-0 w-px bg-gray-300"
                                    style={{ left: `${((0 - min) / range) * 100}%` }}
                                  />
                                  {row.points.map((p, i) => (
                                    <div
                                      key={i}
                                      title={`${p.scenarioLabel}: SHAP ${p.shapValue.toFixed(3)}, value ${p.featureValue.toFixed(2)}`}
                                      className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 rounded-full border border-white shadow-sm"
                                      style={{ left: `${((p.shapValue - min) / range) * 100}%`, background: featureValueColor(p.norm) }}
                                    />
                                  ))}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {/* Dr. Myra Chat Tab */}
                {tab === 'chat' && (
                  <div className="space-y-4">
                    <div className="rounded-xl border border-violet-100 bg-white p-5">
                      <h3 className="text-base font-bold text-gray-900 mb-3 flex items-center gap-2">
                        <Brain className="w-5 h-5 text-violet-600" />
                        Chat with Dr. Myra
                      </h3>

                      <div className="h-96 overflow-y-auto border border-gray-200 rounded-lg p-4 mb-4 space-y-3">
                        {chatMessages.length === 0 ? (
                          <div className="text-center text-gray-500 py-8">
                            <p className="mb-2">👋 Hi! I'm Dr. Myra, your AI clinical assistant.</p>
                            <p className="text-sm">Ask me anything about this explanation or SLE in general!</p>
                          </div>
                        ) : (
                          <>
                            {chatMessages.map((msg, idx) => (
                              <div key={idx} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                                <div className={`max-w-[80%] rounded-2xl px-4 py-2 ${
                                  msg.role === 'user'
                                    ? 'bg-violet-600 text-white rounded-br-sm'
                                    : 'bg-gray-100 text-gray-900 rounded-bl-sm'
                                }`}>
                                  <p className="text-sm whitespace-pre-line">{msg.content}</p>
                                </div>
                              </div>
                            ))}
                            {chatLoading && (
                              <div className="flex justify-start">
                                <div className="bg-gray-100 text-gray-500 rounded-2xl rounded-bl-sm px-4 py-2.5 flex items-center gap-2">
                                  <span className="flex gap-1">
                                    <span className="w-1.5 h-1.5 bg-violet-400 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
                                    <span className="w-1.5 h-1.5 bg-violet-400 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
                                    <span className="w-1.5 h-1.5 bg-violet-400 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
                                  </span>
                                  <span className="text-xs">Dr. Myra is typing…</span>
                                </div>
                              </div>
                            )}
                          </>
                        )}
                      </div>

                      <div className="flex gap-2">
                        <input
                          type="text"
                          value={userMessage}
                          onChange={(e) => setUserMessage(e.target.value)}
                          onKeyPress={(e) => e.key === 'Enter' && handleChatWithDrMyra()}
                          disabled={chatLoading}
                          placeholder={chatLoading ? 'Waiting for Dr. Myra…' : 'Ask Dr. Myra about the explanation...'}
                          className="flex-1 rounded-lg border border-gray-300 px-4 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-violet-500 disabled:bg-gray-50 disabled:text-gray-400"
                        />
                        <button
                          onClick={handleChatWithDrMyra}
                          disabled={chatLoading || !userMessage.trim()}
                          className="px-5 py-2 rounded-lg bg-violet-600 text-white text-sm font-semibold hover:bg-violet-700 flex items-center gap-1.5 disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          {chatLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
                          Send
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </section>
          )}
        </div>
      </main>
      </div>
    </DashboardLayout>
  );
}
