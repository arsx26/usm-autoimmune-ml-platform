import { useState, useEffect, useMemo } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  Award, Info, Loader2, User2, Calculator, Shuffle, ChevronDown, Cpu, Scale,
  CheckCircle2, AlertTriangle, ShieldCheck, Sliders, GitBranch, Gauge, Pencil,
} from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import { reviewAPI } from '../services/api';
import { scorecardAPI } from '../services/api-complete';
import { prettyFeature, prettyTarget, AUCGauge, ModelPicker } from '../components/clinicalProvenance';

const fmtVal = (v) => {
  if (v == null || v === '') return '—';
  const n = Number(v);
  if (Number.isNaN(n)) return String(v);
  return Math.abs(n) >= 100 || Number.isInteger(n) ? String(n) : n.toFixed(2);
};
const prettyClass = (c) => String(c || '').replace(/-/g, ' ');

const BINNING = [
  { value: 'rolling_mean', label: 'Rolling mean (default)' },
  { value: 'quantile', label: 'Equal-frequency (quantile)' },
  { value: 'equal_width', label: 'Equal-width' },
];
const THRESHOLDS = [
  { value: 'youden', label: 'Balanced (Youden)' },
  { value: 'f1', label: 'Best F1' },
  { value: 'median', label: 'Median score' },
];

export default function ClinicianScorecardPage() {
  const [params, setParams] = useSearchParams();
  const [models, setModels] = useState([]);
  const [loadingModels, setLoadingModels] = useState(true);
  const [modelId, setModelId] = useState(null);

  // Scorecard (auto-generated with safe defaults; research knobs under Advanced)
  const [scorecardId, setScorecardId] = useState(null);
  const [threshold, setThreshold] = useState(null);
  const [generating, setGenerating] = useState(false);
  const [genError, setGenError] = useState(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [binningMethod, setBinningMethod] = useState('rolling_mean');
  const [numBins, setNumBins] = useState(4);
  const [thresholdStrategy, setThresholdStrategy] = useState('youden');

  // Patient input
  const [patientData, setPatientData] = useState({});
  const [inputMode, setInputMode] = useState('study');   // study | manual
  const [loadingPatient, setLoadingPatient] = useState(false);
  const [recordedOutcome, setRecordedOutcome] = useState(null);

  // Scoring
  const [scoring, setScoring] = useState(false);
  const [scoreResult, setScoreResult] = useState(null);
  const [scoreError, setScoreError] = useState(null);

  const model = useMemo(() => models.find((m) => m.job_id === modelId) || null, [models, modelId]);
  const columns = model?.data_used?.columns?.length ? model.data_used.columns : (model?.ml_prep?.feature_names || []);
  const target = prettyTarget(model?.data_used?.target_column || model?.ml_prep?.target_column);
  const canScore = model?.has_artifacts !== false;

  // Load promoted models (in clinical use).
  useEffect(() => {
    (async () => {
      setLoadingModels(true);
      try {
        const data = await reviewAPI.getSummary();
        const promoted = data?.promoted_models || [];
        setModels(promoted);
        const wanted = params.get('model');
        const scorable = promoted.filter((m) => m.has_artifacts !== false);
        const initial = (wanted && promoted.find((m) => m.job_id === wanted)) || scorable[0] || promoted[0];
        if (initial) setModelId(initial.job_id);
      } catch (e) {
        setGenError(e.response?.data?.detail || 'Could not load the models in clinical use.');
      } finally { setLoadingModels(false); }
    })();
  }, []); // eslint-disable-line

  // When the model changes: prepare its scorecard and auto-score a study patient.
  useEffect(() => {
    if (!modelId) return;
    let cancelled = false;
    setScorecardId(null); setThreshold(null); setScoreResult(null); setScoreError(null);
    setPatientData({}); setRecordedOutcome(null); setGenError(null);
    const m = models.find((x) => x.job_id === modelId);
    if (m && m.has_artifacts === false) return;   // trace-only: can't score
    (async () => {
      const sid = await generateScorecard();
      if (cancelled || !sid) return;
      const pd = await loadStudyPatient();
      if (cancelled || !pd) return;
      scorePatient(sid, pd);
    })();
    return () => { cancelled = true; };
  }, [modelId]); // eslint-disable-line

  const chooseModel = (id) => { setModelId(id); setParams(id ? { model: id } : {}, { replace: true }); };

  const generateScorecard = async (cfg) => {
    if (!modelId) return null;
    setGenerating(true); setGenError(null);
    try {
      const res = await scorecardAPI.generateScorecard(modelId, {
        binningMethod: cfg?.binningMethod ?? binningMethod,
        numBins: cfg?.numBins ?? numBins,
        thresholdStrategy: cfg?.thresholdStrategy ?? thresholdStrategy,
      });
      setScorecardId(res.scorecard_id);
      setThreshold(res.threshold ?? null);
      return res.scorecard_id;
    } catch (e) {
      setGenError(e.response?.data?.detail || 'Could not prepare the scorecard for this model.');
      return null;
    } finally { setGenerating(false); }
  };

  const loadStudyPatient = async () => {
    if (!modelId) return null;
    setLoadingPatient(true); setScoreError(null);
    try {
      const res = await scorecardAPI.getSamplePatient(modelId);
      setPatientData(res.patient_data || {});
      setRecordedOutcome(res.true_label_name || null);
      setInputMode('study');
      return res.patient_data || {};
    } catch (e) {
      setScoreError(e.response?.data?.detail || 'Could not load an example patient.');
      return null;
    } finally { setLoadingPatient(false); }
  };

  const startManual = () => {
    const blank = {};
    columns.forEach((c) => { blank[c] = ''; });
    setPatientData(blank); setRecordedOutcome(null); setInputMode('manual'); setScoreResult(null); setScoreError(null);
  };

  const setField = (f, v) => setPatientData((p) => ({ ...p, [f]: v }));

  const scorePatient = async (sid, pd) => {
    const scId = sid || scorecardId;
    const data = pd || patientData;
    if (!scId || !data) return;
    const numeric = {};
    Object.entries(data).forEach(([k, v]) => { if (v !== '' && v != null && !Number.isNaN(Number(v))) numeric[k] = Number(v); });
    setScoring(true); setScoreError(null);
    try {
      const res = await scorecardAPI.calculatePatientScore(scId, numeric);
      setScoreResult(res);
    } catch (e) {
      setScoreError(e.response?.data?.detail || 'Could not score this patient.');
    } finally { setScoring(false); }
  };

  const regenerate = async (patch) => {
    const next = { binningMethod, numBins, thresholdStrategy, ...patch };
    setBinningMethod(next.binningMethod); setNumBins(next.numBins); setThresholdStrategy(next.thresholdStrategy);
    const sid = await generateScorecard(next);
    if (sid && Object.keys(patientData).length) scorePatient(sid, patientData);
  };

  const highRisk = scoreResult?.risk_group === 'HIGH_RISK';
  const prob = scoreResult?.base_model_probability != null ? Math.round(scoreResult.base_model_probability * 100) : null;
  const featureScores = scoreResult?.feature_scores || null;
  const maxPts = featureScores ? Math.max(0.0001, ...Object.values(featureScores).map((v) => Math.abs(Number(v) || 0))) : 1;

  return (
    <DashboardLayout>
      <div className="px-6 lg:px-8 py-6 w-full">

        {/* Hero */}
        <div className="rounded-3xl p-7 mb-5 relative overflow-hidden text-white"
          style={{ background: 'linear-gradient(130deg, #4C1D95 0%, #6D28D9 45%, #7C3AED 100%)' }}>
          <div className="absolute -right-10 -top-16 w-72 h-72 rounded-full" style={{ background: 'radial-gradient(circle, rgba(192,132,252,.55), transparent 70%)' }} />
          <div className="absolute -left-8 -bottom-20 w-64 h-64 rounded-full" style={{ background: 'radial-gradient(circle, rgba(139,92,246,.45), transparent 70%)' }} />
          <div className="relative flex items-start gap-4">
            <div className="w-14 h-14 rounded-2xl bg-white/15 backdrop-blur flex items-center justify-center flex-shrink-0 border border-white/20">
              <Award className="w-7 h-7 text-white" />
            </div>
            <div>
              <h1 className="font-display text-3xl font-extrabold tracking-tight">Patient Scoring</h1>
              <p className="text-sm text-purple-100 mt-1.5 max-w-2xl leading-relaxed">
                Score a patient against a model <strong className="text-white">in clinical use</strong> and get a clear
                risk band — with the transparent points behind it, so you can see why.
              </p>
              <p className="text-xs text-purple-200/90 mt-2 flex items-center gap-1.5">
                <Info className="w-3 h-3" /> A decision-support score, not a diagnosis. Use it alongside your own clinical judgement.
              </p>
            </div>
          </div>
        </div>

        {loadingModels ? (
          <div className="flex items-center justify-center py-16 text-gray-500"><Loader2 className="w-5 h-5 animate-spin mr-2" /> Loading…</div>
        ) : models.length === 0 ? (
          <div className="rounded-2xl border border-gray-200 bg-white p-10 text-center text-sm text-gray-500">
            No models are in clinical use yet. Once the research team promotes a model, you can score patients with it here.
          </div>
        ) : (
          <>
            {/* ── Step 1 · Model + scorecard ────────────────────────────── */}
            <div className="rounded-2xl border border-purple-100 bg-white p-4 rv-shadow mb-4">
              <div className="flex items-center gap-2 mb-3">
                <span className="w-7 h-7 rounded-xl bg-gradient-to-br from-violet-500 to-purple-700 flex items-center justify-center shadow-sm"><Cpu className="w-4 h-4 text-white" /></span>
                <h4 className="text-sm font-bold text-gray-900">Step 1 · Model in clinical use</h4>
              </div>
              <div className="flex flex-wrap items-center gap-4">
                {model && <AUCGauge auc={model.test_auc != null ? Number(model.test_auc) : null} size={58} stroke={5} gradId="scAucGrad" />}
                <ModelPicker models={models} current={model} onPick={chooseModel} />
              </div>

              {/* Scorecard status + Advanced */}
              {canScore && (
                <div className="mt-3 pt-3 border-t border-gray-100">
                  <div className="flex items-center justify-between gap-3 flex-wrap">
                    <div className="text-xs text-gray-600 flex items-center gap-2">
                      {generating ? (
                        <><Loader2 className="w-3.5 h-3.5 animate-spin text-purple-500" /> Preparing the scorecard…</>
                      ) : scorecardId ? (
                        <><CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" /> Scorecard ready{target ? <> for <strong className="capitalize text-gray-800">{target}</strong></> : null}{threshold != null ? <> · flagged high-risk when the score passes <strong className="text-gray-800">{Number(threshold).toFixed(2)}</strong></> : null}.</>
                      ) : genError ? (
                        <span className="text-amber-700 flex items-center gap-1.5"><AlertTriangle className="w-3.5 h-3.5" /> {genError}</span>
                      ) : null}
                    </div>
                    <button onClick={() => setShowAdvanced((v) => !v)} className="text-[11px] font-semibold text-gray-500 hover:text-purple-700 flex items-center gap-1">
                      <Sliders className="w-3.5 h-3.5" /> Advanced {showAdvanced ? '▲' : '▼'}
                    </button>
                  </div>
                  {showAdvanced && (
                    <div className="mt-3 rounded-xl border border-gray-200 bg-gray-50/60 p-3 grid sm:grid-cols-3 gap-3 animate-reveal">
                      <label className="text-xs">
                        <span className="block text-gray-500 mb-1">Grouping method</span>
                        <select value={binningMethod} onChange={(e) => regenerate({ binningMethod: e.target.value })}
                          className="w-full border border-gray-300 rounded-lg px-2 py-1.5 bg-white text-gray-800">
                          {BINNING.map((b) => <option key={b.value} value={b.value}>{b.label}</option>)}
                        </select>
                      </label>
                      <label className="text-xs">
                        <span className="block text-gray-500 mb-1">Bands per measurement</span>
                        <select value={numBins} onChange={(e) => regenerate({ numBins: Number(e.target.value) })}
                          className="w-full border border-gray-300 rounded-lg px-2 py-1.5 bg-white text-gray-800">
                          {[3, 4, 5, 6].map((n) => <option key={n} value={n}>{n}</option>)}
                        </select>
                      </label>
                      <label className="text-xs">
                        <span className="block text-gray-500 mb-1">Risk threshold</span>
                        <select value={thresholdStrategy} onChange={(e) => regenerate({ thresholdStrategy: e.target.value })}
                          className="w-full border border-gray-300 rounded-lg px-2 py-1.5 bg-white text-gray-800">
                          {THRESHOLDS.map((t) => <option key={t.value} value={t.value}>{t.label}</option>)}
                        </select>
                      </label>
                      <p className="sm:col-span-3 text-[10px] text-gray-400 flex items-start gap-1">
                        <Info className="w-3 h-3 flex-shrink-0 mt-px" />
                        These are the research settings behind the scorecard. Defaults are sensible — change them only if you know what you’re doing.
                      </p>
                    </div>
                  )}
                </div>
              )}
            </div>

            {!canScore ? (
              /* Trace-only model */
              <div className="rounded-2xl border border-gray-200 bg-white rv-shadow p-8 text-center">
                <div className="w-12 h-12 rounded-2xl bg-gray-50 border border-gray-200 flex items-center justify-center mx-auto mb-3">
                  <GitBranch className="w-6 h-6 text-purple-500" />
                </div>
                <h5 className="text-sm font-bold text-gray-900">This model can’t score a patient</h5>
                <p className="text-xs text-gray-500 mt-1.5 max-w-md mx-auto leading-relaxed">
                  It was promoted to document its build trace and has no saved prediction files. Pick a model with an AUC score above to score a patient.
                </p>
              </div>
            ) : (
              <div className="grid lg:grid-cols-5 gap-4 items-start">
                {/* ── Step 2 · The patient ──────────────────────────────── */}
                <div className="lg:col-span-2 rounded-2xl border border-gray-200 bg-white rv-shadow p-5">
                  <div className="flex items-center justify-between gap-2 mb-3 flex-wrap">
                    <div className="flex items-center gap-2">
                      <span className="w-7 h-7 rounded-xl bg-gradient-to-br from-violet-500 to-purple-700 flex items-center justify-center shadow-sm"><User2 className="w-4 h-4 text-white" /></span>
                      <h4 className="text-sm font-bold text-gray-900">Step 2 · The patient</h4>
                    </div>
                  </div>

                  {/* Mode toggle */}
                  <div className="flex items-center gap-1 p-1 rounded-xl bg-gray-100 mb-3">
                    <button onClick={() => { if (inputMode !== 'study') loadStudyPatient(); }}
                      className={`flex-1 text-xs font-semibold py-1.5 rounded-lg flex items-center justify-center gap-1.5 rv-transition ${inputMode === 'study' ? 'bg-white text-purple-700 shadow-sm' : 'text-gray-500 hover:text-gray-700'}`}>
                      <Shuffle className="w-3.5 h-3.5" /> Study patient
                    </button>
                    <button onClick={startManual}
                      className={`flex-1 text-xs font-semibold py-1.5 rounded-lg flex items-center justify-center gap-1.5 rv-transition ${inputMode === 'manual' ? 'bg-white text-purple-700 shadow-sm' : 'text-gray-500 hover:text-gray-700'}`}>
                      <Pencil className="w-3.5 h-3.5" /> Enter manually
                    </button>
                  </div>

                  {inputMode === 'study' && recordedOutcome && (
                    <div className="mb-3 rounded-xl bg-gray-50 border border-gray-100 px-3 py-2 text-xs text-gray-600">
                      Real held-out patient · recorded outcome <strong className="text-gray-800 capitalize">{prettyClass(recordedOutcome)}</strong>
                    </div>
                  )}
                  {inputMode === 'manual' && (
                    <p className="mb-2 text-[10px] text-amber-600 flex items-start gap-1">
                      <Info className="w-3 h-3 flex-shrink-0 mt-px" />
                      Enter values on the model’s standardized scale. Loading a study patient first shows the expected ranges.
                    </p>
                  )}

                  {loadingPatient ? (
                    <div className="flex flex-col items-center justify-center py-12 text-gray-400"><Loader2 className="w-6 h-6 mb-2 animate-spin text-purple-300" /><p className="text-sm text-gray-500">Loading a patient…</p></div>
                  ) : (
                    <>
                      <div className="space-y-1.5 max-h-[360px] overflow-y-auto pr-1">
                        {(columns.length ? columns : Object.keys(patientData)).map((c) => (
                          <div key={c} className="flex items-center gap-2">
                            <label title={c} className="text-xs text-gray-600 flex-1 truncate capitalize">{prettyFeature(c)}</label>
                            <input type="number" step="any" value={patientData[c] ?? ''} onChange={(e) => setField(c, e.target.value)}
                              placeholder="—"
                              className="w-28 text-xs text-right border border-gray-200 rounded-lg px-2 py-1 bg-white focus:border-purple-300 focus:outline-none" />
                          </div>
                        ))}
                      </div>
                      <button onClick={() => scorePatient()} disabled={scoring || !scorecardId}
                        className="mt-3 w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-purple-600 text-white text-sm font-semibold hover:bg-purple-700 disabled:opacity-60">
                        {scoring ? <Loader2 className="w-4 h-4 animate-spin" /> : <Calculator className="w-4 h-4" />}
                        Calculate risk
                      </button>
                    </>
                  )}
                  {scoreError && <p className="mt-3 text-xs text-amber-700 flex items-start gap-1.5"><Info className="w-3.5 h-3.5 flex-shrink-0 mt-px" />{scoreError}</p>}
                </div>

                {/* ── Step 3 · The risk result ──────────────────────────── */}
                <div className="lg:col-span-3 rounded-2xl border border-gray-200 bg-white rv-shadow p-5 min-h-[280px]">
                  <div className="flex items-center gap-2 mb-3">
                    <span className="w-7 h-7 rounded-xl bg-gradient-to-br from-violet-500 to-purple-700 flex items-center justify-center shadow-sm"><Gauge className="w-4 h-4 text-white" /></span>
                    <h4 className="text-sm font-bold text-gray-900">Step 3 · This patient’s risk</h4>
                  </div>

                  {!scoreResult ? (
                    <div className="flex flex-col items-center justify-center text-center py-16 text-gray-400">
                      <Loader2 className={`w-7 h-7 mb-2 ${scoring || generating ? 'animate-spin' : ''} text-purple-300`} />
                      <p className="text-sm text-gray-500">{generating ? 'Preparing the scorecard…' : scoring ? 'Scoring the patient…' : 'Load or enter a patient, then press “Calculate risk”.'}</p>
                    </div>
                  ) : (
                    <div className="animate-reveal">
                      {/* Risk band — the headline */}
                      <div className="rounded-2xl p-5 relative overflow-hidden text-white mb-4"
                        style={{ background: highRisk ? 'linear-gradient(135deg,#B91C1C,#EF4444)' : 'linear-gradient(135deg,#047857,#059669)' }}>
                        <div className="absolute -right-6 -top-10 w-32 h-32 rounded-full bg-white/10" />
                        <div className="relative flex items-center justify-between gap-4 flex-wrap">
                          <div>
                            <div className="text-[10px] font-semibold uppercase tracking-wider text-white/80">Risk band</div>
                            <div className="font-display text-3xl font-extrabold leading-tight flex items-center gap-2">
                              {highRisk ? <AlertTriangle className="w-7 h-7" /> : <ShieldCheck className="w-7 h-7" />}
                              {highRisk ? 'High risk' : 'Low risk'}
                            </div>
                            <div className="text-xs text-white/90 mt-1">
                              Score <strong>{fmtVal(scoreResult.total_score)}</strong>
                              {scoreResult.optimal_threshold != null ? <> · threshold {Number(scoreResult.optimal_threshold).toFixed(2)}</> : null}
                            </div>
                          </div>
                          {prob != null && (
                            <div className="text-right">
                              <div className="text-[10px] font-semibold uppercase tracking-wider text-white/80">Model probability</div>
                              <div className="font-display text-3xl font-extrabold leading-tight">{prob}%</div>
                              <div className="text-xs text-white/90 mt-1">of {target || 'the outcome'}</div>
                            </div>
                          )}
                        </div>
                      </div>

                      {/* Match vs recorded outcome (study patient) */}
                      {inputMode === 'study' && recordedOutcome && (
                        <div className="mb-4 text-xs text-gray-600">
                          Recorded outcome for this patient: <strong className="text-gray-800 capitalize">{prettyClass(recordedOutcome)}</strong>.
                        </div>
                      )}

                      {/* Points breakdown */}
                      {featureScores && Object.keys(featureScores).length > 0 && (
                        <div>
                          <div className="text-[11px] text-gray-500 mb-2">The points behind the score</div>
                          <div className="space-y-1.5">
                            {Object.entries(featureScores)
                              .sort((a, b) => Math.abs(Number(b[1])) - Math.abs(Number(a[1])))
                              .map(([f, pts]) => {
                                const p = Number(pts) || 0;
                                const frac = Math.max(0.03, Math.abs(p) / maxPts);
                                const pos = p >= 0;
                                return (
                                  <div key={f} className="flex items-center gap-2.5">
                                    <div className="w-36 flex-shrink-0 text-xs text-gray-700 truncate capitalize text-right" title={f}>{prettyFeature(f)}</div>
                                    <div className="flex-1 flex items-center">
                                      <div className="w-1/2 flex justify-end">
                                        {!pos && <div className="h-4 rounded-l-md" style={{ width: `${frac * 100}%`, background: 'linear-gradient(90deg,#94A3B8,#CBD5E1)', transition: 'width .6s cubic-bezier(.22,1,.36,1)' }} />}
                                      </div>
                                      <div className="w-px h-5 bg-gray-200" />
                                      <div className="w-1/2">
                                        {pos && <div className="h-4 rounded-r-md" style={{ width: `${frac * 100}%`, background: 'linear-gradient(90deg,#8B5CF6,#6D28D9)', transition: 'width .6s cubic-bezier(.22,1,.36,1)' }} />}
                                      </div>
                                    </div>
                                    <div className="w-12 flex-shrink-0 text-right text-[11px] font-mono text-gray-600">{p > 0 ? '+' : ''}{p.toFixed(2)}</div>
                                  </div>
                                );
                              })}
                          </div>
                          <div className="flex items-center gap-4 mt-3 text-[10px] text-gray-500">
                            <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: '#6D28D9' }} /> adds to risk</span>
                            <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: '#CBD5E1' }} /> lowers risk</span>
                          </div>
                        </div>
                      )}

                      <p className="mt-4 pt-3 border-t border-gray-100 text-[11px] text-gray-400 flex items-start gap-1.5">
                        <Info className="w-3 h-3 flex-shrink-0 mt-px" />
                        The points come from the transparent scorecard; the probability is the model’s own estimate. A decision-support tool, not a diagnosis.
                      </p>
                    </div>
                  )}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </DashboardLayout>
  );
}
