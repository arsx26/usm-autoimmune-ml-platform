import { useState, useEffect, useMemo } from 'react';
import { useSearchParams, useNavigate } from 'react-router-dom';
import {
  Stethoscope, Info, Loader2, User2, Sparkles, ArrowRight, Cpu,
  Activity, CheckCircle2, Database, Users, Scale, Layers, GitBranch, TrendingUp,
  TrendingDown, ClipboardList,
} from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import { reviewAPI } from '../services/api';
import { scorecardAPI, explainabilityAPI } from '../services/api-complete';
import {
  prettyFeature, prettyTarget, AUCGauge, ClassBalanceBar, HorizontalSteps, ModelPicker,
} from '../components/clinicalProvenance';

// ── Local plain-language helpers (patient-level) ──────────────────────────
const cleanExplanation = (t) => String(t || '')
  .replace(/\*\*/g, '').replace(/__/g, '')
  .replace(/\s*(?=\d+\.\s)/g, '\n').replace(/\n{2,}/g, '\n').trim();
const fmtVal = (v) => {
  if (v == null || v === '') return '—';
  const n = Number(v);
  if (Number.isNaN(n)) return String(v);
  return Math.abs(n) >= 100 || Number.isInteger(n) ? String(n) : n.toFixed(2);
};
const outcomeName = (p) => (p?.true_label_name) || (p?.true_label != null ? `group ${p.true_label}` : null);
const prettyClass = (c) => String(c || '').replace(/-/g, ' ');
const sameClass = (a, b) => !!a && !!b && String(a).toLowerCase().replace(/[-\s]/g, '') === String(b).toLowerCase().replace(/[-\s]/g, '');

// A big stat tile for the "study behind it" card.
function StatTile({ icon: Icon, label, value, sub }) {
  return (
    <div className="rounded-2xl border border-gray-100 bg-white p-3.5 rv-shadow relative overflow-hidden">
      <div className="absolute -right-4 -top-4 w-16 h-16 rounded-full bg-purple-50/70" />
      <div className="relative">
        <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-violet-400 to-purple-700 flex items-center justify-center shadow-sm mb-2">
          <Icon className="w-4 h-4 text-white" />
        </div>
        <div className="text-[10px] font-semibold text-gray-400 uppercase tracking-wide">{label}</div>
        <div className="font-display text-xl font-extrabold text-[#1E1B4B] leading-tight">{value}</div>
        {sub && <div className="text-[11px] text-gray-500 leading-tight mt-0.5">{sub}</div>}
      </div>
    </div>
  );
}

// ── "The model" — what kind of model it is and how it was trained. For a
//    stacking ensemble this spells out the meta-learner, the base models it
//    blends, their learned weights, and the calibration. ─────────────────────
function ModelDetails({ report, modelName }) {
  const [showSettings, setShowSettings] = useState(false);
  if (!report) return null;
  const bp = report.best_params || {};
  const weights = report.meta_weights || null;
  const bases = report.base_models || (weights ? Object.keys(weights) : null);
  const maxW = weights ? Math.max(0.0001, ...Object.values(weights).map((v) => Math.abs(Number(v)))) : 1;

  return (
    <div className="rounded-2xl border border-gray-100 bg-gray-50/60 p-4">
      <div className="flex items-center gap-2 mb-2">
        <Cpu className="w-4 h-4 text-purple-600" />
        <h5 className="text-sm font-bold text-gray-900">The model: <span className="capitalize">{modelName}</span></h5>
      </div>

      {report.is_ensemble ? (
        <>
          <p className="text-sm text-gray-700">
            A <strong>stacking ensemble</strong> — it blends {report.n_base_models || (bases?.length ?? 'several')} base models, and a
            <strong className="capitalize"> {String(report.meta_learner || 'logistic regression').replace(/_/g, ' ')}</strong> meta-learner
            learns how much to trust each one, then combines them into a single score.
            {report.calibration_method ? <> Probabilities are calibrated ({report.calibration_method}).</> : null}
          </p>
          {bases?.length > 0 && (
            <div className="mt-3">
              <div className="text-[11px] text-gray-500 mb-1.5">Base models {weights ? 'and how the meta-learner weights them' : 'blended'}</div>
              <div className="space-y-1.5">
                {bases.map((b) => {
                  const w = weights ? Number(weights[b]) : null;
                  const frac = w == null ? 0 : Math.max(0.03, Math.abs(w) / maxW);
                  const neg = w != null && w < 0;
                  return (
                    <div key={b} className="flex items-center gap-2.5">
                      <div className="w-36 flex-shrink-0 text-xs text-gray-700 truncate capitalize text-right">{String(b).replace(/_/g, ' ')}</div>
                      <div className="flex-1 h-4 rounded-md bg-gray-100 overflow-hidden relative">
                        {w != null && <div className="h-full rounded-md" style={{ width: `${frac * 100}%`, background: neg ? 'linear-gradient(90deg,#CBD5E1,#94A3B8)' : 'linear-gradient(90deg,#A855F7,#6D28D9)' }} />}
                      </div>
                      {w != null && <div className="w-12 flex-shrink-0 text-right text-[10px] text-gray-500 font-mono">{w.toFixed(3)}</div>}
                    </div>
                  );
                })}
              </div>
              {weights && <p className="mt-1.5 text-[10px] text-gray-400">A negative weight means the meta-learner leans against that base model’s vote where it tends to overshoot.</p>}
            </div>
          )}
        </>
      ) : (
        <p className="text-sm text-gray-700">
          A single <strong className="capitalize">{String(modelName).replace(/_/g, ' ')}</strong> model
          {report.n_trials != null ? <>, tuned over <strong>{report.n_trials}</strong> trial{report.n_trials === 1 ? '' : 's'}</> : null}
          {report.cv_folds != null ? <> and checked with <strong>{report.cv_folds}-fold</strong> cross-validation</> : null}
          {report.n_patients != null ? <>, trained on <strong>{report.n_patients}</strong> patients</> : null}
          {report.use_selected_features ? <>, using the LASSO-selected measurements</> : null}.
        </p>
      )}

      {Object.keys(bp).length > 0 && (
        <div className="mt-2.5">
          <button onClick={() => setShowSettings((v) => !v)} className="text-[11px] font-semibold text-purple-700 hover:underline">
            {showSettings ? 'Hide the exact settings' : 'Show the exact model settings'}
          </button>
          {showSettings && (
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {Object.entries(bp).map(([k, v]) => (
                <span key={k} className="px-2 py-0.5 rounded bg-white border border-gray-200 text-[10px] font-mono text-gray-600">{k}: {String(v)}</span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function ClinicianExplainPage() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const [models, setModels] = useState([]);
  const [loadingModels, setLoadingModels] = useState(true);
  const [modelId, setModelId] = useState(null);
  const [patient, setPatient] = useState(null);          // {patient_data, true_label, true_label_name, class_labels}
  const [loadingPatient, setLoadingPatient] = useState(false);
  const [result, setResult] = useState(null);            // SHAP response
  const [aiText, setAiText] = useState('');
  const [explaining, setExplaining] = useState(false);
  const [error, setError] = useState(null);
  const [seen, setSeen] = useState(0);                   // how many patients browsed

  const model = useMemo(() => models.find((m) => m.job_id === modelId) || null, [models, modelId]);
  const columns = model?.data_used?.columns?.length ? model.data_used.columns : (model?.ml_prep?.feature_names || []);
  const classLabels = patient?.class_labels || null;
  const target = prettyTarget(model?.data_used?.target_column || model?.ml_prep?.target_column);
  const nPatients = model?.ml_prep?.total_samples ?? model?.data_used?.n_patients ?? null;
  const dist = model?.ml_prep?.class_distribution || null;
  const nGroups = dist ? Object.keys(dist).length : (classLabels?.length || null);

  // Load the promoted models (the ones in clinical use) — not every experiment.
  useEffect(() => {
    (async () => {
      setLoadingModels(true);
      try {
        const data = await reviewAPI.getSummary();
        const promoted = data?.promoted_models || [];
        setModels(promoted);
        const wanted = params.get('model');
        // Default to a model that can actually explain a patient (has a real
        // evaluated score / saved artifacts); lineage-only promotions can't.
        const explainable = promoted.filter((m) => m.test_auc != null);
        const initial = (wanted && promoted.find((m) => m.job_id === wanted)) || explainable[0] || promoted[0];
        if (initial) setModelId(initial.job_id);
      } catch (e) {
        setError(e.response?.data?.detail || 'Could not load the models in clinical use.');
      } finally { setLoadingModels(false); }
    })();
  }, []); // eslint-disable-line

  // When a model is picked, auto-load a real example patient and explain it,
  // so the page shows a worked case immediately — no form to fill in.
  useEffect(() => {
    if (!modelId) return;
    let cancelled = false;
    setPatient(null); setResult(null); setAiText(''); setError(null); setSeen(0);
    const m = models.find((x) => x.job_id === modelId);
    // A model promoted only to document its build trace has no saved prediction
    // files — it can't score a patient. Don't attempt it; Step 3 shows a clear
    // state instead of an error.
    if (m && m.has_artifacts === false) return;
    (async () => {
      const res = await loadExample();
      if (!cancelled && res?.patient_data) explain(res.patient_data);
    })();
    return () => { cancelled = true; };
  }, [modelId]); // eslint-disable-line

  const chooseModel = (id) => { setModelId(id); setParams(id ? { model: id } : {}, { replace: true }); };

  const loadExample = async () => {
    if (!modelId) return null;
    setLoadingPatient(true); setError(null); setResult(null); setAiText('');
    try {
      const res = await scorecardAPI.getSamplePatient(modelId);
      setPatient(res);
      setSeen((n) => n + 1);
      return res;
    } catch (e) {
      setError(e.response?.data?.detail || 'Could not load an example patient for this model.');
      return null;
    } finally { setLoadingPatient(false); }
  };

  const explain = async (pdOverride) => {
    const data = pdOverride || patient?.patient_data;
    if (!modelId || !data) return;
    setExplaining(true); setError(null); setResult(null); setAiText('');
    try {
      const res = await explainabilityAPI.getSHAPByJobId(modelId, data, 8);
      setResult(res);
      explainabilityAPI.generateLLMExplanation(res)
        .then((r) => setAiText(r?.response || ''))
        .catch(() => setAiText(''));
    } catch (e) {
      const detail = e.response?.data?.detail || '';
      if (e.response?.status === 404 || /artifact|minio/i.test(detail)) {
        setError('This model’s saved files aren’t available, so it can’t work through an individual patient yet. Try another model above.');
      } else {
        setError(detail || 'Could not generate the explanation.');
      }
    } finally { setExplaining(false); }
  };

  const nextPatient = async () => { const r = await loadExample(); if (r?.patient_data) explain(r.patient_data); };
  const maxImp = useMemo(() => Math.max(0.0001, ...((result?.top_features || []).map((f) => f.importance || 0))), [result]);
  const matched = result && outcomeName(patient) && sameClass(result.predicted_class, outcomeName(patient));
  const canScore = model?.has_artifacts !== false;   // false only for trace-only models
  const report = model?.training_report || null;

  return (
    <DashboardLayout>
      <div className="px-6 lg:px-8 py-6 w-full">

        {/* ── Hero ───────────────────────────────────────────────────── */}
        <div className="rounded-3xl p-7 mb-5 relative overflow-hidden text-white"
          style={{ background: 'linear-gradient(130deg, #4C1D95 0%, #6D28D9 45%, #7C3AED 100%)' }}>
          <div className="absolute -right-10 -top-16 w-72 h-72 rounded-full" style={{ background: 'radial-gradient(circle, rgba(192,132,252,.55), transparent 70%)' }} />
          <div className="absolute -left-8 -bottom-20 w-64 h-64 rounded-full" style={{ background: 'radial-gradient(circle, rgba(139,92,246,.45), transparent 70%)' }} />
          <div className="relative flex items-start gap-4">
            <div className="w-14 h-14 rounded-2xl bg-white/15 backdrop-blur flex items-center justify-center flex-shrink-0 border border-white/20">
              <Stethoscope className="w-7 h-7 text-white" />
            </div>
            <div>
              <h1 className="font-display text-3xl font-extrabold tracking-tight">Explain a Patient</h1>
              <p className="text-sm text-purple-100 mt-1.5 max-w-2xl leading-relaxed">
                See how a model <strong className="text-white">in clinical use</strong> reasons about a real patient from the
                study the researchers used — the data it learned from, then a worked case, in plain language.
              </p>
              <p className="text-xs text-purple-200/90 mt-2 flex items-center gap-1.5">
                <Info className="w-3 h-3" /> This is the same analysis the research team runs — the same model and the same factors — shown here for review.
              </p>
            </div>
          </div>
        </div>

        {loadingModels ? (
          <div className="flex items-center justify-center py-16 text-gray-500"><Loader2 className="w-5 h-5 animate-spin mr-2" /> Loading…</div>
        ) : models.length === 0 ? (
          <div className="rounded-2xl border border-gray-200 bg-white p-10 text-center text-sm text-gray-500">
            No models are in clinical use yet. Once the research team promotes a model, you can explain patients with it here.
          </div>
        ) : (
          <>
            {/* ── ① Model in clinical use ──────────────────────────────── */}
            <div className="rounded-2xl border border-purple-100 bg-white p-4 rv-shadow mb-4">
              <div className="flex items-center gap-2 mb-3">
                <span className="w-7 h-7 rounded-xl bg-gradient-to-br from-violet-500 to-purple-700 flex items-center justify-center shadow-sm"><Cpu className="w-4 h-4 text-white" /></span>
                <h4 className="text-sm font-bold text-gray-900">Step 1 · Model in clinical use</h4>
              </div>
              <div className="flex flex-wrap items-center gap-4">
                {model && <AUCGauge auc={model.test_auc != null ? Number(model.test_auc) : null} size={58} stroke={5} gradId="expAucGrad" />}
                <ModelPicker models={models} current={model} onPick={chooseModel} />
              </div>
            </div>

            {/* ── ② The study behind it ────────────────────────────────── */}
            <div className="rounded-2xl border border-gray-200 bg-white p-5 rv-shadow mb-4">
              <div className="flex items-center justify-between gap-2 mb-3 flex-wrap">
                <div className="flex items-center gap-2">
                  <span className="w-7 h-7 rounded-xl bg-gradient-to-br from-violet-500 to-purple-700 flex items-center justify-center shadow-sm"><Database className="w-4 h-4 text-white" /></span>
                  <h4 className="text-sm font-bold text-gray-900">Step 2 · The study behind it</h4>
                </div>
                <button onClick={() => navigate(`/review?model=${modelId}`)}
                  className="text-xs font-semibold text-purple-700 hover:text-purple-900 flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 border border-purple-200 bg-purple-50/60 hover:bg-purple-50 rv-transition group">
                  <GitBranch className="w-3.5 h-3.5" /> See the full data → model trace
                  <ArrowRight className="w-3.5 h-3.5 transition-transform group-hover:translate-x-0.5" />
                </button>
              </div>

              <p className="text-sm text-gray-700 mb-4">
                {model?.data_used?.dataset_label ? <><strong>{model.data_used.dataset_label}</strong></> : 'A prepared study dataset'}
                {' — '}the data this model learned from{target ? <>, used to predict <strong className="capitalize">{target}</strong></> : null}.
              </p>

              {/* Big stat tiles */}
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4">
                <StatTile icon={Users} label="Patients" value={nPatients ?? '—'} sub="in the study" />
                <StatTile icon={Scale} label="Train / Test"
                  value={model?.ml_prep?.train_samples != null ? `${model.ml_prep.train_samples} / ${model.ml_prep.test_samples}` : '—'}
                  sub="learned vs. held out" />
                <StatTile icon={Layers} label="Measurements"
                  value={columns.length || '—'}
                  sub={model?.ml_prep?.n_features_original ? `of ${model.ml_prep.n_features_original} collected` : 'fed to the model'} />
                <StatTile icon={ClipboardList} label="Outcome groups" value={nGroups ?? '—'} sub="possible results" />
              </div>

              {/* Class balance — the data preview a clinician relates to */}
              {dist && (
                <div className="rounded-2xl border border-gray-100 bg-gray-50/60 p-4 mb-4">
                  <ClassBalanceBar dist={dist} labels={classLabels} animate />
                </div>
              )}

              {/* Measurements used */}
              {columns.length > 0 && (
                <div className="mb-4">
                  <div className="text-[11px] text-gray-500 mb-1.5">Measurements fed into this model</div>
                  <div className="flex flex-wrap gap-1.5">
                    {columns.map((c) => (
                      <span key={c} title={c} className="px-2.5 py-1 rounded-lg bg-white border border-gray-200 text-[11px] text-gray-700 rv-shadow capitalize">{prettyFeature(c)}</span>
                    ))}
                  </div>
                </div>
              )}

              {/* Lineage strip */}
              {model?.lineage ? (
                <div className="mb-4">
                  <div className="text-[11px] text-gray-500 mb-2">How it was built</div>
                  <HorizontalSteps lineage={model.lineage} modelName={model.model_name} />
                </div>
              ) : (
                <p className="text-xs text-gray-400 flex items-start gap-1.5 mb-4">
                  <Info className="w-3.5 h-3.5 flex-shrink-0 mt-px" />
                  The step-by-step build trace wasn’t recorded for this model. Its dataset, measurements and model details are shown here.
                </p>
              )}

              {/* The model — algorithm / meta-learner / base models / settings */}
              <ModelDetails report={report} modelName={model?.model_name} />
            </div>

            {/* ── ③ A worked patient ───────────────────────────────────── */}
            <div className="rounded-2xl border border-gray-200 bg-white rv-shadow overflow-hidden">
              <div className="flex items-center justify-between gap-2 p-5 pb-3 flex-wrap">
                <div className="flex items-center gap-2">
                  <span className="w-7 h-7 rounded-xl bg-gradient-to-br from-violet-500 to-purple-700 flex items-center justify-center shadow-sm"><Activity className="w-4 h-4 text-white" /></span>
                  <div>
                    <h4 className="text-sm font-bold text-gray-900">Step 3 · How this model reasons about a real case</h4>
                    <p className="text-[11px] text-gray-500">A real, de-identified patient from the held-out test set{seen > 1 ? ` · patient ${seen} viewed` : ''}.</p>
                  </div>
                </div>
                <button onClick={nextPatient} disabled={!canScore || loadingPatient || explaining}
                  className="text-xs font-semibold text-white bg-purple-600 hover:bg-purple-700 disabled:opacity-60 disabled:cursor-not-allowed flex items-center gap-1.5 rounded-xl px-3.5 py-2 rv-transition">
                  {loadingPatient || explaining ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <User2 className="w-3.5 h-3.5" />}
                  Next patient
                </button>
              </div>

              {!canScore ? (
                /* Trace-only model: promoted to document its build trace, no
                   saved prediction files — a clear state, not an error. */
                <div className="mx-5 mb-5 rounded-2xl border border-gray-200 bg-gray-50/70 p-7 text-center">
                  <div className="w-12 h-12 rounded-2xl bg-white border border-gray-200 flex items-center justify-center mx-auto mb-3 shadow-sm">
                    <GitBranch className="w-6 h-6 text-purple-500" />
                  </div>
                  <h5 className="text-sm font-bold text-gray-900">This model can’t work through an individual patient</h5>
                  <p className="text-xs text-gray-500 mt-1.5 max-w-md mx-auto leading-relaxed">
                    It was promoted to document its full <strong>build trace</strong> (see Step 2) and has no saved prediction files,
                    so it can’t score or explain a single patient. Pick a model with an AUC score above to see patient-level reasoning.
                  </p>
                </div>
              ) : (
                <div className="grid lg:grid-cols-5 gap-0 border-t border-gray-100">
                  {/* Left: the patient — appears as soon as it loads (fast) */}
                  <div className="lg:col-span-2 p-5 lg:border-r border-gray-100">
                    {patient ? (
                      <div className="animate-reveal">
                        {outcomeName(patient) && (
                          <div className="mb-3 rounded-xl bg-gray-50 border border-gray-100 px-3 py-2 text-xs text-gray-600">
                            Recorded outcome: <strong className="text-gray-800 capitalize">{prettyClass(outcomeName(patient))}</strong>
                          </div>
                        )}
                        <div className="text-[11px] text-gray-500 mb-1.5">This patient’s measurements</div>
                        <div className="space-y-1 max-h-[320px] overflow-y-auto pr-1">
                          {(columns.length ? columns : Object.keys(patient?.patient_data || {})).map((c) => {
                            const present = patient?.patient_data?.[c] !== undefined && patient?.patient_data?.[c] !== null;
                            return (
                              <div key={c} className="flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 bg-gray-50/70 border border-gray-100">
                                <span title={c} className="text-xs text-gray-600 truncate capitalize">{prettyFeature(c)}</span>
                                {present ? (
                                  <span className="text-xs font-bold text-gray-800 font-mono flex-shrink-0">{fmtVal(patient.patient_data[c])}</span>
                                ) : (
                                  <span title="Not recorded for this patient; the model treats it as 0." className="text-[10px] text-amber-600 italic flex-shrink-0">not in this record</span>
                                )}
                              </div>
                            );
                          })}
                        </div>
                        {columns.some((c) => patient?.patient_data?.[c] === undefined) && (
                          <p className="mt-2 text-[10px] text-amber-600 flex items-start gap-1">
                            <Info className="w-3 h-3 flex-shrink-0 mt-px" />
                            Some measurements weren’t recorded for this patient — the model treats those as 0.
                          </p>
                        )}
                      </div>
                    ) : error ? (
                      <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800 flex items-start gap-2"><Info className="w-4 h-4 flex-shrink-0 mt-px" />{error}</div>
                    ) : (
                      <div className="flex flex-col items-center justify-center text-center py-14 text-gray-400">
                        <Loader2 className="w-6 h-6 mb-2 animate-spin text-purple-300" /><p className="text-sm text-gray-500">Loading a patient…</p>
                      </div>
                    )}
                  </div>

                  {/* Right: the model's read — streams in after the patient shows */}
                  <div className="lg:col-span-3 p-5">
                    {error && patient ? (
                      <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800 flex items-start gap-2"><Info className="w-4 h-4 flex-shrink-0 mt-px" />{error}</div>
                    ) : !result ? (
                      <div className="flex flex-col items-center justify-center text-center py-16 text-gray-400">
                        <Loader2 className="w-7 h-7 mb-2 animate-spin text-purple-300" />
                        <p className="text-sm text-gray-500">{patient ? 'Working out the model’s reasoning…' : 'Loading…'}</p>
                      </div>
                    ) : (
                      <div className="animate-reveal">
                        {/* Prediction panel — the dramatic moment */}
                        <div className="rounded-2xl p-4 relative overflow-hidden text-white mb-4"
                          style={{ background: matched ? 'linear-gradient(135deg,#047857,#059669)' : 'linear-gradient(135deg,#6D28D9,#8B5CF6)' }}>
                          <div className="absolute -right-6 -top-8 w-28 h-28 rounded-full bg-white/10" />
                          <div className="relative">
                            <div className="text-[10px] font-semibold uppercase tracking-wider text-white/80">The model’s prediction</div>
                            <div className="font-display text-2xl font-extrabold mt-0.5 capitalize leading-tight">{prettyClass(result.predicted_class)}</div>
                            {outcomeName(patient) && (
                              matched ? (
                                <div className="text-xs text-white/90 mt-1.5 flex items-center gap-1.5 font-medium">
                                  <CheckCircle2 className="w-3.5 h-3.5" /> Matches this patient’s recorded outcome.
                                </div>
                              ) : (
                                <div className="text-xs text-white/90 mt-1.5">
                                  Recorded outcome: <strong className="capitalize">{prettyClass(outcomeName(patient))}</strong>.
                                </div>
                              )
                            )}
                          </div>
                        </div>

                        {(aiText || result.explanation_text) && (
                          <>
                            <div className="text-[11px] text-gray-500 mb-1.5 flex items-center gap-1.5"><Sparkles className="w-3.5 h-3.5 text-purple-500" /> Why the model reached this</div>
                            <p className="text-sm text-gray-700 leading-relaxed mb-4 whitespace-pre-line">{cleanExplanation(aiText || result.explanation_text)}</p>
                          </>
                        )}

                        {result.top_features?.length > 0 && (
                          <div>
                        <div className="text-[11px] text-gray-500 mb-2">What drove this prediction most</div>
                        <div className="space-y-2">
                          {result.top_features.map((f, idx) => {
                            const frac = Math.max(0.04, (f.importance || 0) / maxImp);
                            const pos = f.contribution === 'positive';
                            return (
                              <div key={f.feature} className="flex items-center gap-2.5">
                                <div className="w-32 flex-shrink-0 text-xs text-gray-700 truncate capitalize text-right" title={f.feature}>{prettyFeature(f.feature)}</div>
                                <div className="flex-1 flex items-center">
                                  <div className="w-1/2 flex justify-end">
                                    {!pos && <div className="h-4 rounded-l-md flex items-center" style={{ width: `${frac * 100}%`, background: 'linear-gradient(90deg,#94A3B8,#CBD5E1)', transition: 'width .7s cubic-bezier(.22,1,.36,1)', transitionDelay: `${idx * 55}ms` }}>
                                      <TrendingDown className="w-3 h-3 text-white ml-1" /></div>}
                                  </div>
                                  <div className="w-px h-5 bg-gray-200" />
                                  <div className="w-1/2">
                                    {pos && <div className="h-4 rounded-r-md flex items-center justify-end" style={{ width: `${frac * 100}%`, background: 'linear-gradient(90deg,#8B5CF6,#6D28D9)', transition: 'width .7s cubic-bezier(.22,1,.36,1)', transitionDelay: `${idx * 55}ms` }}>
                                      <TrendingUp className="w-3 h-3 text-white mr-1" /></div>}
                                  </div>
                                </div>
                                <div className="w-10 flex-shrink-0 text-right text-[10px] text-gray-400 font-mono">{fmtVal(f.feature_value)}</div>
                              </div>
                            );
                          })}
                        </div>
                        <div className="flex items-center gap-4 mt-3 text-[10px] text-gray-500">
                          <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: '#6D28D9' }} /> pushed toward this outcome</span>
                          <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: '#CBD5E1' }} /> pushed away</span>
                        </div>
                      </div>
                    )}

                    <p className="mt-4 pt-3 border-t border-gray-100 text-[11px] text-gray-400 flex items-start gap-1.5">
                      <Info className="w-3 h-3 flex-shrink-0 mt-px" />
                      A decision-support explanation, not a diagnosis. Use it alongside your own clinical judgement.
                    </p>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </DashboardLayout>
  );
}
