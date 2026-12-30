import { useState, useEffect } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import {
  CheckCircle2, AlertCircle, ChevronDown, ChevronRight, Loader2, Stethoscope,
  FlaskConical, Filter, Sparkles, ClipboardCheck, MessageSquare, Database, Tag, GitFork, Info,
  Users, Calendar, BarChart3, ArrowUpDown, ShieldCheck, Cpu, Link2, Check
} from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import CommentThread from '../components/CommentThread';
import { reviewAPI } from '../services/api';

// ── Plain-language helpers ───────────────────────────────────────────────
// Clinicians read interpretations, not raw numbers. Every number on this page
// is paired with a sentence that says what it means.

const PREPROCESSING_LABELS = {
  imputation: 'Missing values were filled in',
  apply_imputation: 'Missing values were filled in',
  winsorization: 'Extreme outlier values were capped',
  apply_winsorization: 'Extreme outlier values were capped',
  standardization: 'Measurements were put on a common scale',
  normalize: 'Measurements were put on a common scale',
  filtration: 'Low-quality columns were removed',
  filter_variables: 'Low-quality columns were removed',
  composite_features: 'Combined biomarker features were derived',
  apply_composite_features: 'Combined biomarker features were derived',
};

const ENDPOINT_LABELS = {
  'complete-pipeline': 'Full cleaning pipeline applied',
  'filter-variables': 'Low-quality columns were removed',
  'missing-values': 'Missing values were filled in',
  'winsorize': 'Extreme outlier values were capped',
  'normalize': 'Measurements were put on a common scale',
  'encode': 'Categories were encoded for the model',
};

function prettyStep(step) {
  if (!step) return null;
  if (typeof step === 'string') return PREPROCESSING_LABELS[step] || step.replace(/_/g, ' ');
  const ep = step.endpoint ? String(step.endpoint).split('/').pop() : null;
  if (ep && ENDPOINT_LABELS[ep]) return ENDPOINT_LABELS[ep];
  const key = step.step || step.name || step.type || step.id;
  return step.label || PREPROCESSING_LABELS[key]
    || (key ? String(key).replace(/_/g, ' ') : (ep ? ep.replace(/-/g, ' ') : 'Preprocessing step'));
}

function lassoInWords(fs) {
  if (!fs) return null;
  const kept = fs.n_features_selected;
  const total = fs.n_features_input;
  if (kept == null || total == null) return 'A statistical filter was applied to choose the most useful measurements.';
  if (kept === total) return `The statistical filter reviewed all ${total} candidate measurements and kept every one — none were redundant.`;
  return `Out of ${total} candidate measurements, the statistical filter kept the ${kept} that independently help the prediction and set the rest aside.`;
}

// Turn the stored preprocessing params into plain-language cleaning steps WITH
// their real settings — so a clinician/SME can see winsorization limits,
// imputation strategy, the scaling method and the missingness cut-off, not just
// that "cleaning happened". Handles both the one-shot complete-pipeline step and
// the individual per-operation steps, de-duplicated into canonical operations.
function cleaningDetails(steps) {
  const ops = {};
  const set = (k, title, detail) => { ops[k] = { title, detail }; };
  for (const s of steps || []) {
    const p = s.params || {};
    const ep = s.endpoint ? String(s.endpoint).split('/').pop() : '';
    const thr = p.filter_missing_threshold ?? (ep === 'filter-variables' ? p.threshold : null);
    if (thr != null) set('filter', 'Low-quality columns removed', `Columns missing more than ${Math.round(Number(thr) * 100)}% of their values were dropped.`);
    const strat = (p.imputation_strategy && (p.imputation_strategy.default || p.imputation_strategy))
      || (p.strategy && (p.strategy.default || p.strategy)) || (ep === 'missing-values' ? 'median' : null);
    if (strat && typeof strat === 'string') set('missing', 'Missing values filled in', `Gaps were filled using the ${strat} of each measurement.`);
    const lo = p.winsorize_lower ?? p.lower_percentile;
    const hi = p.winsorize_upper ?? p.upper_percentile;
    if (lo != null && hi != null) set('winsorize', 'Extreme outliers capped', `The lowest ${Math.round(Number(lo) * 100)}% and highest ${Math.round((1 - Number(hi)) * 100)}% of values were capped to reduce the pull of extreme outliers.`);
    const method = p.standardization_method || (ep === 'normalize' ? p.method : null);
    if (method) set('standardize', 'Put on a common scale', `All measurements were standardized (${method === 'standard' ? 'z-score' : method}) so none dominates just because of its units.`);
  }
  return ['filter', 'missing', 'winsorize', 'standardize'].filter((k) => ops[k]).map((k) => ops[k]);
}

function labelingInWords(ls) {
  if (!ls) return null;
  const p = ls.params || {};
  const src = p.sourceColumn || p.source_column || p.column;
  const rules = p.rules || p.bins || p.rule_statistics;
  const cleanSrc = src ? String(src).replace(/[._]/g, ' ').replace(/\s+/g, ' ').trim() : null;
  if (Array.isArray(rules) && rules.length && cleanSrc) {
    const total = p.labeled_count;
    return {
      headline: `Patients were grouped by their ${cleanSrc}${total ? ` (${total} patients labeled)` : ''}`,
      rules,
    };
  }
  if (ls.method) {
    return { headline: `Labeling method: ${String(ls.method).replace(/[-_]/g, ' ')}`, rules: null };
  }
  return null;
}

function fmtDate(v) {
  if (!v) return '';
  try { return new Date(v).toLocaleString(); } catch { return String(v); }
}

// ── Sign-off bar ─────────────────────────────────────────────────────────
function SignOffBar({ artifactType, artifactId, signOff, canSign, onSigned }) {
  const [mode, setMode] = useState(null);       // null | 'concerns'
  const [note, setNote] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);

  const submit = async (status) => {
    if (status === 'concerns' && !note.trim()) { setMode('concerns'); return; }
    setSaving(true); setError(null);
    try {
      const res = await reviewAPI.signOff(artifactType, artifactId, status, status === 'concerns' ? note.trim() : null);
      onSigned(res);
      setMode(null); setNote('');
    } catch (e) {
      setError(e.response?.data?.detail || 'Could not save your decision.');
    } finally { setSaving(false); }
  };

  if (signOff) {
    const reasonable = signOff.status === 'reasonable';
    return (
      <div className={`mt-4 rounded-xl border p-3 ${reasonable ? 'border-emerald-200 bg-emerald-50' : 'border-amber-200 bg-amber-50'}`}>
        <div className="flex items-center gap-2 text-sm font-semibold">
          {reasonable
            ? <><CheckCircle2 className="w-4 h-4 text-emerald-600" /> <span className="text-emerald-800">Signed off as clinically reasonable</span></>
            : <><AlertCircle className="w-4 h-4 text-amber-600" /> <span className="text-amber-800">Flagged with concerns</span></>}
        </div>
        {signOff.note && <p className="mt-1 text-xs text-gray-700 whitespace-pre-wrap">“{signOff.note}”</p>}
        <p className="mt-1 text-[11px] text-gray-500">by {signOff.signed_by_name} · {fmtDate(signOff.signed_at)}</p>
        {canSign && (
          <button onClick={() => setMode('reconsider')} className="mt-2 text-xs text-purple-700 hover:underline">
            Change my decision
          </button>
        )}
        {mode === 'reconsider' && (
          <SignOffButtons saving={saving} onReasonable={() => submit('reasonable')} onConcerns={() => setMode('concerns')} />
        )}
        {mode === 'concerns' && (
          <ConcernBox note={note} setNote={setNote} saving={saving} onSubmit={() => submit('concerns')} onCancel={() => setMode(null)} />
        )}
        {error && <p className="mt-2 text-xs text-red-600">{error}</p>}
      </div>
    );
  }

  if (!canSign) {
    return <p className="mt-4 text-xs text-gray-500 italic">Awaiting a clinician’s sign-off.</p>;
  }

  return (
    <div className="mt-4">
      {mode !== 'concerns' ? (
        <SignOffButtons saving={saving} onReasonable={() => submit('reasonable')} onConcerns={() => setMode('concerns')} />
      ) : (
        <ConcernBox note={note} setNote={setNote} saving={saving} onSubmit={() => submit('concerns')} onCancel={() => setMode(null)} />
      )}
      {error && <p className="mt-2 text-xs text-red-600">{error}</p>}
    </div>
  );
}

function SignOffButtons({ saving, onReasonable, onConcerns }) {
  return (
    <div className="flex flex-wrap gap-2">
      <button onClick={onReasonable} disabled={saving}
        className="flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-600 text-white text-sm font-medium hover:bg-emerald-700 disabled:opacity-50">
        {saving ? <Loader2 className="w-4 h-4 animate-spin" /> : <CheckCircle2 className="w-4 h-4" />}
        Looks clinically reasonable
      </button>
      <button onClick={onConcerns} disabled={saving}
        className="flex items-center gap-2 px-4 py-2 rounded-lg bg-white border border-amber-300 text-amber-800 text-sm font-medium hover:bg-amber-50 disabled:opacity-50">
        <AlertCircle className="w-4 h-4" /> I have concerns
      </button>
    </div>
  );
}

function ConcernBox({ note, setNote, saving, onSubmit, onCancel }) {
  return (
    <div className="rounded-xl border border-amber-200 bg-amber-50 p-3">
      <label className="block text-xs font-medium text-amber-900 mb-1">What is your concern? (required)</label>
      <textarea value={note} onChange={(e) => setNote(e.target.value)} rows={3}
        placeholder="e.g. The model leans heavily on ANA titer, which can be unreliable in early disease…"
        className="w-full px-3 py-2 border border-amber-300 rounded-lg text-sm bg-white" />
      <div className="mt-2 flex gap-2">
        <button onClick={onSubmit} disabled={saving || !note.trim()}
          className="flex items-center gap-2 px-4 py-2 rounded-lg bg-amber-600 text-white text-sm font-medium hover:bg-amber-700 disabled:opacity-50">
          {saving ? <Loader2 className="w-4 h-4 animate-spin" /> : <AlertCircle className="w-4 h-4" />}
          Submit concern
        </button>
        <button onClick={onCancel} disabled={saving} className="px-4 py-2 rounded-lg bg-white border border-gray-300 text-gray-700 text-sm">Cancel</button>
      </div>
    </div>
  );
}

// ── A stage block in the "story of the run" ──────────────────────────────
function Stage({ icon: Icon, step, title, children, last, accent }) {
  const node = accent === 'emerald'
    ? { bg: 'bg-emerald-100', fg: 'text-emerald-700', step: 'text-emerald-600' }
    : { bg: 'bg-purple-100', fg: 'text-purple-700', step: 'text-purple-500' };
  return (
    <div className="flex gap-3">
      <div className="flex flex-col items-center">
        <div className={`w-8 h-8 rounded-full ${node.bg} flex items-center justify-center flex-shrink-0`}>
          <Icon className={`w-4 h-4 ${node.fg}`} />
        </div>
        {!last && <div className="w-px flex-1 bg-purple-100 my-1" />}
      </div>
      <div className={`flex-1 ${last ? 'pb-1' : 'pb-5'}`}>
        <div className={`text-[11px] font-semibold uppercase tracking-wide ${node.step}`}>{step}</div>
        <h4 className="text-sm font-bold text-gray-900 mb-1">{title}</h4>
        <div className="text-sm text-gray-700">{children}</div>
      </div>
    </div>
  );
}

// ── Open comments list (read-only here; researchers resolve elsewhere) ────
function OpenComments({ comments }) {
  if (!comments || comments.length === 0) return null;
  return (
    <div className="mt-3 rounded-xl border border-gray-200 bg-gray-50 p-3">
      <div className="flex items-center gap-1.5 text-xs font-semibold text-gray-700 mb-2">
        <MessageSquare className="w-3.5 h-3.5" /> {comments.length} open comment{comments.length === 1 ? '' : 's'}
      </div>
      {comments.map((c) => (
        <div key={c.id} className="text-xs text-gray-700 mb-1">
          <span className="font-medium">{c.author_name}</span>: {c.body}
        </div>
      ))}
    </div>
  );
}

// ── Model quality card ───────────────────────────────────────────────────
function ModelCard({ model, comments, canSign, onSigned }) {
  const [explain, setExplain] = useState(null);
  const [loading, setLoading] = useState(false);

  const loadExplain = async () => {
    if (explain || loading) return;
    setLoading(true);
    try { setExplain(await reviewAPI.explainModel(model.job_id)); }
    catch { setExplain({ summary: `“${model.model_name}” is ${model.auc_words}.`, top_features: [] }); }
    finally { setLoading(false); }
  };

  return (
    <div className="rounded-2xl border border-white/40 bg-white border border-gray-200 shadow-sm p-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="font-syne text-base font-bold text-gray-900">{model.model_name || model.job_id?.slice(0, 8)}</h3>
          <p className="text-xs text-gray-500">Trained by {model.trained_by} · {fmtDate(model.trained_at)}</p>
        </div>
        {model.test_auc != null && (
          <span className="text-xs text-gray-400" title="AUC: how well it separates patients who have the condition from those who don't">
            AUC {Number(model.test_auc).toFixed(3)}
          </span>
        )}
      </div>

      <div className="mt-3 rounded-xl bg-purple-50 border border-purple-100 p-3">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-purple-700 mb-1">
          <Sparkles className="w-3.5 h-3.5" /> What this means
        </div>
        <p className="text-sm text-gray-800">This model is <strong>{model.auc_words}</strong>.</p>
        {!explain && (
          <button onClick={loadExplain} disabled={loading}
            className="mt-2 text-xs text-purple-700 hover:underline flex items-center gap-1">
            {loading && <Loader2 className="w-3 h-3 animate-spin" />} Show the factors it relies on
          </button>
        )}
        {explain && (
          <div className="mt-2">
            <p className="text-sm text-gray-800">{explain.summary}</p>
            {explain.top_features?.length > 0 && (
              <div className="mt-2 flex flex-wrap gap-1.5">
                {explain.top_features.slice(0, 6).map((f) => (
                  <span key={f.feature} className="px-2 py-0.5 rounded bg-white border border-purple-200 text-xs text-purple-800">{f.feature}</span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      <OpenComments comments={comments} />
      <SignOffBar artifactType="trained_model" artifactId={model.job_id} signOff={model.sign_off} canSign={canSign} onSigned={onSigned} />
    </div>
  );
}

// ── The build trace: data → labeling → cleaning → LASSO (how a promoted
//    model was built). Rendered inside a promoted-model card. ───────────────
function AnalysisTrace({ lineage, showNumbers }) {
  const labeling = labelingInWords(lineage.labeling_summary);
  const fs = lineage.feature_selection_summary;
  const cleaning = cleaningDetails(lineage.preprocessing_steps);
  const labeledCount = lineage.labeling_summary?.params?.labeled_count;
  const repro = fs?.reproducibility;

  return (
    <div className="pl-1">
      {/* 1 · Data */}
      <Stage icon={Database} step="Step 1 · Data" title="Which data was used">
        <p>
          Dataset: <strong>{lineage.dataset_label || `batch ${String(lineage.batch_id).slice(0, 8)}`}</strong>
          {labeledCount ? <> · {labeledCount} patient{labeledCount === 1 ? '' : 's'}</> : null}.
        </p>
        {lineage.forked_from_batch_id && (
          <p className="text-xs text-gray-500 mt-1 flex items-center gap-1">
            <GitFork className="w-3 h-3" /> Forked from {lineage.forked_from_label || `batch ${String(lineage.forked_from_batch_id).slice(0, 8)}`}.
          </p>
        )}
        {showNumbers && <p className="text-[11px] text-gray-400 mt-1 font-mono">batch {lineage.batch_id}</p>}
      </Stage>

          {/* 2 · Labeling */}
          <Stage icon={Tag} step="Step 2 · Labeling" title="How patients were grouped">
            {labeling ? (
              <>
                <p>{labeling.headline}.</p>
                {labeling.rules && (
                  <ul className="mt-1.5 space-y-1">
                    {labeling.rules.map((r, i) => (
                      <li key={i} className="text-xs bg-gray-50 border border-gray-200 rounded px-2 py-1 flex items-center justify-between gap-2">
                        <span>
                          <span className="font-mono">{r.condition || r.expr || `${r.min ?? ''}–${r.max ?? ''}`}</span>
                          {' → '}<strong>{r.label || r.class || r.name}</strong>
                          {r.description ? <span className="text-gray-500"> ({r.description})</span> : null}
                        </span>
                        {r.matches != null && <span className="text-gray-500 flex-shrink-0">{r.matches} patient{r.matches === 1 ? '' : 's'}</span>}
                      </li>
                    ))}
                  </ul>
                )}
              </>
            ) : <p className="text-gray-500">No labeling details recorded for this analysis.</p>}
            {lineage.batch_id && (
              <div className="mt-3">
                <CommentThread artifactType="labeling_ruleset" artifactId={lineage.batch_id} label="Labeling" />
              </div>
            )}
          </Stage>

          {/* 3 · Cleaning */}
          <Stage icon={FlaskConical} step="Step 3 · Cleaning" title="How the data was cleaned">
            {cleaning.length > 0 ? (
              <>
                <div className="flex flex-wrap gap-1.5">
                  {cleaning.map((c, i) => (
                    <span key={i} className="px-2 py-0.5 rounded-full bg-emerald-50 border border-emerald-200 text-xs text-emerald-800">{c.title}</span>
                  ))}
                </div>
                {showNumbers && (
                  <ul className="mt-2 space-y-1.5">
                    {cleaning.map((c, i) => (
                      <li key={i} className="text-xs text-gray-600"><strong className="text-gray-800">{c.title}:</strong> {c.detail}</li>
                    ))}
                  </ul>
                )}
              </>
            ) : <p className="text-gray-500">No cleaning steps recorded.</p>}
          </Stage>

          {/* 4 · Feature selection (LASSO) */}
          <Stage icon={Filter} step="Step 4 · Feature selection" title="Which measurements the model may use" last>
            {fs ? (
              <>
                <p>{lassoInWords(fs)}</p>
                {fs.selected_features?.length > 0 && (
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {fs.selected_features.map((f) => (
                      <span key={f} className="px-2 py-0.5 rounded bg-purple-50 border border-purple-200 text-xs text-purple-800">{f}</span>
                    ))}
                  </div>
                )}
                {fs.encoded_categoricals?.length > 0 && (
                  <p className="mt-1.5 text-xs text-gray-500">Category variables included: {fs.encoded_categoricals.join(', ')}.</p>
                )}
                {showNumbers ? (
                  <div className="mt-2 text-xs text-gray-600 space-y-1">
                    <p><strong className="text-gray-800">Method:</strong> LASSO (L1-penalised logistic regression){fs.alpha_used != null ? <> · strength α = {Number(fs.alpha_used).toPrecision(2)}</> : null}{fs.analysis_type ? <> · {fs.analysis_type === 'auto' ? 'auto-detected' : fs.analysis_type} mode</> : null}.</p>
                    <p><strong className="text-gray-800">Kept:</strong> {fs.n_features_selected ?? '—'} of {fs.n_features_input ?? '—'} candidate features.</p>
                    {repro && <p className="text-gray-400">Reproducible: seed {repro.random_state}{repro.sklearn_version ? ` · scikit-learn ${repro.sklearn_version}` : ''}.</p>}
                  </div>
                ) : (
                  <p className="mt-1.5 text-[11px] text-gray-400">LASSO — a standard statistical method for keeping only the measurements that independently help the prediction.</p>
                )}
              </>
            ) : <p className="text-gray-500">No feature selection recorded for this analysis yet.</p>}
          </Stage>

    </div>
  );
}

// ── Small helpers for the compact view ───────────────────────────────────
const truncate = (s, n) => (s && s.length > n ? s.slice(0, n - 1) + '…' : s || '');
const prettyFeature = (f) => String(f).replace(/^(lab_results_|demographics_|clinical_|labs_)/, '').replace(/_/g, ' ');

function labelingSub(ls) {
  const w = labelingInWords(ls);
  if (!w) return 'Not recorded';
  const n = Array.isArray(w.rules) ? w.rules.length : null;
  const p = ls?.params || {};
  const src = p.sourceColumn || p.source_column || p.column;
  const cleanSrc = src ? String(src).replace(/[._]/g, ' ').trim() : null;
  if (cleanSrc && n) return `By ${cleanSrc} · ${n} groups`;
  if (n) return `${n} groups`;
  return 'Grouped';
}

const statusOf = (m) => (!m.sign_off ? 'needs' : m.sign_off.status === 'concerns' ? 'concerns' : 'signed');
const STATUS_META = {
  needs:    { label: 'Needs review', cls: 'bg-purple-50 text-purple-700 border-purple-200', dot: '#7C3AED' },
  signed:   { label: 'Signed off',   cls: 'bg-emerald-50 text-emerald-700 border-emerald-200', dot: '#10B981' },
  concerns: { label: 'Concerns',     cls: 'bg-amber-50 text-amber-700 border-amber-200', dot: '#F59E0B' },
};

// ── Compact horizontal "how it was built" step strip ─────────────────────
function HorizontalSteps({ lineage, modelName }) {
  const has = !!lineage;
  const fs = lineage?.feature_selection_summary;
  const labeledCount = lineage?.labeling_summary?.params?.labeled_count;
  const cleaning = cleaningDetails(lineage?.preprocessing_steps);
  const steps = [
    { icon: Database, label: 'Data', sub: has ? `${truncate(lineage.dataset_label, 18) || 'Patient records'}${labeledCount ? ` · ${labeledCount} pts` : ''}` : '—' },
    { icon: Users, label: 'Patient Groups', sub: has ? labelingSub(lineage.labeling_summary) : '—' },
    { icon: FlaskConical, label: 'Cleaning', sub: has ? (cleaning.length ? `${cleaning.length} step${cleaning.length === 1 ? '' : 's'}` : 'None') : '—' },
    { icon: Filter, label: 'Feature Selection', sub: has && fs ? `LASSO · ${fs.n_features_selected ?? '—'}/${fs.n_features_input ?? '—'}` : (has ? 'LASSO' : '—') },
    { icon: Cpu, label: 'Model', sub: truncate(modelName, 16) || '—' },
  ];
  return (
    <div className="flex items-start gap-1 overflow-x-auto pb-1">
      {steps.map((s, i) => (
        <div key={i} className="flex items-center gap-1 flex-shrink-0">
          <div className={`flex items-start gap-2 ${!has ? 'opacity-50' : ''}`} style={{ minWidth: 118 }}>
            <div className="w-8 h-8 rounded-full bg-purple-50 border border-purple-100 flex items-center justify-center flex-shrink-0">
              <s.icon className="w-4 h-4 text-purple-600" />
            </div>
            <div className="min-w-0">
              <div className="text-[11px] font-semibold text-gray-800 leading-tight">{i + 1}. {s.label}</div>
              <div className="text-[10px] text-gray-500 leading-tight truncate" style={{ maxWidth: 100 }}>{s.sub}</div>
            </div>
          </div>
          {i < steps.length - 1 && <ChevronRight className="w-4 h-4 text-gray-300 flex-shrink-0 mt-1" />}
        </div>
      ))}
    </div>
  );
}

function GlanceStat({ icon: Icon, label, value }) {
  return (
    <div>
      <div className="flex items-center gap-1 text-[10px] text-gray-500 uppercase tracking-wide"><Icon className="w-3 h-3" /> {label}</div>
      <div className="text-sm font-bold text-gray-800">{value}</div>
    </div>
  );
}

// ── AUC gauge: a small ring showing where the AUC sits on the 0.5–1.0
//    useful range. Purely a visualisation of the number, no judgement. ──────
function AUCGauge({ auc, size = 48, stroke = 4 }) {
  const r = (size - stroke) / 2;
  const circ = 2 * Math.PI * r;
  const frac = auc == null ? 0 : Math.max(0, Math.min(1, (auc - 0.5) / 0.5));
  return (
    <div className="relative flex-shrink-0" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#EEF0F4" strokeWidth={stroke} />
        {auc != null && (
          <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="url(#rvAucGrad)" strokeWidth={stroke}
            strokeLinecap="round" strokeDasharray={`${circ * frac} ${circ}`} />
        )}
        <defs>
          <linearGradient id="rvAucGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#A855F7" />
            <stop offset="100%" stopColor="#6D28D9" />
          </linearGradient>
        </defs>
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="font-display font-extrabold text-gray-800 leading-none" style={{ fontSize: size * 0.24 }}>
          {auc != null ? auc.toFixed(2) : '—'}
        </span>
        <span className="text-[7px] font-semibold text-gray-400 tracking-wider leading-none mt-0.5">AUC</span>
      </div>
    </div>
  );
}

function SectionHeader({ icon: Icon, title, action }) {
  return (
    <div className="flex items-center justify-between gap-2 mb-2.5">
      <div className="flex items-center gap-2">
        <span className="w-6 h-6 rounded-lg bg-purple-50 border border-purple-100 flex items-center justify-center flex-shrink-0">
          <Icon className="w-3.5 h-3.5 text-purple-600" />
        </span>
        <h4 className="text-sm font-bold text-gray-900 tracking-tight">{title}</h4>
      </div>
      {action}
    </div>
  );
}

const prettyTarget = (t) => (t ? String(t).replace(/^labels_/, '').replace(/_/g, ' ') : null);
const PCT_METRICS = new Set(['Accuracy', 'Precision', 'Recall', 'F1 score', 'Specificity']);
const fmtMetric = (label, v) => (v == null ? '—' : PCT_METRICS.has(label) ? `${Math.round(v * 100)}%` : Number(v).toFixed(3));

// The headline sentence — facts only. The platform states the measured
// numbers; it does not judge the model "good / fair / bad" (that's the
// clinician's call, not the platform's).
function glanceSentence(model) {
  const tr = model.training_report || {};
  const auc = model.test_auc;
  const acc = tr.metrics?.['Accuracy'];
  const name = model.model_name;
  const nTest = model.ml_prep?.test_samples ?? tr.n_patients;
  if (auc == null) {
    return <>This model has not been tested on held-out patients yet, so no accuracy figures are available.</>;
  }
  return <>In testing, <strong>{name}</strong> reached an <strong>AUC of {Number(auc).toFixed(3)}</strong>{acc != null ? <>, and placed a patient in the correct group <strong>{Math.round(acc * 100)}%</strong> of the time</> : null}{nTest != null ? <>, measured on <strong>{nTest}</strong> held-out patients</> : null}.</>;
}

// ── Cohort class-balance bar — the one data preview a clinician can relate
//    to (how many patients fall in each outcome group). ─────────────────────
const CLASS_COLORS = ['#C4B5FD', '#8B5CF6', '#6D28D9', '#4C1D95', '#A855F7', '#DDD6FE'];
function ClassBalanceBar({ dist }) {
  if (!dist || !Object.keys(dist).length) return null;
  const entries = Object.entries(dist).sort((a, b) => Number(a[0]) - Number(b[0]));
  const total = entries.reduce((s, [, v]) => s + Number(v), 0) || 1;
  return (
    <div>
      <div className="text-[11px] text-gray-500 mb-1">Outcome groups in the data · {total} patients</div>
      <div className="flex h-6 rounded-lg overflow-hidden border border-gray-200">
        {entries.map(([k, v], i) => (
          <div key={k} title={`Group ${k}: ${v} patients`} style={{ width: `${(v / total) * 100}%`, background: CLASS_COLORS[i % CLASS_COLORS.length] }}
            className="flex items-center justify-center">
            {v / total > 0.1 && <span className="text-[10px] font-semibold text-white">{v}</span>}
          </div>
        ))}
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-0.5 mt-1">
        {entries.map(([k, v], i) => (
          <span key={k} className="flex items-center gap-1 text-[10px] text-gray-600">
            <span className="w-2 h-2 rounded-sm" style={{ background: CLASS_COLORS[i % CLASS_COLORS.length] }} /> Group {k}: {v}
          </span>
        ))}
      </div>
    </div>
  );
}

// ── Source-data integrity (batch-freezing Phase 1) — factual, no judgement ──
function DataIntegrityNote({ integrity }) {
  if (!integrity || !integrity.status) return null;
  const s = integrity.status;
  const fmt = (n) => (n == null ? '?' : n);
  let tone, dot, text;
  if (s === 'verified') {
    tone = 'text-emerald-700 bg-emerald-50 border-emerald-200'; dot = 'bg-emerald-500';
    text = 'Source data unchanged since training — this model is reproducible from the live batch.';
  } else if (s === 'monitoring') {
    tone = 'text-sky-700 bg-sky-50 border-sky-200'; dot = 'bg-sky-500';
    text = 'Source data unchanged since integrity monitoring began for this batch.';
  } else if (s === 'drifted') {
    tone = 'text-amber-800 bg-amber-50 border-amber-200'; dot = 'bg-amber-500';
    const d = integrity.change === 'rows_added' ? `grew from ${fmt(integrity.trained_rows)} to ${fmt(integrity.current_rows)} rows`
      : integrity.change === 'rows_removed' ? `shrank from ${fmt(integrity.trained_rows)} to ${fmt(integrity.current_rows)} rows`
      : 'was edited after training';
    text = `Source data has changed since training (${d}). Scoring uses the model's frozen training data, so results are stable, but the model can no longer be reproduced from the live batch.`;
  } else {
    tone = 'text-gray-600 bg-gray-50 border-gray-200'; dot = 'bg-gray-400';
    text = 'Source-data integrity was not recorded at training time (predates integrity tracking). Scoring uses the model’s frozen training data.';
  }
  return (
    <div className={`mt-3 flex items-start gap-2 rounded-lg border px-2.5 py-2 text-[11px] leading-snug ${tone}`}>
      <span className={`mt-1 h-2 w-2 shrink-0 rounded-full ${dot}`} />
      <span>{text}</span>
    </div>
  );
}

// ── "The data it learned from" — dataset, split, cohort balance, columns ──
function DataSection({ data, prep, integrity }) {
  const cols = (data?.columns?.length ? data.columns : prep?.feature_names) || [];
  const target = prettyTarget(data?.target_column || prep?.target_column);
  const total = prep?.total_samples ?? data?.n_patients;
  return (
    <>
      <SectionHeader icon={Database} title="The data it learned from" />
      <p className="text-sm text-gray-700">
        {data?.dataset_label ? <><strong>{data.dataset_label}</strong> · </> : null}
        {total != null ? <><strong>{total}</strong> patients</> : 'Patient dataset'}
        {prep?.train_samples != null ? <> ({prep.train_samples} used to train, {prep.test_samples} held out to test)</> : null}
        {target ? <> · predicts <strong>{target}</strong></> : null}.
      </p>
      {prep?.class_distribution && <div className="mt-3"><ClassBalanceBar dist={prep.class_distribution} /></div>}
      {cols.length > 0 && (
        <div className="mt-3">
          <div className="text-[11px] text-gray-500 mb-1">
            Measurements fed into the model ({cols.length}{prep?.n_features_original ? ` of ${prep.n_features_original} collected` : ''})
          </div>
          <div className="flex flex-wrap gap-1.5">
            {cols.map((c) => (
              <span key={c} title={c} className="px-2 py-0.5 rounded bg-white border border-gray-200 text-[11px] text-gray-700">{prettyFeature(c)}</span>
            ))}
          </div>
        </div>
      )}
      {data?.batch_id && <p className="mt-2 text-[10px] text-gray-400 font-mono">batch {data.batch_id}</p>}
      <DataIntegrityNote integrity={integrity} />
    </>
  );
}

// ── "Data preparation" — the ML-prep config (split, LASSO, scaling) ───────
function MlPrepBlock({ prep }) {
  if (!prep || !prep.found) return null;
  const rows = [];
  rows.push(['Feature selection', prep.use_lasso
    ? `LASSO (α ${prep.lasso_alpha ?? '—'}) narrowed ${prep.n_features_original ?? '?'} measurements down to ${prep.n_features ?? '?'}`
    : `All ${prep.n_features_original ?? prep.n_features ?? '?'} measurements kept (no LASSO)`]);
  if (prep.scaling_strategy)
    rows.push(['Scaling', prep.scaling_strategy === 'standard' ? 'Standardized to z-scores' : String(prep.scaling_strategy)]);
  rows.push(['Preprocessing', prep.skip_preprocessing ? 'Skipped' : 'Applied (cleaning + missing-value handling)']);
  if (prep.test_size != null)
    rows.push(['Train / test split', `${prep.train_samples ?? '?'} to train · ${prep.test_samples ?? '?'} held out (${Math.round(prep.test_size * 100)}% test · seed ${prep.random_state ?? '—'})`]);
  if (prep.min_events_per_patient != null)
    rows.push(['Inclusion', `Patients with at least ${prep.min_events_per_patient} record${prep.min_events_per_patient === 1 ? '' : 's'}`]);
  return (
    <div className="rounded-xl border border-gray-200 bg-gray-50/60 p-3">
      <div className="flex items-center gap-1.5 text-xs font-bold text-gray-800 mb-2">
        <FlaskConical className="w-3.5 h-3.5 text-purple-600" /> Data preparation
      </div>
      <dl className="space-y-1.5">
        {rows.map(([k, v]) => (
          <div key={k} className="flex gap-2 text-xs">
            <dt className="text-gray-500 w-36 flex-shrink-0">{k}</dt>
            <dd className="text-gray-800">{v}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

// ── "Training run report" — the researcher's run: tuning, validation,
//    the settings it landed on, and every test metric. ─────────────────────
function TrainingReportBlock({ report }) {
  const [showSettings, setShowSettings] = useState(false);
  if (!report) return null;
  const metrics = report.metrics || {};
  const bp = report.best_params || {};
  const hasMetrics = Object.keys(metrics).length > 0;
  const hasSettings = Object.keys(bp).length > 0;
  if (!hasMetrics && !hasSettings && !report.cv_folds && !report.n_trials && !report.is_ensemble) return null;
  return (
    <div className="mt-3 rounded-xl border border-gray-200 bg-gray-50/60 p-3">
      <div className="flex items-center gap-1.5 text-xs font-bold text-gray-800 mb-2">
        <BarChart3 className="w-3.5 h-3.5 text-purple-600" /> Training run report
      </div>
      <p className="text-xs text-gray-600">
        {report.is_ensemble
          ? <>An <strong>ensemble</strong> that blends {report.n_base_models || 'several'} base models into one score.</>
          : <><strong>{report.algorithm}</strong>, tuned over <strong>{report.n_trials ?? '—'}</strong> trial{report.n_trials === 1 ? '' : 's'} and checked with <strong>{report.cv_folds ?? '—'}-fold</strong> cross-validation</>}
        {report.n_patients != null ? <>, trained on <strong>{report.n_patients}</strong> patients</> : null}
        {report.use_selected_features ? <>, using the LASSO-selected measurements</> : null}.
      </p>
      {hasMetrics && (
        <div className="mt-2.5 grid grid-cols-3 sm:grid-cols-6 gap-1.5">
          {Object.entries(metrics).map(([k, v]) => {
            const frac = k === 'Brier score' ? Math.max(0, 1 - Number(v)) : (PCT_METRICS.has(k) ? Number(v) : Math.max(0, Math.min(1, (Number(v) - 0.5) / 0.5)));
            return (
              <div key={k} className="relative rounded-lg bg-white border border-gray-200 px-2 pt-2 pb-1.5 text-center overflow-hidden rv-shadow">
                <div className="text-[9px] text-gray-500 uppercase tracking-tight leading-tight">{k}</div>
                <div className="text-sm font-extrabold text-gray-800 font-display leading-tight">{fmtMetric(k, v)}</div>
                <div className="mt-1 h-1 rounded-full bg-gray-100 overflow-hidden">
                  <div className="h-full rounded-full" style={{ width: `${Math.round(frac * 100)}%`, background: 'linear-gradient(90deg,#A855F7,#6D28D9)' }} />
                </div>
              </div>
            );
          })}
        </div>
      )}
      {hasSettings && (
        <div className="mt-2">
          <button onClick={() => setShowSettings((v) => !v)} className="text-[11px] font-medium text-purple-700 hover:underline">
            {showSettings ? 'Hide model settings' : 'Show the exact model settings'}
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

// ── One model as an accordion row (collapsed by default; rich when open) ──
function ModelRow({ model, comments, canSign, onSigned, open, onToggle }) {
  const navigate = useNavigate();
  const [showDetails, setShowDetails] = useState(false);
  const [showNumbers, setShowNumbers] = useState(false);
  const [explain, setExplain] = useState(null);
  const [loadingExplain, setLoadingExplain] = useState(false);
  const [copied, setCopied] = useState(false);

  // Shareable deep link to this exact model, so a clinician can send a colleague
  // "this model" rather than just "the review page".
  const copyLink = async () => {
    const url = `${window.location.origin}/review?model=${model.job_id}`;
    try { await navigator.clipboard.writeText(url); } catch { /* clipboard blocked */ }
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  const status = statusOf(model);
  const meta = STATUS_META[status];
  const report = model.training_report || null;
  const fs = model.lineage?.feature_selection_summary;
  // Prefer the model's own recorded features (works for every model), then
  // fall back to the LASSO-selected list from lineage.
  const features = (report?.feature_names?.length ? report.feature_names : fs?.selected_features) || [];
  const hasReport = !!(report && (Object.keys(report.metrics || {}).length || report.best_params || report.cv_folds || report.n_trials || report.is_ensemble));

  const loadExplain = async () => {
    if (explain || loadingExplain) return;
    setLoadingExplain(true);
    try { setExplain(await reviewAPI.explainModel(model.job_id)); }
    catch { setExplain({ summary: `“${model.model_name}” is ${model.auc_words}.`, top_features: [] }); }
    finally { setLoadingExplain(false); }
  };

  return (
    <div id={`model-${model.job_id}`} className={`relative rounded-2xl border bg-white overflow-hidden rv-transition rv-shadow scroll-mt-24 ${open ? 'border-purple-200 rv-shadow-open' : 'border-gray-200/80 rv-shadow-hover'}`}>
      {/* status accent bar on the left edge */}
      <span className="absolute left-0 top-0 bottom-0 w-1" style={{ background: meta.dot, opacity: open ? 1 : 0.65 }} />

      {/* collapsed header — always visible */}
      <button onClick={onToggle} className="w-full flex items-center gap-3.5 p-4 pl-5 text-left group">
        <div className="w-11 h-11 rounded-xl flex items-center justify-center flex-shrink-0 shadow-sm"
          style={{ background: 'linear-gradient(135deg, #8B5CF6 0%, #6D28D9 100%)' }}>
          <Cpu className="w-5 h-5 text-white" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2 flex-wrap">
            <h3 className="font-display text-[15px] font-bold text-gray-900 tracking-tight">{model.model_name}</h3>
            <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-purple-50 text-purple-700 border border-purple-200">In clinical use</span>
          </div>
          <p className="text-xs text-gray-500 mt-0.5 truncate">Trained by {model.trained_by} · {fmtDate(model.trained_at)}</p>
        </div>
        <AUCGauge auc={model.test_auc != null ? Number(model.test_auc) : null} size={44} />
        <span className={`text-[11px] font-semibold px-2.5 py-1 rounded-full border flex items-center gap-1.5 flex-shrink-0 ${meta.cls}`}>
          <span className="w-1.5 h-1.5 rounded-full" style={{ background: meta.dot }} /> {meta.label}
        </span>
        <ChevronRight className="w-5 h-5 text-gray-400 flex-shrink-0 transition-transform duration-200 group-hover:text-gray-600"
          style={{ transform: open ? 'rotate(90deg)' : 'none' }} />
      </button>

      {/* expanded detail — only when open; each section divided by a line */}
      {open && (
        <div className="px-4 pl-5 pb-4 animate-reveal">
          {/* Share this model */}
          <div className="flex items-center justify-end mb-2">
            <button onClick={copyLink} title="Copy a shareable link to this model"
              className="inline-flex items-center gap-1.5 text-[11px] font-medium text-gray-500 hover:text-purple-700 border border-gray-200 hover:border-purple-200 rounded-lg px-2 py-1 transition-colors bg-white">
              {copied
                ? <><Check className="w-3 h-3 text-emerald-600" /> Link copied</>
                : <><Link2 className="w-3 h-3" /> Copy link to this model</>}
            </button>
          </div>
          {/* At a glance — calm summary panel */}
          <div className="rounded-2xl p-4 flex flex-col md:flex-row md:items-center gap-4 border border-gray-100 bg-gray-50/50">
            <div className="flex items-center gap-3.5 flex-1">
              <AUCGauge auc={model.test_auc != null ? Number(model.test_auc) : null} size={54} stroke={5} />
              <div>
                <div className="text-[10px] font-semibold text-gray-400 uppercase tracking-wide">At a glance</div>
                <p className="text-sm text-gray-700 mt-0.5 leading-relaxed">{glanceSentence(model)}</p>
              </div>
            </div>
            <div className="flex gap-5 md:border-l md:border-gray-200 md:pl-5 flex-shrink-0">
              <GlanceStat icon={Users} label="Measurements" value={features.length ? `${features.length}` : '—'} />
              <GlanceStat icon={Calendar} label="Patients" value={report?.n_patients ?? model.ml_prep?.total_samples ?? model.data_used?.n_patients ?? '—'} />
            </div>
          </div>

          {/* Try it on a real patient */}
          <button
            onClick={() => navigate(`/explainability?model=${model.job_id}`)}
            className="mt-3 w-full flex items-center justify-between gap-2 px-4 py-2.5 rounded-xl border border-purple-200 bg-purple-50/60 hover:bg-purple-50 text-sm font-semibold text-purple-800 rv-transition group">
            <span className="flex items-center gap-2"><Stethoscope className="w-4 h-4" /> Explain a patient with this model</span>
            <ChevronRight className="w-4 h-4 transition-transform group-hover:translate-x-0.5" />
          </button>

          {/* What it relies on */}
          <section className="pt-4 mt-4 border-t border-gray-100">
            <SectionHeader icon={Sparkles} title="What it relies on" action={!explain && (
              <button onClick={loadExplain} disabled={loadingExplain} className="text-xs font-medium text-purple-700 hover:underline flex items-center gap-1">
                {loadingExplain && <Loader2 className="w-3 h-3 animate-spin" />} Show all factors
              </button>
            )} />
            {features.length > 0 ? (
              <div className="flex flex-wrap gap-1.5">
                {(explain ? features : features.slice(0, 6)).map((f) => (
                  <span key={f} title={f} className="px-2.5 py-1 rounded-lg bg-white border border-gray-200 text-xs text-gray-700 rv-shadow">{prettyFeature(f)}</span>
                ))}
                {!explain && features.length > 6 && <span className="px-2.5 py-1 text-xs text-gray-500">+{features.length - 6} more</span>}
              </div>
            ) : (
              <p className="text-xs text-gray-500">Click “Show all factors” to see what this model relies on.</p>
            )}
            {explain && <p className="mt-2 text-xs text-gray-600">{explain.summary}</p>}
          </section>

          {/* The data it learned from */}
          <section className="pt-4 mt-4 border-t border-gray-100">
            <DataSection data={model.data_used} prep={model.ml_prep} integrity={model.data_integrity} />
          </section>

          {/* How it was built */}
          <section className="pt-4 mt-4 border-t border-gray-100">
            <SectionHeader icon={Filter} title="How it was built" action={model.lineage && (
              <button onClick={() => setShowDetails((v) => !v)} className="text-xs font-medium text-purple-700 hover:underline">
                {showDetails ? 'Hide step details' : 'Show step details'}
              </button>
            )} />

            <MlPrepBlock prep={model.ml_prep} />

            {model.lineage && (
              <div className="mt-3">
                <HorizontalSteps lineage={model.lineage} modelName={model.model_name} />
                {showDetails && (
                  <div className="mt-3 pt-3 border-t border-gray-100">
                    <div className="flex justify-end mb-2">
                      <button onClick={() => setShowNumbers((v) => !v)} className="text-[11px] font-medium text-purple-700 hover:underline">
                        {showNumbers ? 'Hide the numbers' : 'Show the numbers'}
                      </button>
                    </div>
                    <AnalysisTrace lineage={model.lineage} showNumbers={showNumbers} />
                  </div>
                )}
              </div>
            )}

            <TrainingReportBlock report={report} />

            {!model.lineage && (model.ml_prep?.found || hasReport) && (
              <p className="mt-3 text-xs text-gray-500 flex items-start gap-1.5 bg-amber-50/60 border border-amber-100 rounded-lg p-2.5">
                <Info className="w-3.5 h-3.5 flex-shrink-0 mt-px text-amber-500" />
                <span>The step-by-step trace — <strong>patient grouping</strong>, <strong>cleaning steps</strong>, and <strong>feature selection</strong> — wasn’t recorded for this model, so it can’t be shown here. The settings above are what we have. To capture the full trace, the researcher can re-run this dataset through the ML-prep workflow.</span>
              </p>
            )}

            {!model.ml_prep?.found && !model.lineage && !hasReport && (
              <p className="text-xs text-gray-400 flex items-start gap-1.5"><Info className="w-3.5 h-3.5 flex-shrink-0 mt-px" /> The build details weren’t recorded for this model.</p>
            )}
          </section>

          {comments?.length > 0 && (
            <section className="pt-4 mt-4 border-t border-gray-100">
              <OpenComments comments={comments} />
            </section>
          )}

          {/* Your decision */}
          <section className="pt-4 mt-4 border-t border-gray-100">
            <div className="rounded-xl bg-amber-50/60 border border-amber-100 p-4">
              <div className="flex items-center gap-2 mb-1">
                <ShieldCheck className="w-4 h-4 text-amber-600" />
                <h4 className="text-sm font-bold text-gray-900">Your decision</h4>
              </div>
              <p className="text-xs text-gray-600 mb-1">Confirm whether this model is clinically reasonable for use. Your decision is recorded with your name and timestamp.</p>
              <SignOffBar artifactType="trained_model" artifactId={model.job_id} signOff={model.sign_off} canSign={canSign} onSigned={onSigned} />
            </div>
          </section>
        </div>
      )}
    </div>
  );
}

// ── Page ─────────────────────────────────────────────────────────────────
export default function ClinicalReviewPage() {
  const [user] = useState(() => { try { return JSON.parse(localStorage.getItem('user') || '{}'); } catch { return {}; } });
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [tab, setTab] = useState('needs');       // needs | signed | concerns | all
  const [sort, setSort] = useState('smart');     // smart | latest | auc | name
  const [researcher, setResearcher] = useState('all');
  const [params, setSearchParams] = useSearchParams();
  // Deep-link: /review?model=<job_id> opens straight to that model's full
  // data→model trace (used by the "see the full trace" link on Explain).
  const [openId, setOpenId] = useState(() => params.get('model') || null);

  const isClinician = user?.role === 'clinician';

  useEffect(() => {
    (async () => {
      setLoading(true); setError(null);
      try { setSummary(await reviewAPI.getSummary()); }
      catch (e) { setError(e.response?.data?.detail || 'Could not load the review queue.'); }
      finally { setLoading(false); }
    })();
  }, []);

  // If arriving with ?model=, make sure that model is visible (any tab) and
  // scroll it into view once the queue has loaded.
  useEffect(() => {
    const wanted = params.get('model');
    if (!wanted || !summary) return;
    setTab('all');
    const t = setTimeout(() => {
      document.getElementById(`model-${wanted}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 150);
    return () => clearTimeout(t);
  }, [summary]); // eslint-disable-line

  const commentsFor = (id) => summary?.open_comments_by_artifact?.[`trained_model:${id}`] || [];
  const updateSignOff = (jobId, so) => setSummary((s) => ({
    ...s, promoted_models: (s.promoted_models || []).map((m) => m.job_id === jobId ? { ...m, sign_off: so } : m),
  }));

  // Clinicians only review PROMOTED models — the ones in clinical use.
  const promoted = summary?.promoted_models || [];
  const counts = {
    needs: promoted.filter((m) => statusOf(m) === 'needs').length,
    signed: promoted.filter((m) => statusOf(m) === 'signed').length,
    concerns: promoted.filter((m) => statusOf(m) === 'concerns').length,
    all: promoted.length,
  };
  const researchers = Array.from(new Set(promoted.map((m) => m.trained_by).filter(Boolean)));

  // Filter → researcher → sort. Default is a status queue, smartest-first.
  let list = promoted.filter((m) => (tab === 'all' ? true : statusOf(m) === tab));
  if (researcher !== 'all') list = list.filter((m) => m.trained_by === researcher);
  const tOf = (m) => new Date(m.promoted_at || m.trained_at || 0).getTime();
  const rank = (m) => {
    const s = statusOf(m);
    if (s === 'concerns') return 0;
    if (s === 'needs' && m.test_auc != null && m.test_auc >= 0.99) return 1;  // suspicious — look first
    if (s === 'needs') return 2;
    return 3;
  };
  list = [...list].sort((a, b) => {
    if (sort === 'latest') return tOf(b) - tOf(a);
    if (sort === 'auc') return (b.test_auc ?? -1) - (a.test_auc ?? -1);
    if (sort === 'name') return String(a.model_name).localeCompare(String(b.model_name));
    return rank(a) - rank(b) || tOf(b) - tOf(a);  // smart
  });

  const TABS = [
    { key: 'needs', label: 'Needs review', n: counts.needs },
    { key: 'signed', label: 'Signed off', n: counts.signed },
    { key: 'concerns', label: 'Concerns', n: counts.concerns },
    { key: 'all', label: 'All', n: counts.all },
  ];

  return (
    <DashboardLayout>
      <div className="px-6 lg:px-8 py-6 w-full min-h-screen" style={{ zoom: 0.78, background: '#FAFBFC' }}>

        {/* Hero */}
        <div className="rounded-2xl p-6 mb-5 relative overflow-hidden"
          style={{ background: 'linear-gradient(120deg, #F5F3FF 0%, #FFFFFF 62%)', border: '1px solid #EDE9FE' }}>
          <div className="flex items-start justify-between gap-6 flex-wrap">
            <div className="flex items-start gap-4">
              <div className="w-14 h-14 rounded-2xl bg-purple-600 flex items-center justify-center flex-shrink-0 shadow-sm">
                <Stethoscope className="w-7 h-7 text-white" />
              </div>
              <div>
                <h1 className="font-display text-2xl font-extrabold text-[#1E1B4B]">Clinical Review</h1>
                <p className="text-sm text-gray-600 mt-1 max-w-xl">
                  Review the AI models before they are trusted to score real patients.
                  Explore how each model works, and confirm it is clinically reasonable.
                </p>
              </div>
            </div>
            <div className="rounded-xl bg-white/70 border border-purple-100 p-3 flex items-start gap-2 max-w-xs">
              <Info className="w-4 h-4 text-purple-600 flex-shrink-0 mt-0.5" />
              <div>
                <div className="text-xs font-bold text-gray-900">Your role</div>
                <p className="text-[11px] text-gray-600 mt-0.5">
                  {isClinician
                    ? 'Make sure each model’s results are sensible, based on your clinical knowledge.'
                    : 'You can read everything here; sign-off is recorded by clinicians.'}
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Section header + controls */}
        <div className="flex items-end justify-between gap-3 flex-wrap mb-3">
          <div>
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-gray-500" />
              <h2 className="font-display text-lg font-bold text-gray-900">Promoted models</h2>
            </div>
            <p className="text-xs text-gray-500 mt-0.5">Models the research team promoted — review and sign off before they are used for patient scoring.</p>
          </div>
          <div className="flex items-center gap-2">
            {researchers.length > 1 && (
              <select value={researcher} onChange={(e) => setResearcher(e.target.value)}
                className="text-xs border border-gray-300 rounded-lg px-2.5 py-1.5 bg-white text-gray-700">
                <option value="all">All researchers</option>
                {researchers.map((r) => <option key={r} value={r}>{r}</option>)}
              </select>
            )}
            <div className="flex items-center gap-1.5 text-xs border border-gray-300 rounded-lg px-2.5 py-1.5 bg-white">
              <ArrowUpDown className="w-3.5 h-3.5 text-gray-400" />
              <select value={sort} onChange={(e) => setSort(e.target.value)} className="bg-transparent text-gray-700 outline-none">
                <option value="smart">Needs attention first</option>
                <option value="latest">Latest</option>
                <option value="auc">Highest accuracy</option>
                <option value="name">Name</option>
              </select>
            </div>
          </div>
        </div>

        {/* Status tabs */}
        <div className="flex items-center gap-1 border-b border-gray-200 mb-4 overflow-x-auto">
          {TABS.map((t) => (
            <button key={t.key} onClick={() => setTab(t.key)}
              className={`px-3 py-2 text-sm font-medium flex items-center gap-1.5 border-b-2 -mb-px flex-shrink-0 ${tab === t.key ? 'border-purple-600 text-purple-700' : 'border-transparent text-gray-500 hover:text-gray-700'}`}>
              {t.label}
              <span className={`text-[10px] px-1.5 py-0.5 rounded-full ${tab === t.key ? 'bg-purple-100 text-purple-700' : 'bg-gray-100 text-gray-500'}`}>{t.n}</span>
            </button>
          ))}
        </div>

        {loading && (
          <div className="flex items-center justify-center py-16 text-gray-500">
            <Loader2 className="w-5 h-5 animate-spin mr-2" /> Loading…
          </div>
        )}
        {error && !loading && <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-700">{error}</div>}

        {!loading && !error && (
          list.length === 0 ? (
            <div className="rounded-2xl border border-gray-200 bg-white p-10 text-center text-sm text-gray-500">
              <ClipboardCheck className="w-10 h-10 mx-auto mb-2 text-gray-300" />
              {promoted.length === 0
                ? 'No models have been promoted for review yet. When the research team promotes a model, it appears here with its full data-to-model trace.'
                : tab === 'needs'
                  ? 'Nothing is waiting for your review right now.'
                  : `No ${tab === 'all' ? '' : tab + ' '}models${researcher !== 'all' ? ` from ${researcher}` : ''}.`}
            </div>
          ) : (
            <div className="space-y-2.5">
              {list.map((m) => (
                <ModelRow key={m.job_id} model={m} comments={commentsFor(m.job_id)}
                  canSign={isClinician} onSigned={(so) => updateSignOff(m.job_id, so)}
                  open={openId === m.job_id} onToggle={() => {
                    const next = openId === m.job_id ? null : m.job_id;
                    setOpenId(next);
                    // Keep the URL shareable: the open model is in ?model=
                    setSearchParams(next ? { model: next } : {}, { replace: true });
                  }} />
              ))}
            </div>
          )
        )}
      </div>
    </DashboardLayout>
  );
}
