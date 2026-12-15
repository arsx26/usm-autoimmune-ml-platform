// Shared clinical-provenance helpers + visualisations.
//
// These turn the stored run/model provenance (data → labeling → cleaning →
// LASSO → model) into plain language and small, consistent visuals. The
// Clinical Review card and the Explain-a-Patient page both draw on the same
// fields, so a clinician sees ONE vocabulary for a model wherever they meet it.

import { useState, useEffect, useMemo, useRef } from 'react';
import { Database, Users, FlaskConical, Filter, Cpu, ChevronRight, ChevronDown, Search, Check, X } from 'lucide-react';

// ── Plain-language label maps ─────────────────────────────────────────────
export const PREPROCESSING_LABELS = {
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

export const ENDPOINT_LABELS = {
  'complete-pipeline': 'Full cleaning pipeline applied',
  'filter-variables': 'Low-quality columns were removed',
  'missing-values': 'Missing values were filled in',
  'winsorize': 'Extreme outlier values were capped',
  'normalize': 'Measurements were put on a common scale',
  'encode': 'Categories were encoded for the model',
};

// ── Small formatters ──────────────────────────────────────────────────────
export const fmtDate = (v) => {
  if (!v) return '';
  try { return new Date(v).toLocaleString(); } catch { return String(v); }
};
export const truncate = (s, n) => (s && s.length > n ? s.slice(0, n - 1) + '…' : s || '');
export const prettyFeature = (f) =>
  String(f).replace(/^(lab_results_|demographics_|clinical_|labs_|other_)/, '').replace(/_/g, ' ');
export const prettyTarget = (t) => (t ? String(t).replace(/^labels_/, '').replace(/_/g, ' ') : null);

// ── Provenance → words ────────────────────────────────────────────────────
export function lassoInWords(fs) {
  if (!fs) return null;
  const kept = fs.n_features_selected;
  const total = fs.n_features_input;
  if (kept == null || total == null) return 'A statistical filter was applied to choose the most useful measurements.';
  if (kept === total) return `The statistical filter reviewed all ${total} candidate measurements and kept every one — none were redundant.`;
  return `Out of ${total} candidate measurements, the statistical filter kept the ${kept} that independently help the prediction and set the rest aside.`;
}

export function cleaningDetails(steps) {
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

export function labelingInWords(ls) {
  if (!ls) return null;
  const p = ls.params || {};
  const src = p.sourceColumn || p.source_column || p.column;
  const rules = p.rules || p.bins || p.rule_statistics;
  const cleanSrc = src ? String(src).replace(/[._]/g, ' ').replace(/\s+/g, ' ').trim() : null;
  if (Array.isArray(rules) && rules.length && cleanSrc) {
    const total = p.labeled_count;
    return { headline: `Patients were grouped by their ${cleanSrc}${total ? ` (${total} patients labeled)` : ''}`, rules };
  }
  if (ls.method) return { headline: `Labeling method: ${String(ls.method).replace(/[-_]/g, ' ')}`, rules: null };
  return null;
}

export function labelingSub(ls) {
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

// ── AUC gauge — a ring showing where the AUC sits on the 0.5–1.0 useful
//    range. Purely a visualisation of the number, no judgement. ─────────────
export function AUCGauge({ auc, size = 48, stroke = 4, gradId = 'cpAucGrad' }) {
  const r = (size - stroke) / 2;
  const circ = 2 * Math.PI * r;
  const frac = auc == null ? 0 : Math.max(0, Math.min(1, (auc - 0.5) / 0.5));
  return (
    <div className="relative flex-shrink-0" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#EEF0F4" strokeWidth={stroke} />
        {auc != null && (
          <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={`url(#${gradId})`} strokeWidth={stroke}
            strokeLinecap="round" strokeDasharray={`${circ * frac} ${circ}`} style={{ transition: 'stroke-dasharray .9s cubic-bezier(.22,1,.36,1)' }} />
        )}
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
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

// ── Cohort class-balance bar — the one data preview a clinician relates to
//    (how many patients fall in each outcome group). Accepts optional
//    class labels so groups read as real outcome names, not "Group 0". ───────
export const CLASS_COLORS = ['#C4B5FD', '#8B5CF6', '#6D28D9', '#4C1D95', '#A855F7', '#DDD6FE'];
export function ClassBalanceBar({ dist, labels = null, animate = false }) {
  if (!dist || !Object.keys(dist).length) return null;
  const entries = Object.entries(dist).sort((a, b) => Number(a[0]) - Number(b[0]));
  const total = entries.reduce((s, [, v]) => s + Number(v), 0) || 1;
  const nameOf = (k) => {
    if (Array.isArray(labels) && labels[Number(k)] != null) return String(labels[Number(k)]).replace(/-/g, ' ');
    return `Group ${k}`;
  };
  return (
    <div>
      <div className="text-[11px] text-gray-500 mb-1">Outcome groups in the data · {total} patients</div>
      <div className="flex h-7 rounded-lg overflow-hidden border border-gray-200 shadow-inner">
        {entries.map(([k, v], i) => (
          <div key={k} title={`${nameOf(k)}: ${v} patients`}
            style={{ width: `${(v / total) * 100}%`, background: CLASS_COLORS[i % CLASS_COLORS.length], transition: animate ? 'width .9s cubic-bezier(.22,1,.36,1)' : undefined }}
            className="flex items-center justify-center">
            {v / total > 0.08 && <span className="text-[10px] font-bold text-white drop-shadow-sm">{v}</span>}
          </div>
        ))}
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-0.5 mt-1.5">
        {entries.map(([k, v], i) => (
          <span key={k} className="flex items-center gap-1 text-[10px] text-gray-600 capitalize">
            <span className="w-2 h-2 rounded-sm" style={{ background: CLASS_COLORS[i % CLASS_COLORS.length] }} /> {nameOf(k)}: {v}
          </span>
        ))}
      </div>
    </div>
  );
}

// ── Compact horizontal "data → model" lineage strip ───────────────────────
export function HorizontalSteps({ lineage, modelName }) {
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
    <div className="flex items-stretch gap-1 overflow-x-auto pb-1">
      {steps.map((s, i) => (
        <div key={i} className="flex items-center gap-1 flex-shrink-0">
          <div className={`flex items-center gap-2.5 rounded-xl px-3 py-2.5 ${!has ? 'opacity-50' : ''} ${i === steps.length - 1 ? 'bg-emerald-50 border border-emerald-100' : 'bg-white border border-purple-100'}`} style={{ minWidth: 140 }}>
            <div className={`w-9 h-9 rounded-xl flex items-center justify-center flex-shrink-0 shadow-sm ${i === steps.length - 1 ? 'bg-gradient-to-br from-emerald-400 to-emerald-600' : 'bg-gradient-to-br from-violet-400 to-purple-700'}`}>
              <s.icon className="w-4.5 h-4.5 text-white" style={{ width: 18, height: 18 }} />
            </div>
            <div className="min-w-0">
              <div className="text-[11px] font-bold text-gray-800 leading-tight">{i + 1}. {s.label}</div>
              <div className="text-[10px] text-gray-500 leading-tight truncate" style={{ maxWidth: 110 }}>{s.sub}</div>
            </div>
          </div>
          {i < steps.length - 1 && <ChevronRight className="w-4 h-4 text-purple-300 flex-shrink-0" />}
        </div>
      ))}
    </div>
  );
}

// ── Scalable model picker ─────────────────────────────────────────────────
// A single dropdown doesn't work past a handful of models. A searchable
// combobox that groups models by what they predict and shows AUC + researcher
// per row, so it stays usable at 60+ models. Shared by the Explain and Patient
// Scoring pages. Models with no saved prediction files are marked "trace only".
export function ModelPicker({ models, current, onPick }) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const ref = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    if (!open) return;
    const onDoc = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
    const onKey = (e) => { if (e.key === 'Escape') setOpen(false); };
    document.addEventListener('mousedown', onDoc);
    document.addEventListener('keydown', onKey);
    setTimeout(() => inputRef.current?.focus(), 30);
    return () => { document.removeEventListener('mousedown', onDoc); document.removeEventListener('keydown', onKey); };
  }, [open]);

  const q = query.trim().toLowerCase();
  const match = (m) => {
    if (!q) return true;
    const hay = `${m.model_name} ${m.trained_by || ''} ${prettyTarget(m.data_used?.target_column || m.ml_prep?.target_column) || ''}`.toLowerCase();
    return hay.includes(q);
  };
  const groups = useMemo(() => {
    const g = {};
    for (const m of models.filter(match)) {
      const key = prettyTarget(m.data_used?.target_column || m.ml_prep?.target_column) || 'Other';
      (g[key] ||= []).push(m);
    }
    for (const k of Object.keys(g)) g[k].sort((a, b) => (b.test_auc ?? -1) - (a.test_auc ?? -1));
    return Object.entries(g).sort((a, b) => b[1].length - a[1].length);
  }, [models, q]); // eslint-disable-line
  const total = models.filter(match).length;

  return (
    <div className="relative flex-1 min-w-[240px]" ref={ref}>
      <button onClick={() => setOpen((v) => !v)}
        className="w-full flex items-center gap-3 border border-gray-300 rounded-xl px-3.5 py-2 bg-white hover:border-purple-300 focus:border-purple-400 focus:outline-none text-left rv-transition">
        <div className="min-w-0 flex-1">
          <div className="text-base font-bold text-[#1E1B4B] truncate">{current?.model_name || 'Choose a model'}</div>
          <div className="text-xs text-gray-500 flex flex-wrap items-center gap-x-2 gap-y-0.5 mt-0.5">
            <span className="inline-flex items-center gap-1 text-purple-700 font-semibold"><span className="w-1.5 h-1.5 rounded-full bg-purple-500" /> In clinical use</span>
            {prettyTarget(current?.data_used?.target_column || current?.ml_prep?.target_column) && <span className="capitalize">· predicts {prettyTarget(current.data_used?.target_column || current.ml_prep?.target_column)}</span>}
            {current?.test_auc != null && <span>· AUC {Number(current.test_auc).toFixed(3)}</span>}
            {current?.trained_by && <span>· by {current.trained_by}</span>}
          </div>
        </div>
        <ChevronDown className={`w-4 h-4 text-gray-400 flex-shrink-0 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>

      {open && (
        <div className="absolute z-50 mt-2 w-full max-w-[560px] rounded-2xl border border-gray-200 bg-white shadow-xl overflow-hidden animate-reveal">
          <div className="p-2.5 border-b border-gray-100 flex items-center gap-2">
            <Search className="w-4 h-4 text-gray-400 flex-shrink-0 ml-1" />
            <input ref={inputRef} value={query} onChange={(e) => setQuery(e.target.value)}
              placeholder="Search by name, researcher, or what it predicts…"
              className="flex-1 text-sm bg-transparent outline-none text-gray-800 placeholder:text-gray-400" />
            <span className="text-[11px] text-gray-400 flex-shrink-0 pr-1">{total} model{total === 1 ? '' : 's'}</span>
            {query && <button onClick={() => setQuery('')} className="p-0.5 text-gray-400 hover:text-gray-600"><X className="w-3.5 h-3.5" /></button>}
          </div>
          <div className="max-h-[360px] overflow-y-auto py-1">
            {groups.length === 0 ? (
              <div className="px-4 py-8 text-center text-sm text-gray-400">No models match “{query}”.</div>
            ) : groups.map(([label, list]) => (
              <div key={label}>
                <div className="px-3 pt-2 pb-1 text-[10px] font-bold text-gray-400 uppercase tracking-wide flex items-center justify-between">
                  <span className="capitalize">Predicts {label}</span>
                  <span className="text-gray-300">{list.length}</span>
                </div>
                {list.map((m) => {
                  const sel = m.job_id === current?.job_id;
                  const auc = m.test_auc != null ? Number(m.test_auc) : null;
                  const frac = auc == null ? 0 : Math.max(0.04, Math.min(1, (auc - 0.5) / 0.5));
                  return (
                    <button key={m.job_id} onClick={() => { onPick(m.job_id); setOpen(false); setQuery(''); }}
                      className={`w-full flex items-center gap-3 px-3 py-2 text-left hover:bg-purple-50/60 rv-transition ${sel ? 'bg-purple-50' : ''}`}>
                      <div className={`w-4 flex-shrink-0 ${sel ? 'text-purple-600' : 'text-transparent'}`}><Check className="w-4 h-4" /></div>
                      <div className="min-w-0 flex-1">
                        <div className="text-sm font-semibold text-gray-900 truncate flex items-center gap-1.5">
                          {m.model_name}
                          {m.has_artifacts === false && <span className="text-[9px] font-semibold px-1.5 py-0.5 rounded-full bg-gray-100 text-gray-500 border border-gray-200">trace only</span>}
                        </div>
                        <div className="text-[11px] text-gray-500 truncate">by {m.trained_by || 'unknown'}</div>
                      </div>
                      <div className="flex-shrink-0 w-24">
                        <div className="text-[10px] text-gray-500 text-right mb-0.5">{m.has_artifacts === false ? 'can’t score' : (auc != null ? `AUC ${auc.toFixed(3)}` : 'not tested')}</div>
                        <div className="h-1.5 rounded-full bg-gray-100 overflow-hidden">
                          <div className="h-full rounded-full" style={{ width: `${frac * 100}%`, background: 'linear-gradient(90deg,#A855F7,#6D28D9)' }} />
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
