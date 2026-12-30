import { useState, useEffect, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ClipboardCheck, CheckCircle2, AlertTriangle, Eye, Award, ArrowRight,
  Loader2, Sparkles, Database, Cpu, ShieldAlert, ChevronRight, Circle,
  MessageSquare, Clock,
} from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import { reviewAPI } from '../services/api';

// Clinician landing — a calm clinical OVERVIEW (the full searchable work
// queue lives on the Clinical Review tab). Two-column 65/35 composition:
// main = featured next item + stats + recent; side = highlights + top
// action items + model status. Neutral surfaces, purple as the one accent,
// honest data only (no invented trends, priorities or patient framing).

function greeting() {
  const h = new Date().getHours();
  if (h < 12) return 'Good morning';
  if (h < 18) return 'Good afternoon';
  return 'Good evening';
}
const todayLong = () => {
  try { return new Date().toLocaleDateString(undefined, { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' }); } catch { return ''; }
};
const shortDate = (v) => {
  if (!v) return '';
  try { return new Date(v).toLocaleDateString(undefined, { month: 'short', day: 'numeric' }); } catch { return ''; }
};
const drName = (full) => {
  if (!full) return 'Doctor';
  const last = full.replace(/^Dr\.?\s*/i, '').split(' ').slice(-1)[0];
  return last ? `Dr. ${last}` : full;
};

// One status vocabulary, shared with the Clinical Review page
// (Needs review / Concerns / Signed off) so a reader scans one column of terms.
const STATUS = {
  pending: { label: 'Needs review', cls: 'text-[#6D28D9] bg-purple-50 border-purple-200' },
  flagged: { label: 'Concerns', cls: 'text-[#B45309] bg-amber-50 border-amber-200' },
  approved: { label: 'Signed off', cls: 'text-[#047857] bg-emerald-50 border-emerald-200' },
};
function StatusPill({ status }) {
  const s = STATUS[status] || STATUS.pending;
  return <span className={`text-[10px] font-semibold px-2 py-0.5 rounded-full border ${s.cls}`}>{s.label}</span>;
}

// ── Compact KPI stat ─────────────────────────────────────────────────────────
function Stat({ label, count, sub, tone, onClick }) {
  const c = {
    purple: { fg: '#6D28D9', dot: '#7C3AED' },
    emerald: { fg: '#047857', dot: '#10B981' },
    amber: { fg: '#B45309', dot: '#F59E0B' },
  }[tone];
  return (
    <button onClick={onClick} className="flex-1 text-left bg-white rounded-xl px-4 py-3.5 border border-slate-200/80 shadow-sm hover:shadow-md hover:border-slate-300 transition-all">
      <div className="flex items-center gap-1.5">
        <span className="w-1.5 h-1.5 rounded-full" style={{ background: c.dot }} />
        <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-slate-500">{label}</span>
      </div>
      <div className="mt-1 flex items-baseline gap-1.5">
        <span className="font-display text-[26px] leading-none font-extrabold" style={{ color: c.fg }}>{count}</span>
        <span className="text-[11px] text-slate-400">{sub}</span>
      </div>
    </button>
  );
}

export default function ClinicianHomePage() {
  const navigate = useNavigate();
  const [user] = useState(() => { try { return JSON.parse(localStorage.getItem('user') || '{}'); } catch { return {}; } });
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    (async () => {
      setLoading(true);
      try { setSummary(await reviewAPI.getSummary()); } catch { /* empty state handles it */ }
      finally { setLoading(false); }
    })();
  }, []);

  // Clinicians only deal with PROMOTED models (the ones in clinical use) —
  // not every experimental run/model. This keeps the queue small and real.
  const items = useMemo(() => {
    const promoted = summary?.promoted_models || [];
    const all = promoted.map((m) => {
      const status = !m.sign_off ? 'pending' : (m.sign_off.status === 'concerns' ? 'flagged' : 'approved');
      const at = m.promoted_at || m.trained_at;
      return {
        kind: 'model', id: m.job_id, title: m.model_name || String(m.job_id).slice(0, 8),
        by: m.trained_by, at, status,
        plain: m.auc_words ? `${m.auc_words.charAt(0).toUpperCase()}${m.auc_words.slice(1)}.` : 'In clinical use — ready for your sign-off.',
        suspicious: m.test_auc != null && m.test_auc >= 0.99,
        hasLineage: !!m.lineage,
        ref: `MDL-${String(m.job_id).slice(0, 8)}`,
        _t: at ? new Date(at).getTime() : 0,
      };
    });
    const rank = (i) => (i.status === 'flagged' ? 0 : i.status === 'pending' && i.suspicious ? 1 : i.status === 'pending' ? 2 : 3);
    return all.sort((a, b) => rank(a) - rank(b) || a._t - b._t);
  }, [summary]);

  const counts = useMemo(() => ({
    pending: items.filter((i) => i.status === 'pending').length,
    flagged: items.filter((i) => i.status === 'flagged').length,
    approved: items.filter((i) => i.status === 'approved').length,
  }), [items]);

  const pending = items.filter((i) => i.status === 'pending');
  const featured = pending[0] || items.find((i) => i.status === 'flagged') || null;
  const actionItems = pending.slice(0, 5);
  const recent = [...items].sort((a, b) => b._t - a._t).slice(0, 4);

  const promotedModels = summary?.promoted_models || [];
  const topModel = promotedModels.find((m) => m.test_auc != null) || promotedModels[0];
  const openComments = Object.values(summary?.open_comments_by_artifact || {}).reduce((n, arr) => n + (arr?.length || 0), 0);
  const suspiciousPending = pending.filter((i) => i.suspicious).length;

  // Derived, honest highlights.
  const highlights = useMemo(() => {
    const h = [];
    if (topModel) h.push({ icon: CheckCircle2, tone: 'emerald', text: <>Patient scoring uses <strong>{topModel.model_name || 'the current model'}</strong> — {topModel.auc_words || 'in use'}.</> });
    if (suspiciousPending > 0) h.push({ icon: ShieldAlert, tone: 'amber', text: <><strong>{suspiciousPending}</strong> pending model{suspiciousPending === 1 ? '' : 's'} reached an AUC of 0.99 or higher.</> });
    if (counts.flagged > 0) h.push({ icon: AlertTriangle, tone: 'amber', text: <><strong>{counts.flagged}</strong> item{counts.flagged === 1 ? '' : 's'} flagged with concerns.</> });
    if (openComments > 0) h.push({ icon: MessageSquare, tone: 'slate', text: <><strong>{openComments}</strong> open team comment{openComments === 1 ? '' : 's'} on items you may review.</> });
    if (h.length === 0) h.push({ icon: CheckCircle2, tone: 'emerald', text: 'Nothing needs your attention right now.' });
    return h.slice(0, 4);
  }, [topModel, suspiciousPending, counts.flagged, openComments]);

  const toneClr = { emerald: '#10B981', amber: '#F59E0B', slate: '#94A3B8' };

  return (
    <DashboardLayout>
      <div className="px-6 lg:px-8 py-6 w-full">

        {/* ── Greeting ──────────────────────────────────────────────── */}
        <div className="flex items-start justify-between gap-4 flex-wrap">
          <div>
            <h1 className="font-display text-[22px] font-extrabold text-[#1E1B4B]">{greeting()}, {drName(user?.full_name)}</h1>
            <p className="text-sm text-slate-500 mt-0.5">
              {loading ? todayLong() : (
                <>{todayLong()} · {counts.pending} {counts.pending === 1 ? 'item awaits' : 'items await'} your review{counts.flagged > 0 ? `, ${counts.flagged} with concerns` : ''}.</>
              )}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button onClick={() => navigate('/explainability')} className="inline-flex items-center gap-2 px-3.5 py-2.5 rounded-lg bg-white border border-slate-200 text-slate-700 text-sm font-medium hover:border-slate-300 hover:bg-slate-50 transition-colors">
              <Eye className="w-4 h-4" /> Explain a patient
            </button>
            {!loading && counts.pending > 0 && (
              <button onClick={() => navigate('/review')} className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#6D28D9] text-white text-sm font-semibold hover:bg-[#5b21b6] transition-colors shadow-sm">
                <ClipboardCheck className="w-4 h-4" /> Continue review <ArrowRight className="w-4 h-4" />
              </button>
            )}
          </div>
        </div>

        {loading ? (
          <div className="flex items-center justify-center gap-2 text-sm text-slate-400 py-24"><Loader2 className="w-5 h-5 animate-spin" /> Loading your overview…</div>
        ) : (
        <div className="mt-6 grid grid-cols-1 lg:grid-cols-3 gap-5 items-stretch">

          {/* ════ MAIN COLUMN (65%) ════ */}
          <div className="lg:col-span-2 flex flex-col gap-5">

            {/* Featured — next for review */}
            {featured ? (
              <div
                className="relative overflow-hidden rounded-2xl p-6 border border-white/60"
                style={{
                  background: 'linear-gradient(135deg, rgba(255,255,255,0.58) 0%, rgba(246,244,255,0.40) 100%)',
                  backdropFilter: 'blur(24px) saturate(140%)',
                  WebkitBackdropFilter: 'blur(24px) saturate(140%)',
                  boxShadow: '0 8px 30px rgba(76,29,149,0.07), inset 0 1px 0 rgba(255,255,255,0.8)',
                }}
              >
                {/* decorative glow — faint, just enough for the glass to refract */}
                <div className="absolute -top-24 -right-12 w-72 h-72 rounded-full pointer-events-none" style={{ background: 'radial-gradient(circle, rgba(168,85,247,0.14), transparent 70%)', filter: 'blur(36px)' }} />
                <div className="absolute -bottom-28 -left-16 w-80 h-80 rounded-full pointer-events-none" style={{ background: 'radial-gradient(circle, rgba(99,102,241,0.08), transparent 70%)', filter: 'blur(38px)' }} />

                <div className="relative">
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[#6D28D9] bg-white border border-gray-200 shadow-sm px-2.5 py-1 rounded-full shadow-sm">
                      <Clock className="w-3 h-3" /> {featured.status === 'flagged' ? 'Needs another look' : 'Next for your review'}
                    </span>
                    {featured.suspicious && (
                      <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-[#B45309] bg-amber-50/90 backdrop-blur-sm border border-amber-200 px-2 py-0.5 rounded-full">
                        <ShieldAlert className="w-3 h-3" /> AUC ≥ 0.99
                      </span>
                    )}
                  </div>
                  <h2 className="font-display text-[26px] font-extrabold text-[#1E1B4B] mt-3 tracking-tight">{featured.title}</h2>
                  <div className="text-xs text-slate-500 mt-1">
                    {featured.kind === 'run' ? 'Prepared analysis' : 'Trained model'}{featured.by ? ` · ${featured.by}` : ''}{featured.at ? ` · ${shortDate(featured.at)}` : ''} · <span className="text-slate-400">{featured.ref}</span>
                  </div>
                  <p className="text-sm text-slate-700 mt-3 leading-relaxed">{featured.plain}</p>
                  <div className="flex items-center gap-2 mt-5">
                    <button onClick={() => navigate('/review')} className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#6D28D9] text-white text-sm font-semibold hover:bg-[#5b21b6] transition-colors shadow-[0_6px_18px_rgba(109,40,217,0.3)]">
                      <ClipboardCheck className="w-4 h-4" /> Review & sign off
                    </button>
                    <button onClick={() => navigate('/explainability')} className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-white border border-gray-200 shadow-sm text-slate-700 text-sm font-medium hover:bg-white transition-colors">
                      Explain
                    </button>
                  </div>
                </div>
              </div>
            ) : (
              <div className="rounded-2xl p-8 border border-slate-200/80 bg-white shadow-sm text-center">
                <CheckCircle2 className="w-10 h-10 mx-auto mb-2 text-emerald-400" />
                <p className="text-sm text-slate-500">You're all caught up — nothing is waiting for your review.</p>
              </div>
            )}

            {/* Stats */}
            <div className="flex flex-col sm:flex-row gap-3">
              <Stat label="Needs review" tone="purple" count={counts.pending} sub="awaiting sign-off" onClick={() => navigate('/review')} />
              <Stat label="Signed off" tone="emerald" count={counts.approved} sub="confirmed" onClick={() => navigate('/review')} />
              <Stat label="Concerns" tone="amber" count={counts.flagged} sub="flagged for review" onClick={() => navigate('/review')} />
            </div>

            {/* Recent activity — grows to match the side column's bottom */}
            <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm overflow-hidden flex-1 flex flex-col">
              <div className="px-5 py-3.5 border-b border-slate-100 flex items-center justify-between">
                <h3 className="font-display text-[15px] font-bold text-[#1E1B4B]">Recent activity</h3>
                <button onClick={() => navigate('/review')} className="text-xs font-medium text-slate-500 hover:text-[#6D28D9] flex items-center gap-1">View all <ArrowRight className="w-3 h-3" /></button>
              </div>
              {recent.length === 0 ? (
                <div className="px-5 py-10 text-center text-sm text-slate-400">No activity yet.</div>
              ) : (
                <ul className="divide-y divide-slate-100">
                  {recent.map((i, idx) => (
                    <li key={`${i.kind}:${i.id}`}>
                      <button onClick={() => navigate('/review')} className={`group w-full text-left px-5 py-3 flex items-center gap-3 hover:bg-slate-50/80 transition-colors ${idx === 0 ? 'bg-purple-50/40' : ''}`}>
                        <div className="w-8 h-8 rounded-lg bg-slate-100 flex items-center justify-center flex-shrink-0">
                          {i.kind === 'run' ? <Database className="w-4 h-4 text-slate-500" /> : <Cpu className="w-4 h-4 text-slate-500" />}
                        </div>
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-2">
                            <span className="text-sm font-semibold text-[#1E1B4B] truncate">{i.title}</span>
                            <StatusPill status={i.status} />
                          </div>
                          <div className="text-xs text-slate-400 truncate">{i.kind === 'run' ? 'Prepared analysis' : 'Trained model'}{i.by ? ` · ${i.by}` : ''}{i.at ? ` · ${shortDate(i.at)}` : ''}</div>
                        </div>
                        <ChevronRight className="w-4 h-4 text-slate-300 group-hover:text-[#6D28D9] flex-shrink-0" />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>

          {/* ════ SIDE COLUMN (35%) ════ */}
          <div className="flex flex-col gap-5">

            {/* Highlights */}
            <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm p-5">
              <div className="flex items-center justify-between mb-3">
                <h3 className="font-display text-[15px] font-bold text-[#1E1B4B]">Highlights</h3>
                <Sparkles className="w-4 h-4 text-slate-300" />
              </div>
              <ul className="space-y-3">
                {highlights.map((h, idx) => {
                  const Icon = h.icon;
                  return (
                    <li key={idx} className="flex items-start gap-2.5">
                      <div className="w-5 h-5 rounded-full flex items-center justify-center flex-shrink-0 mt-0.5" style={{ background: `${toneClr[h.tone]}1A` }}>
                        <Icon className="w-3 h-3" style={{ color: toneClr[h.tone] }} />
                      </div>
                      <p className="text-[13px] text-slate-600 leading-snug">{h.text}</p>
                    </li>
                  );
                })}
              </ul>
            </div>

            {/* Action items — top ones only */}
            <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm p-5">
              <div className="flex items-center justify-between mb-3">
                <h3 className="font-display text-[15px] font-bold text-[#1E1B4B]">Action items</h3>
                {counts.pending > 0 && <span className="text-[11px] font-semibold text-[#6D28D9] bg-purple-50 border border-purple-200 px-2 py-0.5 rounded-full">{counts.pending} pending</span>}
              </div>
              {actionItems.length === 0 ? (
                <p className="text-sm text-slate-400 py-2">Nothing to review.</p>
              ) : (
                <ul className="space-y-1">
                  {actionItems.map((i) => (
                    <li key={`${i.kind}:${i.id}`}>
                      <button onClick={() => navigate('/review')} className="group w-full text-left -mx-2 px-2 py-2 rounded-lg flex items-center gap-2.5 hover:bg-slate-50 transition-colors">
                        <Circle className="w-4 h-4 text-slate-300 group-hover:text-[#7C3AED] flex-shrink-0" />
                        <div className="flex-1 min-w-0">
                          <div className="text-[13px] font-medium text-[#1E1B4B] truncate">{i.title}</div>
                          <div className="text-[11px] text-slate-400 truncate">{i.kind === 'run' ? 'Analysis' : 'Model'}{i.by ? ` · ${i.by}` : ''}</div>
                        </div>
                        <span className="text-[11px] text-slate-400 flex-shrink-0">{shortDate(i.at)}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {counts.pending > actionItems.length && (
                <button onClick={() => navigate('/review')} className="mt-2 w-full text-center text-xs font-medium text-slate-500 hover:text-[#6D28D9] py-1.5">
                  View all {counts.pending} in the review queue →
                </button>
              )}
            </div>

            {/* Model status — flex-1 so this card's bottom edge lines up with
                Recent activity's, instead of stopping short of it. */}
            <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm p-5 flex-1 flex flex-col">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <h3 className="font-display text-[15px] font-bold text-[#1E1B4B]">Patient scoring model</h3>
                  {topModel ? (
                    <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[#047857] bg-emerald-50 border border-emerald-200 px-2 py-0.5 rounded-full">
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" /> Operational
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-500 bg-slate-100 border border-slate-200 px-2 py-0.5 rounded-full">
                      <span className="w-1.5 h-1.5 rounded-full bg-slate-400" /> Not ready
                    </span>
                  )}
                </div>
                {topModel ? (
                  <p className="text-[13px] text-slate-600 leading-snug">
                    <strong className="text-[#1E1B4B]">{topModel.model_name || 'Current model'}</strong> — {topModel.auc_words || 'in use for patient scoring'}.
                    {topModel.test_auc != null && topModel.test_auc >= 0.99 && (
                      <span className="block mt-1 text-[#B45309] inline-flex items-center gap-1"><AlertTriangle className="w-3 h-3" /> AUC 0.99 or higher.</span>
                    )}
                  </p>
                ) : <p className="text-[13px] text-slate-400">No model promoted yet.</p>}
              </div>
              <button onClick={() => navigate('/scorecard')} className="mt-auto pt-3 w-full inline-flex items-center justify-center gap-2 px-3 py-2 rounded-lg bg-slate-50 border border-slate-200 text-slate-700 text-[13px] font-medium hover:bg-slate-100 transition-colors">
                <Award className="w-4 h-4" /> Score a patient
              </button>
            </div>
          </div>
        </div>
        )}
      </div>
    </DashboardLayout>
  );
}
