import { TrendingUp, TrendingDown } from 'lucide-react';
import { ComposedChart, Area, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine } from 'recharts';
import { motion } from 'framer-motion';

// Clinical reference line (genuine context, not fabricated data)
const CLINICAL_TARGET = 80.0;

export function ModelPerformancePanel({ performance, className = '' }) {
  const { accuracy, rocAuc, precision, f1Score, runs } = performance;

  const hasModel = (accuracy != null && accuracy > 0) || (rocAuc != null && rocAuc > 0);

  // Real per-run performance (each point is a completed training run, not an epoch)
  const performanceTrend = (runs && runs.length > 0)
    ? runs.map((run, idx) => ({
        run: run.id || `#${idx + 1}`,
        model: run.model || run.id || 'Model',
        accuracy: parseFloat(run.accuracy) || 0,
      })).reverse() // oldest → newest so the line reads left-to-right
    : [];

  // Real trend delta: latest run vs the previous one (null if we don't have two)
  const delta = performanceTrend.length >= 2
    ? performanceTrend[performanceTrend.length - 1].accuracy - performanceTrend[performanceTrend.length - 2].accuracy
    : null;

  // Auto-scale the Y axis so high-performing models aren't clipped, while still
  // showing the 80% clinical line.
  const accVals = performanceTrend.map(d => d.accuracy);
  const yMin = accVals.length
    ? Math.max(0, Math.floor(Math.min(...accVals, CLINICAL_TARGET) - 5))
    : 70;

  const fmtPct = (v) => (v != null && v > 0 ? `${Number(v).toFixed(2)}%` : 'N/A');

  // Headline ROC AUC — it's the metric the per-run chart and the trend delta are
  // built from, so they stay consistent. The classification metrics (accuracy,
  // precision, F1) sit in the tiles below, where a low accuracy next to a high
  // AUC tells the real story instead of hiding it.
  const headlineLabel = 'ROC AUC';
  const headlineValue = (rocAuc != null && Number(rocAuc) > 0) ? Number(rocAuc).toFixed(3) : 'N/A';
  const suspiciouslyHigh = rocAuc != null && Number(rocAuc) >= 0.99;
  // Flag the AUC↔accuracy gap explicitly: great ranking, poor actual classification.
  const aucAccGap = accuracy != null && accuracy > 0 && rocAuc != null
    && (Number(rocAuc) * 100 - Number(accuracy)) >= 20;

  return (
    <motion.div
      className={`h-full rounded-3xl p-5 border transition-all duration-[350ms] ease-out hover:-translate-y-1 ${className}`}
      style={{
        background: 'rgba(255, 255, 255, 0.72)',
        backdropFilter: 'blur(18px)',
        WebkitBackdropFilter: 'blur(18px)',
        border: '1px solid rgba(255, 255, 255, 0.6)',
        boxShadow: 'inset 0 1px 0 rgba(255,255,255,0.7), 0 8px 32px rgba(15, 23, 42, 0.05)'
      }}
      whileHover={{
        boxShadow: 'inset 0 1px 0 rgba(255,255,255,0.7), 0 18px 50px rgba(15, 23, 42, 0.08)'
      }}
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.1 }}
    >
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-lg font-bold text-gray-900 tracking-wide">Model Performance</h3>
      </div>

      {!hasModel ? (
        <div className="flex flex-col items-center justify-center text-center py-12 px-4">
          <p className="text-sm font-semibold text-slate-500">No trained model yet</p>
          <p className="text-xs text-slate-400 mt-1">Train a model to see its accuracy, ROC AUC and precision here.</p>
        </div>
      ) : (
      <div className="mb-4">
        {/* Headline (real metric) + real trend delta */}
        <div className="flex items-baseline gap-3 mb-2">
          <span className="text-xs text-gray-600 uppercase font-medium">{headlineLabel}</span>
          <span className="text-4xl font-bold text-gray-900">{headlineValue}</span>
          {delta != null && Math.abs(delta) >= 0.01 && (
            <span className={`flex items-center gap-1 text-sm font-medium ${delta >= 0 ? 'text-green-600 dark:text-green-400' : 'text-red-500 dark:text-red-400'}`}>
              {delta >= 0 ? <TrendingUp className="w-4 h-4" /> : <TrendingDown className="w-4 h-4" />}
              {delta >= 0 ? '+' : ''}{delta.toFixed(1)} vs previous
            </span>
          )}
        </div>
        {(suspiciouslyHigh || aucAccGap) && (
          <div className="mb-3 inline-flex items-center gap-1.5 text-[11px] font-medium text-amber-700 bg-amber-50 border border-amber-200 rounded-full px-2.5 py-1">
            <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
            {aucAccGap
              ? `High ROC AUC but only ${Number(accuracy).toFixed(0)}% accuracy — ranks well, classifies poorly. Likely overfit on a small test set.`
              : 'Unusually high — worth verifying it isn\'t overfit'}
          </div>
        )}

        <div className="mb-4 relative group">
          <div className="absolute -inset-2 rounded-2xl blur-2xl opacity-0 group-hover:opacity-100 transition-opacity duration-500" style={{ background: 'linear-gradient(135deg, rgba(74,18,89,0.08), rgba(194,24,91,0.06))' }}></div>

          <div className="relative rounded-2xl p-6 border border-slate-200/80 shadow-[0_2px_8px_rgba(15,23,42,0.08)] group-hover:shadow-[0_8px_24px_rgba(99,102,241,0.12)] transition-all duration-300" style={{
            background: 'linear-gradient(to bottom, #ffffff 0%, #fafbfc 100%)'
          }}>

            {/* Chart Header with Legend */}
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-4">
                <div className="flex items-center gap-2">
                  <div className="w-3 h-0.5 rounded-full" style={{ background: 'linear-gradient(to right, #4A1259, #C2185B)' }}></div>
                  <span className="text-[10px] font-semibold text-slate-700 uppercase tracking-wide">ROC AUC per run</span>
                </div>
                <div className="flex items-center gap-2">
                  <div className="w-3 h-[2px] bg-slate-300 rounded-full" style={{ borderTop: '1px dashed #94A3B8' }}></div>
                  <span className="text-[10px] font-medium text-slate-500 uppercase tracking-wide">Clinical target</span>
                </div>
              </div>
            </div>

            {performanceTrend.length >= 2 ? (
              <ResponsiveContainer width="100%" height={180}>
                <ComposedChart data={performanceTrend} margin={{ top: 10, right: 10, left: -10, bottom: 5 }}>
                  <defs>
                    <linearGradient id="accuracyLineGradient" x1="0" y1="0" x2="1" y2="0">
                      <stop offset="0%" stopColor="#4A1259" />
                      <stop offset="45%" stopColor="#7C2D92" />
                      <stop offset="100%" stopColor="#C2185B" />
                    </linearGradient>
                    <linearGradient id="accuracyAreaGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#9C27B0" stopOpacity={0.18}/>
                      <stop offset="60%" stopColor="#C2185B" stopOpacity={0.06}/>
                      <stop offset="100%" stopColor="#C2185B" stopOpacity={0.01}/>
                    </linearGradient>
                  </defs>

                  <CartesianGrid strokeDasharray="0" stroke="#E2E8F0" strokeWidth={0.5} vertical={false} opacity={0.4} />

                  <ReferenceLine
                    y={CLINICAL_TARGET}
                    stroke="#94A3B8"
                    strokeWidth={1}
                    strokeDasharray="6 3"
                    opacity={0.7}
                    label={{ value: 'Clinical target (80%)', position: 'insideTopRight', fill: '#64748B', fontSize: 9, fontWeight: 600 }}
                  />

                  <Area type="monotone" dataKey="accuracy" stroke="none" fill="url(#accuracyAreaGradient)" isAnimationActive={true} animationDuration={1000} />
                  <Line
                    type="monotone"
                    dataKey="accuracy"
                    stroke="url(#accuracyLineGradient)"
                    strokeWidth={3}
                    dot={{ r: 3, fill: '#9C27B0', stroke: '#fff', strokeWidth: 2 }}
                    activeDot={{ r: 5, fill: '#9C27B0', stroke: '#fff', strokeWidth: 2 }}
                    isAnimationActive={true}
                    animationDuration={1000}
                  />

                  <XAxis
                    dataKey="run"
                    axisLine={{ stroke: '#CBD5E1', strokeWidth: 1 }}
                    tick={{ fill: '#64748B', fontSize: 10, fontWeight: 500 }}
                    tickLine={{ stroke: '#CBD5E1', strokeWidth: 1 }}
                    dy={5}
                    label={{ value: 'Recent training runs', position: 'insideBottom', offset: -3, style: { fontSize: 10, fill: '#475569', fontWeight: 600, letterSpacing: '0.5px' } }}
                  />
                  <YAxis
                    axisLine={{ stroke: '#CBD5E1', strokeWidth: 1 }}
                    tick={{ fill: '#64748B', fontSize: 10, fontWeight: 500 }}
                    tickLine={{ stroke: '#CBD5E1', strokeWidth: 1 }}
                    domain={[yMin, 100]}
                    dx={-5}
                    label={{ value: 'ROC AUC ×100', angle: -90, position: 'insideLeft', offset: 10, style: { fontSize: 10, fill: '#475569', fontWeight: 600, letterSpacing: '0.5px' } }}
                  />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0F172A', border: 'none', borderRadius: '12px', padding: '12px 16px', fontSize: '11px', fontWeight: 600 }}
                    labelStyle={{ color: '#F1F5F9', fontWeight: 700, marginBottom: '8px', fontSize: '11px' }}
                    itemStyle={{ color: '#CBD5E1', padding: '4px 0', fontSize: '11px' }}
                    labelFormatter={(value, payload) => (payload && payload[0]?.payload?.model) || value}
                    formatter={(value) => [`${(Number(value)/100).toFixed(3)}`, 'ROC AUC']}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex items-center justify-center h-[120px] text-center">
                <p className="text-xs text-slate-400">Train at least 2 models to see a performance trend.</p>
              </div>
            )}
          </div>
        </div>

        {/* Metrics Grid */}
        <div className="grid grid-cols-3 gap-4 text-sm">
          <div className="group relative overflow-hidden rounded-xl p-4 border border-slate-200/60 bg-white hover:border-slate-300 transition-all duration-300 hover:shadow-lg">
            <div className="relative">
              <div className="text-[10px] text-slate-500 font-semibold uppercase tracking-wider mb-2">Accuracy</div>
              <div className="text-3xl font-bold text-slate-900 mb-1">{fmtPct(accuracy)}</div>
              <div className="text-[10px] text-slate-400 font-medium">Correct classifications</div>
            </div>
          </div>

          <div className="group relative overflow-hidden rounded-xl p-4 border border-slate-200/60 bg-white hover:border-slate-300 transition-all duration-300 hover:shadow-lg">
            <div className="relative">
              <div className="text-[10px] text-slate-500 font-semibold uppercase tracking-wider mb-2">Precision</div>
              <div className="text-3xl font-bold text-slate-900 mb-1">{fmtPct(precision)}</div>
              <div className="text-[10px] text-slate-400 font-medium">Positive Predictive</div>
            </div>
          </div>

          <div className="group relative overflow-hidden rounded-xl p-4 border border-slate-200/60 bg-white hover:border-slate-300 transition-all duration-300 hover:shadow-lg">
            <div className="relative">
              <div className="text-[10px] text-slate-500 font-semibold uppercase tracking-wider mb-2">F1 Score</div>
              <div className="text-3xl font-bold text-slate-900 mb-1">{fmtPct(f1Score)}</div>
              <div className="text-[10px] text-slate-400 font-medium">Harmonic Mean</div>
            </div>
          </div>
        </div>
      </div>
      )}
    </motion.div>
  );
}
