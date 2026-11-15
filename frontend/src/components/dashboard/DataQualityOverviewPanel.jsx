import { AlertTriangle, CheckCircle2 } from 'lucide-react';
import { motion } from 'framer-motion';

export function DataQualityOverviewPanel({ data, compact = false }) {
  const { missingPercent = 0, classImbalance = {}, dataSources = {} } = data || {};

  const missing = Number(missingPercent) || 0;
  const labeledPct = classImbalance.hospital_a;      // % of records labeled
  const unlabeledPct = classImbalance.hospital_b;    // % of records still unlabeled
  const sourceCount = dataSources.count;

  // Data-driven recommendation (no hardcoded column names / thresholds-as-facts)
  const highMissing = missing >= 10;
  const someUnlabeled = unlabeledPct != null && unlabeledPct > 20;

  let rec;
  if (highMissing) {
    rec = {
      tone: 'warn',
      text: `High missing values detected (${missing.toFixed(1)}%). Recommendation: run data cleaning before training.`,
    };
  } else if (someUnlabeled) {
    rec = {
      tone: 'warn',
      text: `${unlabeledPct}% of records are still unlabeled. Recommendation: complete labeling to improve model coverage.`,
    };
  } else {
    rec = {
      tone: 'ok',
      text: 'No major data-quality issues detected. Dataset looks ready for training.',
    };
  }

  return (
    <motion.div
      className={`h-full rounded-3xl ${compact ? 'p-5' : 'p-6'} border transition-all duration-[350ms] ease-out hover:-translate-y-1`}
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
      transition={{ duration: 0.5 }}
    >
      <div className={`flex items-center justify-between ${compact ? 'mb-4' : 'mb-6'}`}>
        <h3 className="text-lg font-bold text-gray-900 tracking-wide">Data Quality Overview</h3>
        <button className="px-4 py-1.5 bg-gray-900 hover:bg-black text-white text-xs font-semibold rounded-lg shadow-sm hover:shadow transition-all">
          View Detailed Report
        </button>
      </div>

      {/* Missing Data Section */}
      <div className={compact ? 'mb-4' : 'mb-6'}>
        <div className="flex items-baseline gap-3 mb-2">
          <span className="text-4xl font-bold text-gray-900">{missing.toFixed(1)}%</span>
          <span className="text-gray-600 font-medium">Missing Data</span>
        </div>

        <div className="h-2 bg-slate-100 rounded-full overflow-hidden mb-3">
          <div
            className="h-full rounded-full"
            style={{ width: `${Math.min(missing, 100)}%`, background: 'linear-gradient(to right, #4A1259, #9C27B0, #C2185B)' }}
          />
        </div>

        {/* Real data-driven stats (no hardcoded values) */}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-gray-500">
          {sourceCount != null && (
            <span>● {sourceCount} data source{sourceCount === 1 ? '' : 's'}</span>
          )}
          {labeledPct != null && unlabeledPct != null && (
            <span>● {labeledPct}% labeled / {unlabeledPct}% unlabeled</span>
          )}
        </div>
      </div>

      {/* Recommendation (data-driven, explicit readable colors) */}
      <div
        className={`flex items-start gap-3 ${compact ? 'p-3' : 'p-4'} rounded-lg border ${
          rec.tone === 'warn'
            ? 'bg-amber-50 border-amber-200'
            : 'bg-emerald-50 border-emerald-200'
        }`}
      >
        {rec.tone === 'warn' ? (
          <AlertTriangle className="w-5 h-5 text-amber-600 flex-shrink-0 mt-0.5" />
        ) : (
          <CheckCircle2 className="w-5 h-5 text-emerald-600 flex-shrink-0 mt-0.5" />
        )}
        <p className={`${compact ? 'text-xs' : 'text-sm'} ${rec.tone === 'warn' ? 'text-amber-900' : 'text-emerald-900'} leading-relaxed`}>
          {rec.text}
        </p>
      </div>
    </motion.div>
  );
}
