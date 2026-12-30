import { Tag, AlertTriangle, Clock, CheckCircle2, ArrowRight } from 'lucide-react';
import { motion } from 'framer-motion';

/**
 * "Needs your attention" work-queue.
 * Driven entirely by real signals the dashboard already has — no fabricated
 * counts. Only renders rows whose count > 0; when everything is clear it shows
 * a calm all-clear state instead of empty space.
 */
const TONES = {
  amber: { ring: 'border-amber-200', chip: 'bg-amber-100 text-amber-700', icon: 'text-amber-600' },
  rose:  { ring: 'border-rose-200',  chip: 'bg-rose-100 text-rose-700',   icon: 'text-rose-600' },
  slate: { ring: 'border-slate-200', chip: 'bg-slate-100 text-slate-600', icon: 'text-slate-500' },
};

const ICONS = { label: Tag, failed: AlertTriangle, stale: Clock };

export function NeedsAttentionPanel({ items = [], onNavigate }) {
  const active = items.filter((i) => (i.count || 0) > 0);

  return (
    <motion.section
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.15 }}
      className="mb-6"
    >
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
          Needs your attention
        </h3>
        {active.length > 0 && (
          <span className="text-xs text-slate-400">{active.length} item{active.length === 1 ? '' : 's'}</span>
        )}
      </div>

      {active.length === 0 ? (
        <div className="flex items-center gap-3 rounded-2xl border border-emerald-200 bg-emerald-50/60 px-5 py-4">
          <CheckCircle2 className="w-5 h-5 text-emerald-600 flex-shrink-0" />
          <p className="text-sm text-emerald-900 font-medium">
            Nothing needs attention right now — labeling is complete and no jobs are failing.
          </p>
        </div>
      ) : (
        <div className={`grid gap-3 ${active.length >= 3 ? 'md:grid-cols-3' : active.length === 2 ? 'md:grid-cols-2' : 'grid-cols-1'}`}>
          {active.map((item) => {
            const tone = TONES[item.tone] || TONES.slate;
            const Icon = ICONS[item.key] || Tag;
            return (
              <button
                key={item.key}
                onClick={() => onNavigate?.(item.route)}
                className={`group text-left rounded-2xl border ${tone.ring} bg-white px-4 py-4 flex items-start gap-3 transition-all hover:shadow-md hover:-translate-y-0.5`}
              >
                <span className={`mt-0.5 w-9 h-9 rounded-xl ${tone.chip} flex items-center justify-center flex-shrink-0`}>
                  <Icon className={`w-4.5 h-4.5 ${tone.icon}`} />
                </span>
                <span className="flex-1 min-w-0">
                  <span className="flex items-baseline gap-1.5">
                    <span className="text-2xl font-bold text-slate-900 leading-none">
                      {Number(item.count).toLocaleString()}
                    </span>
                    <span className="text-sm text-slate-600">{item.label}</span>
                  </span>
                  <span className="block text-xs text-slate-400 mt-1">{item.desc}</span>
                </span>
                <ArrowRight className="w-4 h-4 text-slate-300 group-hover:text-slate-500 transition-colors flex-shrink-0 mt-1" />
              </button>
            );
          })}
        </div>
      )}
    </motion.section>
  );
}
