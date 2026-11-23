/**
 * Chart-data derivation for the Explainability "Visual Insights" tab.
 * Single-scenario charts (waterfall, tornado) work off one SHAP result.
 * Cross-scenario charts (heatmap, strip/beeswarm) aggregate every patient
 * scenario analyzed in this session — there is no stored population dataset
 * to draw a true population SHAP summary from, so this is the honest
 * equivalent: real SHAP runs, just scoped to what's been analyzed so far.
 */

// Waterfall steps from base value to final prediction, one step per top
// feature (already sorted by |shap_value| from the backend), plus a final
// "Prediction" total bar. Each step carries an invisible "base" offset so a
// plain stacked bar chart draws a waterfall.
export function buildWaterfallSteps(baseValue, topFeatures) {
  let running = baseValue;
  const steps = [{
    label: 'Base value',
    base: 0,
    value: baseValue,
    display: baseValue,
    isTotal: true
  }];
  for (const f of topFeatures) {
    const start = running;
    running += f.shap_value;
    steps.push({
      label: f.feature,
      base: Math.min(start, running),
      value: Math.abs(f.shap_value),
      display: f.shap_value,
      isTotal: false,
      positive: f.shap_value > 0
    });
  }
  steps.push({
    label: 'Prediction',
    base: 0,
    value: running,
    display: running,
    isTotal: true
  });
  return steps;
}

// Tornado bar data: top features sorted by |shap_value| descending, signed
// for a diverging (red = increases risk, blue = decreases) bar chart.
export function buildTornadoData(topFeatures, limit = 12) {
  return topFeatures
    .slice(0, limit)
    .sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value))
    .map(f => ({
      feature: f.feature,
      shapValue: f.shap_value,
      featureValue: f.feature_value,
      positive: f.shap_value > 0
    }));
}

// The union of each scenario's top-K features, ranked by mean |shap_value|
// across scenarios that have it — the shared axis for the heatmap/strip plot.
export function rankSharedFeatures(scenarios, limit = 8) {
  const agg = {};
  for (const sc of scenarios) {
    for (const f of sc.shapResult?.top_features || []) {
      if (!agg[f.feature]) agg[f.feature] = { feature: f.feature, sum: 0, count: 0 };
      agg[f.feature].sum += Math.abs(f.shap_value);
      agg[f.feature].count += 1;
    }
  }
  return Object.values(agg)
    .map(a => ({ feature: a.feature, meanAbs: a.sum / a.count }))
    .sort((a, b) => b.meanAbs - a.meanAbs)
    .slice(0, limit)
    .map(a => a.feature);
}

// Heatmap matrix: rows = scenarios, columns = shared features, cell = that
// scenario's shap_value for that feature (null if the feature wasn't in its
// top-K, rendered as a gap rather than a fabricated zero).
export function buildHeatmapMatrix(scenarios, features) {
  return scenarios.map(sc => {
    const byFeature = Object.fromEntries(
      (sc.shapResult?.top_features || []).map(f => [f.feature, f])
    );
    return {
      scenarioId: sc.id,
      scenarioLabel: sc.label,
      cells: features.map(feat => {
        const f = byFeature[feat];
        return f ? { feature: feat, shapValue: f.shap_value, featureValue: f.feature_value } : null;
      })
    };
  });
}

// Strip/beeswarm data per feature: one point per scenario that has it,
// x = shap_value, colored by that scenario's raw feature value (min-max
// normalized per-feature so color is comparable across scenarios).
export function buildStripData(scenarios, features) {
  return features.map(feature => {
    const points = scenarios
      .map(sc => {
        const f = (sc.shapResult?.top_features || []).find(x => x.feature === feature);
        return f ? { scenarioLabel: sc.label, shapValue: f.shap_value, featureValue: f.feature_value } : null;
      })
      .filter(Boolean);
    const values = points.map(p => p.featureValue);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const range = max - min;
    return {
      feature,
      points: points.map(p => ({
        ...p,
        norm: range > 0 ? (p.featureValue - min) / range : 0.5
      }))
    };
  }).filter(f => f.points.length > 0);
}

// Diverging red/blue for SHAP sign (matches the convention already used on
// the Comparison/Registry pages: rose = increases risk, emerald = decreases).
export const SHAP_POSITIVE_COLOR = '#E11D48';
export const SHAP_NEGATIVE_COLOR = '#059669';

// Sequential amber scale for raw feature-value intensity (0..1 normalized) —
// a different hue from the sign colors above so the two encodings never read
// as the same thing.
export function featureValueColor(norm) {
  const t = Math.max(0, Math.min(1, norm ?? 0.5));
  const light = [254, 243, 199];   // amber-100
  const dark = [120, 53, 15];      // amber-900
  const rgb = light.map((c, i) => Math.round(c + (dark[i] - c) * t));
  return `rgb(${rgb.join(',')})`;
}

// Diverging color for a heatmap cell's shap_value, scaled by the matrix's
// own max absolute value so intensity is comparable across the grid.
export function shapDivergingColor(value, maxAbs) {
  if (value == null || !maxAbs) return '#F3F4F6';
  const t = Math.min(1, Math.abs(value) / maxAbs);
  const color = value >= 0 ? [225, 29, 72] : [5, 150, 105]; // rose-600 / emerald-600
  const bg = [255, 255, 255];
  const rgb = bg.map((c, i) => Math.round(c + (color[i] - c) * (0.15 + t * 0.85)));
  return `rgb(${rgb.join(',')})`;
}
