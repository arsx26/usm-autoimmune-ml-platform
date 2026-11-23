/**
 * Client-side derivation of ROC/PR/calibration/decision-curve/threshold-slider
 * metrics from raw (y_true, y_proba) pairs. Backend persists the raw pairs
 * once at training time; everything else here is computed from them so a new
 * chart never needs its own bespoke server-side endpoint.
 */

// Normalizes raw predictions into a canonical multiclass shape:
// { classes: string[], yTrueIdx: number[], proba: number[][] (N x K) }
// Most models return an N x K probability matrix with explicit class labels.
// The one exception (Ridge's decision_function sigmoid fallback) returns a
// flat array of positive-class scores with no class labels — inferred here
// from the two unique values in y_true.
export function normalizePredictions(yTrue, yProba, classes) {
  if (!yTrue?.length || !yProba?.length) return null;
  const isMatrix = Array.isArray(yProba[0]);
  if (isMatrix && classes?.length) {
    const classIndex = Object.fromEntries(classes.map((c, i) => [c, i]));
    const yTrueIdx = yTrue.map(v => (v in classIndex ? classIndex[v] : -1));
    return { classes, yTrueIdx, proba: yProba };
  }
  if (!isMatrix) {
    const uniq = Array.from(new Set(yTrue)).sort();
    if (uniq.length !== 2) return null;
    const classIndex = Object.fromEntries(uniq.map((c, i) => [c, i]));
    const yTrueIdx = yTrue.map(v => classIndex[v]);
    const proba = yProba.map(p => [1 - p, p]);
    return { classes: uniq, yTrueIdx, proba };
  }
  return null;
}

// One-vs-rest binary labels/scores for a chosen class index.
export function oneVsRest(norm, classIdx) {
  const yBin = norm.yTrueIdx.map(i => (i === classIdx ? 1 : 0));
  const scores = norm.proba.map(row => row[classIdx]);
  return { yBin, scores };
}

// Defaults to the least-prevalent class (the one most likely to be the
// clinically "rare condition of interest") for 3+ classes; index 1 for binary.
export function defaultClassIndex(norm) {
  if (norm.classes.length === 2) return 1;
  const counts = norm.classes.map((_, idx) => norm.yTrueIdx.filter(v => v === idx).length);
  let minIdx = 0;
  for (let i = 1; i < counts.length; i++) if (counts[i] < counts[minIdx]) minIdx = i;
  return minIdx;
}

// ROC curve points (fpr, tpr) swept over every distinct score, plus AUC via
// the trapezoidal rule (so it matches the curve drawn, not a separate formula).
export function computeROC(yBin, scores) {
  const n = yBin.length;
  const P = yBin.reduce((a, b) => a + b, 0);
  const N = n - P;
  if (P === 0 || N === 0) return { points: [], auc: null };
  const order = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  let tp = 0, fp = 0, aucSum = 0, prevFpr = 0, prevTpr = 0;
  const points = [{ fpr: 0, tpr: 0 }];
  for (const i of order) {
    if (yBin[i] === 1) tp++; else fp++;
    const tpr = tp / P, fpr = fp / N;
    aucSum += (fpr - prevFpr) * (tpr + prevTpr) / 2;
    points.push({ fpr, tpr });
    prevFpr = fpr; prevTpr = tpr;
  }
  return { points, auc: aucSum };
}

// Precision-recall curve points, plus the prevalence baseline (a flat line a
// no-skill classifier would score — the "honest view" ROC can hide on
// imbalanced clinical cohorts).
export function computePR(yBin, scores) {
  const n = yBin.length;
  const P = yBin.reduce((a, b) => a + b, 0);
  if (P === 0) return { points: [], prevalence: 0 };
  const order = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  let tp = 0, fp = 0;
  const points = [];
  for (const i of order) {
    if (yBin[i] === 1) tp++; else fp++;
    points.push({ recall: tp / P, precision: tp / (tp + fp) });
  }
  return { points, prevalence: P / n };
}

// Bootstrap resampling CI for AUC — the interval a ~3-point gap between two
// models' AUCs needs before it means anything on a small test set.
export function bootstrapAUC(yBin, scores, nBoot = 500) {
  const n = yBin.length;
  const aucs = [];
  for (let b = 0; b < nBoot; b++) {
    const yb = new Array(n), sb = new Array(n);
    for (let i = 0; i < n; i++) {
      const idx = Math.floor(Math.random() * n);
      yb[i] = yBin[idx]; sb[i] = scores[idx];
    }
    const { auc } = computeROC(yb, sb);
    if (auc != null) aucs.push(auc);
  }
  aucs.sort((a, b) => a - b);
  if (aucs.length === 0) return { lo: null, hi: null };
  return {
    lo: aucs[Math.floor(0.025 * aucs.length)],
    hi: aucs[Math.min(aucs.length - 1, Math.floor(0.975 * aucs.length))]
  };
}

// Confusion counts + sensitivity/specificity/PPV/NPV at an arbitrary
// probability threshold — what a threshold slider updates live.
export function confusionAtThreshold(yBin, scores, threshold) {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (let i = 0; i < yBin.length; i++) {
    const pred = scores[i] >= threshold ? 1 : 0;
    if (pred === 1 && yBin[i] === 1) tp++;
    else if (pred === 1 && yBin[i] === 0) fp++;
    else if (pred === 0 && yBin[i] === 0) tn++;
    else fn++;
  }
  return {
    tp, fp, tn, fn,
    sensitivity: tp + fn > 0 ? tp / (tp + fn) : null,
    specificity: tn + fp > 0 ? tn / (tn + fp) : null,
    ppv: tp + fp > 0 ? tp / (tp + fp) : null,
    npv: tn + fn > 0 ? tn / (tn + fn) : null
  };
}

// Reliability diagram bins: mean predicted probability vs observed frequency
// per bin — the calibration plot a Brier score alone can't show the shape of.
export function calibrationBins(yBin, scores, nBins = 10) {
  const bins = Array.from({ length: nBins }, () => ({ sumPred: 0, sumObs: 0, count: 0 }));
  for (let i = 0; i < yBin.length; i++) {
    const b = Math.min(nBins - 1, Math.max(0, Math.floor(scores[i] * nBins)));
    bins[b].sumPred += scores[i];
    bins[b].sumObs += yBin[i];
    bins[b].count += 1;
  }
  return bins
    .map((b, i) => (b.count > 0 ? {
      binLabel: `${Math.round(i / nBins * 100)}-${Math.round((i + 1) / nBins * 100)}%`,
      meanPredicted: b.sumPred / b.count,
      observedFrequency: b.sumObs / b.count,
      count: b.count
    } : null))
    .filter(Boolean);
}

// Score distribution, split by true class — shows at a glance how well
// positives and negatives separate.
export function scoreHistogram(yBin, scores, nBins = 20) {
  const posBins = Array(nBins).fill(0);
  const negBins = Array(nBins).fill(0);
  for (let i = 0; i < yBin.length; i++) {
    const b = Math.min(nBins - 1, Math.max(0, Math.floor(scores[i] * nBins)));
    if (yBin[i] === 1) posBins[b]++; else negBins[b]++;
  }
  return Array.from({ length: nBins }, (_, i) => ({
    bin: (i / nBins).toFixed(2),
    positive: posBins[i],
    negative: negBins[i]
  }));
}

// Decision curve analysis (net benefit vs threshold) — the clinical-paper
// framing of "treat if predicted risk exceeds threshold t".
export function decisionCurve(yBin, scores, thresholds) {
  const n = yBin.length;
  return thresholds.map(t => {
    const { tp, fp } = confusionAtThreshold(yBin, scores, t);
    const netBenefit = (tp / n) - (fp / n) * (t / (1 - t));
    return { threshold: t, netBenefit };
  });
}
