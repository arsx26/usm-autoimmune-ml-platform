import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import * as Tooltip from '@radix-ui/react-tooltip';
import { authAPI, dashboardAPI, mlAPI } from '../services/api';
import { explainabilityAPI } from '../services/api-complete';
import DashboardLayout from '../components/DashboardLayout';
import PageHeader from '../components/PageHeader';

// Phase 3 Dashboard Components
import { DatasetStatusCard, BestModelCard, TrainedModelsCard, ClinicalUseCard } from '../components/dashboard/StatusCards';
import { NeedsAttentionPanel } from '../components/dashboard/NeedsAttentionPanel';
import { DataQualityOverviewPanel } from '../components/dashboard/DataQualityOverviewPanel';
import { ModelPerformancePanel } from '../components/dashboard/ModelPerformancePanel';
import { FeatureImportancePanel } from '../components/dashboard/FeatureImportancePanel';
import { SystemInsightsPanel } from '../components/dashboard/SystemInsightsPanel';

import {
  Cpu,
  ChevronRight,
  AlertCircle,
  Database,
  List,
  Play,
  Upload,
  Brain,
} from 'lucide-react';

export default function DashboardPage() {
  const navigate = useNavigate();
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);
  // Real data from API
  const [stats, setStats] = useState({
    totalDatasets: 0,
    totalRecords: 0,
    modelsDeployed: 0,
    trainingJobs: 0,
    promotedModels: 0,
    labeledRecords: 0,
    unlabeledRecords: 0,
    totalUsers: 0,
    totalPatients: 0,
    dataQualityIssues: 0,    // records awaiting labels (real count)
    dataQualityLabeledPct: 0 // % of records labeled (real)
  });

  const [alerts, setAlerts] = useState([]);
  const [recentActivity, setRecentActivity] = useState([]);
  const [attention, setAttention] = useState([]);
  
  // Dashboard panel data
  const [modelPerformance, setModelPerformance] = useState({
    accuracy: 0,
    rocAuc: 0,
    precision: 0,
    f1Score: 0,
    bestModelName: '',
    runs: []
  });
  const [featureImportance, setFeatureImportance] = useState([]);
  const [featureImportanceMeta, setFeatureImportanceMeta] = useState(null);
  const [dataQuality, setDataQuality] = useState({
    missingPercent: 0,
    classImbalance: { hospital_a: 50, hospital_b: 50 },
    outliers: 0,
    dataSources: { count: 0, distribution: '0%' }
  });

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      // Load user data
      const userData = await authAPI.getCurrentUser();
      setUser(userData);
      
      // Load dashboard statistics
      const dashboardData = await dashboardAPI.getAllStats({
        includeAdminStats: Boolean(userData?.is_superuser)
      });
      
      // Filter data by current user (unless superuser)
      const currentUserId = userData?.id;
      const currentUsername = userData?.username;
      const isSuperuser = userData?.is_superuser;
      
      
      // Process uploads data (filter by user unless superuser)
      const uploadsData = dashboardData.uploads;
      
      const userUploads = isSuperuser ? uploadsData.uploads : (uploadsData.uploads || []).filter(u => {
        // Use backend's is_owner field if available (most reliable)
        if (u.is_owner !== undefined) {
          return u.is_owner === true;
        }
        
        // Fallback: Check multiple possible ID and username fields with flexible matching
        const userIdMatch = String(u.user_id) === String(currentUserId) || 
                           String(u.uploaded_by_id) === String(currentUserId);
        
        // Flexible username matching - case insensitive and partial
        const uploadedByLower = (u.uploaded_by || '').toLowerCase();
        const currentUserLower = (currentUsername || '').toLowerCase();
        const usernameMatch = uploadedByLower === currentUserLower || 
                             uploadedByLower.includes(currentUserLower) ||
                             currentUserLower.includes(uploadedByLower);
        
        const match = userIdMatch || usernameMatch;
        
        return match;
      });
      
      const totalDatasets = userUploads.length;
      const totalRecordsFromUploads = userUploads.reduce((sum, upload) => {
        return sum + (upload.row_count || 0);
      }, 0) || 0;
      
      // Process labeling data
      const labelingData = dashboardData.labeling;
      const labeledCount = labelingData.labeled_count || 0;
      const unlabeledCount = labelingData.unlabeled_count || 0;
      // API field is total_records (not total); the old key was always undefined,
      // so the denominator silently fell back to the uploads row-count sum.
      const totalRecords = labelingData.total_records || labelingData.total || totalRecordsFromUploads;
      
      // Process platform data
      const platformData = dashboardData.platform;
      const totalUsers = platformData.users?.total || 0;
      const totalPatients = platformData.patients?.total || 0;
      
      // Process ML models data — backend already scopes /ml/models/list to the
      // current user (admins see all); the response has no user_id/username field
      // to re-filter on here.
      const modelsData = dashboardData.models;
      const userModels = modelsData.models || [];
      const totalModels = userModels.length;
      
      // Process training data (filter by user unless superuser)
      const trainingData = dashboardData.training;
      const userJobs = isSuperuser ? trainingData.jobs : (trainingData.jobs || []).filter(j => 
        String(j.user_id) === String(currentUserId) || j.username === currentUsername
      );
      // "Currently training" must mean genuinely-active jobs, not orphans. Many
      // jobs get stuck in 'running' for days/months (no heartbeat), so a raw
      // status count is misleading — require the job to have started recently.
      const DAY_MS = 24 * 60 * 60 * 1000;
      const runningJobs = userJobs.filter(job => {
        if (job.status !== 'running' && job.status !== 'queued') return false;
        const started = new Date(job.created_at || job.started_at || 0).getTime();
        return started > 0 && (Date.now() - started) < DAY_MS;
      }).length;

      // Update stats
      setStats(prev => ({
        ...prev,
        totalDatasets,
        totalRecords,
        labeledRecords: labeledCount,
        unlabeledRecords: unlabeledCount,
        totalUsers,
        totalPatients,
        modelsDeployed: totalModels,
        trainingJobs: runningJobs,
        promotedModels: (userModels || []).filter(m => m.is_promoted).length
      }));
      
      // Generate alerts from data
      const newAlerts = [];
      const progressPct = labelingData.progress_percentage || 0;
      
      if (progressPct < 50) {
        newAlerts.push({
          type: 'warning',
          message: `Only ${progressPct.toFixed(1)}% of records labeled`,
          time: 'now'
        });
      }
      
      if (unlabeledCount > 1000) {
        newAlerts.push({
          type: 'info',
          message: `${unlabeledCount.toLocaleString()} records need labeling`,
          time: 'now'
        });
      }
      
      if (totalDatasets === 0) {
        newAlerts.push({
          type: 'info',
          message: 'No datasets uploaded yet. Upload your first dataset to get started.',
          time: 'now'
        });
      }
      
      setAlerts(newAlerts);

      // ========================================
      // "NEEDS ATTENTION" WORK QUEUE (real signals only)
      // ========================================
      // Jobs running but not started in the last 24h are stuck orphans, not
      // genuine training (no heartbeat on this platform).
      const totalRunning = trainingData.running_jobs ?? 0;
      const staleJobs = Math.max(0, totalRunning - runningJobs);
      const failedJobs = trainingData.failed_jobs ?? 0;
      const labelPct = totalRecords > 0 ? Math.round((labeledCount / totalRecords) * 100) : 0;
      setAttention([
        {
          key: 'label',
          count: unlabeledCount,
          label: 'records to label',
          desc: `Labeling is ${labelPct}% complete`,
          route: '/data-preparation',
          tone: 'amber',
        },
        {
          key: 'failed',
          count: failedJobs,
          label: 'failed training runs',
          desc: 'Across all your jobs — review errors or clean up',
          route: '/training',
          tone: 'rose',
        },
        {
          key: 'stale',
          count: staleJobs,
          label: 'jobs stuck running',
          desc: 'No progress in over 24h — likely orphaned, safe to cancel',
          route: '/training',
          tone: 'slate',
        },
      ]);

      // ========================================
      // FETCH MODEL PERFORMANCE DATA
      // ========================================
      // Shared across the performance + feature-importance panels so both
      // describe the same model.
      let showcaseModelId = null;
      // The model registry (/ml/models/list, already in userModels) carries the
      // REAL per-model test metrics (test_accuracy/precision/f1) and feature_count.
      // The training-history jobs do not, which is why the panel used to show
      // Accuracy/Precision/F1 as N/A. Source everything from userModels instead.
      try {
        const scored = (userModels || []).filter(m => m.oof_auc != null || m.test_auc != null);

        if (scored.length > 0) {
          // Pick ONE coherent showcase model so the headline, the metric tiles
          // and the feature-importance panel all describe the same model.
          // Prefer promoted (in clinical use) and multi-feature models over a
          // degenerate 1-feature experiment that just happens to be newest.
          // Deprioritise ensembles: a stacking model's "features" are its base
          // models, so it would make the "Top predictive biomarkers" panel list
          // model names (xgboost, random_forest…) instead of actual biomarkers.
          const isEnsemble = (m) =>
            Boolean(m.meta_learner_type) ||
            (m.model_name || '').includes('ensemble') ||
            (Array.isArray(m.base_model_ids) && m.base_model_ids.length > 0);
          const rank = (m) =>
            (m.is_promoted ? 1000 : 0) +
            ((m.feature_count || 0) > 1 ? 100 : 0) -
            (isEnsemble(m) ? 400 : 0);
          const showcase = [...scored].sort((a, b) => {
            const r = rank(b) - rank(a);
            if (r !== 0) return r;
            const t = new Date(b.trained_at || 0) - new Date(a.trained_at || 0);
            if (t !== 0) return t;
            return (b.oof_auc || 0) - (a.oof_auc || 0);
          })[0];

          const pct = (v) => (v != null ? parseFloat((v * 100).toFixed(2)) : null);

          // Per-run trend: recent scored models, newest first (panel reverses it)
          const abbr = (name) => {
            const map = {
              logistic_regression: 'LogReg', random_forest: 'RF', xgboost: 'XGB',
              ensemble: 'Ens', lightgbm: 'LGBM', decision_tree: 'Tree',
              gradient_boosting: 'GBM', svm: 'SVM', knn: 'kNN'
            };
            return map[name] || (name ? name.slice(0, 6) : 'Model');
          };
          const seenAbbr = {};
          const trend = [...scored]
            .sort((a, b) => new Date(b.trained_at || 0) - new Date(a.trained_at || 0))
            .slice(0, 6);

          setModelPerformance({
            accuracy: pct(showcase.test_accuracy),
            rocAuc: showcase.oof_auc ?? showcase.test_auc ?? 0,
            precision: pct(showcase.test_precision),
            f1Score: pct(showcase.test_f1),
            bestModelName: showcase.model_name || 'Model',
            showcaseModelId: showcase.model_id,
            featureCount: showcase.feature_count ?? null,
            runs: trend.map((m) => {
              const base = abbr(m.model_name);
              seenAbbr[base] = (seenAbbr[base] || 0) + 1;
              const label = seenAbbr[base] > 1 ? `${base} ${seenAbbr[base]}` : base;
              return {
                id: label,                       // short, unique x-axis label
                model: m.model_name || 'Model',  // full name for the tooltip
                accuracy: ((m.oof_auc ?? m.test_auc ?? 0) * 100).toFixed(1),
                status: 'Ready'
              };
            })
          });

          // Remember which model the panel is describing, so feature importance
          // below pulls from the SAME model (not an unrelated newest one).
          showcaseModelId = showcase.model_id;
        }
      } catch (err) {
        console.error('Error loading model performance:', err);
      }
      
      // ========================================
      // FETCH FEATURE IMPORTANCE
      // ========================================
      try {
        // Describe the SAME model the performance panel shows (the showcase),
        // not just userModels[0] — which is often a degenerate 1-feature
        // experiment that renders as a single lonely bar.
        const fiModelId = showcaseModelId
          || (userModels && userModels[0] && (userModels[0].model_id || userModels[0].id));
        if (fiModelId) {
          const importanceData = await explainabilityAPI.getGlobalFeatureImportance(fiModelId);

          if (importanceData.feature_importance?.length) {
            // Use importance_pct (always a 0-100 share of the ranked set) rather
            // than the raw importance value, since coef_-based models (e.g.
            // logistic regression) aren't normalized to sum to 1 like tree
            // models are — this keeps the dashboard bar chart math sane
            // regardless of which model type produced it.
            const topFeatures = importanceData.feature_importance
              .slice(0, 6)
              .map(f => ({
                name: f.feature || f.name,
                score: (f.importance_pct / 100).toFixed(3),
                modelName: importanceData.model_name,
                trainedAt: importanceData.trained_at
              }));
            setFeatureImportance(topFeatures);
            setFeatureImportanceMeta({
              modelName: importanceData.model_name,
              trainedAt: importanceData.trained_at,
              featureCount: importanceData.feature_importance.length
            });
          }
        }
      } catch (err) {
        console.error('Error loading feature importance:', err);
        // Never fabricate feature importance — leave it empty so the panel shows
        // an honest "no trained model" state instead of fake clinical features.
        setFeatureImportance([]);
      }
      
      // ========================================
      // CALCULATE DATA QUALITY METRICS
      // ========================================
      try {
        const totalRecordCount = totalRecords || 0;
        // The only data-quality signal we can measure honestly here is labeling
        // completeness. We do NOT estimate outliers/missing cells (there's no
        // detector behind it) — fabricated numbers have no place on a clinical
        // research dashboard.
        const unlabeled = unlabeledCount || 0;
        const labeledPct = totalRecordCount > 0 ? (labeledCount / totalRecordCount) * 100 : 0;
        const unlabeledPct = totalRecordCount > 0 ? 100 - labeledPct : 0;

        // Update stats with data quality metrics (real counts only)
        setStats(prev => ({
          ...prev,
          dataQualityIssues: unlabeled,       // records awaiting labels
          dataQualityLabeledPct: labeledPct   // % of records labeled
        }));

        setDataQuality({
          missingPercent: unlabeledPct,
          classImbalance: {
            hospital_a: Math.round(labeledPct),
            hospital_b: Math.round(unlabeledPct)
          },
          outliers: 0,
          dataSources: {
            // Scope to the current user's datasets, same as the "Datasets
            // Ingested" card — the two must never disagree.
            count: totalDatasets,
            distribution: `${Math.round(labeledPct)}%`
          }
        });
      } catch (err) {
        console.error('Error calculating data quality:', err);
      }
      
      // ========================================
      // UNIFIED ACTIVITY FEED - USER-SPECIFIC
      // ========================================
      const allActivities = [];
      
      // 1. Upload activities (use filtered userUploads)
      userUploads.forEach(upload => {
        const fileName = upload.file_name || upload.dataset_name || 'Unnamed dataset';
        const rowCount = upload.row_count || 0;
        
        allActivities.push({
          timestamp: new Date(upload.uploaded_at || upload.created_at),
          user: upload.uploaded_by || 'System',
          activity: `Uploaded ${fileName} (${rowCount.toLocaleString()} rows)`,
          status: upload.is_deleted ? 'error' : 'success',
          type: 'upload'
        });
      });
      
      // 2. Training job activities (use filtered userJobs)
      userJobs.forEach(job => {
        const userName = job.user_full_name || job.username || 'Unknown User';
        const modelName = job.model_name || job.job_type?.replace('_', ' ');
        
        // Job started
        if (job.created_at) {
          allActivities.push({
            timestamp: new Date(job.created_at),
            user: userName,
            activity: `Started training: ${modelName}`,
            status: 'info',
            type: 'training_start'
          });
        }
        
        // Job completed/failed
        if (job.completed_at) {
          const isSuccess = job.status === 'completed';
          const aucText = job.oof_auc ? ` (AUC: ${job.oof_auc.toFixed(3)})` : '';
          allActivities.push({
            timestamp: new Date(job.completed_at),
            user: userName,
            activity: isSuccess 
              ? `Completed training: ${modelName}${aucText}`
              : `Training failed: ${modelName}`,
            status: isSuccess ? 'success' : 'error',
            type: isSuccess ? 'training_complete' : 'training_failed'
          });
        }
      });
      
      // 3. Model deployment activities (use filtered userModels)
      userModels.forEach(model => {
        if (model.trained_at) {
          allActivities.push({
            timestamp: new Date(model.trained_at),
            user: 'System', // Models don't have user info yet
            activity: `Model deployed: ${model.model_name} (${model.model_type})`,
            status: 'info',
            type: 'model_deploy'
          });
        }
      });
      
      // Sort by timestamp (most recent first) and take top 20
      allActivities.sort((a, b) => b.timestamp - a.timestamp);
      
      // Format for display
      const formattedActivities = allActivities.slice(0, 20).map((activity, idx) => ({
        no: idx + 1,
        user: activity.user,
        time: formatTimeAgo(activity.timestamp),
        activity: activity.activity,
        status: activity.status,
        type: activity.type
      }));
      
      setRecentActivity(formattedActivities);
      
    } catch (error) {
      console.error('Failed to load dashboard data:', error);
      if (error.response?.status === 401) {
        navigate('/login');
      } else {
        // Show error alert
        setAlerts([{
          type: 'error',
          message: 'Failed to load dashboard data. Showing partial information.',
          time: 'now'
        }]);
      }
    } finally {
      setLoading(false);
    }
  };
  
  // Helper function to format time ago
  const formatTimeAgo = (dateString) => {
    if (!dateString) return 'Unknown';
    try {
      const date = new Date(dateString);
      const now = new Date();
      const diffMs = now - date;
      const diffMins = Math.floor(diffMs / 60000);
      const diffHours = Math.floor(diffMs / 3600000);
      const diffDays = Math.floor(diffMs / 86400000);
      
      if (diffMins < 1) return 'just now';
      if (diffMins < 60) return `${diffMins}m ago`;
      if (diffHours < 24) return `${diffHours}h ago`;
      if (diffDays === 1) return 'yesterday';
      if (diffDays < 7) return `${diffDays}d ago`;
      return date.toLocaleDateString();
    } catch (e) {
      return 'Unknown';
    }
  };

  if (loading) {
    return (
      <div className="min-h-screen bg-gray-bg flex items-center justify-center">
        <div className="flex flex-col items-center gap-4">
          <div className="w-12 h-12 border-4 border-purple-primary border-t-transparent rounded-full animate-spin"></div>
          <p className="text-sm text-gray-muted">Loading platform...</p>
        </div>
      </div>
    );
  }

  // Get current time greeting
  const getGreeting = () => {
    const hour = new Date().getHours();
    if (hour < 12) return 'Good morning';
    if (hour < 18) return 'Good afternoon';
    return 'Good evening';
  };

  // Format current date
  const getCurrentDate = () => {
    const options = { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' };
    return new Date().toLocaleDateString('en-US', options);
  };

  return (
    <DashboardLayout>
      {/* ═══ PAGE HEADER ═══ */}
      <PageHeader title="Dashboard" user={user} />

      {/* ═══ CONTENT ═══ */}
      <main className="flex-1 overflow-y-auto p-6 transition-colors relative" style={{ 
        zoom: 0.78,
        background: '#FAFBFC'
      }}>
        {/* ── Ambient glow orbs ── */}
        <div aria-hidden="true" className="pointer-events-none fixed inset-0 overflow-hidden" style={{ zIndex: 0 }}>
          {/* Top-right: large soft violet orb */}
          <div style={{
            position: 'absolute', top: '-120px', right: '-100px',
            width: '520px', height: '520px', borderRadius: '50%',
            background: 'radial-gradient(circle, rgba(139,92,246,0.07) 0%, rgba(139,92,246,0.03) 45%, transparent 70%)',
            filter: 'blur(40px)',
          }} />
          {/* Bottom-left: indigo orb */}
          <div style={{
            position: 'absolute', bottom: '80px', left: '-80px',
            width: '420px', height: '420px', borderRadius: '50%',
            background: 'radial-gradient(circle, rgba(99,102,241,0.055) 0%, rgba(99,102,241,0.02) 50%, transparent 70%)',
            filter: 'blur(50px)',
          }} />
          {/* Centre-right: warm rose accent */}
          <div style={{
            position: 'absolute', top: '38%', right: '8%',
            width: '280px', height: '280px', borderRadius: '50%',
            background: 'radial-gradient(circle, rgba(236,72,153,0.035) 0%, transparent 65%)',
            filter: 'blur(35px)',
          }} />
          {/* Mid-left: sky accent */}
          <div style={{
            position: 'absolute', top: '20%', left: '14%',
            width: '200px', height: '200px', borderRadius: '50%',
            background: 'radial-gradient(circle, rgba(14,165,233,0.04) 0%, transparent 65%)',
            filter: 'blur(30px)',
          }} />
          {/* Subtle noise-like grid overlay for depth */}
          <div style={{
            position: 'absolute', inset: 0,
            backgroundImage: `
              linear-gradient(rgba(15,23,42,0.012) 1px, transparent 1px),
              linear-gradient(90deg, rgba(15,23,42,0.012) 1px, transparent 1px)
            `,
            backgroundSize: '48px 48px',
          }} />
        </div>

        {/* All content sits above orbs */}
        <div className="relative" style={{ zIndex: 1 }}>
        {/* Hero Header - Premium Executive Style */}
        <motion.div 
          className="mb-5 relative"
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
        >
          <div className="relative py-5">
            <div className="flex items-center justify-between">
              <div>
                <h1 className="font-syne text-[28px] font-semibold leading-tight mb-1.5 text-[#0A0118] tracking-tight">
                  Welcome back, {user?.full_name?.split(' ')[0] || 'there'}
                </h1>
                <div className="space-y-0.5">
                  <p className="text-[13px] text-[#1A0633] font-semibold tracking-wide">
                    Autoimmune Intelligence Platform
                  </p>
                  <div className="flex items-center gap-4 text-[11px] text-[#64748B]">
                    <span className="flex items-center gap-1.5">
                      <span className="w-1.5 h-1.5 rounded-full bg-green-500 animate-pulse"></span>
                      System status: <span className="font-semibold text-green-600">Operational</span>
                    </span>
                    <span className="text-[#94A3B8]">•</span>
                    <span>
                      Last sync: <span className="font-medium">Today at {new Date().toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' })}</span>
                    </span>
                  </div>
                </div>
              </div>
              <button
                onClick={() => navigate('/data-preparation')}
                className="flex items-center gap-2 px-5 py-2.5 text-white rounded-xl font-semibold shadow-lg hover:shadow-xl transition-all hover:scale-105"
                style={{ background: 'linear-gradient(135deg, #0A0118 0%, #1A0633 100%)' }}
              >
                <Upload className="w-4 h-4" />
                <span>Upload File Now</span>
              </button>
            </div>
          </div>
        </motion.div>

        {/* Greeting Card - OPTION 1: Darker Card (COMMENTED - uncomment to use) */}
        {/*
        <motion.div 
          className="mb-5 relative"
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          whileHover={{ scale: 1.01 }}
        >
          <div className="relative bg-gradient-to-br from-purple-900 via-indigo-900 to-purple-950 dark:from-purple-950/80 dark:via-indigo-950/80 dark:to-purple-950/80 rounded-2xl border-2 border-purple-500/60 dark:border-purple-400/40 p-5 shadow-[0_20px_60px_rgba(168,85,247,0.5)] dark:shadow-[0_20px_60px_rgba(168,85,247,0.3)] backdrop-blur-sm relative overflow-hidden">
            <div className="absolute inset-0 bg-gradient-to-r from-purple-600/20 via-fuchsia-600/20 to-purple-600/20 animate-gradient" style={{ backgroundSize: '200% 200%' }}></div>
            <div className="flex items-center justify-between relative z-10">
              <div>
                <h1 className="font-syne text-[22px] font-bold text-white drop-shadow-lg leading-tight mb-1.5">
                  {getGreeting()}, <span className="text-purple-200 dark:text-purple-300">{user?.username || 's.nasrin'}</span>
                </h1>
                <p className="text-[13px] text-purple-100/90 dark:text-purple-200/70">
                  {getCurrentDate()} · Last Updated: Today
                </p>
              </div>
            </div>
          </div>
        </motion.div>
        */}

        {/* Needs-attention work queue (real signals) */}
        <NeedsAttentionPanel items={attention} onNavigate={navigate} />

        {/* Phase 3: Status Cards Row - 4 Cards */}
        <motion.div
          className="grid grid-cols-4 gap-4 mb-6"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.2 }}
        >
          <motion.div whileHover={{ scale: 1.02, y: -3 }} transition={{ type: "spring", stiffness: 300 }} onClick={() => navigate('/data-preparation')} className="cursor-pointer">
            <DatasetStatusCard
              count={stats.totalDatasets}
            />
          </motion.div>
          <motion.div whileHover={{ scale: 1.02, y: -3 }} transition={{ type: "spring", stiffness: 300 }} onClick={() => navigate('/models')} className="cursor-pointer">
            <ClinicalUseCard count={stats.promotedModels} />
          </motion.div>
          <motion.div whileHover={{ scale: 1.02, y: -3 }} transition={{ type: "spring", stiffness: 300 }} onClick={() => navigate('/models')} className="cursor-pointer">
            <BestModelCard
              auc={modelPerformance.rocAuc}
              modelName={modelPerformance.bestModelName}
              accuracy={modelPerformance.accuracy}
            />
          </motion.div>
          <motion.div whileHover={{ scale: 1.02, y: -3 }} transition={{ type: "spring", stiffness: 300 }} onClick={() => navigate('/models')} className="cursor-pointer">
            <TrainedModelsCard
              count={stats.modelsDeployed}
              training={stats.trainingJobs}
            />
          </motion.div>
        </motion.div>

        {/* Recent Predictions Panel */}
        <RecentPredictionsPanel navigate={navigate} />

        {/* Main dashboard layout: Model Performance + Feature Importance side by
            side (comparable heights), with Data Quality as a full-width row below
            so the feature panel sizes to its content instead of stretching. */}
        <div className="grid grid-cols-[minmax(0,1fr),380px] gap-4 mb-4 items-start">
          <ModelPerformancePanel
            performance={modelPerformance}
          />

          <FeatureImportancePanel
            compact
            features={featureImportance}
            meta={featureImportanceMeta}
            onViewAll={() => navigate('/features')}
          />
        </div>

        <div className="mb-4">
          <DataQualityOverviewPanel
            data={dataQuality}
          />
        </div>
        </div>{/* end z-index wrapper */}
      </main>
    </DashboardLayout>
  );
}

// ═══ COMPONENTS ═══

function MetricCard({ label, value, subtitle, icon, color }) {
  return (
    <motion.div 
      className="relative group"
      whileHover={{ scale: 1.02, y: -4 }}
      transition={{ type: "spring", stiffness: 300, damping: 20 }}
    >
      {/* Subtle glow on hover */}
      <div className="absolute -inset-0.5 rounded-xl blur opacity-0 group-hover:opacity-30 transition-opacity duration-500" 
           style={{ background: `linear-gradient(135deg, ${color}40, ${color}20)` }}>
      </div>
      
      <div className="relative bg-white rounded-xl border border-gray-200/60 shadow-sm group-hover:shadow-lg transition-all overflow-hidden">
        {/* TOP ACCENT BAR */}
        <div className="h-[3px]" style={{ backgroundColor: color }} />

        <div className="p-4 flex items-center gap-4">
          {/* Icon */}
          <div className="flex-shrink-0 w-14 h-14 rounded-xl flex items-center justify-center" style={{ backgroundColor: `${color}15` }}>
            <div style={{ color: color }}>
              {icon}
            </div>
          </div>
          
          {/* Content */}
          <div className="flex-1 min-w-0">
            {/* Label */}
            <div className="text-[11px] font-medium text-[#888] uppercase tracking-wider mb-1">
              {label}
            </div>
            
            {/* Value */}
            <div className="text-[32px] font-semibold text-[#111] leading-none mb-1">
              {value}
            </div>
            
            {/* Subtitle */}
            <div className="text-[12px] text-[#888]">
              {subtitle}
            </div>
          </div>
        </div>
      </div>
    </motion.div>
  );
}

function StatCardClean({ value, label, status, trend }) {
  const getStatusBadge = () => {
    if (trend) return <span className="text-[9.5px] font-semibold px-2 py-0.5 rounded bg-[rgba(22,163,74,0.09)] text-[#16A34A]">{trend}</span>;
    if (status === 'running') return <span className="text-[9.5px] font-semibold px-2 py-0.5 rounded bg-[rgba(123,92,240,0.10)] text-[#7B5CF0]">2 running</span>;
    if (status === 'active') return <span className="text-[9.5px] font-semibold px-2 py-0.5 rounded bg-[rgba(123,92,240,0.10)] text-[#7B5CF0]">Active</span>;
    if (status === 'live') return <span className="text-[9.5px] font-semibold px-2 py-0.5 rounded bg-[rgba(123,92,240,0.10)] text-[#7B5CF0]">Live</span>;
    return null;
  };

  return (
    <div 
      className="bg-white rounded-xl border border-gray-200 border-t-[3px] border-t-[#5d0696] px-4 py-3.5 shadow-sm hover:shadow-lg hover:-translate-y-1 transition-all"
      style={{ boxShadow: '0 1px 3px 0 rgba(0, 0, 0, 0.1), 0 0 20px 0 rgba(123, 92, 240, 0.08)' }}
    >
      <div className="flex items-center justify-between mb-2">
        <div className="w-8 h-8 rounded-lg bg-[rgba(123,92,240,0.10)] flex items-center justify-center">
          <Database className="w-3.5 h-3.5 text-[#7B5CF0]" />
        </div>
        {getStatusBadge()}
      </div>
      <div className="font-syne text-[24px] font-bold text-[#0F0F11] leading-none">{value}</div>
      <div className="text-[10.5px] text-[#8585A0] font-medium mt-2">{label}</div>
    </div>
  );
}

function ActivityRow({ no, user, time, activity, status }) {
  // Generate profile image with first letter of username
  const getInitials = (username) => {
    return username.charAt(0).toUpperCase();
  };

  // Color variations for profile avatars
  const colorMap = {
    'testp22026': 'bg-[#7B5CF0]',
    'researcher_a': 'bg-[#10B981]',
    'researcher_b': 'bg-[#3B82F6]',
    'dr_ahmad': 'bg-[#F59E0B]',
    'dr_lim': 'bg-[#EF4444]'
  };

  const renderStatusIcon = () => {
    switch(status) {
      case 'success':
        return (
          <svg className="w-4 h-4" viewBox="0 0 16 16" fill="none">
            <circle cx="8" cy="8" r="7" fill="#10B981" fillOpacity="0.15"/>
            <path d="M5 8l2 2 4-4" stroke="#10B981" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
          </svg>
        );
      case 'error':
        return (
          <svg className="w-4 h-4" viewBox="0 0 16 16" fill="none">
            <circle cx="8" cy="8" r="7" fill="#EF4444" fillOpacity="0.15"/>
            <path d="M10 6L6 10M6 6l4 4" stroke="#EF4444" strokeWidth="1.5" strokeLinecap="round"/>
          </svg>
        );
      case 'warning':
        return (
          <svg className="w-4 h-4" viewBox="0 0 16 16" fill="none">
            <path d="M8 1L1 14h14L8 1z" fill="#F59E0B" fillOpacity="0.15"/>
            <path d="M8 6v3M8 11h.01" stroke="#F59E0B" strokeWidth="1.5" strokeLinecap="round"/>
          </svg>
        );
      case 'info':
        return (
          <svg className="w-4 h-4" viewBox="0 0 16 16" fill="none">
            <circle cx="8" cy="8" r="7" fill="#7B5CF0" fillOpacity="0.15"/>
            <path d="M8 7v4M8 5h.01" stroke="#7B5CF0" strokeWidth="1.5" strokeLinecap="round"/>
          </svg>
        );
      default:
        return null;
    }
  };

  return (
    <tr className="hover:bg-white/50 transition-colors border-b border-gray-200 last:border-0">
      <td className="px-3 py-2.5 text-[#8585A0]">{no}</td>
      <td className="px-3 py-2.5">
        <div className="flex items-center gap-2">
          <div className={`w-6 h-6 rounded-full ${colorMap[user] || 'bg-gray-400'} flex items-center justify-center text-white text-[10px] font-bold flex-shrink-0`}>
            {getInitials(user)}
          </div>
          <span className="text-[#0F0F11] font-medium">{user}</span>
        </div>
      </td>
      <td className="px-3 py-2.5 text-[#8585A0]">{time}</td>
      <td className="px-3 py-2.5 text-[#0F0F11]">{activity}</td>
      <td className="px-3 py-2.5 text-center">
        <div className="flex justify-center">
          {renderStatusIcon()}
        </div>
      </td>
    </tr>
  );
}

function LogEntry({ time, type, msg }) {
  const renderIcon = () => {
    switch(type) {
      case 'success':
        return (
          <svg className="w-3.5 h-3.5 flex-shrink-0" viewBox="0 0 16 16" fill="none">
            <circle cx="8" cy="8" r="7" fill="#10B981" fillOpacity="0.15"/>
            <path d="M5 8l2 2 4-4" stroke="#10B981" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
          </svg>
        );
      case 'error':
        return (
          <svg className="w-3.5 h-3.5 flex-shrink-0" viewBox="0 0 16 16" fill="none">
            <circle cx="8" cy="8" r="7" fill="#EF4444" fillOpacity="0.15"/>
            <path d="M10 6L6 10M6 6l4 4" stroke="#EF4444" strokeWidth="1.5" strokeLinecap="round"/>
          </svg>
        );
      case 'warning':
        return (
          <svg className="w-3.5 h-3.5 flex-shrink-0" viewBox="0 0 16 16" fill="none">
            <path d="M8 1L1 14h14L8 1z" fill="#F59E0B" fillOpacity="0.15"/>
            <path d="M8 6v3M8 11h.01" stroke="#F59E0B" strokeWidth="1.5" strokeLinecap="round"/>
          </svg>
        );
      case 'info':
        return (
          <svg className="w-3.5 h-3.5 flex-shrink-0" viewBox="0 0 16 16" fill="none">
            <circle cx="8" cy="8" r="7" fill="#7B5CF0" fillOpacity="0.15"/>
            <path d="M8 7v4M8 5h.01" stroke="#7B5CF0" strokeWidth="1.5" strokeLinecap="round"/>
          </svg>
        );
      default:
        return null;
    }
  };
  
  return (
    <div className="flex gap-3 text-[12px] hover:bg-white/40 px-2 py-1.5 rounded-lg transition-colors font-mono">
      <span className="text-[#8585A0] flex-shrink-0">{time}</span>
      {renderIcon()}
      <span className="text-[#0F0F11]">{msg}</span>
    </div>
  );
}

// Recent Predictions Panel Component
function RecentPredictionsPanel({ navigate }) {
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchPredictions = async () => {
      try {
        const { predictionHistoryAPI } = await import('../services/api-complete');
        const response = await predictionHistoryAPI.getHistory(5); // Get last 5 predictions
        setPredictions(response.predictions || []);
      } catch (error) {
        console.error('[Dashboard] Error loading predictions:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchPredictions();
  }, []);

  if (loading) {
    return (
      <motion.div
        className="bg-white rounded-2xl p-5 border border-gray-200 shadow-sm mb-6"
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, delay: 0.4 }}
      >
        <div className="flex items-center justify-center py-8">
          <div className="w-8 h-8 border-4 border-purple-primary border-t-transparent rounded-full animate-spin"></div>
        </div>
      </motion.div>
    );
  }

  // Only show predictions we can actually attribute. Right now the backend
  // doesn't persist model_id / dataset / target on batch predictions, so these
  // rows carry no meaningful content ("unknown" model, 109 predictions, nothing
  // else). Hide the panel entirely until that provenance is recorded, rather
  // than show a row of empty cards.
  const meaningfulPredictions = predictions.filter(
    (p) => p.model_id || (p.model_name && p.model_name !== 'unknown')
  );
  if (meaningfulPredictions.length === 0) {
    return null;
  }

  const formatDate = (dateString) => {
    try {
      const date = new Date(dateString);
      const now = new Date();
      const diffMs = now - date;
      const diffMins = Math.floor(diffMs / 60000);
      const diffHours = Math.floor(diffMs / 3600000);
      const diffDays = Math.floor(diffMs / 86400000);

      if (diffMins < 1) return 'Just now';
      if (diffMins < 60) return `${diffMins}m ago`;
      if (diffHours < 24) return `${diffHours}h ago`;
      if (diffDays < 7) return `${diffDays}d ago`;
      
      return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    } catch {
      return dateString;
    }
  };

  return (
    <motion.div
      className="bg-white rounded-2xl p-5 border border-gray-200 shadow-sm mb-6"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.6, delay: 0.4 }}
    >
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-sm font-semibold text-gray-900 uppercase tracking-wider">Recent Predictions</h3>
        <button 
          className="text-xs text-purple-600 hover:text-purple-700 font-medium"
          onClick={() => navigate('/predictions-history')}
        >
          View All →
        </button>
      </div>
      
      <div className="grid grid-cols-5 gap-3">
        {meaningfulPredictions.slice(0, 5).map((prediction, idx) => {
          const colorClasses = [
            { bg: 'bg-purple-50', icon: 'text-purple-600', iconBg: 'bg-purple-100' },
            { bg: 'bg-blue-50', icon: 'text-blue-600', iconBg: 'bg-blue-100' },
            { bg: 'bg-green-50', icon: 'text-green-600', iconBg: 'bg-green-100' },
            { bg: 'bg-orange-50', icon: 'text-orange-600', iconBg: 'bg-orange-100' },
            { bg: 'bg-pink-50', icon: 'text-pink-600', iconBg: 'bg-pink-100' }
          ];
          const colors = colorClasses[idx % 5];
          
          return (
            <div 
              key={prediction.batch_id}
              onClick={() => navigate('/predictions-history')}
              className={`flex items-start gap-3 p-3 ${colors.bg} rounded-lg hover:shadow-sm transition-all cursor-pointer`}
            >
              <div className={`w-8 h-8 rounded-lg ${colors.iconBg} flex items-center justify-center flex-shrink-0`}>
                <Brain className={`w-4 h-4 ${colors.icon}`} />
              </div>
              <div className="flex-1 min-w-0">
                <div className="text-xs font-medium text-gray-900 truncate">
                  {prediction.model_name && prediction.model_name !== 'unknown'
                    ? prediction.model_name
                    : 'Prediction run'}
                </div>
                <div className="text-xs text-gray-600 truncate">{prediction.total_predictions} predictions</div>
                <div className="text-xs text-gray-400 mt-1">{formatDate(prediction.predicted_at)}</div>
              </div>
            </div>
          );
        })}
      </div>
    </motion.div>
  );
}
