/**
 * Training Jobs Page - Enhanced with Model Selection & API Integration
 * Complete ML training workflow: Select models → Configure → Train → Monitor → Results
 */
import { useState, useEffect } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import {
  Zap,
  Brain,
  CheckCircle,
  AlertCircle,
  Clock,
  TrendingUp,
  Cpu,
  BarChart3,
  Eye,
  RefreshCw,
  Calendar,
  Plus,
  ArrowDown,
  Lock,
  Layers,
  GitBranch,
  Sparkles,
  Settings,
  Database,
  Activity,
  XCircle,
  Trash2,
  PlayCircle,
  Users,
  X,
  ChevronRight,
  ChevronLeft,
  ChevronDown,
  FolderOpen
} from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import Toast, { useToast } from '../components/Toast';
import ModelingStepsNav from '../components/ModelingStepsNav';
import PageHeader from '../components/PageHeader';
import CommentThread from '../components/CommentThread';
import { authAPI } from '../services/api';
import { mlPreparationAPI, trainingAPI } from '../services/api-complete';
import { flexibleAPI } from '../services/api';

// Available ML Algorithms - ALL 13 MODELS FROM RESEARCH FRAMEWORK
const AVAILABLE_MODELS = [
  { id: 'xgboost', name: 'XGBoost', icon: Zap, category: 'Gradient Boosting', implemented: true, speed: 'Fast', interpretability: 'Medium' },
  { id: 'lightgbm', name: 'LightGBM', icon: Cpu, category: 'Gradient Boosting', implemented: true, speed: 'Very Fast', interpretability: 'Medium' },
  { id: 'catboost', name: 'CatBoost', icon: Database, category: 'Gradient Boosting', implemented: true, speed: 'Moderate', interpretability: 'High' },
  { id: 'gradient_boosting', name: 'Gradient Boosting', icon: TrendingUp, category: 'Gradient Boosting', implemented: true, speed: 'Moderate', interpretability: 'Medium' },
  { id: 'random_forest', name: 'Random Forest', icon: GitBranch, category: 'Ensemble', implemented: true, speed: 'Moderate', interpretability: 'Medium' },
  { id: 'adaboost', name: 'AdaBoost', icon: Activity, category: 'Ensemble', implemented: true, speed: 'Fast', interpretability: 'Medium' },
  { id: 'decision_tree', name: 'Decision Tree', icon: GitBranch, category: 'Trees', implemented: true, speed: 'Very Fast', interpretability: 'Very High' },
  { id: 'svm', name: 'SVM', icon: Layers, category: 'Linear & Distance', implemented: true, speed: 'Slow', interpretability: 'Low' },
  { id: 'knn', name: 'K-Nearest Neighbors', icon: Users, category: 'Linear & Distance', implemented: true, speed: 'Fast', interpretability: 'High' },
  { id: 'logistic_regression', name: 'Logistic Regression', icon: BarChart3, category: 'Linear & Distance', implemented: true, speed: 'Very Fast', interpretability: 'Very High' },
  { id: 'ridge_classifier', name: 'Ridge Classifier', icon: BarChart3, category: 'Linear & Distance', implemented: true, speed: 'Very Fast', interpretability: 'Very High' },
  { id: 'linear_discriminant', name: 'Linear Discriminant Analysis', icon: Layers, category: 'Linear & Distance', implemented: true, speed: 'Very Fast', interpretability: 'Very High' },
  { id: 'mlp', name: 'ANN (MLP)', icon: Brain, category: 'Neural Network', implemented: true, speed: 'Moderate', interpretability: 'Low' }
];

// SVM (esp. with an RBF kernel) and MLP fit substantially more parameters than
// tree/linear models and are well-documented to need more training examples to
// generalize well. Flagged as a soft, visible hint only — never hidden/blocking.
const DATA_HUNGRY_MODEL_IDS = ['svm', 'mlp'];
const SMALL_DATASET_THRESHOLD = 200; // below this, flag data-hungry models

// Meta-learner choices for stacking ensembles. ids must match the backend's
// StackingEnsemble._create_meta_learner() accepted values exactly
// (app/ml/training/ensemble.py) — it also supports random_forest, ridge and
// elastic_net, not surfaced here to keep the picker to one option per style.
const META_LEARNERS = [
  { id: 'logistic_regression', label: 'Logistic Regression', desc: 'Fast, interpretable, good baseline' },
  { id: 'xgboost', label: 'XGBoost', desc: 'Powerful gradient boosting, handles non-linearity' },
  { id: 'mlp', label: 'Neural Network (MLP)', desc: 'Deep stacking, highest capacity' },
];

export default function TrainingJobsPage() {
  const { toast, showToast, dismissToast } = useToast();
  const navigate = useNavigate();
  const location = useLocation();
  const [user, setUser] = useState(null);
  
  // Load user data
  useEffect(() => {
    const loadUser = async () => {
      try {
        const userData = await authAPI.getCurrentUser();
        setUser(userData);
      } catch (error) {
        console.error('Failed to load user:', error);
      }
    };
    loadUser();
  }, []);
  
  // State management
  const [showNewRunDialog, setShowNewRunDialog] = useState(false);
  const [expandedActiveJobs, setExpandedActiveJobs] = useState(new Set());
  const [expandedHistoryJobs, setExpandedHistoryJobs] = useState(new Set());
  const [selectedModels, setSelectedModels] = useState([]);
  const [trainingRuns, setTrainingRuns] = useState([]);
  const [activeRun, setActiveRun] = useState(null);
  const [showComparison, setShowComparison] = useState(false);
  const [selectedForComparison, setSelectedForComparison] = useState([]);
  
  // Ensemble training state
  const [showEnsembleDialog, setShowEnsembleDialog] = useState(false);
  const [isTrainingEnsemble, setIsTrainingEnsemble] = useState(false);
  const [ensembleStatus, setEnsembleStatus] = useState('');

  // Training history state
  const [trainingHistory, setTrainingHistory] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [expandedSessions, setExpandedSessions] = useState(new Set(['session-0']));  // open newest by default
  const [historyPage, setHistoryPage] = useState(1);
  const SESSIONS_PER_PAGE = 5;
  const [historySearch, setHistorySearch] = useState('');
  const [historyStatusFilter, setHistoryStatusFilter] = useState('all'); // all | completed | running | failed
  const [historyDateFilter, setHistoryDateFilter] = useState('all'); // all | today | 7d | 30d
  // History ensemble state
  const [historyEnsembleSession, setHistoryEnsembleSession] = useState(null);
  const [historyEnsembleLoading, setHistoryEnsembleLoading] = useState(false);
  const [historyEnsembleJobs, setHistoryEnsembleJobs] = useState({});
  
  // Loading states for better UX
  const [isPreparingDataset, setIsPreparingDataset] = useState(false);
  const [datasetPrepStatus, setDatasetPrepStatus] = useState('');
  const [isStartingTraining, setIsStartingTraining] = useState(false);
  
  // Training configuration
  const [config, setConfig] = useState({
    batchId: null,  // Selected dataset batch ID
    targetColumn: 'labels_disease_classification',  // Disease classification for autoimmune dataset
    testSize: 0.35,  // Research framework: 65% train / 35% test (n=67 train, n=37 test)
    nTrials: 30,    // Optuna trials for hyperparameter optimization
    cvFolds: 5,     // 5-fold cross-validation (research standard)
    randomState: 42
  });

  // Load batch_id and target_column from navigation state or sessionStorage (from ML Prep workflow)
  useEffect(() => {
    // Priority 1: Navigation state (passed from DataPreparationPage)
    if (location.state?.dataset_id || location.state?.target_column) {
      console.log('[Training] Loaded from navigation state:', location.state);
      setConfig(prev => ({
        ...prev,
        batchId: location.state.dataset_id || prev.batchId,
        targetColumn: location.state.target_column || prev.targetColumn,
        testSize: location.state.train_test_split ?? prev.testSize,
        cvFolds: location.state.cv_folds || prev.cvFolds
      }));
      
      // Also update sessionStorage for persistence
      if (location.state.dataset_id) {
        sessionStorage.setItem('current_batch_id', location.state.dataset_id);
      }
      if (location.state.target_column) {
        sessionStorage.setItem('current_target_column', location.state.target_column);
      }
      // Auto-open the wizard when navigated from ML Queue
      setShowNewRunDialog(true);
      return; // Skip sessionStorage check if we have navigation state
    }
    
    // Priority 2: sessionStorage (from previous session or direct navigation)
    const savedBatchId = sessionStorage.getItem('current_batch_id');
    const savedTargetColumn = sessionStorage.getItem('current_target_column');
    
    if (savedBatchId || savedTargetColumn) {
      console.log('[Training] Loaded from session - batch:', savedBatchId, 'target:', savedTargetColumn);
      setConfig(prev => ({ 
        ...prev, 
        batchId: savedBatchId || prev.batchId,
        targetColumn: savedTargetColumn || prev.targetColumn
      }));
    }
    
    // Load active training run from sessionStorage (for persistence across pages)
    const savedActiveRun = sessionStorage.getItem('active_training_run');
    if (savedActiveRun) {
      try {
        const run = JSON.parse(savedActiveRun);
        console.log('[Training] Restored active training run from session:', run);
        setActiveRun(run);
      } catch (error) {
        console.error('[Training] Failed to parse saved training run:', error);
        sessionStorage.removeItem('active_training_run');
      }
    }
  }, [location.state]);

  // Dataset selection
  const [availableDatasets, setAvailableDatasets] = useState([]);
  const [selectedDataset, setSelectedDataset] = useState(null);
  const [datasetPage, setDatasetPage] = useState(1);  // for "load more"
  const DATASET_PAGE_SIZE = 10;

  // Fetch available datasets — default to 10 most recent
  useEffect(() => {
    const fetchDatasets = async () => {
      try {
        console.log('[Training] Fetching datasets...');
        // includeStaging=false: unsaved preview sessions aren't real import batches —
        // training against one fails since they never land in flexible_dataset_wide —
        // and including them was the source of confusing duplicate-named entries here.
        const response = await flexibleAPI.getRecentUploads(50, false, true);
        console.log('[Training] Got uploads:', response.uploads?.length || 0);
        
        if (!response.uploads || response.uploads.length === 0) {
          setAvailableDatasets([]);
          return;
        }
        
        const datasets = response.uploads
          .filter(upload => upload.row_count > 0)
          // sort newest first
          .sort((a, b) => new Date(b.uploaded_at) - new Date(a.uploaded_at))
          .map(upload => ({
            batch_id: upload.id,
            original_filename: upload.file_name,
            uploaded_at: upload.uploaded_at,
            record_count: upload.row_count || 0,
            labeled_count: upload.labeled_count ?? 0,
            dataset_type: upload.dataset_type || 'General',
            source: upload.source || 'Upload',
            is_staging: upload.source === 'staging',
            isToday: new Date(upload.uploaded_at).toDateString() === new Date().toDateString(),
            // ML Prep readiness — 'ml_ready' | 'in_progress' | 'not_started'
            ml_prep_status: upload.ml_prep_status || 'not_started',
            active_label_column: upload.active_label_column || null,
            available_label_columns: upload.available_label_columns || [],
            // Ownership + provenance for a strategic, lineage-aware picker
            is_owner: upload.is_owner !== false,
            uploaded_by: upload.uploaded_by || null,
            forked_from: upload.forked_from || null,
          }));
        
        console.log('[Training] Datasets transformed:', datasets.length);
        setAvailableDatasets(datasets);
        
        // Auto-select: navigation state > sessionStorage > newest (first in sorted list)
        const targetBatchId = location.state?.dataset_id || 
                              sessionStorage.getItem('current_batch_id') || 
                              config.batchId;
        
        // When auto-selecting (not an explicit click in the dialog), still sync the
        // target column to this dataset's detected label column — otherwise it would
        // silently keep whatever was last in config (often the hardcoded default),
        // which may not even exist on this dataset. An explicit target_column passed
        // via navigation state (from ML Prep's Target Selection) always wins.
        const syncTargetColumn = (dataset) => {
          if (!location.state?.target_column && dataset?.active_label_column) {
            setConfig(prev => ({ ...prev, targetColumn: dataset.active_label_column }));
          }
        };

        if (targetBatchId && datasets.length > 0) {
          const match = datasets.find(d => d.batch_id === targetBatchId) || datasets[0];
          setSelectedDataset(match);
          syncTargetColumn(match);
        } else if (datasets.length > 0 && !selectedDataset) {
          setSelectedDataset(datasets[0]);  // always default to newest
          syncTargetColumn(datasets[0]);
        }
        
      } catch (error) {
        console.error('[Training] Error fetching datasets:', error);
        setAvailableDatasets([]);
      }
    };
    
    fetchDatasets();
  }, [location.state, config.batchId]);

  // Sync config.batchId with selectedDataset
  useEffect(() => {
    if (selectedDataset && selectedDataset.batch_id !== config.batchId) {
      console.log('[Training] Syncing config.batchId with selectedDataset:', selectedDataset.batch_id);
      setConfig(prev => ({ ...prev, batchId: selectedDataset.batch_id }));
    }
  }, [selectedDataset]);

  // Poll active training run (every 3 seconds)
  useEffect(() => {
    if (!activeRun) return;
    
    const interval = setInterval(async () => {
      try {
        let allCompleted = true;
        const updatedJobs = { ...activeRun.jobs };
        
        // Poll each job in the active run
        for (const [modelId, job] of Object.entries(activeRun.jobs)) {
          if (job.status !== 'completed' && job.status !== 'failed') {
            allCompleted = false;
            const statusData = await trainingAPI.getJobStatus(job.job_id);
            
            updatedJobs[modelId] = {
              ...job,
              status: statusData.status,
              progress: statusData.progress?.percentage || 0,
              result: statusData.result
            };
          }
        }
        
        const updatedRun = {
          ...activeRun,
          jobs: updatedJobs
        };
        
        setActiveRun(updatedRun);
        
        // Save to sessionStorage for persistence
        sessionStorage.setItem('active_training_run', JSON.stringify(updatedRun));
        
        // Check if all non-ensemble jobs done, AND if ensemble exists it's also terminal
        const hasEnsemble = !!updatedJobs['ensemble'];
        const ensembleTerminal = !hasEnsemble || ['completed', 'failed'].includes(updatedJobs['ensemble']?.status);
        if (allCompleted && ensembleTerminal) {
          const completedModelIds = Object.entries(updatedJobs)
            .filter(([_, job]) => job.status === 'completed' && job.result?.model_id)
            .map(([_, job]) => job.result.model_id);
          
          if (completedModelIds.length > 0) {
            sessionStorage.setItem('trained_model_ids', JSON.stringify(completedModelIds));
            sessionStorage.setItem('workflow_stage', 'model_comparison');
            console.log('[Training] All models complete. Model IDs:', completedModelIds);
          }
          
          // Clear active run after brief delay to show completion
          setTimeout(() => {
            sessionStorage.removeItem('active_training_run');
            setActiveRun(null);
            refreshHistory(); // auto-refresh history list after run finishes
          }, 5000);
        }
      } catch (error) {
        console.error('Error polling job status:', error);
      }
    }, 3000); // Poll every 3 seconds
    
    return () => clearInterval(interval);
  }, [activeRun]);

  // Fetch training history on mount
  useEffect(() => {
    const fetchHistory = async () => {
      setLoadingHistory(true);
      try {
        const data = await trainingAPI.getTrainingHistory(100);
        // Include ensemble jobs too — a completed ensemble must show up here,
        // not just its base models.
        const jobs = (data.jobs || []).filter(j => ['base_model', 'base_model_training', 'ensemble', 'ensemble_training'].includes(j.job_type));
        setTrainingHistory(jobs);
      } catch (error) {
        console.error('[Training] Failed to fetch history:', error);
      } finally {
        setLoadingHistory(false);
      }
    };
    fetchHistory();
  }, []);

  const refreshHistory = async () => {
    setLoadingHistory(true);
    try {
      const data = await trainingAPI.getTrainingHistory(100);
      const jobs = (data.jobs || []).filter(j => ['base_model', 'base_model_training', 'ensemble', 'ensemble_training'].includes(j.job_type));
      setTrainingHistory(jobs);
    } catch (error) {
      console.error('[Training] Failed to refresh history:', error);
    } finally {
      setLoadingHistory(false);
    }
  };

  const [cleaningJobs, setCleaningJobs] = useState(false);

  const handleCancelStuck = async () => {
    setCleaningJobs(true);
    try {
      const { cancelled } = await trainingAPI.cancelStuckJobs(30);
      showToast('success', cancelled > 0
        ? `Cancelled ${cancelled} stuck job${cancelled !== 1 ? 's' : ''}.`
        : 'No stuck jobs to cancel.');
      await refreshHistory();
    } catch (error) {
      showToast('warning', 'Could not cancel stuck jobs: ' + (error?.message || 'unknown error'));
    } finally {
      setCleaningJobs(false);
    }
  };

  const handleClearFailed = async () => {
    const failedCount = trainingHistory.filter(j => j.status === 'failed').length;
    if (failedCount > 0 && !window.confirm(`Permanently delete your ${failedCount} failed job${failedCount !== 1 ? 's' : ''}? This cannot be undone.`)) return;
    setCleaningJobs(true);
    try {
      const { deleted } = await trainingAPI.clearFailedJobs();
      showToast('success', deleted > 0
        ? `Cleared ${deleted} failed job${deleted !== 1 ? 's' : ''}.`
        : 'No failed jobs to clear.');
      await refreshHistory();
    } catch (error) {
      showToast('warning', 'Could not clear failed jobs: ' + (error?.message || 'unknown error'));
    } finally {
      setCleaningJobs(false);
    }
  };

  // Toggle model selection
  const toggleModel = (modelId) => {
    setSelectedModels(prev =>
      prev.includes(modelId)
        ? prev.filter(id => id !== modelId)
        : [...prev, modelId]
    );
  };

  // Start new training run
  const startTrainingRun = async () => {
    try {
      // Validate dataset selection
      if (!config.batchId) {
        showToast('warning', 'Please select a dataset first');
        return;
      }

      console.log('[Training] ========== STARTING TRAINING ==========');
      console.log('[Training] Batch ID:', config.batchId);
      console.log('[Training] Target Column:', config.targetColumn);
      console.log('[Training] Selected Dataset:', selectedDataset);
      console.log('[Training] Full Config:', config);
      
      setIsPreparingDataset(true);
      setDatasetPrepStatus('Initializing dataset preparation...');

      // Step 1: Prepare dataset using mlPreparationAPI
      console.log('[Training] Preparing dataset with config:', config);
      const datasetResponse = await mlPreparationAPI.prepareDataset(config.batchId, {
        targetColumn: config.targetColumn,
        testSize: config.testSize,
        randomState: config.randomState
      });
      
      const datasetJobId = datasetResponse.job_id;  // Backend returns job_id, not dataset_id
      console.log('[Training] Dataset preparation job started:', datasetJobId);
      
      // Step 1.5: Wait for dataset preparation to complete (poll status)
      setDatasetPrepStatus('Preparing dataset (splitting train/test, scaling features)...');
      let datasetReady = false;
      let attempts = 0;
      const maxAttempts = 60; // 60 attempts * 2s = 2 minutes max wait
      
      while (!datasetReady && attempts < maxAttempts) {
        try {
          const statusResponse = await trainingAPI.getJobStatus(datasetJobId);
          console.log(`[Training] Dataset job status (attempt ${attempts + 1}):`, statusResponse.status, statusResponse);
          
          setDatasetPrepStatus(`Preparing dataset... (${attempts + 1}/${maxAttempts}) - Status: ${statusResponse.status}`);
          
          if (statusResponse.status === 'completed') {
            datasetReady = true;
            setDatasetPrepStatus('Dataset ready! Starting model training...');
            console.log('[Training] Dataset preparation completed!');
          } else if (statusResponse.status === 'failed') {
            // Backend returns error_message, not error
            throw new Error('Dataset preparation failed: ' + (statusResponse.error_message || statusResponse.error || 'Unknown error'));
          }
          
          if (!datasetReady) {
            await new Promise(resolve => setTimeout(resolve, 2000)); // Wait 2 seconds
            attempts++;
          }
        } catch (error) {
          console.error('[Training] Error checking dataset status:', error);
          throw new Error('Failed to prepare dataset: ' + error.message);
        }
      }
      
      if (!datasetReady) {
        throw new Error('Dataset preparation timed out after 2 minutes');
      }
      
      setIsPreparingDataset(false);
      setIsStartingTraining(true);
      
      // Step 2: Start training selected models
      const jobs = {};
      for (const modelId of selectedModels) {
        console.log('[Training] Starting training for:', modelId);
        setDatasetPrepStatus(`Queueing ${modelId} for training...`);
        
        const response = await trainingAPI.trainBaseModel({
          model_name: modelId,
          dataset_id: datasetJobId,  // Use the job_id from dataset preparation
          n_trials: config.nTrials || 100,
          cv_folds: config.cvFolds || 5,
          use_selected_features: true
        });
        
        jobs[modelId] = {
          job_id: response.job_id,
          model_name: modelId,
          status: 'queued',
          progress: 0
        };
      }
      
      // Create active run
      const newRun = {
        id: `run-${Date.now()}`,
        name: `${selectedModels.length}-Model Training Run`,
        datasetId: datasetJobId,
        startedAt: new Date().toISOString(),
        jobs
      };
      
      console.log('[Training] Training run created:', newRun);
      setActiveRun(newRun);
      
      // Save to sessionStorage for persistence across pages
      sessionStorage.setItem('active_training_run', JSON.stringify(newRun));
      
      setShowNewRunDialog(false);
      setIsStartingTraining(false);
      setDatasetPrepStatus('');
      
    } catch (error) {
      console.error('Error starting training run:', error);
      showToast('warning', 'Failed to start training run: ' + error.message);
      setIsPreparingDataset(false);
      setIsStartingTraining(false);
      setDatasetPrepStatus('');
    }
  };

  // Calculate stats
  const activeJobs = activeRun ? Object.values(activeRun.jobs).filter(j => j.status === 'running').length : 0;
  const completedJobs = activeRun ? Object.values(activeRun.jobs).filter(j => j.status === 'completed').length : 0;
  const totalJobs = activeRun ? Object.keys(activeRun.jobs).length : 0;
  
  // Get completed models for comparison
  const completedModels = activeRun ? Object.entries(activeRun.jobs)
    .filter(([_, job]) => job.status === 'completed' && job.result)
    .map(([modelId, job]) => ({
      modelId,
      modelName: AVAILABLE_MODELS.find(m => m.id === modelId)?.name || modelId,
      jobId: job.job_id,  // Include the job ID for ensemble training
      ...job.result
    })) : [];
  
  // Toggle model for comparison
  const toggleComparison = (modelId) => {
    setSelectedForComparison(prev =>
      prev.includes(modelId)
        ? prev.filter(id => id !== modelId)
        : [...prev, modelId]
    );
  };
  
  // Show comparison view
  const handleShowComparison = () => {
    if (completedModels.length >= 2) {
      setSelectedForComparison(completedModels.slice(0, 3).map(m => m.modelId));
      setShowComparison(true);
    }
  };

  // Start ensemble training
  const startEnsembleTraining = async (ensembleConfig) => {
    try {
      setIsTrainingEnsemble(true);
      setEnsembleStatus('Starting ensemble training...');
      
      console.log('[Ensemble] Starting ensemble training with config:', ensembleConfig);
      
      // Get all completed base model job IDs
      const baseModelJobs = completedModels.map(m => m.jobId);
      
      console.log('[Ensemble] Dataset ID:', activeRun.datasetId);
      console.log('[Ensemble] Base model jobs:', baseModelJobs);
      
      // Train ensemble
      const response = await trainingAPI.trainEnsemble({
        datasetId: activeRun.datasetId,  // Fixed: Use datasetId, not datasetJobId
        baseModelJobs: baseModelJobs,
        metaLearnerType: ensembleConfig.metaLearnerType || 'logistic_regression',
        targetColumn: config.targetColumn,
        batchId: config.batchId
      });
      
      console.log('[Ensemble] Ensemble training started:', response.job_id);
      
      // Add ensemble job to activeRun so the polling loop tracks it
      const ensembleJob = {
        job_id: response.job_id,
        model_name: 'ensemble',
        status: 'queued',
        progress: 0,
        result: null
      };
      const updatedRun = {
        ...activeRun,
        jobs: { ...activeRun.jobs, ensemble: ensembleJob }
      };
      setActiveRun(updatedRun);
      sessionStorage.setItem('active_training_run', JSON.stringify(updatedRun));
      
      setShowEnsembleDialog(false);
      setIsTrainingEnsemble(false);
      setEnsembleStatus('');
      
    } catch (error) {
      console.error('[Ensemble] Failed to start ensemble training:', error);
      console.error('[Ensemble] Error details:', error.response?.data);
      setEnsembleStatus('');
      setIsTrainingEnsemble(false);
      
      // Show detailed error message
      const errorMsg = error.response?.data?.detail || error.message;
      showToast('warning', `Failed to start ensemble training:\n\n${errorMsg}\n\nDataset ID: ${activeRun?.datasetId}\nBase Models: ${completedModels.map(m => m.jobId).join(', ')}`);
    }
  };

  // Start ensemble training from a history session (not an active run)
  const startHistoryEnsemble = async (session, ensembleConfig) => {
    setHistoryEnsembleLoading(true);
    try {
      // Use the researcher's selection when the picker provided one, falling
      // back to every completed base model for any other caller.
      const baseModelJobIds = ensembleConfig.baseModelJobIds || session.jobs
        .filter(j => j.job_type === 'base_model' && j.status === 'completed')
        .map(j => j.job_id);
      const response = await trainingAPI.trainEnsemble({
        datasetId: session.datasetId,
        baseModelJobs: baseModelJobIds,
        metaLearnerType: ensembleConfig.metaLearnerType || 'logistic_regression',
        batchId: session.datasetId,
      });
      setHistoryEnsembleJobs(prev => ({
        ...prev,
        [session.key]: { jobId: response.job_id, status: 'running' }
      }));
      setHistoryEnsembleSession(null);
      // Keep polling history until the ensemble job shows up as completed —
      // a fixed 8s/30s/90s schedule gave up before slower runs finished,
      // which is why a completed ensemble could go missing from the UI.
      let attempts = 0;
      const maxAttempts = 24; // ~4 minutes at 10s intervals
      const poller = setInterval(() => {
        attempts += 1;
        refreshHistory();
        if (attempts >= maxAttempts) clearInterval(poller);
      }, 10000);
    } catch (error) {
      const msg = error.response?.data?.detail || error.message;
      showToast('warning', `Failed to start ensemble: ${msg}`);
    } finally {
      setHistoryEnsembleLoading(false);
    }
  };

  return (
    <DashboardLayout>
      <Toast toast={toast} onDismiss={dismissToast} />
      <div className="flex-1 flex flex-col" style={{ background: '#FAFBFC' }}>
      <PageHeader title="Training Jobs" subtitle="Training" user={user} />
      <ModelingStepsNav />
      <div className="min-h-screen flex flex-col" style={{ zoom: 0.78, background: '#FAFBFC' }}>

        {/* Stats Bar */}
        {activeRun && (
          <div className="px-6 py-4 border-b border-gray-200">
            <div className="w-full grid grid-cols-4 gap-4">
              <StatCard icon={Layers} label="Selected Models" value={totalJobs} color="purple" />
              <StatCard icon={Zap} label="Currently Training" value={activeJobs} color="amber" />
              <StatCard icon={CheckCircle} label="Completed" value={completedJobs} color="green" />
              <StatCard icon={BarChart3} label="Progress" value={`${Math.round((completedJobs / totalJobs) * 100)}%`} color="blue" />
            </div>
          </div>
        )}

        {/* Content */}
        <div className="p-6">
          <div className="w-full space-y-6">
            
            {/* Active Training Run */}
            {activeRun && (
              <div
                className="bg-white border rounded-2xl p-6 relative overflow-hidden"
                style={{ borderColor: 'rgba(124,58,237,0.25)', boxShadow: '0 0 0 1px rgba(124,58,237,0.06), 0 8px 24px rgba(124,58,237,0.08)' }}
              >
                {/* Prominent accent strip marking this as the active focus of the page */}
                <div className="absolute top-0 left-0 right-0 h-1" style={{ background: 'linear-gradient(90deg, #A855F7, #7C3AED, #3B82F6)' }} />
                <div className="flex items-center justify-between mb-5">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="relative flex h-2.5 w-2.5">
                        <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-purple-primary opacity-75" />
                        <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-purple-primary" />
                      </span>
                      <span className="text-[11px] font-bold tracking-wide uppercase text-purple-primary">Live</span>
                      <h2 className="font-syne text-base font-bold text-black-text">{activeRun.name}</h2>
                    </div>
                    <p className="text-sm text-gray-muted mt-1">
                      Started: {new Date(activeRun.startedAt).toLocaleString()}
                    </p>
                  </div>
                  <div className="flex items-center gap-3">
                    <button
                      onClick={() => {
                        setActiveRun(null);
                        sessionStorage.removeItem('active_training_run');
                        setShowNewRunDialog(true);
                      }}
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-purple-primary text-purple-primary hover:bg-purple-dim transition-colors text-sm font-medium"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      New Run
                    </button>
                    <button
                      onClick={() => window.location.reload()}
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg hover:bg-gray-50 transition-colors text-sm text-gray-muted"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      Refresh
                    </button>
                    {completedModels.length >= 3 && !activeRun.jobs['ensemble'] && (
                      <button
                        onClick={() => {
                          // Scroll down to the inline EnsembleSection
                          document.querySelector('[data-ensemble-section]')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
                        }}
                        className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-gradient-to-r from-purple-primary to-blue-500 text-white hover:opacity-90 transition-opacity text-sm font-medium"
                      >
                        <Layers className="w-3.5 h-3.5" />
                        Train Ensemble ({completedModels.length} models) ↓
                      </button>
                    )}
                    {completedModels.length >= 1 && (
                      <button
                        onClick={() => navigate('/model-comparison')}
                        className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-purple-primary text-white hover:bg-purple-primary/90 transition-colors text-sm font-medium"
                      >
                        <BarChart3 className="w-3.5 h-3.5" />
                        Go to Model Comparison ({completedModels.length})
                      </button>
                    )}
                  </div>
                </div>
                
                <div className="space-y-3">
                  {Object.entries(activeRun.jobs).map(([modelId, job]) => (
                    <TrainingJobCard
                      key={modelId}
                      job={job}
                      modelInfo={AVAILABLE_MODELS.find(m => m.id === modelId)}
                      isExpanded={expandedActiveJobs.has(modelId)}
                      onToggle={() => setExpandedActiveJobs(prev => {
                        const next = new Set(prev);
                        next.has(modelId) ? next.delete(modelId) : next.add(modelId);
                        return next;
                      })}
                    />
                  ))}

                  {/* Inline Ensemble Section — appears once ≥2 base models complete */}
                  {completedModels.length >= 2 && !activeRun.jobs['ensemble'] && (
                    <div data-ensemble-section>
                    <EnsembleSection
                      completedModels={completedModels}
                      activeRun={activeRun}
                      onStart={startEnsembleTraining}
                      isLoading={isTrainingEnsemble}
                    />
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* No Active Run Banner */}
            {!activeRun && (
              <div className="bg-white border border-gray-200 shadow-sm rounded-2xl p-5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-4">
                    <div className="w-10 h-10 rounded-xl bg-purple-dim flex items-center justify-center">
                      <Brain className="w-5 h-5 text-purple-primary" />
                    </div>
                    <div>
                      <h3 className="font-syne text-sm font-bold text-black-text">No Active Training Run</h3>
                      <p className="text-sm text-gray-muted mt-0.5">Select a dataset and models to start a new run</p>
                    </div>
                  </div>
                  <button
                    onClick={() => setShowNewRunDialog(true)}
                    className="flex items-center gap-2 px-5 py-2.5 text-white rounded-xl font-semibold shadow-lg hover:shadow-xl transition-all hover:scale-105"
                    style={{ background: 'linear-gradient(135deg, #0A0118 0%, #1A0633 100%)' }}
                  >
                    <Plus className="w-4 h-4" />
                    New Training Run
                  </button>
                </div>
              </div>
            )}

            {/* Training History — always visible */}
            <div className="bg-white border border-gray-200 shadow-sm rounded-2xl p-6">
              <div className="flex items-center justify-between mb-3">
                <div>
                  <h2 className="font-syne text-base font-bold text-black-text">Training History</h2>
                  <p className="text-sm text-gray-muted mt-1">
                    {loadingHistory ? 'Loading...' : `${trainingHistory.length} model run${trainingHistory.length !== 1 ? 's' : ''} completed`}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={handleCancelStuck}
                    disabled={cleaningJobs || loadingHistory}
                    title="Mark orphaned running/pending jobs as failed"
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg hover:bg-amber-50 transition-colors text-sm text-amber disabled:opacity-50"
                  >
                    <XCircle className="w-3.5 h-3.5" />
                    Cancel stuck
                  </button>
                  <button
                    onClick={handleClearFailed}
                    disabled={cleaningJobs || loadingHistory}
                    title="Permanently delete your failed jobs"
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg hover:bg-red-50 transition-colors text-sm text-red-500 disabled:opacity-50"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Clear failed
                  </button>
                  <button
                    onClick={refreshHistory}
                    disabled={loadingHistory}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg hover:bg-gray-50 transition-colors text-sm text-gray-muted disabled:opacity-50"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${loadingHistory ? 'animate-spin' : ''}`} />
                    Refresh
                  </button>
                </div>
              </div>
              {/* Quick status overview — also doubles as a filter */}
              <div className="flex items-center gap-2 mb-3 flex-wrap">
                {[
                  { key: 'all', label: 'All', active: 'bg-purple-primary text-white', idle: 'bg-gray-100 text-gray-600 hover:bg-gray-200' },
                  { key: 'completed', label: 'Completed', active: 'bg-green text-white', idle: 'bg-green-dim text-green hover:bg-green-100' },
                  { key: 'running', label: 'Running', active: 'bg-amber text-white', idle: 'bg-amber-dim text-amber hover:bg-amber-100' },
                  { key: 'failed', label: 'Failed', active: 'bg-red-500 text-white', idle: 'bg-red-50 text-red-500 hover:bg-red-100' },
                ].map(({ key, label, active, idle }) => {
                  const count = key === 'all' ? trainingHistory.length : trainingHistory.filter(j => j.status === key).length;
                  const isActive = historyStatusFilter === key;
                  return (
                    <button
                      key={key}
                      onClick={() => { setHistoryStatusFilter(key); setHistoryPage(1); }}
                      className={`px-3 py-1.5 rounded-full text-xs font-semibold transition-colors ${isActive ? active : idle}`}
                    >
                      {label} <span className="opacity-70">({count})</span>
                    </button>
                  );
                })}
                <select
                  value={historyDateFilter}
                  onChange={e => { setHistoryDateFilter(e.target.value); setHistoryPage(1); }}
                  className="ml-auto px-3 py-1.5 rounded-full text-xs font-semibold bg-gray-100 text-gray-600 border-none focus:outline-none focus:ring-2 focus:ring-purple-primary/30 cursor-pointer"
                >
                  <option value="all">All time</option>
                  <option value="today">Today</option>
                  <option value="7d">Last 7 days</option>
                  <option value="30d">Last 30 days</option>
                </select>
              </div>

              {/* Search bar */}
              <div className="relative mb-4">
                <input
                  type="text"
                  placeholder="Search runs by model name, dataset ID, or status…"
                  value={historySearch}
                  onChange={e => { setHistorySearch(e.target.value); setHistoryPage(1); }}
                  className="w-full pl-8 pr-3 py-2 text-sm rounded-lg border border-gray-200 bg-gray-50 focus:outline-none focus:ring-2 focus:ring-purple-primary/30 focus:border-purple-primary"
                />
                <Eye className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-gray-400 pointer-events-none" />
              </div>

              {loadingHistory ? (
                <div className="flex items-center justify-center py-12">
                  <div className="w-6 h-6 border-2 border-purple-primary border-t-transparent rounded-full animate-spin" />
                </div>
              ) : trainingHistory.length === 0 ? (
                <div className="text-center py-10">
                  <BarChart3 className="w-10 h-10 text-purple-primary/30 mx-auto mb-3" />
                  <p className="text-sm text-gray-muted">No training runs recorded yet</p>
                  <p className="text-sm text-gray-muted mt-1">Results will appear here after your first run completes</p>
                </div>
              ) : (() => {
                // Resolve a training job's original uploaded dataset name from its
                // persisted batch_id, so history doesn't just show a raw job UUID.
                const batchIdToName = new Map(availableDatasets.map(d => [d.batch_id, d.original_filename]));

                // Apply status + date-range filters before grouping into sessions
                let filteredJobs = trainingHistory;
                if (historyStatusFilter !== 'all') {
                  filteredJobs = filteredJobs.filter(j => j.status === historyStatusFilter);
                }
                if (historyDateFilter !== 'all') {
                  const cutoff = new Date();
                  if (historyDateFilter === 'today') {
                    cutoff.setHours(0, 0, 0, 0);
                  } else {
                    cutoff.setDate(cutoff.getDate() - { '7d': 7, '30d': 30 }[historyDateFilter]);
                  }
                  filteredJobs = filteredJobs.filter(j => new Date(j.created_at) >= cutoff);
                }

                // ── Group jobs into sessions by dataset_id ──
                const sessionsMap = new Map();
                filteredJobs.forEach(job => {
                  const key = job.dataset_id || `no-dataset-${new Date(job.created_at).toDateString()}`;
                  if (!sessionsMap.has(key)) sessionsMap.set(key, []);
                  sessionsMap.get(key).push(job);
                });
                // Sort sessions newest-first
                let sessions = Array.from(sessionsMap.entries())
                  .map(([key, jobs]) => ({
                    key,
                    jobs: jobs.sort((a, b) => new Date(b.created_at) - new Date(a.created_at)),
                    latestDate: jobs.reduce((d, j) => new Date(j.created_at) > new Date(d) ? j.created_at : d, jobs[0].created_at),
                    bestAuc: Math.max(...jobs.map(j => j.test_auc || j.oof_auc || 0).filter(Boolean)),
                    datasetId: jobs[0].dataset_id,
                    datasetName: batchIdToName.get(jobs[0].dataset_batch_id) || null,
                  }))
                  .sort((a, b) => new Date(b.latestDate) - new Date(a.latestDate));

                // Apply search filter
                if (historySearch.trim()) {
                  const q = historySearch.toLowerCase();
                  sessions = sessions.filter(s =>
                    s.jobs.some(j =>
                      (j.model_name || '').toLowerCase().includes(q) ||
                      (j.job_id || '').toLowerCase().includes(q) ||
                      (j.dataset_id || '').toLowerCase().includes(q) ||
                      (j.status || '').toLowerCase().includes(q) ||
                      (j.job_type || '').toLowerCase().includes(q)
                    ) || (s.datasetId || '').toLowerCase().includes(q) || (s.datasetName || '').toLowerCase().includes(q)
                  );
                }

                const pagedSessions = sessions.slice(0, historyPage * SESSIONS_PER_PAGE);
                const hasMore = sessions.length > historyPage * SESSIONS_PER_PAGE;

                const toggleSession = (key) => setExpandedSessions(prev => {
                  const next = new Set(prev);
                  next.has(key) ? next.delete(key) : next.add(key);
                  return next;
                });

                return (
                  <div className="space-y-3">
                    {sessions.length === 0 && (historySearch || historyStatusFilter !== 'all' || historyDateFilter !== 'all') && (
                      <p className="text-center py-6 text-sm text-gray-400">
                        {historySearch ? `No runs match "${historySearch}"` : 'No runs match these filters'}
                      </p>
                    )}
                    {pagedSessions.map((session, si) => {
                      const isOpen = expandedSessions.has(session.key) || (si === 0 && expandedSessions.has('session-0'));
                      const completedJobs = session.jobs.filter(j => j.status === 'completed');
                      const modelJobIds = completedJobs.map(j => j.job_id);
                      const sessionDate = new Date(session.latestDate);
                      const isToday = sessionDate.toDateString() === new Date().toDateString();
                      const dateLabel = isToday ? 'Today' : sessionDate.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
                      const baseCount = session.jobs.filter(j => j.job_type === 'base_model').length;
                      const ensembleCount = session.jobs.filter(j => j.job_type === 'ensemble').length;

                      return (
                        <div key={session.key} className={`border rounded-xl overflow-hidden transition-all ${isToday ? 'border-purple-200 bg-purple-50/20' : 'border-gray-150 bg-white/60'}`}>
                          {/* Session Header */}
                          <button
                            onClick={() => toggleSession(si === 0 ? 'session-0' : session.key)}
                            className="w-full flex items-center gap-3 px-4 py-3 hover:bg-black/5 transition-colors text-left"
                          >
                            <div className={`w-8 h-8 rounded-lg flex items-center justify-center flex-shrink-0 ${isToday ? 'bg-purple-dim' : 'bg-gray-100'}`}>
                              <FolderOpen className={`w-4 h-4 ${isToday ? 'text-purple-primary' : 'text-gray-400'}`} />
                            </div>
                            <div className="flex-1 min-w-0">
                              <div className="flex items-center gap-2 flex-wrap">
                                <span className="font-syne text-sm font-bold text-black-text">{dateLabel}</span>
                                {isToday && <span className="text-[11px] font-bold px-1.5 py-0.5 rounded-full bg-purple-primary text-white">Today</span>}
                                <span className="text-[11px] text-gray-400">{baseCount} base{ensembleCount ? `, ${ensembleCount} ensemble` : ''}</span>
                              </div>
                              <div className="text-[11px] text-gray-400 mt-0.5 truncate">
                                {session.datasetName
                                  ? <span className="font-medium text-gray-500">{session.datasetName}</span>
                                  : session.datasetId ? <span className="font-mono">dataset: {session.datasetId.slice(0, 8)}…</span> : 'no dataset ref'}
                              </div>
                              {/* Submitted by */}
                              {session.jobs[0]?.user_full_name && (
                                <div className="flex items-center gap-1 mt-0.5">
                                  <Users className="w-3 h-3 text-gray-400 flex-shrink-0" />
                                  <span className="text-[11px] text-gray-600 font-medium">{session.jobs[0].user_full_name}</span>
                                  {session.jobs[0].user_full_name !== user?.full_name && (
                                    <span className="text-[11px] text-gray-400">(Other Team Member)</span>
                                  )}
                                </div>
                              )}
                            </div>
                            {session.bestAuc > 0 && (
                              <div className="text-right flex-shrink-0 mr-2">
                                <div className="text-[11px] text-gray-400">Best AUC</div>
                                <div className={`font-bold text-sm flex items-center gap-1 justify-end ${session.bestAuc >= 0.99 ? 'text-amber-600' : 'text-purple-primary'}`}>
                                  {session.bestAuc >= 0.99 && (
                                    <span title="Suspiciously high — check for data leakage">⚠️</span>
                                  )}
                                  {session.bestAuc.toFixed(3)}
                                </div>
                              </div>
                            )}
                            {completedJobs.length >= 1 && (
                              <button
                                onClick={e => { e.stopPropagation(); navigate('/models', { state: { highlightIds: modelJobIds } }); }}
                                className="flex-shrink-0 flex items-center gap-1 text-[11px] font-semibold px-2 py-1 rounded-lg bg-purple-dim text-purple-primary hover:bg-purple-primary hover:text-white transition-colors mr-1"
                                title="View these models in Registry"
                              >
                                <Layers className="w-3 h-3" /> Registry →
                              </button>
                            )}
                            <ChevronDown className={`w-4 h-4 text-gray-400 flex-shrink-0 transition-transform duration-200 ${isOpen ? 'rotate-180' : ''}`} />
                          </button>

                          {/* Session Jobs */}
                          {isOpen && (
                            <div className="px-4 pb-4 border-t border-gray-100 space-y-2 pt-3">
                              {session.jobs.map(job => (
                                <HistoryJobCard
                                  key={job.job_id}
                                  job={job}
                                  sessionJobs={session.jobs}
                                  isExpanded={expandedHistoryJobs.has(job.job_id)}
                                  onToggle={() => setExpandedHistoryJobs(prev => {
                                    const next = new Set(prev);
                                    next.has(job.job_id) ? next.delete(job.job_id) : next.add(job.job_id);
                                    return next;
                                  })}
                                />
                              ))}
                              {/* Add Ensemble within session — functional inline form.
                                  Stays available even after an ensemble already exists, so a
                                  researcher can try a different meta-learner or subset of
                                  base models without it disappearing after the first run. */}
                              {completedJobs.filter(j => j.job_type === 'base_model').length >= 2 && (
                                historyEnsembleSession === session.key ? (
                                  <HistoryEnsembleSection
                                    session={session}
                                    onStart={(cfg) => startHistoryEnsemble(session, cfg)}
                                    onCancel={() => setHistoryEnsembleSession(null)}
                                    isLoading={historyEnsembleLoading}
                                  />
                                ) : historyEnsembleJobs[session.key] ? (
                                  <div className="flex items-center gap-2 px-3 py-2 rounded-lg border border-blue-200 bg-blue-50 text-sm text-blue-700 font-medium">
                                    <div className="w-3 h-3 border-2 border-blue-500 border-t-transparent rounded-full animate-spin flex-shrink-0" />
                                    Ensemble training in progress — history will refresh automatically
                                  </div>
                                ) : (
                                  <button
                                    onClick={() => {
                                      setHistoryEnsembleSession(session.key);
                                      // auto-expand the session
                                      setExpandedSessions(prev => new Set([...prev, session.key, 'session-0']));
                                    }}
                                    className="w-full flex items-center gap-3 px-4 py-3 rounded-xl border-2 border-dashed border-purple-300 bg-purple-50/40 text-left hover:bg-purple-dim hover:border-purple-primary transition-colors"
                                  >
                                    <div className="w-8 h-8 rounded-lg bg-white flex items-center justify-center flex-shrink-0 border border-purple-200">
                                      <Layers className="w-4 h-4 text-purple-primary" />
                                    </div>
                                    <div className="flex-1">
                                      <div className="text-sm font-bold text-purple-primary">
                                        {ensembleCount > 0 ? 'Add Another Ensemble →' : 'Add Ensemble on these base models →'}
                                      </div>
                                      <div className="text-[11px] text-gray-500 mt-0.5">
                                        {ensembleCount > 0
                                          ? `Try a different meta-learner or subset of the ${completedJobs.filter(j => j.job_type === 'base_model').length} completed models`
                                          : `Stack ${completedJobs.filter(j => j.job_type === 'base_model').length} completed models with a meta-learner — usually beats any single model's accuracy`}
                                      </div>
                                    </div>
                                  </button>
                                )
                              )}
                              {/* Ensembling needs >=2 base models to stack - explain the gap
                                  instead of silently omitting the section, so it doesn't look
                                  like the feature went missing. */}
                              {completedJobs.filter(j => j.job_type === 'base_model').length === 1 && (
                                <div className="flex items-center gap-2 px-3 py-2 rounded-lg border border-dashed border-gray-200 text-[11px] text-gray-400">
                                  <Layers className="w-3.5 h-3.5 flex-shrink-0" />
                                  Train 1 more base model on this dataset to unlock ensembling
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}

                    {hasMore && (
                      <button
                        onClick={() => setHistoryPage(p => p + 1)}
                        className="w-full py-2.5 rounded-xl border border-gray-200 text-sm text-gray-muted hover:bg-gray-50 transition-colors"
                      >
                        Load older sessions ({sessions.length - pagedSessions.length} more)
                      </button>
                    )}
                  </div>
                );
              })()}
            </div>
          </div>
        </div>
      </div>

      {/* Training Wizard Dialog */}
      {showNewRunDialog && (
        <NewTrainingRunDialog
          availableDatasets={availableDatasets}
          selectedModels={selectedModels}
          onToggleModel={toggleModel}
          onSetModels={setSelectedModels}
          config={config}
          onConfigChange={setConfig}
          onStart={startTrainingRun}
          onClose={() => setShowNewRunDialog(false)}
          selectedDataset={selectedDataset}
          onSelectDataset={(dataset) => {
            setSelectedDataset(dataset);
            setConfig(prev => ({
              ...prev,
              batchId: dataset.batch_id,
              // Default to this dataset's most-labeled column; the Setup step lets
              // the user override it if the batch has more than one labeled column.
              targetColumn: dataset.active_label_column || prev.targetColumn
            }));
          }}
          isLoading={isPreparingDataset || isStartingTraining}
          loadingStatus={datasetPrepStatus}
        />
      )}
      
      {/* Model Comparison Dialog */}
      {showComparison && (
        <ModelComparisonDialog
          models={completedModels}
          selectedModels={selectedForComparison}
          onToggleModel={toggleComparison}
          onClose={() => setShowComparison(false)}
        />
      )}
      </div>
    </DashboardLayout>
  );
}

// Inline Ensemble Section — shown below base models when ≥2 are complete
function EnsembleSection({ completedModels, activeRun, onStart, isLoading }) {
  const [expanded, setExpanded] = useState(false);
  const [metaLearner, setMetaLearner] = useState('logistic_regression');

  const handleStart = () => {
    onStart({ metaLearnerType: metaLearner, baseModels: completedModels });
  };

  return (
    <div className="border-2 border-dashed border-purple-200 rounded-xl overflow-hidden">
      <button onClick={() => setExpanded(v => !v)} className="w-full flex items-center gap-3 px-4 py-3 hover:bg-purple-50/50 transition-colors text-left">
        <div className="w-8 h-8 rounded-lg bg-purple-dim flex items-center justify-center flex-shrink-0">
          <Layers className="w-4 h-4 text-purple-primary" />
        </div>
        <div className="flex-1">
          <div className="flex items-center gap-2">
            <span className="font-syne text-sm font-bold text-purple-primary">Train Stacking Ensemble</span>
            <span className="px-2 py-0.5 text-[11px] font-semibold rounded-full bg-purple-dim text-purple-primary">
              {completedModels.length} base models ready
            </span>
          </div>
          <p className="text-[11px] text-gray-400 mt-0.5">Combine your trained models into a meta-learner</p>
        </div>
        <ChevronDown className={`w-4 h-4 text-purple-300 transition-transform duration-200 ${expanded ? 'rotate-180' : ''}`} />
      </button>

      {expanded && (
        <div className="px-4 pb-4 border-t border-purple-100 bg-purple-50/30">
          <p className="text-sm text-gray-500 mt-3 mb-2">Select meta-learner algorithm:</p>
          <div className="space-y-2 mb-4">
            {META_LEARNERS.map(ml => (
              <label key={ml.id} className={`flex items-start gap-3 p-3 rounded-lg border cursor-pointer transition-all ${metaLearner === ml.id ? 'border-purple-primary bg-purple-dim' : 'border-gray-200 hover:border-purple-200'}`}>
                <input type="radio" name="metaLearner" value={ml.id} checked={metaLearner === ml.id} onChange={() => setMetaLearner(ml.id)} className="mt-0.5 accent-purple-600" />
                <div>
                  <div className="text-sm font-semibold text-black-text">{ml.label}</div>
                  <div className="text-[11px] text-gray-400">{ml.desc}</div>
                </div>
              </label>
            ))}
          </div>
          <button
            onClick={handleStart}
            disabled={isLoading}
            className="w-full py-2.5 rounded-lg bg-purple-primary text-white text-sm font-medium hover:bg-purple-primary/90 disabled:opacity-60 transition-colors flex items-center justify-center gap-2"
          >
            {isLoading ? (
              <><div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" /> Starting...</>
            ) : (
              <><Layers className="w-4 h-4" /> Start Ensemble Training</>
            )}
          </button>
        </div>
      )}
    </div>
  );
}

// Inline Ensemble Section for History sessions
function HistoryEnsembleSection({ session, onStart, onCancel, isLoading }) {
  const [metaLearner, setMetaLearner] = useState('logistic_regression');
  const completedBaseJobs = session.jobs.filter(j => j.job_type === 'base_model' && j.status === 'completed');
  // Default to including every completed base model (previous behavior),
  // but let the researcher deselect ones they don't want in this ensemble.
  const [selectedIds, setSelectedIds] = useState(() => new Set(completedBaseJobs.map(j => j.job_id)));
  const toggleId = (id) => setSelectedIds(prev => {
    const next = new Set(prev);
    next.has(id) ? next.delete(id) : next.add(id);
    return next;
  });
  const canStart = selectedIds.size >= 2;

  return (
    <div className="border-2 border-purple-200 rounded-xl overflow-hidden bg-purple-50/30">
      <div className="flex items-center gap-2 px-4 py-2.5 border-b border-purple-100">
        <Layers className="w-4 h-4 text-purple-primary flex-shrink-0" />
        <span className="font-syne text-sm font-bold text-purple-primary flex-1">
          Stack {selectedIds.size} of {completedBaseJobs.length} base models into an ensemble
        </span>
        <button onClick={onCancel} className="text-gray-400 hover:text-gray-600 text-sm px-2 py-1 rounded transition-colors">Cancel</button>
      </div>
      <div className="px-4 pb-4 pt-3">
        <p className="text-[11px] text-gray-500 mb-2">Select base models to include:</p>
        <div className="space-y-1.5 mb-3">
          {completedBaseJobs.map(job => {
            const modelInfo = AVAILABLE_MODELS.find(m => m.id === job.model_name);
            const checked = selectedIds.has(job.job_id);
            return (
              <label key={job.job_id} className={`flex items-center gap-2.5 p-2 rounded-lg border cursor-pointer transition-all ${checked ? 'border-purple-primary bg-white' : 'border-gray-200 hover:border-purple-200'}`}>
                <input type="checkbox" checked={checked} onChange={() => toggleId(job.job_id)} className="accent-purple-600" />
                <span className="text-[12px] font-semibold text-black-text flex-1">{modelInfo?.name || job.model_name}</span>
                {job.oof_auc != null && <span className="text-[11px] text-gray-400">AUC {job.oof_auc.toFixed(3)}</span>}
              </label>
            );
          })}
        </div>
        {!canStart && (
          <p className="text-[11px] text-amber-600 mb-2">Select at least 2 base models to stack.</p>
        )}
        <p className="text-[11px] text-gray-500 mb-2">Select meta-learner:</p>
        <div className="space-y-1.5 mb-3">
          {META_LEARNERS.map(ml => (
            <label key={ml.id} className={`flex items-start gap-2.5 p-2.5 rounded-lg border cursor-pointer transition-all ${metaLearner === ml.id ? 'border-purple-primary bg-white' : 'border-gray-200 hover:border-purple-200'}`}>
              <input type="radio" name={`histMeta-${session.key}`} value={ml.id} checked={metaLearner === ml.id} onChange={() => setMetaLearner(ml.id)} className="mt-0.5 accent-purple-600" />
              <div>
                <div className="text-[12px] font-semibold text-black-text">{ml.label}</div>
                <div className="text-[11px] text-gray-400">{ml.desc}</div>
              </div>
            </label>
          ))}
        </div>
        <button
          onClick={() => onStart({ metaLearnerType: metaLearner, baseModelJobIds: [...selectedIds] })}
          disabled={isLoading || !canStart}
          className="w-full py-2 rounded-lg bg-purple-primary text-white text-sm font-medium hover:bg-purple-primary/90 disabled:opacity-60 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
        >
          {isLoading ? (
            <><div className="w-3 h-3 border-2 border-white border-t-transparent rounded-full animate-spin" /> Starting…</>
          ) : (
            <><Layers className="w-3.5 h-3.5" /> Start Ensemble Training</>
          )}
        </button>
      </div>
    </div>
  );
}

// Training Job Card Component (expandable row)
function TrainingJobCard({ job, modelInfo, isExpanded, onToggle }) {
  const isEnsemble = job.model_name === 'ensemble' || !modelInfo;
  const Icon = isEnsemble ? Layers : (modelInfo?.icon || Brain);

  const statusConfig = {
    running:   { icon: Zap,         color: 'text-amber',     bg: 'bg-amber-dim',  label: 'Training...' },
    completed: { icon: CheckCircle, color: 'text-green',     bg: 'bg-green-dim',  label: 'Complete' },
    failed:    { icon: XCircle,     color: 'text-red-500',   bg: 'bg-red-50',     label: 'Failed' },
    queued:    { icon: Clock,       color: 'text-blue-500',  bg: 'bg-blue-50',    label: 'Queued' },
  }[job.status] || { icon: Clock, color: 'text-gray-muted', bg: 'bg-gray-100', label: 'Unknown' };
  const StatusIcon = statusConfig.icon;
  const displayName = isEnsemble ? 'Stacking Ensemble' : (modelInfo?.name || job.model_name);

  return (
    <div className={`border rounded-xl overflow-hidden transition-all ${isEnsemble ? 'border-purple-200 bg-purple-50/30' : 'border-gray-100 bg-white/50'}`}>
      <button onClick={onToggle} className="w-full flex items-center gap-3 px-4 py-3 hover:bg-black/5 transition-colors text-left">
        <div className={`w-8 h-8 rounded-lg ${statusConfig.bg} flex items-center justify-center flex-shrink-0`}>
          {job.status === 'running'
            ? <Icon className={`w-4 h-4 ${statusConfig.color} animate-pulse`} />
            : <Icon className={`w-4 h-4 ${statusConfig.color}`} />
          }
        </div>

        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-syne text-sm font-bold text-black-text truncate">{displayName}</span>
            <span className={`flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold ${statusConfig.bg} ${statusConfig.color} flex-shrink-0`}>
              <StatusIcon className="w-2.5 h-2.5" />
              {statusConfig.label}
            </span>
          </div>
          {job.status === 'running' && (
            <div className="flex items-center gap-2 mt-1">
              <div className="h-1 flex-1 bg-gray-200 rounded-full overflow-hidden">
                <div className="h-full bg-amber rounded-full transition-all" style={{ width: `${job.progress || 15}%` }} />
              </div>
              <span className="text-[11px] text-amber font-medium">{job.progress || 0}%</span>
            </div>
          )}
        </div>

        {job.status === 'completed' && job.result && (
          <div className="flex items-center gap-4 text-sm flex-shrink-0 mr-2">
            <div className="text-right">
              <div className="text-[11px] text-gray-400">AUC</div>
              <div className="font-bold text-purple-primary">
                {(job.result.test_auc ?? job.result.ensemble_test_auc ?? job.result.oof_auc)?.toFixed(3) || '—'}
              </div>
            </div>
            <div className="text-right">
              <div className="text-[11px] text-gray-400">F1</div>
              <div className="font-bold text-green">
                {(job.result.test_f1 ?? job.result.ensemble_test_f1 ?? job.result.f1)?.toFixed(3) || '—'}
              </div>
            </div>
            <div className="text-right">
              <div className="text-[11px] text-gray-400">Time</div>
              <div className="font-bold text-black-text">
                {job.result.training_time_seconds ? `${Math.round(job.result.training_time_seconds)}s` : '—'}
              </div>
            </div>
          </div>
        )}
        {job.status === 'queued' && <span className="text-sm text-blue-400 flex-shrink-0 mr-2">Waiting...</span>}

        <ChevronDown className={`w-4 h-4 text-gray-400 flex-shrink-0 transition-transform duration-200 ${isExpanded ? 'rotate-180' : ''}`} />
      </button>

      {isExpanded && (
        <div className="px-4 py-3 border-t border-gray-100 bg-gray-50/50">
          {job.status === 'queued' && (
            <div className="flex items-center gap-2 text-sm text-blue-500 py-1">
              <Clock className="w-3.5 h-3.5" /> Waiting for resources to become available...
            </div>
          )}
          {job.status === 'running' && (
            <div className="space-y-2">
              <div className="h-2 bg-gray-200 rounded-full overflow-hidden">
                <div className="h-full bg-amber rounded-full transition-all" style={{ width: `${job.progress || 15}%` }} />
              </div>
              <p className="text-sm text-gray-500">Training in progress — {job.progress || 0}% complete</p>
            </div>
          )}
          {job.status === 'completed' && job.result && (() => {
            const cvAuc = job.result.oof_auc ?? job.result.ensemble_oof_auc;
            const testAuc = job.result.test_auc ?? job.result.ensemble_test_auc;
            const suspiciouslyHigh = (v) => v != null && v >= 0.99;
            const cvMetrics = [
              { label: 'AUC', value: cvAuc?.toFixed(3), suspicious: suspiciouslyHigh(cvAuc) },
            ].filter(m => m.value != null);
            const testMetrics = [
              { label: 'AUC', value: testAuc?.toFixed(3), suspicious: suspiciouslyHigh(testAuc) },
              { label: 'Precision', value: (job.result.test_precision ?? job.result.ensemble_test_precision)?.toFixed(3) },
              { label: 'Recall', value: (job.result.test_recall ?? job.result.ensemble_test_recall)?.toFixed(3) },
              { label: 'F1', value: (job.result.test_f1 ?? job.result.ensemble_test_f1)?.toFixed(3) },
            ].filter(m => m.value != null);
            const trainingTime = job.result.training_time_seconds ? `${Math.round(job.result.training_time_seconds)}s` : null;
            return (
              <div className="space-y-3">
                {cvMetrics.length > 0 && (
                  <div>
                    <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wide mb-1">Cross-Validation (Training)</div>
                    <div className="grid grid-cols-3 gap-2">
                      {cvMetrics.map(({ label, value, suspicious }) => (
                        <div key={label} className="bg-white rounded-lg px-3 py-2 border border-gray-100">
                          <div className="text-[11px] text-gray-400 mb-0.5">{label}</div>
                          <div className={`text-sm font-bold flex items-center gap-1 ${suspicious ? 'text-amber-600' : 'text-purple-primary/70'}`}>
                            {suspicious && <span title="Suspiciously high — check for data leakage">⚠️</span>}
                            {value}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                {testMetrics.length > 0 && (
                  <div>
                    <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wide mb-1">Held-Out Test Set</div>
                    <div className="grid grid-cols-3 gap-2">
                      {testMetrics.map(({ label, value, suspicious }) => (
                        <div key={label} className="bg-white rounded-lg px-3 py-2 border border-gray-100">
                          <div className="text-[11px] text-gray-400 mb-0.5">{label}</div>
                          <div className={`text-sm font-bold flex items-center gap-1 ${suspicious ? 'text-amber-600' : 'text-purple-primary'}`}>
                            {suspicious && <span title="Suspiciously high — check for data leakage">⚠️</span>}
                            {value}
                          </div>
                        </div>
                      ))}
                      {trainingTime && (
                        <div className="bg-white rounded-lg px-3 py-2 border border-gray-100">
                          <div className="text-[11px] text-gray-400 mb-0.5">Training Time</div>
                          <div className="text-sm font-bold text-black-text">{trainingTime}</div>
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            );
          })()}
          {job.status === 'failed' && (
            <div className="text-sm text-red-600 bg-red-50 rounded-lg px-3 py-2">
              Error: {job.error_message || 'Training failed'}
            </div>
          )}
          {job.status === 'completed' && job.job_id && (
            <div className="mt-3">
              <CommentThread artifactType="trained_model" artifactId={job.job_id} label={displayName} />
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// 3-Step Training Wizard
function NewTrainingRunDialog({ availableDatasets, selectedModels, onToggleModel, onSetModels, config, onConfigChange, onStart, onClose, selectedDataset, onSelectDataset, isLoading, loadingStatus }) {
  const [step, setStep] = useState(selectedDataset ? 2 : 1);
  const [datasetSearch, setDatasetSearch] = useState('');
  const [showAllDatasets, setShowAllDatasets] = useState(false);
  const [datasetScope, setDatasetScope] = useState('mine'); // 'mine' | 'all' researchers
  const [showUnprepared, setShowUnprepared] = useState(false);
  const DATASET_VISIBLE = 10;
  const isTrainable = (d) => d.ml_prep_status === 'ml_ready' || (d.labeled_count || 0) > 0;

  const getCleanName = (dataset) => {
    const raw = dataset.original_filename || dataset.file_name || '';
    const cleaned = raw
      .replace(/^Preprocessed Session\s+/i, '')
      .replace(/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/gi, '')
      .replace(/\.csv\s*$/i, '')
      .trim();
    if (cleaned) return cleaned;
    // Build a descriptive fallback from metadata
    const count = dataset.record_count || dataset.row_count;
    const date = dataset.uploaded_at ? new Date(dataset.uploaded_at) : null;
    const dateStr = date ? `${date.toLocaleString('en-US', { month: 'short' })} ${date.getDate()}` : '';
    const countStr = count ? ` · ${count} rows` : '';
    return dateStr ? `Upload ${dateStr}${countStr}` : `Dataset${countStr}`;
  };

  const modelsByCategory = AVAILABLE_MODELS.reduce((acc, model) => {
    if (!acc[model.category]) acc[model.category] = [];
    acc[model.category].push(model);
    return acc;
  }, {});

  // Status badge for a dataset's ML Prep readiness — mirrors MLPreparationQueuePage
  const getReadinessBadge = (dataset) => {
    if (dataset.ml_prep_status === 'ml_ready')
      return <span className="text-[11px] font-bold px-1.5 py-0.5 rounded-full bg-green-100 text-green-700 flex-shrink-0">✓ ML-Ready</span>;
    if (dataset.ml_prep_status === 'in_progress')
      return <span className="text-[11px] font-bold px-1.5 py-0.5 rounded-full bg-blue-100 text-blue-700 flex-shrink-0">Labeling {dataset.labeled_count}/{dataset.record_count}</span>;
    return <span className="text-[11px] font-bold px-1.5 py-0.5 rounded-full bg-amber-100 text-amber-700 flex-shrink-0">Needs Labeling</span>;
  };

  const canNext1 = !!selectedDataset;
  const canNext2 = !!config.targetColumn;
  const canStart = selectedModels.length > 0 && !!selectedDataset && !!config.targetColumn;

  const STEPS = [{ num: 1, label: 'Dataset' }, { num: 2, label: 'Setup' }, { num: 3, label: 'Models' }];
  const canAdvanceTo = (num) => num === 2 ? canNext1 : num === 3 ? (canNext1 && canNext2) : true;

  return (
    <div className="fixed inset-0 bg-black/50 backdrop-blur-sm flex items-center justify-center p-4 z-50">
      <div className="bg-white rounded-2xl max-w-2xl w-full max-h-[92vh] flex flex-col shadow-2xl">

        {/* Header */}
        <div className="flex items-center justify-between px-6 pt-5 pb-4 border-b border-gray-100">
          <div>
            <h2 className="font-syne text-lg font-bold text-black-text">New Training Run</h2>
            <p className="text-sm text-gray-muted mt-0.5">Select a dataset and the algorithms to run</p>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg hover:bg-gray-100 transition-colors">
            <X className="w-5 h-5 text-gray-muted" />
          </button>
        </div>

        {/* Step indicator */}
        <div className="flex items-center px-6 py-3 border-b border-gray-100 gap-1">
          {STEPS.map((s, i) => (
            <div key={s.num} className="flex items-center">
              <button
                onClick={() => { if (s.num < step || canAdvanceTo(s.num)) setStep(s.num); }}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-sm font-medium transition-all ${
                  step === s.num ? 'bg-purple-dim text-purple-primary' : s.num < step ? 'text-purple-primary hover:bg-purple-dim/50 cursor-pointer' : 'text-gray-400 cursor-default'
                }`}
              >
                <span className={`w-5 h-5 rounded-full flex items-center justify-center text-[11px] font-bold ${
                  s.num < step ? 'bg-green-100 text-green-700' : step === s.num ? 'bg-purple-primary text-white' : 'bg-gray-100 text-gray-400'
                }`}>
                  {s.num < step ? '✓' : s.num}
                </span>
                {s.label}
              </button>
              {i < STEPS.length - 1 && <ChevronRight className="w-3 h-3 text-gray-300 mx-1" />}
            </div>
          ))}
          {selectedModels.length > 0 && (
            <span className="ml-auto text-sm text-purple-primary font-medium">{selectedModels.length} model{selectedModels.length !== 1 ? 's' : ''} selected</span>
          )}
        </div>

        {/* Scrollable body */}
        <div className="flex-1 overflow-y-auto px-6 py-5">

          {/* ─── STEP 1: Dataset ─── */}
          {step === 1 && (
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <p className="text-sm text-gray-muted">Pick a dataset to train on. Ready-to-train datasets are shown first.</p>
                {/* Scope: your own datasets vs every researcher's */}
                <div className="inline-flex rounded-lg border border-gray-200 overflow-hidden text-xs font-medium flex-shrink-0">
                  <button
                    onClick={() => setDatasetScope('mine')}
                    className={`px-3 py-1.5 transition-colors ${datasetScope === 'mine' ? 'bg-purple-primary text-white' : 'bg-white text-gray-600 hover:bg-gray-50'}`}
                  >
                    My datasets
                  </button>
                  <button
                    onClick={() => setDatasetScope('all')}
                    className={`px-3 py-1.5 border-l border-gray-200 transition-colors ${datasetScope === 'all' ? 'bg-purple-primary text-white' : 'bg-white text-gray-600 hover:bg-gray-50'}`}
                  >
                    All researchers
                  </button>
                </div>
              </div>

              {/* Search */}
              <div className="relative">
                <input
                  type="text"
                  placeholder="Search datasets…"
                  value={datasetSearch}
                  onChange={e => setDatasetSearch(e.target.value)}
                  className="w-full pl-8 pr-3 py-2 text-sm border border-gray-200 rounded-lg focus:outline-none focus:border-purple-primary/50"
                />
                <svg className="absolute left-2.5 top-2.5 w-3.5 h-3.5 text-gray-400" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-4.35-4.35M17 11A6 6 0 111 11a6 6 0 0116 0z" /></svg>
              </div>

              {availableDatasets.length === 0 ? (
                <div className="text-center py-10">
                  <Database className="w-10 h-10 text-gray-300 mx-auto mb-2" />
                  <p className="text-sm text-gray-muted">No datasets available</p>
                  <p className="text-sm text-gray-muted mt-1">Upload and label a dataset in Data Preparation first</p>
                </div>
              ) : (() => {
                const pickedId = selectedDataset?.batch_id;
                // Scope: own datasets (+ whichever other-researcher dataset was explicitly picked), or everyone's.
                const scoped = availableDatasets.filter(d =>
                  datasetScope === 'all' || d.is_owner || d.batch_id === pickedId
                );
                // Trainable-first: hide unprepared behind a toggle (always keep the picked one visible).
                const unpreparedCount = scoped.filter(d => !isTrainable(d) && d.batch_id !== pickedId).length;
                const readyScoped = showUnprepared
                  ? scoped
                  : scoped.filter(d => isTrainable(d) || d.batch_id === pickedId);
                const searched = readyScoped.filter(d =>
                  !datasetSearch || getCleanName(d).toLowerCase().includes(datasetSearch.toLowerCase())
                );
                // Ready datasets sort above not-yet-ready ones; parent already ordered newest-first.
                const filtered = [...searched].sort((a, b) => (isTrainable(b) ? 1 : 0) - (isTrainable(a) ? 1 : 0));
                const visible = showAllDatasets || datasetSearch ? filtered : filtered.slice(0, DATASET_VISIBLE);
                const hiddenCount = filtered.length - visible.length;

                if (filtered.length === 0) {
                  return (
                    <div className="text-center py-10">
                      <Database className="w-10 h-10 text-gray-300 mx-auto mb-2" />
                      <p className="text-sm text-gray-muted">
                        {datasetScope === 'mine' ? 'No ready-to-train datasets of yours yet.' : 'No ready-to-train datasets found.'}
                      </p>
                      {unpreparedCount > 0 && (
                        <button onClick={() => setShowUnprepared(true)} className="mt-2 text-sm text-purple-primary hover:underline">
                          Show {unpreparedCount} unprepared dataset{unpreparedCount !== 1 ? 's' : ''}
                        </button>
                      )}
                    </div>
                  );
                }

                return (
                  <div className="space-y-2">
                    {visible.map(dataset => {
                      const isSel = selectedDataset?.batch_id === dataset.batch_id;
                      return (
                        <button
                          key={dataset.batch_id}
                          onClick={() => onSelectDataset(dataset)}
                          className={`w-full p-3.5 rounded-xl border-2 text-left transition-all ${
                            isSel ? 'border-purple-primary bg-purple-primary/5' : 'border-gray-100 hover:border-purple-primary/30 hover:bg-gray-50'
                          }`}
                        >
                          <div className="flex items-center gap-3">
                            <div className={`w-9 h-9 rounded-lg flex items-center justify-center flex-shrink-0 ${isSel ? 'bg-purple-dim' : 'bg-gray-100'}`}>
                              <Database className={`w-4 h-4 ${isSel ? 'text-purple-primary' : 'text-gray-400'}`} />
                            </div>
                            <div className="flex-1 min-w-0">
                              <div className="flex items-center gap-2 flex-wrap">
                                <span className="font-syne font-bold text-sm text-black-text truncate">{getCleanName(dataset)}</span>
                                {dataset.isToday && (
                                  <span className="text-[11px] font-bold px-1.5 py-0.5 rounded-full bg-green-100 text-green-700 flex-shrink-0">New</span>
                                )}
                                {getReadinessBadge(dataset)}
                              </div>
                              <div className="text-sm text-gray-muted mt-0.5">
                                {dataset.record_count.toLocaleString()} records · {new Date(dataset.uploaded_at).toLocaleDateString()}
                                {dataset.active_label_column && (
                                  <span className="text-gray-400"> · target: {dataset.active_label_column}</span>
                                )}
                                {!dataset.is_owner && dataset.uploaded_by && (
                                  <span className="text-gray-400"> · by {dataset.uploaded_by}</span>
                                )}
                              </div>
                              {/* Lineage: forked from another researcher's dataset */}
                              {dataset.forked_from && (
                                <div className="mt-1 inline-flex items-center gap-1.5 text-[11px] text-purple-700 bg-purple-50 border border-purple-100 rounded-md px-1.5 py-0.5">
                                  <GitBranch className="w-3 h-3 flex-shrink-0" />
                                  <span className="truncate">Forked from "{dataset.forked_from.dataset_name}" · by {dataset.forked_from.owner}</span>
                                </div>
                              )}
                            </div>
                            {isSel && <CheckCircle className="w-5 h-5 text-purple-primary flex-shrink-0" />}
                          </div>
                        </button>
                      );
                    })}
                    {hiddenCount > 0 && (
                      <button onClick={() => setShowAllDatasets(true)} className="w-full py-2 text-sm text-purple-primary hover:underline text-center">
                        Show {hiddenCount} older dataset{hiddenCount !== 1 ? 's' : ''} →
                      </button>
                    )}
                    {/* Reveal unprepared datasets (hidden by default so the list stays trainable-first) */}
                    {!showUnprepared && unpreparedCount > 0 && (
                      <button onClick={() => setShowUnprepared(true)} className="w-full py-2 text-xs text-gray-500 hover:text-gray-700 hover:underline text-center">
                        Show {unpreparedCount} unprepared dataset{unpreparedCount !== 1 ? 's' : ''} (not yet labeled)
                      </button>
                    )}
                  </div>
                );
              })()}
            </div>
          )}

          {/* ─── STEP 2: Setup (target column, split, CV) ─── */}
          {step === 2 && selectedDataset && (
            <div className="space-y-4">
              {/* Dataset summary */}
              <div className="flex items-center gap-3 p-3 bg-gray-50 rounded-xl text-sm">
                <Database className="w-3.5 h-3.5 text-purple-primary flex-shrink-0" />
                <span className="font-medium text-black-text truncate">{getCleanName(selectedDataset)}</span>
                <span className="text-gray-400 flex-shrink-0">{selectedDataset.record_count} records</span>
                <button onClick={() => setStep(1)} className="text-purple-primary hover:underline ml-auto flex-shrink-0 text-sm">Change</button>
              </div>

              {/* ① What to Predict */}
              <div className="p-4 rounded-xl border border-gray-150 bg-white">
                <div className="flex items-center gap-2 mb-2">
                  <span className="w-5 h-5 rounded-full bg-purple-dim text-purple-primary text-[11px] font-bold flex items-center justify-center flex-shrink-0">1</span>
                  <span className="text-sm font-bold text-black-text">What to Predict</span>
                </div>
                {selectedDataset.available_label_columns?.length > 1 ? (
                  <>
                    <p className="text-sm text-gray-muted mb-2">This dataset has more than one labeled column. Choose which one to train on:</p>
                    <div className="space-y-1.5">
                      {selectedDataset.available_label_columns.map(col => (
                        <button
                          key={col.column}
                          onClick={() => onConfigChange(prev => ({ ...prev, targetColumn: col.column }))}
                          className={`w-full flex items-center justify-between px-3 py-2 rounded-lg border text-sm text-left transition-colors ${
                            config.targetColumn === col.column ? 'border-purple-primary bg-purple-primary/5 text-purple-primary font-medium' : 'border-gray-150 hover:border-purple-primary/30'
                          }`}
                        >
                          <span className="font-mono text-xs">{col.column}</span>
                          <span className="text-gray-400 text-xs flex-shrink-0">{col.labeled_count}/{selectedDataset.record_count} labeled</span>
                        </button>
                      ))}
                    </div>
                  </>
                ) : config.targetColumn ? (
                  <p className="text-sm text-gray-700">
                    Training will predict <span className="font-mono font-semibold text-purple-primary">{config.targetColumn}</span>.
                    {selectedDataset.labeled_count < selectedDataset.record_count && (
                      <span className="block text-amber-600 mt-1">⚠ Only {selectedDataset.labeled_count}/{selectedDataset.record_count} records are labeled on this column — unlabeled rows can't be used for training.</span>
                    )}
                  </p>
                ) : (
                  <p className="text-sm text-amber-600">⚠ No labeled column found on this dataset yet — label it in Data Preparation before training, or results will be unreliable.</p>
                )}
              </div>

              {/* ② How We'll Evaluate It */}
              {(() => {
                const labeled = selectedDataset?.labeled_count || selectedDataset?.record_count || 0;
                const trainN = Math.floor(labeled * (1 - config.testSize));
                const testN = Math.ceil(labeled * config.testSize);
                const perFold = config.cvFolds > 0 ? Math.floor(trainN / config.cvFolds) : 0;
                return (
                  <div className="p-4 rounded-xl border border-gray-150 bg-white space-y-4">
                    <div className="flex items-center gap-2">
                      <span className="w-5 h-5 rounded-full bg-purple-dim text-purple-primary text-[11px] font-bold flex items-center justify-center flex-shrink-0">2</span>
                      <span className="text-sm font-bold text-black-text">How We'll Evaluate It</span>
                    </div>
                    <p className="text-xs text-gray-muted -mt-1">The held-out test split and cross-validation are always used together for a reliable result on a small dataset.</p>

                    <div>
                      <div className="flex items-center justify-between mb-1">
                        <span className="text-sm text-gray-700">Held-out test split</span>
                        <span className="text-sm font-semibold text-black-text">{Math.round((1 - config.testSize) * 100)}% train / {Math.round(config.testSize * 100)}% test</span>
                      </div>
                      <input
                        type="range" min="0.1" max="0.4" step="0.05"
                        value={config.testSize}
                        onChange={e => onConfigChange(prev => ({ ...prev, testSize: parseFloat(e.target.value) }))}
                        className="w-full accent-purple-600"
                      />
                      {labeled > 0 && (
                        <div className="text-xs text-gray-500 mt-1">Approx. <strong>{trainN}</strong> train, <strong>{testN}</strong> test samples (of {labeled} labeled) · stratified</div>
                      )}
                    </div>

                    <div>
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <span className="text-sm text-gray-700">Cross-validation folds</span>
                          <span className="text-[11px] font-bold px-1.5 py-0.5 rounded-full bg-green-100 text-green-700">ALWAYS ON</span>
                        </div>
                        <div className="flex items-center gap-2">
                          {labeled > 0 && <span className="text-xs text-gray-500">~{perFold} samples/fold</span>}
                          <input
                            type="number" min="3" max="10"
                            value={config.cvFolds}
                            onChange={e => onConfigChange(prev => ({ ...prev, cvFolds: Math.max(3, Math.min(10, parseInt(e.target.value) || 5)) }))}
                            className="w-16 px-2 py-1 text-sm text-center border border-gray-200 rounded-lg"
                          />
                        </div>
                      </div>
                      <p className="text-sm text-gray-muted mt-2">Used internally during training for hyperparameter tuning — independent of the held-out test split above, which measures final performance.</p>
                    </div>
                  </div>
                );
              })()}
            </div>
          )}

          {/* ─── STEP 3: Model Selection ─── */}
          {step === 3 && (
            <div className="space-y-4">
              {/* Dataset summary */}
              {selectedDataset && (
                <div className="flex items-center gap-3 p-3 bg-gray-50 rounded-xl text-sm">
                  <Database className="w-3.5 h-3.5 text-purple-primary flex-shrink-0" />
                  <span className="font-medium text-black-text truncate">{getCleanName(selectedDataset)}</span>
                  <span className="text-gray-400 flex-shrink-0">{selectedDataset.record_count} records</span>
                  <button onClick={() => setStep(1)} className="text-purple-primary hover:underline ml-auto flex-shrink-0 text-sm">Change</button>
                </div>
              )}

              {/* Preset shortcuts */}
              <div className="flex items-center gap-2">
                <span className="text-sm text-gray-400 mr-1">Quick select:</span>
                <button onClick={() => onSetModels(['logistic_regression','decision_tree','random_forest','xgboost','lightgbm'])}
                  className="text-sm px-2.5 py-1 rounded-full border border-gray-200 hover:border-purple-primary/40 hover:bg-purple-dim transition-colors text-gray-600 hover:text-purple-primary">
                  5 core models
                </button>
                <button onClick={() => onSetModels(AVAILABLE_MODELS.map(m => m.id))}
                  className="text-sm px-2.5 py-1 rounded-full border border-gray-200 hover:border-purple-primary/40 hover:bg-purple-dim transition-colors text-gray-600 hover:text-purple-primary">
                  All 13
                </button>
                <button onClick={() => onSetModels([])}
                  className="text-sm px-2.5 py-1 rounded-full border border-gray-200 hover:border-gray-300 transition-colors text-gray-400 hover:text-gray-600">
                  Clear
                </button>
              </div>

              {/* Small-dataset hint — soft, transparent, never blocks selection */}
              {selectedDataset && selectedDataset.record_count < SMALL_DATASET_THRESHOLD && (
                <div className="px-3 py-2 rounded-lg bg-amber-50 border border-amber-200 text-sm text-amber-700">
                  ⚠ This dataset has {selectedDataset.record_count} records, under the {SMALL_DATASET_THRESHOLD} commonly recommended for data-hungry models (marked ⚡ below) to generalize well. They're still available to select — tree-based and linear models tend to be more reliable on small datasets.
                </div>
              )}

              {/* Model grid */}
              {Object.entries(modelsByCategory).map(([category, models]) => (
                <div key={category}>
                  <div className="text-[11px] font-bold text-gray-400 uppercase tracking-wider mb-1.5">{category}</div>
                  <div className="grid grid-cols-3 gap-1.5">
                    {models.map(model => {
                      const Icon = model.icon;
                      const isSel = selectedModels.includes(model.id);
                      const isDataHungry = DATA_HUNGRY_MODEL_IDS.includes(model.id) &&
                        selectedDataset && selectedDataset.record_count < SMALL_DATASET_THRESHOLD;
                      return (
                        <button
                          key={model.id}
                          onClick={() => onToggleModel(model.id)}
                          title={`Speed: ${model.speed} · Interpretability: ${model.interpretability}`}
                          className={`flex flex-col gap-1 px-2.5 py-2 rounded-lg border text-left text-sm transition-all ${
                            isSel ? 'border-purple-primary bg-purple-dim' : 'border-gray-100 hover:border-purple-primary/30 hover:bg-gray-50'
                          }`}
                        >
                          <div className="flex items-center gap-2">
                            <Icon className={`w-3.5 h-3.5 flex-shrink-0 ${isSel ? 'text-purple-primary' : 'text-gray-400'}`} />
                            <span className={`font-medium truncate ${isSel ? 'text-purple-primary' : 'text-black-text'}`}>{model.name}</span>
                            {isDataHungry && <span className="text-amber-500 flex-shrink-0" title="Needs more data to generalize well">⚡</span>}
                          </div>
                          <div className={`text-[10px] truncate ${isSel ? 'text-purple-primary/70' : 'text-gray-400'}`}>
                            {model.speed} · {model.interpretability} interp.
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))}

              {/* Loading status */}
              {isLoading && loadingStatus && (
                <div className="px-4 py-3 rounded-lg bg-purple-primary/10 border border-purple-primary/20">
                  <div className="flex items-center gap-2">
                    <div className="w-4 h-4 border-2 border-purple-primary border-t-transparent rounded-full animate-spin flex-shrink-0" />
                    <span className="text-sm text-purple-primary font-medium">{loadingStatus}</span>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center gap-3 px-6 py-4 border-t border-gray-100">
          {step > 1 ? (
            <button onClick={() => setStep(s => s - 1)} disabled={isLoading}
              className="flex items-center gap-1.5 px-4 py-2 rounded-lg border border-gray-200 hover:bg-gray-50 text-sm font-medium transition-colors disabled:opacity-50">
              <ChevronLeft className="w-4 h-4" /> Back
            </button>
          ) : (
            <button onClick={onClose}
              className="px-4 py-2 rounded-lg border border-gray-200 hover:bg-gray-50 text-sm font-medium transition-colors">
              Cancel
            </button>
          )}
          <div className="flex-1" />
          {step < 3 ? (
            <button onClick={() => setStep(s => s + 1)} disabled={step === 1 ? !canNext1 : !canNext2}
              className="flex items-center gap-1.5 px-5 py-2 rounded-lg bg-purple-primary text-white hover:bg-purple-primary/90 text-sm font-medium transition-colors disabled:opacity-40 disabled:cursor-not-allowed">
              Next <ChevronRight className="w-4 h-4" />
            </button>
          ) : (
            <button onClick={onStart} disabled={!canStart || isLoading}
              className="flex items-center gap-2 px-5 py-2 rounded-lg bg-purple-primary text-white hover:bg-purple-primary/90 text-sm font-medium transition-colors disabled:opacity-40 disabled:cursor-not-allowed">
              {isLoading ? (
                <><div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" /> Processing...</>
              ) : (
                <><PlayCircle className="w-4 h-4" /> Start Training ({selectedModels.length} model{selectedModels.length !== 1 ? 's' : ''})</>
              )}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}


// Stat Card Component
function StatCard({ icon: Icon, label, value, color }) {
  const colorMap = {
    amber: { bg: 'bg-amber-dim', text: 'text-amber' },
    green: { bg: 'bg-green-dim', text: 'text-green' },
    purple: { bg: 'bg-purple-dim', text: 'text-purple-primary' },
    blue: { bg: 'bg-blue-50', text: 'text-blue-500' }
  };
  const c = colorMap[color];

  return (
    <div className="bg-white border border-gray-200 shadow-sm rounded-xl p-4">
      <div className="flex items-center gap-3">
        <div className={`w-10 h-10 rounded-lg ${c.bg} flex items-center justify-center`}>
          <Icon className={`w-5 h-5 ${c.text}`} />
        </div>
        <div>
          <div className="text-sm text-gray-muted">{label}</div>
          <div className="font-syne text-xl font-bold text-black-text">{value}</div>
        </div>
      </div>
    </div>
  );
}

// Model Comparison Dialog Component
function ModelComparisonDialog({ models, selectedModels, onToggleModel, onClose }) {
  // Get selected model data
  const comparisonData = models.filter(m => selectedModels.includes(m.modelId));
  
  // Metrics to compare
  const metrics = [
    { key: 'accuracy', label: 'Accuracy', format: (v) => v?.toFixed(3) || 'N/A', color: 'text-green' },
    { key: 'auc_roc', label: 'AUC-ROC', format: (v) => v?.toFixed(3) || 'N/A', color: 'text-purple-primary' },
    { key: 'precision', label: 'Precision', format: (v) => v?.toFixed(3) || 'N/A', color: 'text-blue-500' },
    { key: 'recall', label: 'Recall', format: (v) => v?.toFixed(3) || 'N/A', color: 'text-amber' },
    { key: 'f1', label: 'F1 Score', format: (v) => v?.toFixed(3) || 'N/A', color: 'text-green' },
    { key: 'training_time_seconds', label: 'Training Time', format: (v) => v ? `${Math.round(v)}s` : 'N/A', color: 'text-gray-700' }
  ];
  
  // Find best model per metric
  const getBestValue = (metricKey) => {
    if (metricKey === 'training_time_seconds') {
      return Math.min(...comparisonData.map(m => m[metricKey] || Infinity));
    }
    return Math.max(...comparisonData.map(m => m[metricKey] || 0));
  };

  return (
    <div className="fixed inset-0 bg-black/50 backdrop-blur-sm flex items-center justify-center p-4 z-50">
      <div className="bg-white rounded-2xl p-6 max-w-6xl w-full max-h-[90vh] overflow-y-auto">
        <div className="flex items-center justify-between mb-5">
          <div>
            <h2 className="font-syne text-xl font-bold text-black-text">Model Performance Comparison</h2>
            <p className="text-sm text-gray-muted mt-1">LAYER 7: ML Training + LAYER 8: Evaluation Metrics</p>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-gray-100 transition-colors"
          >
            <X className="w-5 h-5 text-gray-muted" />
          </button>
        </div>
        
        {/* Model Selector */}
        <div className="mb-6 p-4 bg-purple-50 rounded-lg">
          <div className="text-sm font-bold text-gray-muted mb-2">Select Models to Compare (up to 4)</div>
          <div className="flex flex-wrap gap-2">
            {models.map(model => {
              const isSelected = selectedModels.includes(model.modelId);
              const modelInfo = AVAILABLE_MODELS.find(m => m.id === model.modelId);
              const Icon = modelInfo?.icon || Brain;
              
              return (
                <button
                  key={model.modelId}
                  onClick={() => selectedModels.length < 4 || isSelected ? onToggleModel(model.modelId) : null}
                  disabled={!isSelected && selectedModels.length >= 4}
                  className={`flex items-center gap-2 px-3 py-2 rounded-lg border-2 transition-all ${
                    isSelected
                      ? 'border-purple-primary bg-purple-dim'
                      : 'border-gray-200 hover:border-purple-primary/50'
                  } ${!isSelected && selectedModels.length >= 4 ? 'opacity-50 cursor-not-allowed' : ''}`}
                >
                  <Icon className={`w-4 h-4 ${isSelected ? 'text-purple-primary' : 'text-gray-muted'}`} />
                  <span className="text-sm font-medium text-black-text">{model.modelName}</span>
                </button>
              );
            })}
          </div>
        </div>
        
        {comparisonData.length === 0 && (
          <div className="text-center py-12 text-gray-500">
            <BarChart3 className="w-12 h-12 mx-auto mb-3 opacity-50" />
            <p className="text-sm">Select at least 2 models to compare</p>
          </div>
        )}
        
        {comparisonData.length > 0 && (
          <>
            {/* Side-by-Side Comparison Table */}
            <div className="mb-6">
              <h3 className="font-syne text-sm font-bold text-black-text mb-3">Performance Metrics (Side-by-Side)</h3>
              <div className="bg-gray-50 rounded-lg overflow-hidden">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-gray-200">
                      <th className="px-4 py-3 text-left font-bold text-gray-700 bg-white">Metric</th>
                      {comparisonData.map(model => (
                        <th key={model.modelId} className="px-4 py-3 text-center font-bold text-gray-700 bg-white">
                          {model.modelName}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.map((metric, idx) => {
                      const bestValue = getBestValue(metric.key);
                      
                      return (
                        <tr key={metric.key} className={idx % 2 === 0 ? 'bg-white' : 'bg-gray-50'}>
                          <td className="px-4 py-3 font-medium text-gray-700">{metric.label}</td>
                          {comparisonData.map(model => {
                            const value = model[metric.key];
                            const isBest = value === bestValue;
                            
                            return (
                              <td key={model.modelId} className={`px-4 py-3 text-center font-bold ${isBest ? `${metric.color} bg-green-50` : 'text-gray-700'}`}>
                                {metric.format(value)}
                                {isBest && <span className="ml-1 text-green text-[11px]">★ BEST</span>}
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
            
            {/* Confusion Matrix Section */}
            {comparisonData.length > 0 && comparisonData[0].confusion_matrix && (
              <div className="mb-6">
                <h3 className="font-syne text-sm font-bold text-black-text mb-3">Confusion Matrices</h3>
                <div className="grid grid-cols-2 gap-4">
                  {comparisonData.slice(0, 4).map(model => (
                    <ConfusionMatrixCard key={model.modelId} model={model} />
                  ))}
                </div>
              </div>
            )}
            
          </>
        )}
      </div>
    </div>
  );
}

// History Job Card Component
function HistoryJobCard({ job, sessionJobs, isExpanded, onToggle }) {
  const isEnsemble = job.job_type === 'ensemble' || job.job_type === 'ensemble_training';
  const modelInfo = AVAILABLE_MODELS.find(m => m.id === job.model_name);
  const Icon = modelInfo?.icon || (isEnsemble ? Layers : Brain);

  // For an ensemble, show which base models it was actually stacked from,
  // resolved from its own base_model_jobs list (falls back to every
  // completed base model in the session, for ensembles trained before that
  // field existed).
  const baseModelNames = isEnsemble
    ? (job.base_model_jobs && job.base_model_jobs.length > 0
        ? job.base_model_jobs
        : (sessionJobs || []).filter(j => j.job_type === 'base_model' && j.status === 'completed').map(j => j.job_id)
      )
        .map(id => (sessionJobs || []).find(j => j.job_id === id))
        .filter(Boolean)
        .map(j => AVAILABLE_MODELS.find(m => m.id === j.model_name)?.name || j.model_name)
    : [];
  const metaLearnerLabel = isEnsemble && job.meta_learner_type
    ? (META_LEARNERS.find(m => m.id === job.meta_learner_type)?.label || job.meta_learner_type)
    : null;
  const displayName = isEnsemble ? 'Stacking Ensemble' : (modelInfo?.name || job.model_name || 'Unknown Model');

  const statusMap = {
    completed: { color: 'text-green',     bg: 'bg-green-dim', label: 'Completed', icon: CheckCircle },
    failed:    { color: 'text-red-500',   bg: 'bg-red-50',    label: 'Failed',    icon: XCircle },
    running:   { color: 'text-amber',     bg: 'bg-amber-dim', label: 'Running',   icon: Zap },
    queued:    { color: 'text-blue-500',  bg: 'bg-blue-50',   label: 'Queued',    icon: Clock },
  };
  const statusConfig = statusMap[job.status] || statusMap.queued;
  const StatusIcon = statusConfig.icon;

  const formatDate = (dt) => {
    if (!dt) return 'N/A';
    return new Date(dt).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
  };
  const formatDuration = (s) => {
    if (s == null) return null;
    // Stacking an ensemble just fits a meta-learner on predictions the base
    // models already produced, so it can genuinely finish in a few hundred
    // milliseconds — show that precisely instead of rounding it down to "0s".
    if (s < 1) return `${s.toFixed(1)}s`;
    return s < 60 ? `${Math.round(s)}s` : `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  };

  return (
    <div className="border border-gray-100 rounded-xl overflow-hidden">
      <button onClick={onToggle} className="w-full flex items-center gap-3 px-4 py-3 hover:bg-gray-50 transition-colors text-left">
        <div className={`w-8 h-8 rounded-lg ${statusConfig.bg} flex items-center justify-center flex-shrink-0`}>
          <Icon className={`w-4 h-4 ${statusConfig.color}`} />
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-syne text-sm font-bold text-black-text truncate">
              {displayName}
            </span>
            <span className={`flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold ${statusConfig.bg} ${statusConfig.color} flex-shrink-0`}>
              <StatusIcon className="w-2.5 h-2.5" />
              {statusConfig.label}
            </span>
          </div>
          <div
            className="text-[11px] text-gray-400 mt-0.5 truncate"
            title={isEnsemble ? [baseModelNames.join(' + '), metaLearnerLabel && `meta-learner: ${metaLearnerLabel}`].filter(Boolean).join(' · ') : undefined}
          >
            {isEnsemble && baseModelNames.length > 0 ? `${baseModelNames.join(' + ')} ` : ''}
            {isEnsemble && metaLearnerLabel ? `→ ${metaLearnerLabel} meta · ` : ''}
            {formatDate(job.created_at)}
          </div>
        </div>
        <div className="flex items-center gap-4 flex-shrink-0 text-sm mr-2">
          {job.oof_auc != null && (
            <div className="text-right">
              <div className="text-[11px] text-gray-400">CV AUC</div>
              <div className="font-bold text-purple-primary">{job.oof_auc.toFixed(3)}</div>
            </div>
          )}
          {formatDuration(job.training_time_seconds) && (
            <div className="text-right">
              <div className="text-[11px] text-gray-400">Duration</div>
              <div className="font-bold text-black-text">{formatDuration(job.training_time_seconds)}</div>
            </div>
          )}
        </div>
        <ChevronDown className={`w-4 h-4 text-gray-400 flex-shrink-0 transition-transform duration-200 ${isExpanded ? 'rotate-180' : ''}`} />
      </button>

      {isExpanded && (
        <div className="px-4 py-3 border-t border-gray-100 bg-gray-50/50">
          {/* Performance chart — split Cross-Validation (training) from the Held-Out Test Set, not blended */}
          {(() => {
            const cvMetrics = [
              { label: 'CV AUC (OOF)', value: job.oof_auc, color: '#7C3AED' },
            ].filter(m => m.value != null);
            const testMetrics = [
              { label: 'Test AUC', value: job.test_auc, color: '#3B82F6' },
              { label: 'Test F1', value: job.test_f1, color: '#0D9488' },
            ].filter(m => m.value != null);
            const renderGroup = (title, metrics) => metrics.length === 0 ? null : (
              <div className="space-y-1.5">
                <div className="text-[11px] font-semibold text-gray-400 uppercase tracking-wide">{title}</div>
                {metrics.map(m => {
                  const suspicious = m.value >= 0.99;
                  return (
                    <div key={m.label} className="flex items-center gap-3">
                      <div className="w-24 flex-shrink-0 text-[11px] text-gray-500">{m.label}</div>
                      <div className="flex-1 h-2 rounded-full bg-gray-200/70 overflow-hidden">
                        <div
                          className="h-full rounded-full"
                          style={{ width: `${Math.min(100, Math.max(0, m.value * 100))}%`, background: suspicious ? '#D97706' : m.color }}
                        />
                      </div>
                      <div className={`w-16 flex-shrink-0 text-right text-[11px] font-bold flex items-center justify-end gap-1 ${suspicious ? 'text-amber-600' : 'text-gray-700'}`}>
                        {suspicious && <span title="Suspiciously high — check for data leakage">⚠️</span>}
                        {m.value.toFixed(3)}
                      </div>
                    </div>
                  );
                })}
              </div>
            );
            if (cvMetrics.length === 0 && testMetrics.length === 0) return null;
            return (
              <div className="mb-3 space-y-3">
                {renderGroup('Cross-Validation (Training)', cvMetrics)}
                {renderGroup('Held-Out Test Set', testMetrics)}
              </div>
            );
          })()}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-sm">
            <div className="bg-white rounded-lg px-3 py-2 border border-gray-100">
              <div className="text-[11px] text-gray-400 mb-0.5">Job ID</div>
              <div className="font-mono text-gray-500 text-[11px]">{job.job_id?.slice(0, 8)}…</div>
            </div>
            <div className="bg-white rounded-lg px-3 py-2 border border-gray-100">
              <div className="text-[11px] text-gray-400 mb-0.5">Completed</div>
              <div className="text-gray-700">{formatDate(job.completed_at)}</div>
            </div>
            <div className="bg-white rounded-lg px-3 py-2 border border-gray-100">
              <div className="text-[11px] text-gray-400 mb-0.5">CV AUC (OOF)</div>
              <div className="font-bold text-purple-primary">{job.oof_auc?.toFixed(4) || '—'}</div>
            </div>
            <div className="bg-white rounded-lg px-3 py-2 border border-gray-100">
              <div className="text-[11px] text-gray-400 mb-0.5">Duration</div>
              <div className="font-bold text-black-text">{formatDuration(job.training_time_seconds) || '—'}</div>
            </div>
            {job.user_full_name && (
              <div className="bg-white rounded-lg px-3 py-2 border border-gray-100 col-span-2">
                <div className="text-[11px] text-gray-400 mb-0.5">Trained by</div>
                <div className="text-gray-700">{job.user_full_name}</div>
              </div>
            )}
          </div>
          {job.job_id && (
            <div className="mt-3">
              <CommentThread artifactType="trained_model" artifactId={job.job_id} label={modelInfo?.name || job.model_name} />
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// Confusion Matrix Card Component
function ConfusionMatrixCard({ model }) {
  const cm = model.confusion_matrix || [[0, 0], [0, 0]];
  const total = cm.flat().reduce((a, b) => a + b, 0);
  
  return (
    <div className="bg-white border border-gray-200 rounded-lg p-4">
      <div className="flex items-center gap-2 mb-3">
        <div className="font-syne text-sm font-bold text-gray-900">{model.modelName}</div>
        <div className="ml-auto text-sm text-gray-500">Total: {total}</div>
      </div>
      
      <div className="grid grid-cols-2 gap-2">
        <div className="bg-green-100 border border-green-200 rounded p-3 text-center">
          <div className="text-sm text-gray-600 mb-1">True Negative</div>
          <div className="font-bold text-lg text-green-700">{cm[0]?.[0] || 0}</div>
          <div className="text-[11px] text-gray-500 mt-1">
            {total > 0 ? `${((cm[0]?.[0] || 0) / total * 100).toFixed(1)}%` : '0%'}
          </div>
        </div>
        
        <div className="bg-red-100 border border-red-200 rounded p-3 text-center">
          <div className="text-sm text-gray-600 mb-1">False Positive</div>
          <div className="font-bold text-lg text-red-700">{cm[0]?.[1] || 0}</div>
          <div className="text-[11px] text-gray-500 mt-1">
            {total > 0 ? `${((cm[0]?.[1] || 0) / total * 100).toFixed(1)}%` : '0%'}
          </div>
        </div>
        
        <div className="bg-red-100 border border-red-200 rounded p-3 text-center">
          <div className="text-sm text-gray-600 mb-1">False Negative</div>
          <div className="font-bold text-lg text-red-700">{cm[1]?.[0] || 0}</div>
          <div className="text-[11px] text-gray-500 mt-1">
            {total > 0 ? `${((cm[1]?.[0] || 0) / total * 100).toFixed(1)}%` : '0%'}
          </div>
        </div>
        
        <div className="bg-green-100 border border-green-200 rounded p-3 text-center">
          <div className="text-sm text-gray-600 mb-1">True Positive</div>
          <div className="font-bold text-lg text-green-700">{cm[1]?.[1] || 0}</div>
          <div className="text-[11px] text-gray-500 mt-1">
            {total > 0 ? `${((cm[1]?.[1] || 0) / total * 100).toFixed(1)}%` : '0%'}
          </div>
        </div>
      </div>
    </div>
  );
}
