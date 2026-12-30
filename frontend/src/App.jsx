import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { ThemeProvider } from './contexts/ThemeContext';
import LoginPage from './pages/LoginPage';
import SignUpPage from './pages/SignUpPage';
import ForgotPasswordPage from './pages/ForgotPasswordPage';
import ResetPasswordPage from './pages/ResetPasswordPage';
import DashboardPage from './pages/DashboardPage';
import DataPipelinePage from './pages/DataPipelinePage';
import DataPreparationPage from './pages/DataPreparationPage';
import DataCleaningPage from './pages/DataCleaningPage';
import DataCatalogPage from './pages/DataCatalogPage';
import MLPreparationQueuePage from './pages/MLPreparationQueuePage';
import EDADetailPage from './pages/EDADetailPage';
import TrainingJobsPage from './pages/TrainingJobsPage';
import ModelRegistryPage from './pages/ModelRegistryPage';
import PatientScoringHub from './pages/PatientScoringHub';
import PredictionsHistoryPage from './pages/PredictionsHistoryPage';
import UserProfilePage from './pages/UserProfilePage';
import SettingsPage from './pages/SettingsPage';
import ModelExplainabilityPage from './pages/ModelExplainabilityPageConnected';
import ClinicianExplainPage from './pages/ClinicianExplainPage';
import FeatureImportancePage from './pages/FeatureImportancePage';
import ClinicalReviewPage from './pages/ClinicalReviewPage';
import ClinicianHomePage from './pages/ClinicianHomePage';
import ProtectedRoute from './components/ProtectedRoute';
import './index.css';

// Clinicians land on their Review workspace; everyone else on the dashboard.
function RoleLanding() {
  let role = '';
  try { role = (JSON.parse(localStorage.getItem('user') || '{}').role) || ''; } catch { role = ''; }
  return <Navigate to={role === 'clinician' ? '/home' : '/dashboard'} replace />;
}

// /explainability renders a calm, example-patient-centric page for clinicians,
// and the full researcher explainability tool for everyone else.
function ExplainRoute() {
  let role = '';
  try { role = (JSON.parse(localStorage.getItem('user') || '{}').role) || ''; } catch { role = ''; }
  return role === 'clinician' ? <ClinicianExplainPage /> : <ModelExplainabilityPage />;
}

// /scorecard renders the unified Patient Scoring hub: clinicians get the
// calculator-first scorecard directly; researchers get a single page with a
// mode switch between single-patient scoring and whole-cohort predictions.
function ScorecardRoute() {
  return <PatientScoringHub />;
}

function App() {
  return (
    <ThemeProvider>
      <Router>
        <Routes>
        <Route path="/login" element={<LoginPage />} />
        <Route path="/signup" element={<SignUpPage />} />
        <Route path="/forgot-password" element={<ForgotPasswordPage />} />
        <Route path="/reset-password" element={<ResetPasswordPage />} />
        <Route
          path="/"
          element={
            <ProtectedRoute>
              <RoleLanding />
            </ProtectedRoute>
          }
        />
        <Route
          path="/home"
          element={
            <ProtectedRoute>
              <ClinicianHomePage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/review"
          element={
            <ProtectedRoute>
              <ClinicalReviewPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/dashboard"
          element={
            <ProtectedRoute>
              <DashboardPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/data-preparation"
          element={
            <ProtectedRoute>
              <DataPipelinePage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/ml-prep-workflow"
          element={
            <ProtectedRoute>
              <DataPreparationPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/data-cleaning"
          element={
            <ProtectedRoute>
              <DataCleaningPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/data-catalog"
          element={
            <ProtectedRoute>
              <DataCatalogPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/ml-preparation"
          element={
            <ProtectedRoute>
              <MLPreparationQueuePage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/ml-preparation/:id"
          element={
            <ProtectedRoute>
              <MLPreparationQueuePage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/eda-detail/:id"
          element={
            <ProtectedRoute>
              <EDADetailPage />
            </ProtectedRoute>
          }
        />
        {/* Quality view = the real EDA detail page (real stats, no mock numbers). */}
        <Route
          path="/data-quality/:id"
          element={
            <ProtectedRoute>
              <EDADetailPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/training"
          element={
            <ProtectedRoute>
              <TrainingJobsPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/models"
          element={
            <ProtectedRoute>
              <ModelRegistryPage />
            </ProtectedRoute>
          }
        />
        {/* Comparison is now the "Compare" tab inside the Model Registry.
            Redirect the old standalone path to the registry. */}
        <Route path="/model-comparison" element={<Navigate to="/models" replace />} />
        {/* Batch prediction now lives inside the unified Patient Scoring hub —
            keep the old path working by redirecting to the cohort mode. */}
        <Route path="/batch-prediction" element={<Navigate to="/scorecard?mode=cohort" replace />} />
        <Route
          path="/predictions-history"
          element={
            <ProtectedRoute>
              <PredictionsHistoryPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/profile"
          element={
            <ProtectedRoute>
              <UserProfilePage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/settings"
          element={
            <ProtectedRoute>
              <SettingsPage />
            </ProtectedRoute>
          }
        />
        <Route
          path="/scorecard"
          element={
            <ProtectedRoute>
              <ScorecardRoute />
            </ProtectedRoute>
          }
        />
        <Route
          path="/explainability"
          element={
            <ProtectedRoute>
              <ExplainRoute />
            </ProtectedRoute>
          }
        />
        <Route
          path="/features"
          element={
            <ProtectedRoute>
              <FeatureImportancePage />
            </ProtectedRoute>
          }
        />
        {/* Catch-all: anything unknown lands on the role's home instead of a blank screen. */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Router>
    </ThemeProvider>
  );
}

export default App;
