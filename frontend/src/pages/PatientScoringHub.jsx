/**
 * Patient Scoring Hub
 * One home for turning a trained model into patient-facing results, with two modes:
 *   - Single patient : interpretable points scorecard (ClinicalScorecardPage)
 *   - Whole cohort   : batch predictions over a dataset (BatchPredictionPage)
 * Clinicians only ever see single-patient scoring, so they get that page directly.
 */

import { useState, useEffect } from 'react';
import { useSearchParams } from 'react-router-dom';
import { User, Users } from 'lucide-react';
import DashboardLayout from '../components/DashboardLayout';
import PageHeader from '../components/PageHeader';
import { authAPI } from '../services/api';
import ClinicalScorecardPage from './ClinicalScorecardPage';
import BatchPredictionPage from './BatchPredictionPage';
import ClinicianScorecardPage from './ClinicianScorecardPage';

function getRole() {
  try { return (JSON.parse(localStorage.getItem('user') || '{}').role) || ''; }
  catch { return ''; }
}

export default function PatientScoringHub() {
  const [user, setUser] = useState(null);
  const [searchParams, setSearchParams] = useSearchParams();
  const role = getRole();

  // 'single' = one patient (scorecard), 'cohort' = batch predictions.
  const [mode, setMode] = useState(searchParams.get('mode') === 'cohort' ? 'cohort' : 'single');

  useEffect(() => {
    authAPI.getCurrentUser().then(setUser).catch(() => {});
  }, []);

  const changeMode = (m) => {
    setMode(m);
    const next = new URLSearchParams(searchParams);
    if (m === 'cohort') next.set('mode', 'cohort'); else next.delete('mode');
    setSearchParams(next, { replace: true });
  };

  // Clinicians have no batch workflow — give them their scorecard page as-is.
  if (role === 'clinician') {
    return <ClinicianScorecardPage />;
  }

  const subtitle = mode === 'cohort'
    ? 'Score a whole cohort at once'
    : 'Score one patient with an interpretable point system';

  const Tab = ({ id, icon: Icon, label, hint }) => {
    const active = mode === id;
    return (
      <button
        onClick={() => changeMode(id)}
        className={`flex-1 flex items-start gap-3 px-4 py-3 rounded-xl border-2 text-left transition-all ${
          active ? 'border-purple-600 bg-purple-50' : 'border-gray-200 bg-white hover:border-purple-300'
        }`}
      >
        <Icon className={`w-5 h-5 mt-0.5 flex-shrink-0 ${active ? 'text-purple-600' : 'text-gray-400'}`} />
        <div>
          <p className={`font-semibold text-sm ${active ? 'text-purple-800' : 'text-gray-800'}`}>{label}</p>
          <p className="text-xs text-gray-500 mt-0.5">{hint}</p>
        </div>
      </button>
    );
  };

  return (
    <DashboardLayout>
      <PageHeader title="Patient Scoring" subtitle={subtitle} user={user} />
      <div className="flex-1 overflow-y-auto" style={{ background: '#FAFBFC' }}>
        {/* Mode switcher — one page, two clearly-labelled jobs */}
        <div className="px-6 pt-6">
          <div className="max-w-7xl mx-auto" style={{ zoom: 0.78 }}>
            <div className="flex flex-col sm:flex-row gap-3">
              <Tab
                id="single"
                icon={User}
                label="Single patient"
                hint="Enter one patient → interpretable points score & risk band"
              />
              <Tab
                id="cohort"
                icon={Users}
                label="Whole cohort"
                hint="Run a model over a whole dataset → predictions for every patient"
              />
            </div>
          </div>
        </div>
        {/* Chosen workflow, rendered without its own sidebar/header */}
        {mode === 'single'
          ? <ClinicalScorecardPage embedded />
          : <BatchPredictionPage embedded />}
      </div>
    </DashboardLayout>
  );
}
