import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { authAPI } from '../services/api';
import {
  User,
  Mail,
  Shield,
  Calendar,
  ChevronLeft,
  Settings as SettingsIcon
} from 'lucide-react';

// Account profile. Shows only real account data from the API — there is no
// profile-update endpoint yet, so the page is read-only rather than offering a
// Save button that silently discards changes. Activity stats / achievements that
// used to live here were fabricated and have been removed.
export default function UserProfilePage() {
  const navigate = useNavigate();
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    authAPI.getCurrentUser()
      .then((u) => setUser(u))
      .catch(() => navigate('/login'))
      .finally(() => setLoading(false));
  }, [navigate]);

  const isClinician = user?.role === 'clinician';
  const homePath = isClinician ? '/home' : '/dashboard';

  const fmtDate = (v) => {
    if (!v) return null;
    const d = new Date(v);
    return isNaN(d.getTime()) ? null : d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
  };
  const joined = fmtDate(user?.created_at);

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center" style={{ background: '#FAFBFC' }}>
        <div className="flex flex-col items-center gap-4">
          <div className="w-12 h-12 border-4 border-[#7B5CF0] border-t-transparent rounded-full animate-spin"></div>
          <p className="text-sm text-[#8585A0]">Loading profile...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen" style={{ background: '#FAFBFC' }}>
      <div className="max-w-3xl mx-auto p-6">
        {/* Header */}
        <div className="mb-6">
          <button
            onClick={() => navigate(homePath)}
            className="flex items-center gap-2 text-[#8585A0] hover:text-[#7B5CF0] transition-colors mb-4"
          >
            <ChevronLeft className="w-4 h-4" />
            <span className="text-[12px] font-medium">Back{isClinician ? '' : ' to Dashboard'}</span>
          </button>
          <h1 className="font-syne text-[28px] font-bold text-[#0F0F11]">User Profile</h1>
          <p className="text-[13px] text-[#8585A0] mt-1">Your account details</p>
        </div>

        {/* Profile card */}
        <div className="bg-[#F5F5F7] rounded-[28px] border border-gray-200 shadow-md p-8">
          <div className="flex flex-col items-center">
            <div className="w-24 h-24 rounded-full bg-[rgba(123,92,240,0.12)] border-2 border-[#7B5CF0]/30 flex items-center justify-center mb-4">
              <span className="font-syne text-[32px] font-bold text-[#7B5CF0]">
                {user?.full_name?.split(' ').map(n => n[0]).join('').slice(0, 2) || 'U'}
              </span>
            </div>
            <h2 className="font-syne text-[18px] font-bold text-[#0F0F11] mb-1">{user?.full_name}</h2>
            <div className="flex items-center gap-2 mb-5">
              <Shield className="w-3.5 h-3.5 text-[#7B5CF0]" />
              <span className="text-[12px] text-[#8585A0] font-medium capitalize">{user?.role}</span>
            </div>

            <div className="w-full max-w-md space-y-3 pt-5 border-t border-gray-200">
              <ProfileField icon={Mail} label="Email" value={user?.email} />
              <ProfileField icon={User} label="Username" value={user?.username} />
              {joined && <ProfileField icon={Calendar} label="Joined" value={joined} />}
            </div>

            <button
              onClick={() => navigate('/settings')}
              className="w-full max-w-md mt-6 flex items-center justify-center gap-2 px-4 py-2.5 bg-white border border-gray-200 text-[#0F0F11] rounded-xl transition-colors hover:bg-gray-50"
            >
              <SettingsIcon className="w-4 h-4" />
              <span className="text-[12px] font-medium">Settings &amp; preferences</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

function ProfileField({ icon: Icon, label, value }) {
  return (
    <div className="flex items-center gap-3">
      <Icon className="w-4 h-4 text-[#8585A0]" />
      <div className="flex-1">
        <div className="text-[10px] text-[#8585A0] uppercase tracking-wide mb-0.5">{label}</div>
        <div className="text-[12px] text-[#0F0F11] font-medium">{value || '—'}</div>
      </div>
    </div>
  );
}
