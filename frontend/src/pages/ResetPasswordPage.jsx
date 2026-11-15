import { useState } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import myAriaLogo from '../assets/myaria-logo.png';
import { Lock, ArrowRight, ArrowLeft, Check, Copyright, AlertCircle, Eye, EyeOff } from 'lucide-react';
import { authAPI } from '../services/api';

export default function ResetPasswordPage() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const token = searchParams.get('token') || '';

  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [done, setDone] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmPassword, setShowConfirmPassword] = useState(false);

  const validate = () => {
    if (!password) return 'Password is required';
    if (password.length < 8) return 'Password must be at least 8 characters';
    if (!/(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[^A-Za-z0-9])/.test(password)) {
      return 'Password must include uppercase, lowercase, number, and special character';
    }
    if (password !== confirmPassword) return 'Passwords do not match';
    return '';
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');

    if (!token) {
      setError('This reset link is invalid or has expired. Please request a new one.');
      return;
    }
    const validationError = validate();
    if (validationError) {
      setError(validationError);
      return;
    }

    setLoading(true);
    try {
      await authAPI.resetPassword(token, password);
      setDone(true);
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to reset password. Please try again.');
    } finally {
      setLoading(false);
    }
  };

  if (done) {
    return (
      <div className="fixed inset-0 bg-gradient-to-br from-slate-900 via-gray-900 to-purple-900/50 overflow-hidden flex items-center justify-center p-6" style={{ zoom: 0.9 }}>
        <div className="absolute top-[-150px] left-[-150px] w-[500px] h-[500px] bg-purple-500/20 rounded-full blur-3xl animate-pulse"></div>
        <div className="absolute bottom-[-100px] right-[-100px] w-[400px] h-[400px] bg-blue-400/15 rounded-full blur-3xl"></div>

        <div className="relative z-10 w-full max-w-md animate-fade-up">
          <div className="bg-white/95 backdrop-blur-xl rounded-card shadow-2xl p-panel text-center">
            <div className="w-20 h-20 rounded-full bg-purple-primary mx-auto mb-6 flex items-center justify-center">
              <Check className="w-10 h-10 text-white" strokeWidth={3} />
            </div>
            <h2 className="font-syne text-2xl font-bold text-black-cta mb-3">Password reset!</h2>
            <p className="text-gray-muted mb-8">
              Your password has been updated. You can now sign in with your new password.
            </p>
            <button onClick={() => navigate('/login')} className="btn-primary w-full group">
              <ArrowLeft className="w-5 h-5" />
              <span>Back to login</span>
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="fixed inset-0 bg-gradient-to-br from-slate-900 via-gray-900 to-purple-900/50 overflow-hidden flex items-center justify-center p-6" style={{ zoom: 0.9 }}>
      <div className="absolute top-[-150px] left-[-150px] w-[500px] h-[500px] bg-purple-500/20 rounded-full blur-3xl animate-pulse"></div>
      <div className="absolute bottom-[-100px] right-[-100px] w-[400px] h-[400px] bg-blue-400/15 rounded-full blur-3xl"></div>

      <div className="relative z-10 w-full max-w-md animate-fade-up">
        <div className="bg-white/95 backdrop-blur-xl rounded-card shadow-2xl p-panel">
          {/* Logo */}
          <div className="flex items-center gap-3 mb-8">
            <div className="w-12 h-12 rounded-lg bg-black-cta flex items-center justify-center p-1.5">
              <img src={myAriaLogo} alt="MyAria-i Logo" className="w-full h-full object-contain" />
            </div>
            <span className="font-syne text-2xl font-bold text-black-cta flex items-center gap-2">
              MyAria-i
              <Copyright className="w-4 h-4" />
            </span>
          </div>

          <h2 className="font-syne text-3xl font-bold text-black-cta mb-2">Set a new password</h2>
          <p className="text-gray-muted mb-8">Choose a strong password you don't use elsewhere.</p>

          {error && (
            <div className="mb-6 p-4 bg-red-50 border border-red-200 rounded-md flex items-start gap-2">
              <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
              <p className="text-sm text-red-600">{error}</p>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-6">
            <div>
              <label className="block text-sm font-medium text-gray-muted mb-2">New password</label>
              <div className="relative">
                <Lock className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-gray-muted" />
                <input
                  type={showPassword ? 'text' : 'password'}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="New password"
                  className="input-field w-full pl-12 pr-12"
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((v) => !v)}
                  className="absolute right-4 top-1/2 -translate-y-1/2 text-gray-muted hover:text-purple-primary transition-colors"
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  tabIndex={-1}
                >
                  {showPassword ? <EyeOff className="w-5 h-5" /> : <Eye className="w-5 h-5" />}
                </button>
              </div>
              <p className="text-xs text-gray-muted mt-1">
                Min 8 chars with uppercase, lowercase, number &amp; special character
              </p>
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-muted mb-2">Confirm new password</label>
              <div className="relative">
                <Lock className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-gray-muted" />
                <input
                  type={showConfirmPassword ? 'text' : 'password'}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="Confirm new password"
                  className="input-field w-full pl-12 pr-12"
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowConfirmPassword((v) => !v)}
                  className="absolute right-4 top-1/2 -translate-y-1/2 text-gray-muted hover:text-purple-primary transition-colors"
                  aria-label={showConfirmPassword ? 'Hide password' : 'Show password'}
                  tabIndex={-1}
                >
                  {showConfirmPassword ? <EyeOff className="w-5 h-5" /> : <Eye className="w-5 h-5" />}
                </button>
              </div>
            </div>

            <button type="submit" disabled={loading} className="btn-primary w-full group">
              {loading ? (
                <span>Resetting...</span>
              ) : (
                <>
                  <span>Reset password</span>
                  <ArrowRight className="w-5 h-5 arrow-icon transition-transform duration-150" />
                </>
              )}
            </button>
          </form>

          <p className="text-caption text-center mt-8">
            Remember your password?{' '}
            <button onClick={() => navigate('/login')} className="text-purple-primary hover:underline font-medium">
              Sign in
            </button>
          </p>
        </div>
      </div>
    </div>
  );
}
