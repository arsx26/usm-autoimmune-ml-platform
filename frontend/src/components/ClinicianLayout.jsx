import { useLocation, Link } from 'react-router-dom';
import { useState, useEffect } from 'react';
import myAriaLogo from '../assets/myaria-logo.png';
import ChatbotWidget from './ChatbotWidget';
import { notificationsAPI } from '../services/api';
import { Home, ClipboardCheck, Eye, Award, LogOut, Copyright, Bell } from 'lucide-react';

/**
 * Clinician shell — HEADER navigation.
 *
 * ≤5 primary modules → top header bar (researchers keep the sidebar).
 * Design language is shared with the researcher app (same logo, the same
 * purple token, Syne type, spacing). The difference is restraint: a white
 * header on a neutral clinical background, with purple used only as an
 * accent (active tab underline, primary actions) and green/amber/red
 * carrying status — so hierarchy and contrast read like a clinical tool,
 * not a lavender AI dashboard.
 */

const NAV = [
  { icon: Home, label: 'Home', path: '/home' },
  { icon: ClipboardCheck, label: 'Clinical Review', path: '/review' },
  { icon: Award, label: 'Patient Scoring', path: '/scorecard' },
  { icon: Eye, label: 'Explain a Patient', path: '/explainability' },
];

export default function ClinicianLayout({ children, user, onLogout }) {
  const location = useLocation();
  const [logoFailed, setLogoFailed] = useState(false);
  const [scrolled, setScrolled] = useState(false);
  const [unreadCount, setUnreadCount] = useState(0);
  const path = location.pathname;

  // Real notification state — the dot only shows when there is something unread,
  // instead of a hardcoded always-on red dot.
  useEffect(() => {
    let active = true;
    notificationsAPI.get(30)
      .then((data) => {
        if (!active) return;
        const items = data?.notifications || [];
        setUnreadCount(items.filter((n) => !n.read).length);
      })
      .catch(() => { if (active) setUnreadCount(0); });
    return () => { active = false; };
  }, []);

  // Slim "powered by" footer — stays off-screen until the clinician scrolls,
  // so it never competes with the header/content on first load.
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const initials = user?.full_name?.split(' ').map((n) => n[0]).join('').slice(0, 2)
    || (user?.username || 'U').slice(0, 2).toUpperCase();

  return (
    <div className="min-h-screen flex flex-col" style={{ background: '#F6F7F9', fontFamily: "'Plus Jakarta Sans', system-ui, sans-serif" }}>
      {/* ── Top header navigation ─────────────────────────────────────── */}
      <header
        className="sticky top-0 z-[9999] h-[60px] flex items-stretch px-6 bg-white flex-shrink-0 relative"
        style={{ borderBottom: '1px solid rgba(15,23,42,0.08)' }}
      >
        {/* Brand */}
        <Link
          to="/home"
          className="flex items-center gap-2.5 flex-shrink-0 cursor-pointer z-10"
          title="MyAria-i home"
        >
          {logoFailed ? (
            <div
              className="w-8 h-8 flex items-center justify-center text-white text-[18px] font-bold rounded-lg"
              style={{ background: 'linear-gradient(135deg,#A855F7,#7C3AED)' }}
            >
              M
            </div>
          ) : (
            <img src={myAriaLogo} alt="MyAria-i" className="w-8 h-8 object-contain" onError={() => setLogoFailed(true)} />
          )}
          <span className="font-syne font-extrabold text-[15px] text-[#1E1B4B] tracking-wide flex items-center gap-1">
            MyAria-i
            <Copyright className="w-3 h-3" />
          </span>
        </Link>

        {/* Primary navigation — absolutely centered on the full header width,
            independent of how wide the brand or account cluster are, so it
            stays truly centered instead of just centered in the leftover
            flex space between them. */}
        <nav className="absolute left-1/2 top-0 bottom-0 -translate-x-1/2 flex items-stretch justify-center gap-1">
          {NAV.map((item) => {
            const Icon = item.icon;
            const isActive = path === item.path || (item.path === '/home' && path === '/');
            return (
              <Link
                key={item.path}
                to={item.path}
                className={`relative flex items-center gap-2 px-3 text-[14px] transition-colors ${
                  isActive
                    ? 'text-[#6D28D9] font-semibold'
                    : 'text-[#475569] font-medium hover:text-[#1E1B4B]'
                }`}
                style={{ borderBottom: isActive ? '2px solid #6D28D9' : '2px solid transparent', marginBottom: '-1px' }}
              >
                <Icon className="w-[15px] h-[15px] flex-shrink-0" strokeWidth={1.75} />
                <span className="whitespace-nowrap">{item.label}</span>
              </Link>
            );
          })}
        </nav>

        {/* Account cluster (right) */}
        <div className="flex-shrink-0 flex items-center gap-3 ml-auto z-10">
          <Link
            to="/review"
            className="relative w-9 h-9 rounded-lg flex items-center justify-center text-[#475569] hover:text-[#6D28D9] hover:bg-slate-50 transition-colors"
            title={unreadCount > 0 ? `${unreadCount} unread notification${unreadCount === 1 ? '' : 's'}` : 'Notifications'}
          >
            <Bell className="w-[18px] h-[18px]" strokeWidth={1.75} />
            {unreadCount > 0 && (
              <span className="absolute top-2 right-2 w-1.5 h-1.5 bg-[#DC2626] rounded-full border border-white" />
            )}
          </Link>

          <div className="h-6 w-px bg-slate-200" />

          <Link to="/profile" className="flex items-center gap-2.5 pl-1 pr-1 h-10 rounded-lg hover:bg-slate-50 transition-colors cursor-pointer">
            <div className="hidden sm:block text-right">
              <div className="text-[12px] font-semibold text-[#1E1B4B] leading-tight whitespace-nowrap">{user?.full_name || user?.username || 'Clinician'}</div>
              <div className="text-[10px] text-[#94A3B8] capitalize leading-tight">{user?.role || 'clinician'}</div>
            </div>
            <div
              className="relative w-9 h-9 rounded-full flex items-center justify-center flex-shrink-0"
              style={{ background: 'linear-gradient(135deg, #A855F7, #7C3AED)' }}
              title={user?.full_name || 'Profile'}
            >
              <span className="font-display text-[11px] font-bold text-white">{initials}</span>
              <div className="absolute -bottom-0.5 -right-0.5 w-2.5 h-2.5 rounded-full border-2 border-white" style={{ background: 'linear-gradient(135deg, #10B981, #059669)' }} />
            </div>
          </Link>

          <button onClick={onLogout} className="p-2 rounded-lg text-[#94A3B8] hover:text-[#6D28D9] hover:bg-slate-50 transition-colors cursor-pointer" title="Log out">
            <LogOut className="w-[18px] h-[18px]" strokeWidth={1.75} />
          </button>
        </div>
      </header>

      {/* ── Page content ──────────────────────────────────────────────── */}
      <main className="flex-1 flex flex-col overflow-hidden">{children}</main>

      {/* Slim credit footer — hidden until the clinician scrolls down, so it
          never shows on a fresh, unscrolled page. Gold text-clip matches the
          "Powered by Aras Integrasi Sdn. Bhd." credit in the researcher
          sidebar (DashboardLayout.jsx). */}
      <footer
        className={`fixed bottom-0 inset-x-0 z-50 h-6 flex items-center justify-center gap-1 bg-white/90 backdrop-blur-sm border-t border-slate-200/70 text-[10px] transition-transform duration-300 ease-out ${
          scrolled ? 'translate-y-0' : 'translate-y-full'
        }`}
      >
        <span className="text-slate-400">Powered by</span>
        <span
          className="font-bold tracking-wide"
          style={{
            background: 'linear-gradient(90deg, #8A6D1A, #B8860B)',
            WebkitBackgroundClip: 'text',
            WebkitTextFillColor: 'transparent',
          }}
        >
          Aras Integrasi
        </span>
      </footer>

      <ChatbotWidget />
    </div>
  );
}
