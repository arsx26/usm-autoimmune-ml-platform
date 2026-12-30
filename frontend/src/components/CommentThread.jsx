/**
 * CommentThread - Clinical Review comment UI
 *
 * Attachable to any reviewable artifact (a labeling rule set, a preprocessing
 * run, a trained model, a scorecard). Clinicians flag concerns here; the
 * technical team reads them and marks them resolved once addressed.
 */
import { useState, useEffect, useCallback } from 'react';
import { MessageSquare, Send, CheckCircle2, RotateCcw, Stethoscope, Wrench } from 'lucide-react';
import { commentsAPI, authAPI } from '../services/api';

const ROLE_BADGES = {
  clinician: { label: 'Doctor', className: 'bg-purple-100 text-purple-700', icon: Stethoscope },
  admin: { label: 'Admin', className: 'bg-gray-200 text-gray-700', icon: Wrench },
  researcher: { label: 'Tech', className: 'bg-blue-100 text-blue-700', icon: Wrench },
  viewer: { label: 'Viewer', className: 'bg-gray-100 text-gray-600', icon: Wrench },
};

function RoleBadge({ role }) {
  const info = ROLE_BADGES[role] || { label: role || 'User', className: 'bg-gray-100 text-gray-600', icon: Wrench };
  const Icon = info.icon;
  return (
    <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold ${info.className}`}>
      <Icon className="w-3 h-3" />
      {info.label}
    </span>
  );
}

function formatTimestamp(iso) {
  if (!iso) return '';
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

export default function CommentThread({ artifactType, artifactId, label }) {
  const [comments, setComments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [currentUser, setCurrentUser] = useState(null);
  const [newBody, setNewBody] = useState('');
  const [posting, setPosting] = useState(false);
  const [resolvingId, setResolvingId] = useState(null);

  const loadComments = useCallback(async () => {
    if (!artifactId) return;
    setLoading(true);
    setError(null);
    try {
      const data = await commentsAPI.list(artifactType, artifactId);
      setComments(data || []);
    } catch (err) {
      setError(err.response?.data?.detail || 'Could not load comments');
    } finally {
      setLoading(false);
    }
  }, [artifactType, artifactId]);

  useEffect(() => {
    let cancelled = false;
    authAPI.getCurrentUser()
      .then((u) => { if (!cancelled) setCurrentUser(u); })
      .catch(() => {});
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    loadComments();
  }, [loadComments]);

  const handlePost = async () => {
    const body = newBody.trim();
    if (!body || posting) return;
    setPosting(true);
    setError(null);
    try {
      const created = await commentsAPI.create(artifactType, artifactId, body);
      setComments((prev) => [...prev, created]);
      setNewBody('');
    } catch (err) {
      setError(err.response?.data?.detail || 'Could not post comment');
    } finally {
      setPosting(false);
    }
  };

  const handleResolve = async (id) => {
    setResolvingId(id);
    try {
      const updated = await commentsAPI.resolve(id);
      setComments((prev) => prev.map((c) => (c.id === id ? updated : c)));
    } catch (err) {
      setError(err.response?.data?.detail || 'Could not resolve comment');
    } finally {
      setResolvingId(null);
    }
  };

  const handleReopen = async (id) => {
    setResolvingId(id);
    try {
      const updated = await commentsAPI.reopen(id);
      setComments((prev) => prev.map((c) => (c.id === id ? updated : c)));
    } catch (err) {
      setError(err.response?.data?.detail || 'Could not reopen comment');
    } finally {
      setResolvingId(null);
    }
  };

  if (!artifactId) return null;

  const isClinician = currentUser?.role === 'clinician';
  const openCount = comments.filter((c) => c.status === 'open').length;

  // On the technical/researcher side this panel is an INBOX for clinician concerns —
  // it resolves them, it doesn't raise them. So don't show an empty "flag a concern"
  // box to the team; it only appears once a reviewing clinician has actually commented.
  if (!loading && currentUser && !isClinician && comments.length === 0) return null;

  return (
    <div className="bg-white rounded-xl border border-gray-200 overflow-hidden">
      <div className="flex items-center justify-between px-4 py-3 border-b border-gray-100 bg-gray-50">
        <div className="flex items-center gap-2">
          <MessageSquare className="w-4 h-4 text-gray-500" />
          <span className="text-sm font-semibold text-gray-800">
            Clinical Review{label ? ` — ${label}` : ''}
          </span>
        </div>
        {openCount > 0 && (
          <span className="px-2 py-0.5 rounded-full text-[11px] font-semibold bg-amber-100 text-amber-700">
            {openCount} open
          </span>
        )}
      </div>

      <div className="p-4 space-y-3">
        {loading ? (
          <div className="text-sm text-gray-400">Loading comments…</div>
        ) : comments.length === 0 ? (
          <div className="text-sm text-gray-400">
            {isClinician
              ? 'No comments yet. Flag a clinical concern about this and the technical team will see and resolve it.'
              : 'No clinical comments yet. Concerns a reviewing clinician raises will appear here for your team to resolve.'}
          </div>
        ) : (
          comments.map((c) => (
            <div
              key={c.id}
              className={`rounded-lg border p-3 ${c.status === 'resolved' ? 'border-gray-100 bg-gray-50' : 'border-gray-200 bg-white'}`}
            >
              <div className="flex items-center justify-between gap-2 mb-1">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium text-gray-800">{c.author_name}</span>
                  <RoleBadge role={c.author_role} />
                </div>
                <span className="text-[11px] text-gray-400">{formatTimestamp(c.created_at)}</span>
              </div>
              <p className={`text-sm whitespace-pre-wrap ${c.status === 'resolved' ? 'text-gray-500' : 'text-gray-700'}`}>
                {c.body}
              </p>
              <div className="flex items-center justify-between mt-2">
                {c.status === 'resolved' ? (
                  <span className="inline-flex items-center gap-1 text-[11px] text-emerald-600 font-medium">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Resolved by {c.resolved_by_name} · {formatTimestamp(c.resolved_at)}
                  </span>
                ) : <span />}
                {c.status === 'open' && c.can_resolve && (
                  <button
                    onClick={() => handleResolve(c.id)}
                    disabled={resolvingId === c.id}
                    className="text-[11px] font-semibold text-emerald-600 hover:text-emerald-700 disabled:opacity-50 inline-flex items-center gap-1"
                  >
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Mark resolved
                  </button>
                )}
                {c.status === 'resolved' && currentUser && ['admin', 'researcher', 'viewer'].includes(currentUser.role) && (
                  <button
                    onClick={() => handleReopen(c.id)}
                    disabled={resolvingId === c.id}
                    className="text-[11px] font-semibold text-gray-500 hover:text-gray-700 disabled:opacity-50 inline-flex items-center gap-1"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Reopen
                  </button>
                )}
              </div>
            </div>
          ))
        )}

        {error && <div className="text-xs text-red-600">{error}</div>}

        <div className="flex items-start gap-2 pt-2 border-t border-gray-100">
          <textarea
            value={newBody}
            onChange={(e) => setNewBody(e.target.value)}
            placeholder={currentUser?.role === 'clinician' ? 'Flag a clinical concern…' : 'Add a comment…'}
            rows={2}
            className="flex-1 text-sm border border-gray-200 rounded-lg px-3 py-2 resize-none focus:outline-none focus:ring-2 focus:ring-purple-300"
          />
          <button
            onClick={handlePost}
            disabled={!newBody.trim() || posting}
            className="shrink-0 inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-purple-600 text-white text-sm font-medium hover:bg-purple-700 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            <Send className="w-3.5 h-3.5" />
            Post
          </button>
        </div>
      </div>
    </div>
  );
}
