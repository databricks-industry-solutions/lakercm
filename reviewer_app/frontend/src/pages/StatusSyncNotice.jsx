import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { syncDocumentStatus } from '../api/lakeRcmApi';
import './StatusSyncNotice.css';

// Status sync (POST /api/documents/sync-status) moves documents out of
// 'processing' once the gold MV has them. The dashboard and the documents
// queue both run it before reading statuses, and both used to swallow a
// failure, so a reviewer had no way to tell the statuses on screen might be
// stale. This file is the one place both pages run the sync and report it.
//
// "This session" is this browser tab, so the last-success time is kept in
// sessionStorage: scoped to the tab, kept across a reload and across moving
// between the two pages, and not shared with other tabs.
//
// The time is a store every mounted hook subscribes to, not state each hook
// reads once on mount. A sync can finish after its page has gone: leave the
// documents page mid-sync and the dashboard is already showing when that sync
// succeeds. The dashboard has to pick that time up then, or its notice keeps
// saying no sync succeeded while storage says otherwise.
const LAST_SUCCESS_KEY = 'statusSync.lastSuccessAt';

// Used only when storage is blocked, so the pages still share the time for as
// long as the app stays loaded.
let memoryLastSuccess = null;
const listeners = new Set();

const readLastSuccess = () => {
  try {
    const ms = Number(window.sessionStorage.getItem(LAST_SUCCESS_KEY));
    return ms > 0 ? ms : null;
  } catch {
    return memoryLastSuccess;
  }
};

const recordSuccess = (ms) => {
  memoryLastSuccess = ms;
  try {
    window.sessionStorage.setItem(LAST_SUCCESS_KEY, String(ms));
  } catch {
    // Storage blocked; see memoryLastSuccess.
  }
  listeners.forEach((listener) => listener());
};

const subscribe = (listener) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};

export const useStatusSync = () => {
  const [failed, setFailed] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const lastSuccessAt = useSyncExternalStore(subscribe, readLastSuccess);
  const inFlightRef = useRef(null);
  // A sync outlives its page when the reviewer navigates away mid-request.
  // Its success is still recorded for whichever page is showing; only this
  // page's own state is left alone once it has unmounted.
  const mountedRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Resolves true on success and false on failure, and never rejects, so a
  // page can await it and load the rest of its data either way. A call made
  // while a sync is running joins that one instead of sending a second
  // request: that, not just the disabled button, is what stops a double-click
  // on Retry (or a poll tick landing mid-retry) from syncing twice.
  const sync = useCallback(() => {
    if (inFlightRef.current) return inFlightRef.current;
    setSyncing(true);
    const run = syncDocumentStatus()
      .then(() => {
        recordSuccess(Date.now());
        if (mountedRef.current) setFailed(false);
        return true;
      })
      .catch((err) => {
        console.warn('sync-status failed:', err);
        if (mountedRef.current) setFailed(true);
        return false;
      })
      .finally(() => {
        inFlightRef.current = null;
        if (mountedRef.current) setSyncing(false);
      });
    inFlightRef.current = run;
    return run;
  }, []);

  return { sync, failed, syncing, lastSuccessAt };
};

const formatSyncTime = (ms) => {
  const at = new Date(ms);
  const sameDay = at.toDateString() === new Date().toDateString();
  return sameDay
    ? at.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
    : at.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
};

const StatusSyncNotice = ({ failed, syncing, lastSuccessAt, onRetry }) => {
  if (!failed) return null;
  return (
    <div className="status-sync-notice">
      <span className="status-sync-notice__icon" aria-hidden="true">!</span>
      {/* role="alert" sits on the message only: it is announced when the
          notice appears, and the button's "Retrying…" label changes do not
          re-announce it. The copy says "recorded" because only the dashboard
          and the documents queue record their successes; DocumentDetailPage's
          own syncs are not counted. */}
      <p className="status-sync-notice__text" role="alert">
        Document statuses could not be refreshed and may be out of date.{' '}
        {lastSuccessAt ? (
          <>
            Last recorded successful sync:{' '}
            <time dateTime={new Date(lastSuccessAt).toISOString()}>
              {formatSyncTime(lastSuccessAt)}
            </time>
            .
          </>
        ) : (
          'No successful sync recorded yet in this session.'
        )}
      </p>
      <button
        type="button"
        className="status-sync-notice__retry"
        onClick={onRetry}
        disabled={syncing}
      >
        {syncing ? 'Retrying…' : 'Retry'}
      </button>
    </div>
  );
};

export default StatusSyncNotice;
