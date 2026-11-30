/* VisionAttend Shared Client Utilities (100% Local & Offline) */
(function () {
  'use strict';

  function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str == null ? '' : String(str);
    return div.innerHTML;
  }

  function initials(name) {
    const parts = String(name || '').trim().split(/\s+/).filter(Boolean);
    if (parts.length === 0) return '?';
    if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }

  function localDateIso(offsetDays = 0) {
    const now = new Date();
    now.setDate(now.getDate() + offsetDays);
    const y = now.getFullYear();
    const m = String(now.getMonth() + 1).padStart(2, '0');
    const d = String(now.getDate()).padStart(2, '0');
    return `${y}-${m}-${d}`;
  }

  function shiftDateIso(dateStr, deltaDays) {
    const [y, m, d] = String(dateStr || localDateIso()).split('-').map(Number);
    const dt = new Date(y, (m || 1) - 1, d || 1);
    dt.setDate(dt.getDate() + deltaDays);
    const yy = dt.getFullYear();
    const mm = String(dt.getMonth() + 1).padStart(2, '0');
    const dd = String(dt.getDate()).padStart(2, '0');
    return `${yy}-${mm}-${dd}`;
  }

  function formatTime(iso) {
    if (!iso) return '—';
    const d = new Date(String(iso).replace(' ', 'T'));
    return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }

  function timeAgo(iso) {
    if (!iso) return 'never seen';
    const then = new Date(String(iso).replace(' ', 'T'));
    const diffMin = Math.round((Date.now() - then.getTime()) / 60000);
    if (diffMin < 1) return 'just now';
    if (diffMin < 60) return `${diffMin}m ago`;
    const diffHr = Math.round(diffMin / 60);
    if (diffHr < 24) return `${diffHr}h ago`;
    return then.toLocaleDateString();
  }

  function debounce(fn, delayMs = 150) {
    let timer = null;
    return function (...args) {
      clearTimeout(timer);
      timer = setTimeout(() => fn.apply(this, args), delayMs);
    };
  }

  function toast(message, kind = 'info', durationMs = 3200) {
    let container = document.getElementById('toast-container');
    if (!container) {
      container = document.createElement('div');
      container.id = 'toast-container';
      container.className = 'toast-container no-print';
      document.body.appendChild(container);
    }
    const el = document.createElement('div');
    el.className = `toast ${kind}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = '0';
      el.style.transition = 'opacity 0.2s ease';
      setTimeout(() => el.remove(), 220);
    }, durationMs);
  }

  function startNavClock() {
    const el = document.getElementById('nav-clock');
    if (!el) return;
    const render = () => {
      const now = new Date();
      const datePart = now.toLocaleDateString([], { month: 'short', day: 'numeric' });
      const timePart = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
      el.textContent = `${datePart} · ${timePart}`;
    };
    render();
    setInterval(render, 1000);
  }

  async function pollHealth() {
    const pill = document.getElementById('ai-engine-pill');
    const txt = document.getElementById('ai-engine-text');
    if (!pill || !txt) return;
    try {
      const res = await fetch('/api/health');
      const data = await res.json();
      if (data.ready) {
        pill.classList.add('ready');
        txt.textContent = 'AI Engine Ready';
      } else {
        pill.classList.remove('ready');
        txt.textContent = data.warming_up ? 'Warming AI…' : 'AI Standby';
        setTimeout(pollHealth, 1200);
      }
    } catch {
      setTimeout(pollHealth, 2500);
    }
  }

  /**
   * Capture a mirrored webcam frame onto an offscreen canvas capped at `maxWidth` (640px)
   * and encode as JPEG (`quality = 0.78`) to minimize upload/decode latency.
   */
  function captureMirroredJpeg(videoEl, canvasEl, maxWidth = 640, quality = 0.78) {
    const vw = videoEl.videoWidth || 640;
    const vh = videoEl.videoHeight || 480;
    const scale = Math.min(1, maxWidth / Math.max(vw, 1));
    canvasEl.width = Math.max(1, Math.round(vw * scale));
    canvasEl.height = Math.max(1, Math.round(vh * scale));
    const ctx = canvasEl.getContext('2d');
    ctx.save();
    ctx.translate(canvasEl.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
    ctx.restore();
    return {
      dataUrl: canvasEl.toDataURL('image/jpeg', quality),
      width: canvasEl.width,
      height: canvasEl.height,
    };
  }

  function isEditableTarget(el) {
    if (!el) return false;
    const tag = el.tagName ? el.tagName.toUpperCase() : '';
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable;
  }

  function closeOpenModals() {
    document.querySelectorAll('.modal-backdrop.open').forEach(m => m.classList.remove('open'));
  }

  async function parseJsonResponse(res) {
    const text = await res.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {}
    }
    return { ok: res.ok, status: res.status, statusText: res.statusText || '', data, text };
  }

  const syncChannel = typeof BroadcastChannel !== 'undefined'
    ? new BroadcastChannel('visionattend_sync')
    : null;

  function broadcastSync(type, detail = {}) {
    if (!syncChannel) return;
    try {
      syncChannel.postMessage({ type, detail, ts: Date.now() });
    } catch {}
  }

  function onSync(handler) {
    if (!syncChannel || typeof handler !== 'function') return () => {};
    const listener = (evt) => {
      if (evt && evt.data && evt.data.type) handler(evt.data);
    };
    syncChannel.addEventListener('message', listener);
    return () => syncChannel.removeEventListener('message', listener);
  }

  document.addEventListener('keydown', (evt) => {
    if (evt.key === 'Escape') {
      closeOpenModals();
    }
  });

  window.VA = {
    escapeHtml,
    initials,
    localDateIso,
    shiftDateIso,
    formatTime,
    timeAgo,
    debounce,
    toast,
    startNavClock,
    pollHealth,
    captureMirroredJpeg,
    isEditableTarget,
    closeOpenModals,
    parseJsonResponse,
    broadcastSync,
    onSync,
  };
})();
