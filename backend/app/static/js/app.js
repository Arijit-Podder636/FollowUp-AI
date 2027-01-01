/* App entry point: hash router with query params, AI Insights route, and live AI status. */
import { api, state, initTheme } from './api.js';
import { $, esc } from './ui.js';
import { renderDashboard } from './views/dashboard.js';
import { renderAnalyze } from './views/analyze.js';
import { renderList } from './views/list.js';
import { renderDetail } from './views/detail.js';
import { renderSettings } from './views/settings.js';
import { renderMetrics } from './views/metrics.js';

const view = $('#view');

function paintStatus() {
  const h = state.health || {};
  const isAi = h.ai_mode === 'ai';
  const modeEl = $('#mode');
  const metaEl = $('#mode-meta');

  if (modeEl) {
    modeEl.innerHTML = `<span class="dot ${isAi ? '' : 'demo'}"></span><span>${isAi ? 'AI connected' : 'Hybrid ML Mode'}</span>`;
    modeEl.title = h.ai_label || (isAi ? 'AI connected' : 'Hybrid ML Mode');
  }
  if (metaEl) {
    const modelText = isAi
      ? `${h.ai_model || h.ai_provider} + Local ML`
      : h.triage_model || 'Local ML Triage';
    const latencyText = state.lastLatencyMs != null ? ` · ${state.lastLatencyMs}ms` : '';
    metaEl.textContent = `${modelText}${latencyText}`;
  }
}

async function render() {
  const rawHash = location.hash || '#/';
  const [pathPart, queryPart] = rawHash.split('?');
  const segs = pathPart.split('/');
  const route = segs[1] || 'dash';
  const queryParams = new URLSearchParams(queryPart || '');

  document.querySelectorAll('nav a').forEach((a) => {
    const active = a.dataset.r === (route === 'f' ? 'followups' : route);
    if (active) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });

  try {
    state.health = await api('/health');
    paintStatus();

    if (route === 'analyze') {
      renderAnalyze(view, paintStatus);
    } else if (route === 'followups') {
      await renderList(view, false, queryParams);
    } else if (route === 'completed') {
      await renderList(view, true, queryParams);
    } else if (route === 'insights') {
      await renderMetrics(view);
    } else if (route === 'settings') {
      renderSettings(view);
    } else if (route === 'f') {
      await renderDetail(view, segs[2], paintStatus);
    } else {
      await renderDashboard(view, paintStatus);
    }
  } catch (e) {
    view.innerHTML = `
      <div class="banner err" role="alert">${esc(e.message)}</div>
      <button class="btn" id="retry-btn" type="button">Try again</button>
    `;
    const rb = $('#retry-btn');
    if (rb) rb.onclick = render;
  }

  window.scrollTo(0, 0);
}

initTheme();
addEventListener('hashchange', render);
render();
