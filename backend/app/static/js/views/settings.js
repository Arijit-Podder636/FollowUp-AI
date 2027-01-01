/* Settings view: user preferences, AI provider transparency, and demo workspace loader. */
import { api, state, getSettings, saveSettings } from '../api.js';
import { $, esc, toast } from '../ui.js';

export function renderSettings(view) {
  const s = getSettings();
  const h = state.health || {};

  view.innerHTML = `
    <h2>Settings</h2>
    <p class="sub">Personal preferences are stored in this browser only.</p>

    <div class="panel" style="max-width:560px">
      <label for="sn" style="margin-top:0">Your name (used in greetings and drafts)</label>
      <input id="sn" value="${esc(s.name)}" placeholder="e.g. Arijit">

      <label for="st">Default draft tone</label>
      <select id="st">
        ${['professional', 'friendly', 'concise', 'formal']
          .map((t) => `<option value="${t}" ${t === s.tone ? 'selected' : ''}>${t[0].toUpperCase() + t.slice(1)}</option>`)
          .join('')}
      </select>

      <label for="tz">Timezone</label>
      <input id="tz" value="${esc(h.timezone || '')}" disabled>
      <p class="small-muted" style="margin-top:4px">Set <code>APP_TIMEZONE</code> in <code>.env</code> to change it.</p>

      <label for="ai">AI connection</label>
      <input id="ai" value="${esc(h.ai_label || '')}" disabled>
      ${
        state.lastLatencyMs != null
          ? `<p class="small-muted" style="margin-top:4px">Last AI response latency: <strong>${state.lastLatencyMs}ms</strong></p>`
          : ''
      }

      <div class="row" style="margin-top:var(--s4);justify-content:space-between">
        <button class="btn p" id="ss" type="button">Save settings</button>
        <button class="btn" id="seed-force" type="button">Add 4 Demo Follow-Ups</button>
      </div>
    </div>
  `;

  $('#ss').onclick = () => {
    saveSettings({ name: $('#sn').value.trim(), tone: $('#st').value });
    toast('Settings saved');
  };

  $('#seed-force').onclick = async () => {
    const b = $('#seed-force');
    b.disabled = true;
    b.textContent = 'Adding…';
    try {
      const r = await api('/demo/seed?force=true', { method: 'POST' });
      toast(`Added ${r.created} demo follow-ups`);
      location.hash = '#/';
    } catch (e) {
      toast(e.message, 'error');
      b.disabled = false;
      b.textContent = 'Add 4 Demo Follow-Ups';
    }
  };
}
