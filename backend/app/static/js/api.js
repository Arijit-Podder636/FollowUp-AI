/* API client, shared app state, settings, and theme helpers. */

export const state = {
  health: {},
  analysis: null,
  analyzedText: '',
  analyzedAt: null,
  lastLatencyMs: null,
  busy: false,
};

export const DEMO_TEXT =
  "Hi Arijit, we've received your internship application two weeks ago. I'll forward it to the hiring manager today. You should hear back within 5 working days. If you don't receive an update by then, please follow up with me.";

export function getSettings() {
  try {
    return {
      name: '',
      tone: 'professional',
      ...JSON.parse(localStorage.getItem('fu_settings') || '{}'),
    };
  } catch {
    return { name: '', tone: 'professional' };
  }
}

export function saveSettings(next) {
  localStorage.setItem('fu_settings', JSON.stringify(next));
}

export async function api(path, opt = {}) {
  let res;
  try {
    res = await fetch('/api' + path, {
      headers: { 'Content-Type': 'application/json' },
      ...opt,
      body: opt.body ? JSON.stringify(opt.body) : undefined,
    });
  } catch {
    throw new Error('Can\u2019t reach the server. Check your connection and try again.');
  }
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (res.status === 404) throw new Error('Follow-up not found.');
    if (res.status >= 500 && !data.detail) {
      throw new Error('Something went wrong. Please try again.');
    }
    throw new Error(
      typeof data.detail === 'string'
        ? data.detail
        : 'Please check your input and try again.'
    );
  }
  return data;
}

/* ---------- Theme ---------- */
export function getTheme() {
  return document.documentElement.getAttribute('data-theme') || 'light';
}

export function paintThemeToggles() {
  const dark = getTheme() === 'dark';
  const label = dark ? 'Switch to light mode' : 'Switch to dark mode';
  document.querySelectorAll('.theme-toggle').forEach((btn) => {
    btn.setAttribute('aria-label', label);
    btn.title = label;
  });
}

export function setTheme(next, persist) {
  const el = document.documentElement;
  el.classList.add('theme-anim');
  el.setAttribute('data-theme', next);
  if (persist) {
    try { localStorage.setItem('fu_theme', next); } catch {}
  }
  paintThemeToggles();
  setTimeout(() => el.classList.remove('theme-anim'), 300);
}

export function initTheme() {
  document.querySelectorAll('.theme-toggle').forEach((btn) => {
    btn.onclick = () => setTheme(getTheme() === 'dark' ? 'light' : 'dark', true);
  });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
    let saved = null;
    try { saved = localStorage.getItem('fu_theme'); } catch {}
    if (!saved) setTheme(e.matches ? 'dark' : 'light', false);
  });
  paintThemeToggles();
}
