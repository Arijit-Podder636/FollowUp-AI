/* Shared UI helpers: formatting, chips, skeletons, Undo toasts, dialogs, evidence highlighter, and date math. */
import { api } from './api.js';

export const $ = (sel, root = document) => root.querySelector(sel);

const NUL = /^\s*(null|none|undefined|n\/a|nil)\s*$/i;
export const cl = (s) => (s == null || NUL.test(String(s)) ? '' : String(s));

export const esc = (s) =>
  String(cl(s)).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[c]));

/* ---------- Dates & Relative Times ---------- */
export const dayDiff = (d) =>
  Math.round((new Date(d + 'T00:00') - new Date(new Date().toDateString())) / 864e5);

export function fmtDate(d) {
  if (!d) return 'No date';
  const n = dayDiff(d);
  if (n === 0) return 'Today';
  if (n === 1) return 'Tomorrow';
  if (n === -1) return 'Yesterday';
  const o = new Date(d + 'T00:00');
  if (n > 1 && n < 7) return o.toLocaleDateString(undefined, { weekday: 'long' });
  return o.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    ...(o.getFullYear() !== new Date().getFullYear() ? { year: 'numeric' } : {}),
  });
}

export function ago(iso) {
  const s = (Date.now() - new Date(iso + 'Z')) / 1000;
  if (s < 90) return 'just now';
  const m = s / 60;
  if (m < 60) return Math.round(m) + ' min ago';
  const h = m / 60;
  if (h < 24) return Math.round(h) + ' hr ago';
  const d = Math.round(h / 24);
  return d === 1 ? 'yesterday' : d + ' days ago';
}

export function when(iso) {
  const d = new Date(iso + 'Z');
  const t = d.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' });
  const n = dayDiff(d.toLocaleDateString('en-CA'));
  const day =
    n === 0
      ? 'Today'
      : n === -1
        ? 'Yesterday'
        : d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  return `${day}, ${t}`;
}

/* ---------- Chips & Labels ---------- */
const PRI = {
  urgent: ['danger', 'Urgent priority'],
  high: ['warn', 'High priority'],
  medium: ['', 'Medium priority'],
  low: ['', 'Low priority'],
};

export function prChip(p) {
  const [c, l] = PRI[p] || ['', p];
  return `<span class="chip ${c}">${p === 'urgent' || p === 'high' ? '▲' : '●'} ${esc(l)}</span>`;
}

export function dueChip(f) {
  if (f.bucket === 'completed') {
    return `<span class="chip ok">✓ Completed ${f.completed_at ? ago(f.completed_at) : ''}</span>`;
  }
  if (f.bucket === 'overdue') {
    return `<span class="chip danger">⚠ Overdue by ${f.days_overdue} day${f.days_overdue > 1 ? 's' : ''}</span>`;
  }
  if (f.bucket === 'today') return `<span class="chip danger">● Due today</span>`;
  if (!f.follow_up_date) return `<span class="chip warn">No date set</span>`;
  return `<span class="chip ${f.bucket === 'waiting' ? 'warn' : 'info'}">${
    f.bucket === 'waiting' ? 'Waiting · ' : ''
  }${fmtDate(f.follow_up_date)}</span>`;
}

export function confLabel(a) {
  if (a.needs_date_confirmation || a.confidence < 0.55) return 'Needs review';
  const pct = Math.round((a.confidence || 0) * 100);
  return a.confidence >= 0.8
    ? `AI confidence: High (${pct}%)`
    : `AI confidence: Medium (${pct}%)`;
}

export const nextAction = (f) =>
  cl(f.recommended_action) || cl(f.pending_action) || 'Follow up and confirm the status.';

/* ---------- Toasts (with optional Undo action) ---------- */
export function toast(message, opt = {}) {
  const kind = typeof opt === 'string' ? opt : opt.kind || '';
  const onUndo = typeof opt === 'object' ? opt.onUndo : null;
  const duration = kind === 'error' ? 4500 : onUndo ? 5500 : 2500;

  const el = document.createElement('div');
  el.className = 'toast ' + kind;

  const textSpan = document.createElement('span');
  textSpan.textContent = message;
  el.append(textSpan);

  let timer;
  if (onUndo) {
    const undoBtn = document.createElement('button');
    undoBtn.type = 'button';
    undoBtn.className = 'toast-undo';
    undoBtn.textContent = 'Undo';
    undoBtn.onclick = async () => {
      clearTimeout(timer);
      undoBtn.disabled = true;
      undoBtn.textContent = 'Undoing…';
      try {
        await onUndo();
        el.remove();
        toast('Action undone');
      } catch (e) {
        el.remove();
        toast(e.message || 'Could not undo.', 'error');
      }
    };
    el.append(undoBtn);
  }

  $('#toasts').append(el);
  timer = setTimeout(() => el.remove(), duration);
}

/* ---------- Skeleton Loaders ---------- */
export const skeletonDashboard = () => `
  <div class="skel skel-title"></div>
  <div class="skel skel-sub"></div>
  <div class="stats">
    <div class="skel skel-stat"></div>
    <div class="skel skel-stat"></div>
    <div class="skel skel-stat"></div>
    <div class="skel skel-stat"></div>
  </div>
  <div class="skel skel-card"></div>
  <div class="skel skel-card"></div>
`;

export const skeletonList = () => `
  <div class="skel skel-card" style="height:68px"></div>
  <div class="skel skel-card" style="height:68px"></div>
  <div class="skel skel-card" style="height:68px"></div>
`;

export const skeletonDetail = () => `
  <div class="skel skel-title" style="width:300px"></div>
  <div class="skel skel-sub" style="width:180px"></div>
  <div class="detail-grid">
    <div>
      <div class="skel skel-card" style="height:130px"></div>
      <div class="skel skel-card" style="height:260px"></div>
    </div>
    <div>
      <div class="skel skel-card" style="height:220px"></div>
      <div class="skel skel-card" style="height:140px"></div>
    </div>
  </div>
`;

/* ---------- Evidence Span Highlighter & Date Math ---------- */
function escapeRegex(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export function highlightEvidence(text, item) {
  if (!text) return '<span class="muted">No original text saved.</span>';
  const spans = [];
  const addPhrase = (phrase, cls, label) => {
    const clean = cl(phrase).trim();
    if (!clean || clean.length < 3) return;
    const re = new RegExp(escapeRegex(clean), 'i');
    const m = re.exec(text);
    if (m) {
      spans.push({ start: m.index, end: m.index + m[0].length, cls, label });
    }
  };

  addPhrase(item.anchor_expression, 'hl-time', 'Anchor timing');
  addPhrase(item.response_window_expression, 'hl-time', 'Response window');
  addPhrase(item.follow_up_date_expression, 'hl-time', 'Explicit follow-up date');
  addPhrase(item.deadline_expression, 'hl-time', 'Deadline');
  addPhrase(item.person_or_organization, 'hl-who', 'Person / Org');
  addPhrase(item.their_commitment, 'hl-commit', 'Their commitment');

  // Sort and drop overlaps
  spans.sort((a, b) => a.start - b.start || (b.end - b.start) - (a.end - a.start));
  const merged = [];
  let cursor = 0;
  for (const sp of spans) {
    if (sp.start >= cursor) {
      merged.push(sp);
      cursor = sp.end;
    }
  }

  if (!merged.length) return esc(text);

  let html = '';
  let pos = 0;
  for (const sp of merged) {
    if (sp.start > pos) html += esc(text.slice(pos, sp.start));
    html += `<mark class="${sp.cls}" title="${esc(sp.label)}">${esc(text.slice(sp.start, sp.end))}</mark>`;
    pos = sp.end;
  }
  if (pos < text.length) html += esc(text.slice(pos));
  return html;
}

export function buildDateMath(a) {
  const parts = [];
  if (a.anchor_expression) {
    parts.push(`"${esc(a.anchor_expression)}"${a.anchor_date ? ` (${esc(fmtDate(a.anchor_date))})` : ''}`);
  }
  if (a.follow_up_source === 'explicit' && a.follow_up_date_expression) {
    parts.push(`Explicit: "${esc(a.follow_up_date_expression)}"`);
  } else if (a.response_window_expression) {
    parts.push(`+ "${esc(a.response_window_expression)}"`);
  } else if (a.deadline_expression) {
    parts.push(`Deadline: "${esc(a.deadline_expression)}"`);
  }
  if (!parts.length || !a.follow_up_date) return '';

  const outcome = `Follow up ${esc(fmtDate(a.follow_up_date))}`;
  return `
    <div class="date-math" aria-label="Deterministic date calculation">
      <span class="small-muted" style="font-weight:700;text-transform:uppercase;letter-spacing:.05em">Date math:</span>
      ${parts.map((p) => `<span class="math-step">${p}</span>`).join('<span class="math-arrow">+</span>')}
      <span class="math-arrow">→</span>
      <span class="math-step" style="border-color:var(--accent);color:var(--accent)">${outcome}</span>
    </div>
  `;
}

/* ---------- Dialogs ---------- */
export function confirmDialog({ title, body, ok, danger }) {
  return new Promise((res) => {
    const d = document.createElement('dialog');
    d.setAttribute('aria-labelledby', 'dt');
    d.innerHTML = `<form method="dialog">
      <h4 id="dt">${esc(title)}</h4>
      <p class="sub" style="margin:0">${esc(body)}</p>
      <div class="row">
        <button class="btn" value="">Cancel</button>
        <button class="btn ${danger ? 'dd' : 'p'}" value="ok">${esc(ok)}</button>
      </div>
    </form>`;
    document.body.append(d);
    d.addEventListener('close', () => {
      const v = d.returnValue === 'ok';
      d.remove();
      res(v);
    });
    d.showModal();
    $('button', d).focus();
  });
}

export function pickSnooze() {
  return new Promise((res) => {
    const d = document.createElement('dialog');
    d.setAttribute('aria-labelledby', 'dt');
    d.innerHTML = `<form method="dialog">
      <h4 id="dt">Snooze until</h4>
      <div class="snz">
        ${[
          ['later_today', 'Later today'],
          ['tomorrow', 'Tomorrow'],
          ['in_3_days', 'In 3 days'],
          ['next_week', 'Next week'],
        ]
          .map(([v, l]) => `<button class="btn" value="${v}">${l}</button>`)
          .join('')}
      </div>
      <label for="cd">Or pick a date</label>
      <input type="date" id="cd">
      <div class="row">
        <button class="btn" value="">Cancel</button>
        <button class="btn p" value="custom">Snooze to date</button>
      </div>
    </form>`;
    document.body.append(d);
    d.addEventListener('close', () => {
      const v = d.returnValue;
      const c = $('#cd', d).value;
      d.remove();
      res(v === 'custom' ? (c ? { custom_date: c } : null) : v ? { option: v } : null);
    });
    d.showModal();
  });
}

export const PR = ['urgent', 'high', 'medium', 'low'];

export function editFields(a, p = 'e_') {
  const f = (id, l, v, t) =>
    `<label for="${p}${id}">${l}</label>${
      t
        ? `<textarea id="${p}${id}" style="min-height:70px">${esc(v)}</textarea>`
        : `<input id="${p}${id}" value="${esc(v)}">`
    }`;
  return `
    <h3 style="margin-top:var(--s3)">Basics</h3>
    ${f('title', 'Title', a.title)}
    ${f('org', 'Person / organization', a.person_or_organization)}
    <label for="${p}pri">Priority</label>
    <select id="${p}pri">
      ${PR.map((x) => `<option value="${x}" ${x === a.priority ? 'selected' : ''}>${x[0].toUpperCase() + x.slice(1)}</option>`).join('')}
    </select>
    <h3 style="margin-top:var(--s4)">Commitment</h3>
    ${f('their', 'Their commitment', a.their_commitment || '', 1)}
    ${f('act', 'My next action', a.pending_action || '', 1)}
    ${f('exp', 'Expected response', a.expected_response || '')}
    ${f('cond', 'Follow up if', a.follow_up_condition || '')}
    ${f('sum', 'AI understanding', a.summary || '', 1)}
  `;
}

export function readFields(p, a) {
  const g = (i) => $('#' + p + i).value.trim();
  return {
    title: g('title') || a.title,
    person_or_organization: g('org'),
    priority: g('pri'),
    their_commitment: g('their'),
    pending_action: g('act'),
    expected_response: g('exp'),
    follow_up_condition: g('cond'),
    summary: g('sum'),
    recommended_action: a.recommended_action || g('act'),
  };
}

export function editDialog(f, after) {
  const d = document.createElement('dialog');
  d.setAttribute('aria-labelledby', 'dt');
  d.innerHTML = `<form method="dialog" style="max-height:calc(90vh - 48px);overflow:auto">
    <h4 id="dt">Edit follow-up</h4>
    ${editFields(f, 'x_')}
    <label for="x_date">Follow-up date</label>
    <input type="date" id="x_date" value="${f.follow_up_date || ''}">
    <div id="xm" aria-live="assertive"></div>
    <div class="row">
      <button class="btn" value="" type="submit">Cancel</button>
      <button class="btn p" id="xs" type="button">Save changes</button>
    </div>
  </form>`;
  document.body.append(d);
  d.addEventListener('close', () => d.remove());
  d.showModal();
  $('#xs', d).onclick = async () => {
    const g = (i) => $('#x_' + i, d).value.trim();
    if (!g('title')) {
      $('#xm', d).innerHTML = '<div class="banner err" role="alert">Title can\u2019t be empty.</div>';
      return;
    }
    const body = {
      title: g('title'),
      person_or_organization: g('org'),
      priority: g('pri'),
      their_commitment: g('their'),
      pending_action: g('act'),
      expected_response: g('exp'),
      follow_up_condition: g('cond'),
      summary: g('sum'),
    };
    if (g('date')) body.follow_up_date = g('date');
    try {
      await api('/followups/' + f.id, { method: 'PATCH', body });
      d.close();
      toast('Saved');
      after();
    } catch (e) {
      $('#xm', d).innerHTML = `<div class="banner err" role="alert">${esc(e.message)}</div>`;
    }
  };
}

/* ---------- Shared Lifecycle Actions with Undo ---------- */
export async function performAction(action, item, onRefresh) {
  const id = typeof item === 'object' ? item.id : item;
  const prevStatus = typeof item === 'object' ? item.status : null;
  const prevDate = typeof item === 'object' ? item.follow_up_date : null;

  try {
    if (action === 'done') {
      await api(`/followups/${id}/complete`, { method: 'POST' });
      toast('Marked complete', {
        onUndo: async () => {
          await api(`/followups/${id}/undo`, {
            method: 'POST',
            body: { previous_status: prevStatus, previous_follow_up_date: prevDate },
          });
          if (onRefresh) await onRefresh();
        },
      });
      return true;
    }
    if (action === 'snz') {
      const b = await pickSnooze();
      if (!b) return false;
      await api(`/followups/${id}/snooze`, { method: 'POST', body: b });
      toast('Follow-up snoozed', {
        onUndo: async () => {
          await api(`/followups/${id}/undo`, {
            method: 'POST',
            body: { previous_status: prevStatus, previous_follow_up_date: prevDate },
          });
          if (onRefresh) await onRefresh();
        },
      });
      return true;
    }
    if (action === 'del') {
      const ok = await confirmDialog({
        title: 'Delete this follow-up?',
        body: 'This action cannot be undone.',
        ok: 'Delete',
        danger: true,
      });
      if (!ok) return false;
      await api(`/followups/${id}`, { method: 'DELETE' });
      toast('Deleted');
      return true;
    }
  } catch (e) {
    toast(e.message, 'error');
  }
  return false;
}
