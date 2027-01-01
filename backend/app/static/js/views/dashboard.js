/* Dashboard view: clickable stat cards, inline Quick-Analyze bar, 1-click Demo Workspace, and inline card actions. */
import { api, state, getSettings, DEMO_TEXT } from '../api.js';
import { $, cl, esc, dueChip, prChip, nextAction, toast, performAction, skeletonDashboard } from '../ui.js';

const greet = () => {
  const h = new Date().getHours();
    return h >= 5 && h < 12 ? 'Good morning' : h >= 12 && h < 17 ? 'Good afternoon' : h >= 17 && h < 22 ? 'Good evening' : 'Welcome back';
};

function attnCard(f) {
  return `
    <article class="card" data-id="${f.id}">
      <div class="who">${esc(cl(f.person_or_organization) || 'The sender')}</div>
      <h4><a href="#/f/${f.id}">${esc(f.title)}</a></h4>
      <p class="next">${esc(nextAction(f))}</p>
      <div class="foot">
        <div class="chips">${dueChip(f)}${prChip(f.priority)}</div>
        <div class="quick-actions">
          <button class="btn sm" data-act="done" data-id="${f.id}" type="button" title="Mark complete">✓ Done</button>
          <button class="btn sm" data-act="snz" data-id="${f.id}" type="button" title="Snooze">Snooze</button>
          <a class="btn p sm" href="#/f/${f.id}">Draft / Open</a>
        </div>
      </div>
    </article>`;
}

function rowItem(f) {
  return `
    <div class="compact-row" data-id="${f.id}">
      <a class="compact-link" href="#/f/${f.id}">
        <strong>${esc(f.title)}</strong>
        <small>${cl(f.person_or_organization) ? esc(cl(f.person_or_organization)) + ' · ' : ''}${esc(nextAction(f))}</small>
      </a>
      <div class="row">
        <span class="chips">${dueChip(f)}</span>
        <button class="btn sm ghost" data-act="done" data-id="${f.id}" type="button" title="Mark complete">✓</button>
        <button class="btn sm ghost" data-act="snz" data-id="${f.id}" type="button" title="Snooze">Snooze</button>
      </div>
    </div>`;
}

export async function renderDashboard(view, onUpdateStatus) {
  view.innerHTML = skeletonDashboard();
  const d = await api('/dashboard');
  const s = d.stats;
  const n = getSettings().name;
  const allItems = [...d.today, ...d.waiting, ...d.upcoming, ...d.completed];
  const byId = new Map(allItems.map((x) => [String(x.id), x]));
  const total = allItems.length;

  const sec = (title, items, fn) =>
    items.length
      ? `<section class="sec"><h3>${title}<span class="n">${items.length}</span></h3>${items.map(fn).join('')}</section>`
      : '';

  view.innerHTML = `
    <h2>${greet()}${n ? ', ' + esc(n) : ''} 👋</h2>
    <p class="sub">Here's what needs your attention.</p>

    <div class="stats">
      <a class="stat ${s.today ? 'hot' : ''}" href="#/followups?status=attention">
        <b>${s.today}</b>
        <span>Needs attention${s.overdue ? ` · ${s.overdue} overdue` : ''}</span>
      </a>
      <a class="stat" href="#/followups?status=waiting">
        <b>${s.waiting}</b>
        <span>Waiting</span>
      </a>
      <a class="stat" href="#/followups?status=upcoming">
        <b>${s.upcoming}</b>
        <span>Upcoming</span>
      </a>
      <a class="stat" href="#/completed">
        <b>${s.completed}</b>
        <span>Completed</span>
      </a>
    </div>

    <section class="quick-box" aria-label="Quick analyze">
      <div class="quick-head">
        <h3 style="margin:0">Quick Analyze</h3>
        <span class="kbd-hint">Ctrl/⌘ + Enter to analyze</span>
      </div>
      <label for="qtxt" class="sr">Paste a message to analyze</label>
      <textarea id="qtxt" maxlength="8000" placeholder="Paste an email or message right here to detect commitments and follow-up timing..."></textarea>
      <div class="textarea-meta">
        <span id="qcount">0 / 8,000</span>
        <div class="row">
          <button class="btn sm ghost" id="qclr" type="button" hidden>Clear</button>
          <button class="btn sm" id="qsmp" type="button">Try sample</button>
          <button class="btn sm p" id="qgo" type="button">Analyze</button>
        </div>
      </div>
    </section>

    ${
      d.today.length
        ? `<section class="sec"><h3>Needs attention<span class="n">${d.today.length}</span></h3>${d.today.map(attnCard).join('')}</section>`
        : `<div class="empty">
            <h4>You're all caught up 🎉</h4>
            <p>${total === 0 ? 'Load a realistic 4-item demo workspace or paste a message above to start.' : 'Analyze a message whenever you need to track a commitment.'}</p>
            <div class="row">
              <a class="btn p" href="#/analyze">Analyze a Conversation</a>
              ${total === 0 ? '<button class="btn" id="seed-demo" type="button">Load Demo Workspace (4 items)</button>' : ''}
              ${total === 0 ? '<button class="btn ghost" id="demo-msg" type="button">Try sample message</button>' : ''}
            </div>
          </div>`
    }

    ${sec('Waiting on others', d.waiting, rowItem)}
    ${sec('Upcoming', d.upcoming, rowItem)}
  `;

  // Quick-Analyze box handlers
  const qtxt = $('#qtxt');
  const qcount = $('#qcount');
  const qclr = $('#qclr');
  const updateCount = () => {
    const len = qtxt.value.length;
    qcount.textContent = `${len.toLocaleString()} / 8,000`;
    qclr.hidden = len === 0;
  };
  qtxt.oninput = updateCount;
  qclr.onclick = () => {
    qtxt.value = '';
    updateCount();
    qtxt.focus();
  };
  $('#qsmp').onclick = () => {
    qtxt.value = DEMO_TEXT;
    updateCount();
    qtxt.focus();
  };
  const submitQuick = () => {
    const text = qtxt.value.trim();
    if (!text) {
      toast('Paste a message first.', 'error');
      qtxt.focus();
      return;
    }
    state.analysis = null;
    state.analyzedText = text;
    state.autoRunAnalyze = true;
    location.hash = '#/analyze';
  };
  $('#qgo').onclick = submitQuick;
  qtxt.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      submitQuick();
    }
  });

  // 1-click Demo Workspace seed
  const seedBtn = $('#seed-demo');
  if (seedBtn) {
    seedBtn.onclick = async () => {
      seedBtn.disabled = true;
      seedBtn.textContent = 'Loading demo workspace…';
      try {
        const res = await api('/demo/seed', { method: 'POST' });
        toast(`Loaded ${res.created || 4} demo follow-ups`);
        await renderDashboard(view, onUpdateStatus);
      } catch (e) {
        toast(e.message, 'error');
        seedBtn.disabled = false;
        seedBtn.textContent = 'Load Demo Workspace (4 items)';
      }
    };
  }

  const demoMsg = $('#demo-msg');
  if (demoMsg) {
    demoMsg.onclick = () => {
      state.analysis = null;
      state.analyzedText = DEMO_TEXT;
      state.autoRunAnalyze = true;
      location.hash = '#/analyze';
    };
  }

  // Inline card quick actions (Complete / Snooze with Undo)
  view.querySelectorAll('[data-act]').forEach((btn) => {
    btn.onclick = async (e) => {
      e.preventDefault();
      const item = byId.get(btn.dataset.id);
      const ok = await performAction(btn.dataset.act, item || btn.dataset.id, () =>
        renderDashboard(view, onUpdateStatus)
      );
      if (ok) await renderDashboard(view, onUpdateStatus);
    };
  });
}
