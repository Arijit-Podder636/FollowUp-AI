/* Follow-Ups and Completed list views with hybrid Semantic Search toggle, URL-synced filters, and inline quick actions. */
import { api } from '../api.js';
import { $, cl, esc, dueChip, prChip, nextAction, performAction, skeletonList } from '../ui.js';

function listRow(f, done) {
  return `
    <div class="compact-row" data-id="${f.id}">
      <a class="compact-link" href="#/f/${f.id}">
        <strong>${esc(f.title)}</strong>
        <small>${cl(f.person_or_organization) ? esc(cl(f.person_or_organization)) + ' · ' : ''}${esc(nextAction(f))}</small>
      </a>
      <div class="row">
        <span class="chips">${dueChip(f)}${done ? '' : prChip(f.priority)}</span>
        ${
          done
            ? ''
            : `<button class="btn sm ghost" data-act="done" data-id="${f.id}" type="button" title="Mark complete">✓</button>
               <button class="btn sm ghost" data-act="snz" data-id="${f.id}" type="button" title="Snooze">Snooze</button>`
        }
      </div>
    </div>`;
}

export async function renderList(view, done, queryParams = new URLSearchParams()) {
  const initialStatus = done ? 'completed' : queryParams.get('status') || '';
  const initialPriority = done ? '' : queryParams.get('priority') || '';

  view.innerHTML = `
    <h2>${done ? 'Completed' : 'Follow-Ups'}</h2>
    <p class="sub">${done ? 'Everything you have resolved.' : 'Search (keyword or vector semantic) and filter your commitments.'}</p>
    ${
      done
        ? ''
        : `<div class="bar">
            <div>
              <label class="sr" for="q">Search</label>
              <input id="q" type="search" placeholder="Search follow-ups…">
              <label style="display:inline-flex;align-items:center;gap:6px;margin:6px 0 0;font-size:12.5px;cursor:pointer">
                <input type="checkbox" id="sem" checked style="width:auto;min-height:auto">
                <span>Semantic vector search</span>
              </label>
            </div>
            <div>
              <label class="sr" for="fp">Priority</label>
              <select id="fp">
                <option value="">All priorities</option>
                <option value="urgent" ${initialPriority === 'urgent' ? 'selected' : ''}>Urgent</option>
                <option value="high" ${initialPriority === 'high' ? 'selected' : ''}>High</option>
                <option value="medium" ${initialPriority === 'medium' ? 'selected' : ''}>Medium</option>
                <option value="low" ${initialPriority === 'low' ? 'selected' : ''}>Low</option>
              </select>
            </div>
            <div>
              <label class="sr" for="fs">Status</label>
              <select id="fs">
                <option value="">All statuses</option>
                <option value="attention" ${initialStatus === 'attention' ? 'selected' : ''}>Needs attention</option>
                <option value="overdue" ${initialStatus === 'overdue' ? 'selected' : ''}>Overdue</option>
                <option value="today" ${initialStatus === 'today' ? 'selected' : ''}>Due today</option>
                <option value="waiting" ${initialStatus === 'waiting' ? 'selected' : ''}>Waiting</option>
                <option value="upcoming" ${initialStatus === 'upcoming' ? 'selected' : ''}>Upcoming</option>
                <option value="completed" ${initialStatus === 'completed' ? 'selected' : ''}>Completed</option>
              </select>
            </div>
          </div>`
    }
    <div id="items">${skeletonList()}</div>
  `;

  const load = async () => {
    const p = new URLSearchParams();
    if (done) {
      p.set('status', 'completed');
    } else {
      if ($('#q').value) {
        p.set('q', $('#q').value);
        if ($('#sem') && $('#sem').checked) p.set('semantic', 'true');
      }
      if ($('#fp').value) p.set('priority', $('#fp').value);
      if ($('#fs').value) p.set('status', $('#fs').value);
    }
    try {
      const items = await api('/followups?' + p);
      if (!$('#items')) return;
      const byId = new Map(items.map((x) => [String(x.id), x]));
      const filtered = !done && ($('#q').value || $('#fp').value || $('#fs').value);
      $('#items').innerHTML = items.length
        ? items.map((x) => listRow(x, done)).join('')
        : `<div class="empty">
            <h4>${done ? 'Nothing completed yet' : filtered ? 'No follow-ups match your filters.' : "You're all caught up 🎉"}</h4>
            ${
              filtered || done
                ? ''
                : '<p>Analyze a message whenever you need to track a commitment.</p><div class="row"><a class="btn p" href="#/analyze">Analyze a Conversation</a></div>'
            }
          </div>`;

      $('#items')
        .querySelectorAll('[data-act]')
        .forEach((btn) => {
          btn.onclick = async (e) => {
            e.preventDefault();
            const item = byId.get(btn.dataset.id);
            const ok = await performAction(btn.dataset.act, item || btn.dataset.id, load);
            if (ok) await load();
          };
        });
    } catch (e) {
      if ($('#items')) {
        $('#items').innerHTML = `<div class="banner err" role="alert">${esc(e.message)}</div>`;
      }
    }
  };

  if (!done) {
    let timer;
    $('#q').oninput = () => {
      clearTimeout(timer);
      timer = setTimeout(load, 250);
    };
    $('#sem').onchange = load;
    $('#fp').onchange = load;
    $('#fs').onchange = load;
  }

  await load();
}
