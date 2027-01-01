/* Detail view: 2-column desktop workspace, segmented tone pills, smooth draft reveal, mailto link, inline date/priority, and highlighted original text. */
import { api, state, getSettings } from '../api.js';
import {
  $,
  cl,
  esc,
  fmtDate,
  when,
  dueChip,
  prChip,
  nextAction,
  toast,
  editDialog,
  performAction,
  skeletonDetail,
  highlightEvidence,
  PR,
} from '../ui.js';

const TONES = ['professional', 'friendly', 'concise', 'formal'];

function streamIntoTextarea(textarea, fullText) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced || fullText.length < 20) {
    textarea.value = fullText;
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    textarea.value = '';
    const words = fullText.split(/(\s+)/);
    let idx = 0;
    const step = () => {
      const chunk = words.slice(idx, idx + 4).join('');
      textarea.value += chunk;
      idx += 4;
      if (idx < words.length) {
        requestAnimationFrame(step);
      } else {
        resolve();
      }
    };
    requestAnimationFrame(step);
  });
}

export async function renderDetail(view, id, onUpdateStatus) {
  view.innerHTML = skeletonDetail();
  const [f, acts] = await Promise.all([
    api('/followups/' + id),
    api(`/followups/${id}/activity`),
  ]);
  const st = getSettings();
  const open = f.status !== 'completed';
  let activeTone = st.tone || 'professional';

  const summaryRow = (k, v) =>
    cl(v) ? `<div style="margin-bottom:10px"><dt>${k}</dt><dd>${esc(v)}</dd></div>` : '';

  view.innerHTML = `
    <a class="back" href="#/">← Dashboard</a>
    <div class="row" style="justify-content:space-between;align-items:flex-start;gap:var(--s3)">
      <div style="min-width:0">
        <h2 style="overflow-wrap:anywhere">${esc(f.title)}</h2>
        <p class="sub" style="margin-bottom:var(--s3)">${esc(cl(f.person_or_organization) || 'The sender')}</p>
      </div>
      <div class="row">
        <button class="btn sm" id="edit" type="button">Edit details</button>
        ${open ? '<button class="btn sm p" id="done-top" type="button">✓ Mark Complete</button>' : ''}
      </div>
    </div>

    <div class="chips" style="margin-bottom:var(--s4)">
      ${dueChip(f)}
      ${prChip(f.priority)}
      <span class="chip">${
        f.status === 'completed'
          ? 'Completed'
          : f.status === 'snoozed'
            ? 'Snoozed'
            : f.status === 'scheduled'
              ? 'Scheduled'
              : 'Waiting'
      }${f.follow_up_date && f.bucket !== 'completed' ? ' · ' + esc(fmtDate(f.follow_up_date)) : ''}</span>
    </div>

    <div class="detail-grid">
      <!-- LEFT: Primary Action + Draft Composer -->
      <div class="detail-main">
        ${
          open
            ? `<section class="panel next-box">
                <h3>Next action</h3>
                <p class="big">${esc(nextAction(f))}</p>
                <div class="row">
                  <button class="btn p" id="goto" type="button">${f.ai_generated_draft ? 'Focus Draft' : 'Generate Draft'}</button>
                  <button class="btn" id="snz" type="button">Snooze</button>
                  <button class="btn d ghost" id="del" type="button">Delete</button>
                </div>
              </section>`
            : `<div class="row" style="margin-bottom:var(--s3)"><button class="btn d sm" id="del" type="button">Delete</button></div>`
        }

        <section class="panel" id="draftp">
          <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:4px">
            <h3 style="margin:0">Suggested response</h3>
            <span class="small-muted" id="draft-latency"></span>
          </div>
          <p class="muted"><strong>AI-generated draft — review before sending.</strong> Nothing is sent automatically.</p>

          <div class="row" style="margin:var(--s3) 0;justify-content:space-between">
            <div class="tone-pills" role="group" aria-label="Draft tone">
              ${TONES.map(
                (t) =>
                  `<button class="tone-pill" type="button" data-tone="${t}" aria-pressed="${
                    t === activeTone ? 'true' : 'false'
                  }">${t[0].toUpperCase() + t.slice(1)}</button>`
              ).join('')}
            </div>
            <button class="btn p sm" id="gen" type="button">${f.ai_generated_draft ? 'Regenerate' : 'Generate response'}</button>
          </div>

          <label for="draft" class="sr">Draft message</label>
          <textarea id="draft" placeholder="Pick a tone and generate a draft, then edit it here.">${esc(f.ai_generated_draft)}</textarea>
          <div id="dmsg" aria-live="assertive"></div>

          <div class="row" style="margin-top:var(--s3)">
            <button class="btn" id="save" type="button">Save edits</button>
            <button class="btn p" id="copy" type="button">Copy</button>
            <a class="btn" id="mailto" href="#" target="_blank" rel="noopener">
              <svg width="16" height="16"><use href="#i-mail"/></svg>
              <span>Open in Email</span>
            </a>
          </div>
        </section>
      </div>

      <!-- RIGHT: Sticky Context Rail -->
      <div class="detail-rail">
        <section class="panel">
          <h3>Commitment Summary</h3>
          <dl class="facts" style="display:block">
            ${summaryRow('AI understanding', f.summary)}
            ${summaryRow('Their commitment', f.their_commitment)}
            ${summaryRow('Expected response', f.expected_response)}
            ${summaryRow('Follow up if', f.follow_up_condition)}
            ${summaryRow('Why this recommendation?', f.reasoning)}
          </dl>

          ${
            open
              ? `<div class="inline-controls">
                  <div>
                    <label for="inline-date" style="margin-top:0">Follow-up date</label>
                    <input type="date" id="inline-date" value="${f.follow_up_date || ''}">
                  </div>
                  <div>
                    <label for="inline-pri" style="margin-top:0">Priority</label>
                    <select id="inline-pri">
                      ${PR.map(
                        (p) =>
                          `<option value="${p}" ${p === f.priority ? 'selected' : ''}>${
                            p[0].toUpperCase() + p.slice(1)
                          }</option>`
                      ).join('')}
                    </select>
                  </div>
                </div>`
              : ''
          }
        </section>

        <section class="panel">
          <details class="collapsible">
            <summary>Original message</summary>
            <div class="evidence-text muted">${highlightEvidence(f.original_text, f)}</div>
          </details>
        </section>

        <section class="panel">
          <h3>Activity</h3>
          <ol class="tl">
            ${acts.map((a) => `<li>${esc(a.message)}<small>${when(a.created_at)}</small></li>`).join('')}
          </ol>
        </section>
      </div>
    </div>
  `;

  // Update mailto link dynamically
  const syncMailto = () => {
    const subj = encodeURIComponent(`Following up: ${f.title}`);
    const body = encodeURIComponent($('#draft').value || '');
    $('#mailto').href = `mailto:?subject=${subj}&body=${body}`;
  };
  syncMailto();
  $('#draft').oninput = syncMailto;

  // Segmented tone pills
  view.querySelectorAll('.tone-pill').forEach((pill) => {
    pill.onclick = () => {
      activeTone = pill.dataset.tone;
      view.querySelectorAll('.tone-pill').forEach((p) => {
        p.setAttribute('aria-pressed', p === pill ? 'true' : 'false');
      });
    };
  });

  // Inline Date & Priority auto-save
  if ($('#inline-date')) {
    $('#inline-date').onchange = async (e) => {
      const val = e.target.value;
      if (!val) return;
      try {
        await api('/followups/' + id, { method: 'PATCH', body: { follow_up_date: val } });
        toast('Follow-up date updated');
        await renderDetail(view, id, onUpdateStatus);
      } catch (er) {
        toast(er.message, 'error');
      }
    };
  }
  if ($('#inline-pri')) {
    $('#inline-pri').onchange = async (e) => {
      try {
        await api('/followups/' + id, { method: 'PATCH', body: { priority: e.target.value } });
        toast('Priority updated');
        await renderDetail(view, id, onUpdateStatus);
      } catch (er) {
        toast(er.message, 'error');
      }
    };
  }

  $('#edit').onclick = () => editDialog(f, () => renderDetail(view, id, onUpdateStatus));

  if ($('#goto')) {
    $('#goto').onclick = () => {
      $('#draftp').scrollIntoView({
        behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
      });
      if (!$('#draft').value) $('#gen').click();
      else $('#draft').focus();
    };
  }

  $('#gen').onclick = async (e) => {
    if (state.busy) return;
    state.busy = true;
    const b = e.currentTarget;
    const old = b.textContent;
    b.disabled = true;
    b.textContent = 'Drafting…';
    $('#dmsg').innerHTML = '';
    try {
      const r = await api(`/followups/${id}/draft`, {
        method: 'POST',
        body: { tone: activeTone, user_name: st.name },
      });
      await streamIntoTextarea($('#draft'), r.draft);
      syncMailto();
      if (r.latency_ms != null) {
        state.lastLatencyMs = r.latency_ms;
        $('#draft-latency').textContent = `${r.mode === 'ai' ? 'LLM' : 'Template'} · ${r.latency_ms}ms`;
        if (onUpdateStatus) onUpdateStatus();
      }
      $('#dmsg').innerHTML =
        r.mode === 'demo'
          ? '<div class="banner warn">Demo Mode: template draft, not written by a live AI model.</div>'
          : '';
      b.textContent = 'Regenerate';
      toast('Draft ready');
    } catch (er) {
      $('#dmsg').innerHTML = `<div class="banner err" role="alert">${esc(er.message)}</div>`;
      b.textContent = old;
    }
    b.disabled = false;
    state.busy = false;
  };

  $('#save').onclick = async () => {
    try {
      await api('/followups/' + id, {
        method: 'PATCH',
        body: { ai_generated_draft: $('#draft').value },
      });
      toast('Draft saved');
    } catch (e) {
      toast(e.message, 'error');
    }
  };

  $('#copy').onclick = async () => {
    const v = $('#draft').value;
    if (!v) return toast('Nothing to copy yet', 'error');
    try {
      await navigator.clipboard.writeText(v);
      toast('Response copied');
    } catch {
      try {
        $('#draft').select();
        document.execCommand('copy')
          ? toast('Response copied')
          : toast('Couldn\u2019t copy. Select the text and copy manually.', 'error');
      } catch {
        toast('Couldn\u2019t copy. Select the text and copy manually.', 'error');
      }
    }
  };

  if ($('#done-top')) {
    $('#done-top').onclick = async () => {
      if (await performAction('done', f, () => renderDetail(view, id, onUpdateStatus))) {
        location.hash = '#/';
      }
    };
  }
  if ($('#snz')) {
    $('#snz').onclick = async () => {
      if (await performAction('snz', f, () => renderDetail(view, id, onUpdateStatus))) {
        await renderDetail(view, id, onUpdateStatus);
      }
    };
  }
  $('#del').onclick = async () => {
    if (await performAction('del', f)) location.hash = '#/';
  };
}
