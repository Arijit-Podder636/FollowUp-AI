/* Analyze view: 4 clickable ML demo scenario pills, Ctrl+Enter shortcut, routing/PII badges, thread RAG resolution banner, evidence spans, and date-math breakdown. */
import { api, state, DEMO_TEXT } from '../api.js';
import {
  $,
  cl,
  esc,
  fmtDate,
  confLabel,
  nextAction,
  toast,
  editFields,
  readFields,
  highlightEvidence,
  buildDateMath,
  performAction,
} from '../ui.js';

const DEMO_SCENARIOS = [
  {
    id: 'overdue',
    label: 'Overdue Recruiter',
    badge: 'Date Math',
    text: DEMO_TEXT,
  },
  {
    id: 'newsletter',
    label: 'Newsletter (0-Token Fast-Path)',
    badge: 'Local ML',
    text: 'Weekly AI Research Digest: Top 10 papers on reasoning models and quantization this week. Unsubscribe anytime. This is an automated email — do not reply.',
  },
  {
    id: 'pii',
    label: 'PII Email (+91 & PAN)',
    badge: 'Privacy',
    text: 'Hi Arijit, please reach recruiter Priya at priya.hr@acmelabs.com or +91 98300 11223 regarding your internship offer and PAN ABCDE1234F verification. Follow up on October 18 if you have not heard back.',
  },
  {
    id: 'resolution',
    label: 'Resolution Reply (RAG Match)',
    badge: 'RAG',
    text: 'Hi Arijit, thanks for your patience on the Acme Labs ML Intern Application! Here is your interview link for Thursday at 3 PM—we are excited to move forward with you.',
  },
];

function lead(a) {
  const who = cl(a.person_or_organization) || 'The sender';
  const c = cl(a.their_commitment).trim().replace(/\.$/, '');
  return c
    ? esc(who + ': ' + c.charAt(0).toLowerCase() + c.slice(1) + '.')
    : esc(cl(a.summary) || 'A follow-up may be needed.');
}

function routingBadge(path) {
  if (path === 'local_ml_fast_path') {
    return '<span class="chip ok" style="letter-spacing:0">⚡ Local ML Fast-Path (0 LLM tokens)</span>';
  }
  if (path === 'llm_escalated') {
    return '<span class="chip info" style="letter-spacing:0">🤖 LLM Escalated</span>';
  }
  return '<span class="chip" style="letter-spacing:0">🧠 Hybrid ML + Rules</span>';
}

export function renderAnalyze(view, onUpdateStatus) {
  view.innerHTML = `
    <h2>Analyze a conversation</h2>
    <p class="sub">Paste a message or pick a scenario pill below to test Stage-1 ML fast-path routing, PII masking, RAG resolution, and deterministic date math.</p>
    <div class="panel">
      <div class="scenario-bar" role="group" aria-label="Demo scenarios">
        <span class="small-muted" style="font-weight:700;text-transform:uppercase;letter-spacing:.05em">Try a scenario:</span>
        ${DEMO_SCENARIOS.map(
          (s) =>
            `<button class="scenario-pill" type="button" data-sc="${s.id}">
              <span>${esc(s.label)}</span>
              <span class="pill-tag">${esc(s.badge)}</span>
            </button>`
        ).join('')}
      </div>

      <label for="txt" class="sr">Message to analyze</label>
      <textarea id="txt" maxlength="8000" placeholder="Paste a message, email, or conversation...">${esc(state.analyzedText)}</textarea>
      <div class="textarea-meta">
        <span id="char-count">0 / 8,000</span>
        <span class="kbd-hint">Ctrl/⌘ + Enter to analyze</span>
      </div>
      <div class="row" style="margin-top:var(--s3)">
        <button class="btn p" id="go" type="button">Analyze conversation</button>
        <button class="btn ghost" id="clr" type="button" hidden>Clear</button>
      </div>
      <div id="msg" aria-live="assertive"></div>
    </div>
    <div id="res"></div>
  `;

  const txt = $('#txt');
  const charCount = $('#char-count');
  const clrBtn = $('#clr');

  const syncMeta = () => {
    const len = txt.value.length;
    charCount.textContent = `${len.toLocaleString()} / 8,000`;
    clrBtn.hidden = len === 0;
  };
  txt.oninput = syncMeta;
  syncMeta();

  const run = async () => {
    if (state.busy) return;
    const t = txt.value.trim();
    const m = $('#msg');
    m.innerHTML = '';
    if (!t) {
      m.innerHTML = '<div class="banner err" role="alert">Please enter a message to analyze.</div>';
      txt.focus();
      return;
    }
    state.busy = true;
    const g = $('#go');
    g.disabled = true;
    clrBtn.disabled = true;
    txt.disabled = true;
    view.querySelectorAll('.scenario-pill').forEach((b) => (b.disabled = true));
    $('#res').innerHTML = '';

    const steps = [
      'Running Stage-1 ML triage & PII guardrail…',
      'Searching open threads via semantic RAG…',
      'Computing deterministic follow-up dates…',
    ];
    let i = 0;
    const paint = () => {
      m.innerHTML = `<div class="loading" role="status">
        <div class="step on"><span class="spin" aria-hidden="true"></span>${steps[i]}</div>
        ${steps.slice(0, i).map((x) => `<div class="step done">✓ ${x}</div>`).join('')}
      </div>`;
    };
    paint();
    const iv = setInterval(() => {
      if (i < steps.length - 1) {
        i++;
        paint();
      }
    }, 900);

    try {
      state.analyzedText = t;
      state.analysis = await api('/analyze', { method: 'POST', body: { text: t } });
      state.analyzedAt = new Date().toISOString();
      if (state.analysis.latency_ms != null) {
        state.lastLatencyMs = state.analysis.latency_ms;
        if (onUpdateStatus) onUpdateStatus();
      }
      m.innerHTML = '';
      showResult();
    } catch (e) {
      m.innerHTML = `<div class="banner err" role="alert">${esc(e.message)}</div>`;
    }
    clearInterval(iv);
    state.busy = false;
    if ($('#go')) {
      g.disabled = false;
      clrBtn.disabled = false;
      txt.disabled = false;
      view.querySelectorAll('.scenario-pill').forEach((b) => (b.disabled = false));
    }
  };

  $('#go').onclick = run;

  view.querySelectorAll('.scenario-pill').forEach((pill) => {
    pill.onclick = () => {
      const sc = DEMO_SCENARIOS.find((x) => x.id === pill.dataset.sc);
      if (!sc) return;
      txt.value = sc.text;
      syncMeta();
      view.querySelectorAll('.scenario-pill').forEach((p) => p.classList.toggle('active', p === pill));
      run();
    };
  });

  clrBtn.onclick = () => {
    txt.value = '';
    state.analyzedText = '';
    state.analysis = null;
    $('#res').innerHTML = '';
    $('#msg').innerHTML = '';
    view.querySelectorAll('.scenario-pill').forEach((p) => p.classList.remove('active'));
    syncMeta();
    txt.focus();
  };

  txt.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      run();
    }
  });

  if (state.autoRunAnalyze && txt.value.trim()) {
    state.autoRunAnalyze = false;
    run();
  } else if (state.analysis) {
    showResult();
  }
}

function showResult() {
  const a = state.analysis;
  const fld = (k, v, wide) =>
    v ? `<div class="${wide ? 'wide' : ''}"><dt>${k}</dt><dd>${esc(v)}</dd></div>` : '';
  const latencyChip =
    a.latency_ms != null
      ? `<span class="chip" style="letter-spacing:0">${a.latency_ms}ms</span>`
      : '';
  const piiChip =
    a.pii_redacted_count > 0
      ? `<span class="chip ok" style="letter-spacing:0">🛡 ${a.pii_redacted_count} PII masked</span>`
      : '';
  const injChip = a.prompt_injection_suspected
    ? '<span class="chip danger" style="letter-spacing:0">⚠ Prompt injection neutralized</span>'
    : '';

  const matches = a.matched_threads || [];
  const topMatch = matches[0];
  const ragBanner = topMatch
    ? `<section class="panel" style="border-color:var(--accent);background:var(--accent-soft)">
        <div class="row" style="justify-content:space-between;align-items:center;gap:var(--s2)">
          <div>
            <h3 style="margin:0 0 4px;color:var(--accent)">
              ${topMatch.transition === 'resolves' ? '✓ Possible Thread Resolution Detected' : '🔗 Related Open Thread Matched'} (${Math.round(topMatch.similarity * 100)}% similarity)
            </h3>
            <p style="margin:0;font-weight:600">${esc(topMatch.title)}${topMatch.person_or_organization ? ' · ' + esc(topMatch.person_or_organization) : ''}</p>
            <p class="small-muted" style="margin-top:2px">${esc(topMatch.transition_reason)}</p>
          </div>
          <div class="row">
            ${
              topMatch.transition === 'resolves'
                ? `<button class="btn p sm" id="resolve-match" data-id="${topMatch.followup_id}" type="button">Mark Matched Complete</button>`
                : ''
            }
            <a class="btn sm" href="#/f/${topMatch.followup_id}">Open Thread</a>
          </div>
        </div>
      </section>`
    : '';

  const headingLabel = a.follow_up_required ? 'COMMITMENT DETECTED' : 'NO FOLLOW-UP NEEDED';

  $('#res').innerHTML = `
    ${
      a.mode === 'demo' && a.routing_path !== 'local_ml_fast_path'
        ? '<div class="banner warn">Hybrid Local ML Mode: running calibrated Stage-1 ML triage + deterministic rules (no external API key set).</div>'
        : ''
    }
    ${ragBanner}
    <section class="panel hero" aria-labelledby="cdh">
      <div class="eyebrow" id="cdh">
        ${headingLabel}
        <span class="chip ${a.needs_date_confirmation || a.confidence < 0.55 ? 'warn' : 'info'}" style="letter-spacing:0">
          ${esc(confLabel(a))}
        </span>
        ${routingBadge(a.routing_path)}
        ${piiChip}
        ${injChip}
        ${latencyChip}
      </div>
      <p class="lead">${lead(a)}</p>
      <dl class="facts">
        ${fld('Who', cl(a.person_or_organization) || 'The sender')}
        ${fld('Their commitment', a.their_commitment)}
        ${fld('Expected response', a.expected_response)}
        <div>
          <dt>When</dt>
          <dd id="when-val">${
            !a.follow_up_required
              ? 'No follow-up required'
              : a.follow_up_date
                ? esc(fmtDate(a.follow_up_date))
                : 'Follow-up timing needs confirmation'
          }</dd>
          ${
            a.follow_up_source
              ? `<small class="muted" id="when-src" style="color:var(--text-muted)">${
                  a.follow_up_source === 'explicit'
                    ? 'Date stated in the message'
                    : 'Based on the promised response window'
                }</small>`
              : ''
          }
        </div>
        ${fld('Follow up if', a.follow_up_condition)}
        ${fld('Priority', { urgent: 'Urgent', high: 'High', medium: 'Medium', low: 'Low' }[a.priority])}
        ${fld('My next action', nextAction(a), true)}
      </dl>

      ${buildDateMath(a)}

      ${
        state.analyzedText
          ? `<div class="evidence-box">
              <h3 style="margin-bottom:6px">Extracted Evidence in Message</h3>
              <div class="evidence-text">${highlightEvidence(state.analyzedText, a)}</div>
              <div class="hl-legend">
                <span><mark class="hl-time">Timing</mark></span>
                <span><mark class="hl-who">Person / Org</mark></span>
                <span><mark class="hl-commit">Commitment</mark></span>
              </div>
            </div>`
          : ''
      }

      ${a.reasoning ? `<div class="why"><strong>Why this recommendation?</strong> ${esc(a.reasoning)}</div>` : ''}
    </section>

    <div id="edit" hidden class="panel">
      <h3>Review details</h3>
      ${editFields(a)}
    </div>

    <div class="panel">
      <label for="fd" style="margin-top:0">Follow-up date${a.needs_date_confirmation ? ' — select a date' : ''}</label>
      <input type="date" id="fd" value="${a.follow_up_date || ''}" style="max-width:240px" ${
        a.needs_date_confirmation ? 'aria-describedby="fdh"' : ''
      }>
      ${
        a.needs_date_confirmation
          ? '<p class="muted" id="fdh" style="margin-top:6px">We couldn\u2019t find clear timing in this message, so we haven\u2019t guessed.</p>'
          : ''
      }
      <div class="row" style="margin-top:var(--s3)">
        <button class="btn p" id="mk" type="button">Create Follow-Up</button>
        <button class="btn" id="ed" type="button" aria-expanded="false">Edit fields</button>
      </div>
      <div id="msg2" aria-live="assertive"></div>
    </div>
  `;

  const resMatchBtn = $('#resolve-match');
  if (resMatchBtn) {
    resMatchBtn.onclick = async () => {
      const ok = await performAction('done', { id: topMatch.followup_id, status: topMatch.status });
      if (ok) {
        resMatchBtn.disabled = true;
        resMatchBtn.textContent = '✓ Marked Complete';
      }
    };
  }

  $('#fd').oninput = () => {
    const v = $('#fd').value;
    $('#when-val').textContent = v ? fmtDate(v) : 'Follow-up timing needs confirmation';
    const s = $('#when-src');
    if (s) s.textContent = v === (a.follow_up_date || '') ? s.textContent : 'Date chosen by you';
  };

  $('#ed').onclick = () => {
    const e = $('#edit');
    e.hidden = !e.hidden;
    $('#ed').setAttribute('aria-expanded', String(!e.hidden));
    if (!e.hidden) $('#e_title').focus();
  };

  $('#mk').onclick = async () => {
    if (state.busy) return;
    const fd = $('#fd').value;
    const mm = $('#msg2');
    mm.innerHTML = '';
    if (!fd) {
      mm.innerHTML = '<div class="banner err" role="alert">Select a follow-up date to continue.</div>';
      $('#fd').focus();
      return;
    }
    state.busy = true;
    const b = $('#mk');
    b.disabled = true;
    b.textContent = 'Creating…';
    const v = readFields('e_', a);
    try {
      const f = await api('/followups', {
        method: 'POST',
        body: {
          ...v,
          original_text: state.analyzedText,
          intent: a.intent,
          deadline: a.deadline,
          follow_up_date: fd,
          confidence: a.calibrated_confidence || a.confidence,
          reasoning: a.reasoning,
          analyzed_at: state.analyzedAt,
          analysis_mode: a.mode,
        },
      });
      state.analysis = null;
      state.analyzedText = '';
      toast('Follow-up created');
      location.hash = '#/f/' + f.id;
    } catch (e) {
      mm.innerHTML = `<div class="banner err" role="alert">${esc(e.message)}</div>`;
      b.disabled = false;
      b.textContent = 'Create Follow-Up';
    }
    state.busy = false;
  };
}
