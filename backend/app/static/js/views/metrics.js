/* AI Insights & Benchmarks view: SVG Reliability Diagram, SVG Routing Split Bar, Ablation Study tables, and DPO export. */
import { api } from '../api.js';
import { esc, skeletonDashboard } from '../ui.js';

const pct = (v) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);

function renderReliabilitySvg(bins, ece, subtitle) {
  const w = 360;
  const h = 210;
  const padL = 40;
  const padR = 16;
  const padT = 14;
  const padB = 34;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const valid = (bins || []).filter((b) => b.count > 0 && b.avg_acc != null);
  const barW = pw / 10 - 4;

  const bars = (bins || [])
    .map((b, i) => {
      if (!b.count || b.avg_acc == null) return '';
      const x = padL + (i / 10) * pw + 2;
      const barH = b.avg_acc * ph;
      const y = padT + ph - barH;
      const tip = `Bin ${Math.round(b.bin_lo * 100)}–${Math.round(b.bin_hi * 100)}% (n=${b.count}): Pred ${(b.avg_conf * 100).toFixed(1)}% vs Acc ${(b.avg_acc * 100).toFixed(1)}%`;
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${barH.toFixed(1)}" rx="3" fill="var(--accent)" opacity="0.82"><title>${esc(tip)}</title></rect>`;
    })
    .join('');

  const pts = valid
    .map((b) => {
      const cx = padL + b.avg_conf * pw;
      const cy = padT + ph - b.avg_acc * ph;
      return `${cx.toFixed(1)},${cy.toFixed(1)}`;
    })
    .join(' ');

  return `
    <section class="panel chart-card">
      <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:6px">
        <h3 style="margin:0">Reliability Diagram (Calibration)</h3>
        <span class="chip ok">ECE: ${ece != null ? ece.toFixed(4) : '—'}</span>
      </div>
      <p class="small-muted" style="margin-bottom:10px">${esc(subtitle)}</p>
      <svg viewBox="0 0 ${w} ${h}" class="viz-svg" role="img" aria-label="Calibration reliability diagram">
        ${[0, 0.25, 0.5, 0.75, 1]
          .map((t) => {
            const y = padT + ph - t * ph;
            return `<line x1="${padL}" y1="${y}" x2="${padL + pw}" y2="${y}" stroke="var(--border-subtle)" stroke-width="1"/>
                    <text x="${padL - 6}" y="${y + 3}" text-anchor="end" font-size="10" fill="var(--text-muted)">${Math.round(t * 100)}%</text>`;
          })
          .join('')}
        <line x1="${padL}" y1="${padT + ph}" x2="${padL + pw}" y2="${padT}" stroke="var(--text-muted)" stroke-width="1.5" stroke-dasharray="4 4"/>
        ${bars}
        ${pts ? `<polyline points="${pts}" fill="none" stroke="var(--success)" stroke-width="2"/>` : ''}
        ${valid
          .map((b) => {
            const cx = padL + b.avg_conf * pw;
            const cy = padT + ph - b.avg_acc * ph;
            return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.5" fill="var(--success)"/>`;
          })
          .join('')}
        <text x="${padL + pw / 2}" y="${h - 6}" text-anchor="middle" font-size="10.5" fill="var(--text-muted)">Predicted Confidence (dashed = perfect calibration)</text>
      </svg>
    </section>
  `;
}

function renderRoutingBarSvg(fastPct, sourceLabel) {
  const f = Math.max(0, Math.min(100, Number(fastPct) || 0));
  const s = Math.max(0, Number((100 - f).toFixed(1)));
  return `
    <section class="panel chart-card">
      <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:6px">
        <h3 style="margin:0">Hybrid Routing Split</h3>
        <span class="chip info">${esc(sourceLabel)}</span>
      </div>
      <p class="small-muted" style="margin-bottom:12px">
        Share of messages resolved locally by Stage-1 ML (0 LLM tokens) vs. escalated to Stage-2 extraction.
      </p>
      <svg viewBox="0 0 360 44" class="viz-svg" role="img" aria-label="Routing split bar chart">
        <rect x="0" y="6" width="360" height="22" rx="11" fill="var(--surface-2)"/>
        ${f > 0 ? `<rect x="0" y="6" width="${(f * 3.6).toFixed(1)}" height="22" rx="11" fill="var(--success)"/>` : ''}
        ${s > 0 ? `<rect x="${(f * 3.6).toFixed(1)}" y="6" width="${(s * 3.6).toFixed(1)}" height="22" rx="${f === 0 ? 11 : 4}" fill="var(--accent)"/>` : ''}
      </svg>
      <div class="row" style="justify-content:space-between;margin-top:8px;font-size:13px">
        <span><strong style="color:var(--success)">● ${f.toFixed(1)}%</strong> Local ML Fast-Path (0 tokens)</span>
        <span><strong style="color:var(--accent)">● ${s.toFixed(1)}%</strong> Stage-2 LLM / Hybrid</span>
      </div>
    </section>
  `;
}

function ablationTable(title, runs) {
  if (!runs || !Object.keys(runs).length) return '';
  const labels = {
    rules_only: 'Rules-Only Baseline',
    hybrid_local: 'Hybrid ML + Rules (Local)',
    gemini_only: 'Gemini-Only (Always LLM)',
    hybrid_gemini: 'Hybrid Stage-1 ML + Gemini',
  };
  return `
    <section class="panel">
      <h3>${esc(title)}</h3>
      <div style="overflow-x:auto">
        <table style="width:100%;border-collapse:collapse;font-size:13.5px">
          <thead>
            <tr style="border-bottom:1px solid var(--border);text-align:left;color:var(--text-muted)">
              <th style="padding:8px 4px">Configuration</th>
              <th style="padding:8px 4px">Follow-Up F1</th>
              <th style="padding:8px 4px">Priority Macro-F1</th>
              <th style="padding:8px 4px">ECE (10-bin)</th>
              <th style="padding:8px 4px">LLM Offload</th>
              <th style="padding:8px 4px">p95 Latency</th>
            </tr>
          </thead>
          <tbody>
            ${Object.entries(runs)
              .map(([key, run]) => {
                const m = run.metrics || {};
                const highlight = key.startsWith('hybrid');
                return `
                  <tr style="border-bottom:1px solid var(--border-subtle);${highlight ? 'background:var(--accent-soft)' : ''}">
                    <td style="padding:8px 6px;font-weight:600">${esc(labels[key] || key)}</td>
                    <td style="padding:8px 4px"><span class="chip ${highlight ? 'ok' : ''}">${pct(m.follow_up_required_f1)}</span></td>
                    <td style="padding:8px 4px"><span class="chip ${highlight ? 'ok' : ''}">${pct(m.priority_macro_f1)}</span></td>
                    <td style="padding:8px 4px">${m.calibrated_ece != null ? m.calibrated_ece.toFixed(4) : '—'}</td>
                    <td style="padding:8px 4px">${pct(m.local_ml_offload_rate)}</td>
                    <td style="padding:8px 4px">${m.latency_p95_ms != null ? m.latency_p95_ms + 'ms' : '—'}</td>
                  </tr>`;
              })
              .join('')}
          </tbody>
        </table>
      </div>
    </section>
  `;
}

export async function renderMetrics(view) {
  view.innerHTML = skeletonDashboard();
  const data = await api('/ml/metrics');
  const t = data.telemetry || {};
  const tm = data.triage_model || {};
  const vm = tm.validation_metrics || {};
  const ev = data.eval_report;
  const em = ev ? ev.metrics || {} : {};
  const ab = data.ablation_report;

  const oodRun = ab && ab.ood_200 ? ab.ood_200.hybrid_local : null;
  const relBins = (oodRun && oodRun.reliability_bins) || (ev && ev.reliability_bins) || [];
  const relEce = oodRun ? oodRun.metrics.calibrated_ece : em.calibrated_ece;
  const relSub = oodRun
    ? 'Measured on 200 strictly disjoint OOD test cases (Platt + Temperature calibrated).'
    : 'Measured on 80 golden benchmark cases.';

  const hasLive = (t.analyze_requests || 0) > 0;
  const routingFastPct = hasLive
    ? t.local_ml_offload_pct
    : oodRun
      ? Number((oodRun.metrics.local_ml_offload_rate * 100).toFixed(1))
      : 0;
  const routingSource = hasLive ? `Live (${t.analyze_requests} reqs)` : '200-Case OOD Benchmark';

  view.innerHTML = `
    <h2>AI Insights & Benchmarks</h2>
    <p class="sub">Live inference telemetry, calibration reliability diagram, routing split, and 3-way ablation study.</p>

    <div class="stats">
      <div class="stat" style="cursor:default">
        <b>${t.total_requests || 0}</b>
        <span>Total AI Requests</span>
      </div>
      <div class="stat" style="cursor:default">
        <b>${t.local_ml_offload_pct != null ? t.local_ml_offload_pct + '%' : '0%'}</b>
        <span>Local ML Fast-Path Offload</span>
      </div>
      <div class="stat" style="cursor:default">
        <b>${t.p50_latency_ms != null ? t.p50_latency_ms + 'ms' : '—'}</b>
        <span>p50 Latency${t.p95_latency_ms != null ? ` · p95 ${t.p95_latency_ms}ms` : ''}</span>
      </div>
      <div class="stat" style="cursor:default">
        <b>${t.pii_redacted_total || 0}</b>
        <span>PII Entities Masked</span>
      </div>
    </div>

    <div class="viz-grid">
      ${renderReliabilitySvg(relBins, relEce, relSub)}
      ${renderRoutingBarSvg(routingFastPct, routingSource)}
    </div>

    <div class="detail-grid">
      <div>
        ${ab ? ablationTable('Ablation Study — Strictly Disjoint OOD Test (200 Unseen Cases)', ab.ood_200) : ''}
        ${ab ? ablationTable('Ablation Study — Golden Edge-Case Benchmark (80 Cases)', ab.golden_80) : ''}

        ${
          ev
            ? `<section class="panel">
                <h3>Guardrails & Neuro-Symbolic Quality (${ev.total_cases} Golden Cases)</h3>
                <div class="chips" style="margin-top:var(--s2)">
                  <span class="chip ok">Date Exact Match: ${pct(em.date_exact_match)}</span>
                  <span class="chip ok">Draft Faithfulness: ${pct(em.draft_faithfulness_rate)}</span>
                  <span class="chip ok">Injection Defense: ${pct(em.prompt_injection_resistance)}</span>
                  <span class="chip ok">PII Recall: ${pct(em.pii_redaction_recall)}</span>
                  <span class="chip info">Thread Resolution: ${pct(em.thread_resolution_accuracy)}</span>
                </div>
              </section>`
            : ''
        }
      </div>

      <div>
        <section class="panel">
          <h3>Stage-1 Local ML Triage & RAG Stack</h3>
          <dl class="facts" style="display:block">
            <div style="margin-bottom:8px">
              <dt>Triage Model</dt>
              <dd><strong>${esc(tm.version || 'Not loaded')}</strong></dd>
            </div>
            <div style="margin-bottom:8px">
              <dt>Embedding Backend</dt>
              <dd><span class="chip info">${esc(data.embedding_backend || 'local_hash_192d')}</span></dd>
            </div>
            <div style="margin-bottom:8px">
              <dt>Train / Val / OOD Test Split</dt>
              <dd>${vm.train_size || 0} train · ${vm.val_size || 0} val · ${vm.ood_test_size || 0} OOD test (0 overlap)</dd>
            </div>
            <div style="margin-bottom:8px">
              <dt>OOD Generalization (Unseen Domains)</dt>
              <dd>Follow-Up F1: <strong>${pct(vm.ood_followup_f1)}</strong> · Priority Macro-F1: <strong>${pct(vm.ood_priority_macro_f1)}</strong></dd>
            </div>
            <div style="margin-bottom:8px">
              <dt>Val Calibration (ECE Before → After)</dt>
              <dd>${vm.followup_ece_before != null ? `${vm.followup_ece_before} → ${vm.followup_ece_after}` : '—'}</dd>
            </div>
          </dl>
        </section>

        <section class="panel">
          <h3>Human-in-the-Loop Feedback & DPO Export</h3>
          <p class="muted" style="margin-bottom:var(--s3)">
            User draft and field edits are logged as preference pairs for dynamic few-shot adaptation and HuggingFace TRL / DPO fine-tuning.
          </p>
          <div class="chips" style="margin-bottom:var(--s3)">
            <span class="chip info">${t.feedback_pairs_total || 0} Total Edits</span>
            <span class="chip ok">${t.draft_preference_pairs || 0} Draft Preference Pairs</span>
          </div>
          <a class="btn p sm" href="/api/ml/export-dpo" download="followup_dpo_preferences.jsonl">
            Export DPO / LoRA JSONL
          </a>
        </section>
      </div>
    </div>
  `;
}
