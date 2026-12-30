/* =====================================================================
   Workshop Machine Failure Forecaster — 8-Section Icon Rail SPA
   EXACTLY EIGHT main sections (fixed left icon-based navigation rail):
     1. Command Centre         5. Maintenance Operations
     2. Asset Observatory      6. Scenario Lab
     3. Risk Forecast          7. Data & Model Studio
     4. Lifecycle Intelligence 8. Insights & Reports
   ===================================================================== */
const App = (() => {
  const MODULES = [
    { key: 'command', title: 'Command Centre', desc: 'Fleet KPIs, health donut, risk ranking, activity & launcher', icon: '<rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/>' },
    { key: 'observatory', title: 'Asset Observatory', desc: 'Machine inventory, sensor replay, Digital Twin & comparison', icon: '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>' },
    { key: 'risk', title: 'Risk Forecast', desc: 'Failure probabilities, thresholds, explainability & risk ranking', icon: '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>' },
    { key: 'lifecycle', title: 'Lifecycle Intelligence', desc: 'Degradation stages, RMS/FFT features, RUL & event timeline', icon: '<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 15"/>' },
    { key: 'maintenance', title: 'Maintenance Operations', desc: 'Inspection CRUD, scheduling, history, costs & audit log', icon: '<path d="M9 5H7a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2"/><rect x="9" y="3" width="6" height="4" rx="1"/><path d="m9 14 2 2 4-4"/>' },
    { key: 'scenario', title: 'Scenario Lab', desc: 'What-if risk simulation, before/after charts & saved runs', icon: '<path d="M9 3h6M10 3v5l-5.5 9A2 2 0 0 0 6.2 20h11.6a2 2 0 0 0 1.7-3L14 8V3"/>' },
    { key: 'studio', title: 'Data & Model Studio', desc: 'CSV upload, validation, model metrics, versions & PSI drift', icon: '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/><path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/>' },
    { key: 'reports', title: 'Insights & Reports', desc: 'Operational analytics plus PDF, CSV & Excel (.xlsx) exports', icon: '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/><line x1="2" y1="20" x2="22" y2="20"/>' },
  ];
  const MOD_MAP = Object.fromEntries(MODULES.map(m => [m.key, m]));
  const STATUS_COLOR = { Healthy: '#22C55E', Warning: '#F59E0B', Critical: '#EF4444', Informational: '#3B82F6', Unavailable: '#64748B', High: '#F59E0B', Moderate: '#F59E0B', Low: '#22C55E' };

  const state = {
    section: 'command',
    sys: null,
    machines: [],
    selectedMachine: null,
    obsTab: 'inventory', // inventory | replay | twin | compare
    replayData: null,
    replayStart: '',
    replayEnd: '',
    replayIdx: 0,
    replaySpeed: 1,
    replayTimer: null,
    twinComp: 'outer_race',
    compareIds: [],
    lcTab: 'stages', // stages | features | timeline
    timelineFilter: 'All',
    maintTab: 'planner', // planner | history | cost | audit
    inspFilter: { status: '', priority: '', search: '' },
    inspections: [],
    whatIfResult: null,
    studioTab: 'upload', // upload | models | drift | versions
    modelSubTab: 'classification',
    selectedModelName: null,
    stagedUpload: null,
    dashStatus: 'All',
    dashExp: 'All',
    railExpanded: false,
    assistantBusy: false,
    assistantSuggestions: [],
  };

  const $ = s => document.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const badge = s => `<span class="badge badge-${esc(String(s || 'Healthy').toLowerCase().replace(/\s+/g, '-'))}">${esc(s || 'Healthy')}</span>`;

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(data.error || (data.errors ? data.errors.join(' ') : `HTTP ${res.status}`));
      err.data = data;
      throw err;
    }
    return data;
  }

  function toast(msg, kind = 'info') {
    const s = $('#toastStack'); if (!s) return;
    const t = document.createElement('div'); t.className = `toast ${kind}`; t.textContent = msg; s.appendChild(t);
    setTimeout(() => { t.remove(); }, 3400);
  }

  function openModal(title, html) { $('#modalTitle').textContent = title; $('#modalBody').innerHTML = html; $('#modalBackdrop').hidden = false; }
  function closeModal() { $('#modalBackdrop').hidden = true; }
  function stopReplay() { if (state.replayTimer) { clearInterval(state.replayTimer); state.replayTimer = null; } const b = $('#playBtn'); if (b) b.textContent = 'Play'; }

  function updateClock() {
    const el = $('#liveClock'); if (!el) return;
    const now = new Date();
    el.textContent = now.toLocaleDateString(undefined, { month: 'short', day: '2-digit' }) + ' ' + now.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }

  function buildModuleCardsHtml(activeKey) {
    return MODULES.map(m => `
      <button class="module-card ${m.key === activeKey ? 'active' : ''}" onclick="App.navigate('${m.key}')">
        <div class="mod-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${m.icon}</svg></div>
        <div class="mod-title">${esc(m.title)}</div>
        <div class="mod-desc">${esc(m.desc)}</div>
        <div class="mod-cta">${m.key === activeKey ? '● Active Workspace' : 'Open Workspace →'}</div>
      </button>`).join('');
  }

  function renderNavRail(activeKey = state.section) {
    const nav = $('#railNav');
    if (!nav) return;
    nav.innerHTML = MODULES.map(m => `
      <button type="button"
              class="rail-item ${m.key === activeKey ? 'active' : ''}"
              data-section="${m.key}"
              data-tooltip="${esc(m.title)}"
              title="${esc(m.title)}"
              aria-label="${esc(m.title)}"
              aria-current="${m.key === activeKey ? 'page' : 'false'}"
              onclick="App.navigate('${m.key}')">
        <span class="rail-item-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${m.icon}</svg>
        </span>
        <span class="rail-label">${esc(m.title)}</span>
      </button>`).join('');
  }

  function applyRailState(expanded) {
    state.railExpanded = !!expanded;
    const shell = $('#appShell');
    const rail = $('#navRail');
    const btn = $('#railToggleBtn');
    if (shell) shell.classList.toggle('rail-expanded', state.railExpanded);
    if (rail) rail.setAttribute('data-expanded', String(state.railExpanded));
    if (btn) {
      btn.setAttribute('aria-expanded', String(state.railExpanded));
      btn.setAttribute('title', state.railExpanded ? 'Collapse navigation' : 'Expand navigation');
      const lbl = btn.querySelector('.rail-label');
      if (lbl) lbl.textContent = state.railExpanded ? 'Collapse Menu' : 'Expand Menu';
    }
  }

  function toggleNavRail(force) {
    const next = force !== undefined ? !!force : !state.railExpanded;
    applyRailState(next);
    try { localStorage.setItem('wmff_rail_expanded', next ? '1' : '0'); } catch {}
    // Allow CSS width transition to complete, then let responsive charts redraw cleanly
    setTimeout(() => { window.dispatchEvent(new Event('resize')); }, 230);
  }

  function toggleMobileNav(force) {
    const shell = $('#appShell');
    const bd = $('#railBackdrop');
    if (!shell) return;
    const open = force !== undefined ? !!force : !shell.classList.contains('mobile-nav-open');
    shell.classList.toggle('mobile-nav-open', open);
    if (bd) bd.hidden = !open;
  }

  // Backward-compatible no-op shim in case legacy callers invoke toggleMegaMenu
  function toggleMegaMenu() { toggleNavRail(); }

  function toggleAlertCentre(force) {
    const dr = $('#alertDrawer'), bd = $('#alertBackdrop');
    const open = force !== undefined ? force : !dr.classList.contains('open');
    if (open) toggleAssistant(false);
    dr.classList.toggle('open', open); bd.hidden = !open;
    dr.setAttribute('aria-hidden', String(!open));
    if (open) loadAlertCentre();
  }

  function toggleAssistant(force) {
    const dr = $('#assistantDrawer');
    if (!dr) return;
    const open = force !== undefined ? force : !dr.classList.contains('open');
    if (open) {
      const al = $('#alertDrawer'), abd = $('#alertBackdrop');
      if (al && al.classList.contains('open')) { al.classList.remove('open'); if (abd) abd.hidden = true; al.setAttribute('aria-hidden', 'true'); }
    }
    dr.classList.toggle('open', open);
    dr.setAttribute('aria-hidden', String(!open));
    if (open) {
      setTimeout(() => { const inp = $('#assistantInput'); if (inp) inp.focus(); }, 180);
    }
  }

  async function refreshStatusAndBadge() {
    try {
      const [s, al] = await Promise.all([api('/api/system/status'), api('/api/alerts?limit=1')]);
      state.sys = s;
      const dot1 = $('#systemStatusDot'), dot2 = $('#pillStatusDot'), txt = $('#systemStatusText');
      if (s.models_ready && s.has_data) { dot1.className = 'hdr-status-dot'; dot2.className = 'status-dot'; txt.textContent = 'Online • Models Active'; }
      else { dot1.className = 'hdr-status-dot warn'; dot2.className = 'status-dot warn'; txt.textContent = s.has_data ? 'Models Missing' : 'No Dataset'; }
      const b = $('#alertUnreadBadge');
      const unread = al.unread_count || 0;
      b.textContent = unread > 99 ? '99+' : String(unread);
      b.hidden = unread === 0;
    } catch {
      $('#systemStatusDot').className = 'hdr-status-dot err';
      $('#pillStatusDot').className = 'status-dot err';
      $('#systemStatusText').textContent = 'Backend Offline';
    }
  }

  async function navigate(section, opts = {}, pushHash = true) {
    if (!MOD_MAP[section]) section = 'command';
    stopReplay();
    toggleMobileNav(false);
    state.section = section;
    renderNavRail(section);
    if (opts.machineId) { state.selectedMachine = opts.machineId; state.replayStart = ''; state.replayEnd = ''; }
    if (opts.obsTab) state.obsTab = opts.obsTab;
    if (opts.lcTab) state.lcTab = opts.lcTab;
    if (opts.maintTab) state.maintTab = opts.maintTab;
    if (opts.studioTab) state.studioTab = opts.studioTab;
    if (pushHash && location.hash !== '#' + section) history.pushState({ section }, '', '#' + section);

    const mod = MOD_MAP[section];
    $('#pageTitle').textContent = mod.title;
    $('#pageSubtitle').textContent = mod.desc;
    $('#breadcrumbNav').innerHTML = section === 'command'
      ? `<span>Command Centre</span>`
      : `<button onclick="App.navigate('command')">Command Centre</button><span>/</span><span style="color:#fff">${esc(mod.title)}</span>`;

    $('#viewContainer').innerHTML = `<div class="loading-state"><div class="spinner"></div><p>Loading ${esc(mod.title)}…</p></div>`;
    try {
      if (section === 'command') await renderCommandCentre();
      else if (section === 'observatory') await renderObservatory();
      else if (section === 'risk') await renderRiskForecast();
      else if (section === 'lifecycle') await renderLifecycle();
      else if (section === 'maintenance') await renderMaintenance();
      else if (section === 'scenario') await renderScenarioLab();
      else if (section === 'studio') await renderStudio();
      else if (section === 'reports') await renderReports();
    } catch (e) {
      $('#viewContainer').innerHTML = `<div class="card"><div class="notice err"><strong>Error:</strong> ${esc(e.message)}</div></div>`;
    }
  }

  /* ---------------- Global Search ---------------- */
  let _gsT = null;
  function onGlobalSearch(val) {
    clearTimeout(_gsT);
    const box = $('#globalSearchResults');
    if (!val || !val.trim()) { box.hidden = true; return; }
    _gsT = setTimeout(async () => {
      try {
        const res = await api('/api/global-search?q=' + encodeURIComponent(val.trim()));
        if (!res.results.length) {
          box.innerHTML = `<div style="padding:10px;color:#94A3B8;font-size:12px">No matches found.</div>`;
        } else {
          box.innerHTML = res.results.map(h => `
            <button class="search-hit" onclick="App.pickSearch('${esc(h.section)}','${esc(h.machine_id || '')}')">
              <div><strong>${esc(h.title)}</strong><div class="search-hit-sub">${esc(h.sub)}</div></div>
              ${badge(h.kind)}
            </button>`).join('');
        }
        box.hidden = false;
      } catch { box.hidden = true; }
    }, 180);
  }
  function pickSearch(sec, mid) {
    $('#globalSearchResults').hidden = true;
    $('#globalSearchInput').value = '';
    navigate(sec, mid ? { machineId: mid, obsTab: 'replay' } : {});
  }

  /* ---------------- Settings & Profile Modals ---------------- */
  async function openSettingsModal() {
    const res = await api('/api/settings/thresholds');
    const t = res.thresholds;
    openModal('Risk Threshold Settings (Persistent)', `
      <form onsubmit="App.saveSettings(event)">
        <div class="form-grid">
          <div class="form-field"><label>Warning Probability (0.05–0.98)</label><input type="number" step="0.01" min="0.05" max="0.98" name="prob_warning" value="${t.prob_warning}" required></div>
          <div class="form-field"><label>Critical Probability (0.06–0.99)</label><input type="number" step="0.01" min="0.06" max="0.99" name="prob_critical" value="${t.prob_critical}" required></div>
          <div class="form-field"><label>Warning RUL (hours)</label><input type="number" step="1" name="rul_warning_hours" value="${t.rul_warning_hours}" required></div>
          <div class="form-field"><label>Critical RUL (hours)</label><input type="number" step="1" name="rul_critical_hours" value="${t.rul_critical_hours}" required></div>
          <div class="form-field"><label>Warning Health Index</label><input type="number" step="1" name="hi_warning" value="${t.hi_warning}" required></div>
          <div class="form-field"><label>Critical Health Index</label><input type="number" step="1" name="hi_critical" value="${t.hi_critical}" required></div>
        </div>
        <div class="modal-actions"><button type="button" class="btn" onclick="App.closeModal()">Cancel</button><button type="submit" class="btn btn-primary">Save Thresholds</button></div>
      </form>`);
  }
  async function saveSettings(evt) {
    evt.preventDefault();
    try {
      await api('/api/settings/thresholds', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.fromEntries(new FormData(evt.target).entries())) });
      closeModal(); toast('Risk thresholds saved.', 'ok'); navigate(state.section);
    } catch (e) { toast(e.message, 'err'); }
  }
  function openProfileModal() {
    const s = state.sys || {};
    openModal('Operator Profile & System Info', `
      <div class="notice ok"><div><strong>Workshop Maintenance Engineer</strong> (Local Offline Operator Session)</div></div>
      <div class="table-wrap"><table>
        <tr><td>Active Dataset</td><td class="mono">${esc(s.active_dataset?.name || 'None')}</td></tr>
        <tr><td>Failure Classifier</td><td class="mono">${esc(s.classifier_model || 'N/A')}</td></tr>
        <tr><td>RUL Regressor</td><td class="mono">${esc(s.rul_model || 'N/A')}</td></tr>
        <tr><td>Prediction Horizon</td><td class="mono">${s.prediction_horizon_hours || 24} operating hours</td></tr>
        <tr><td>Server Time (UTC)</td><td class="mono">${esc(s.server_time_utc || '—')}</td></tr>
      </table></div>`);
  }

  /* ---------------- Global Alert Centre ---------------- */
  async function loadAlertCentre() {
    const q = new URLSearchParams({ limit: 80 });
    const sv = $('#acSeverity')?.value, rs = $('#acReadState')?.value, sr = $('#acSearch')?.value?.trim();
    if (sv) q.set('severity', sv);
    if (rs) q.set('read_state', rs);
    if (sr) q.set('search', sr);
    const res = await api('/api/alerts?' + q.toString());
    $('#alertDrawerSub').textContent = `${res.unread_count || 0} unread alert(s) • ${res.alerts.length} shown`;
    const b = $('#alertUnreadBadge');
    b.textContent = res.unread_count > 99 ? '99+' : String(res.unread_count || 0);
    b.hidden = (res.unread_count || 0) === 0;
    $('#alertDrawerBody').innerHTML = res.alerts.length ? res.alerts.map(a => `
      <div class="alert-item ${esc(a.severity)} ${a.is_read ? '' : 'unread'} ${a.acknowledged ? 'acked' : ''}">
        <div class="alert-title">${badge(a.severity)} ${esc(a.machine_id)} — ${esc(a.alert_type.replace(/_/g, ' '))}</div>
        <div class="alert-msg">${esc(a.message)}</div>
        <div class="alert-meta">${esc(a.data_timestamp || a.created_at)} • ${esc(a.recommended_action)}</div>
        <div class="alert-actions">
          ${a.machine_id !== 'FLEET' ? `<button class="btn btn-sm btn-primary" onclick="App.toggleAlertCentre(false);App.navigate('observatory',{machineId:'${esc(a.machine_id)}',obsTab:'replay'})">Open Machine</button>` : ''}
          ${a.is_read ? '' : `<button class="btn btn-sm" onclick="App.markAlertRead(${a.id})">Mark Read</button>`}
          ${a.acknowledged ? '<span class="badge badge-neutral">Ack</span>' : `<button class="btn btn-sm" onclick="App.ackAlert(${a.id})">Acknowledge</button>`}
        </div>
      </div>`).join('') : `<div class="empty-state" style="padding:24px"><p>No alerts match these filters.</p></div>`;
  }
  async function markAlertRead(id) { await api(`/api/alerts/${id}/read`, { method: 'POST' }); loadAlertCentre(); }
  async function markAllAlertsRead() { await api('/api/alerts/read-all', { method: 'POST' }); toast('All alerts marked read.', 'ok'); loadAlertCentre(); }
  async function ackAlert(id) { await api(`/api/alerts/${id}/ack`, { method: 'POST' }); toast('Alert acknowledged.', 'ok'); loadAlertCentre(); if (state.section === 'command') renderCommandCentre(); }

  /* =================================================================
     1. COMMAND CENTRE
     ================================================================= */
  async function renderCommandCentre() {
    const q = new URLSearchParams();
    if (state.dashExp !== 'All') q.set('experiment', state.dashExp);
    const d = await api('/api/dashboard?' + q.toString());
    if (d.empty) {
      $('#viewContainer').innerHTML = `<div class="card empty-state"><h3>No Dataset Loaded</h3><button class="btn btn-primary" onclick="App.navigate('studio',{studioTab:'upload'})">Upload Dataset</button></div>`;
      return;
    }
    const s = d.summary;
    const rankRows = (d.risk_ranking?.rankings || []).slice(0, 8).map(r => `
      <tr>
        <td class="num"><strong>#${r.rank}</strong></td>
        <td><strong>${esc(r.machine_id)}</strong></td>
        <td>${badge(r.risk_category)}</td>
        <td class="num"><strong>${r.risk_score}</strong>/100</td>
        <td class="num">${r.failure_prob_pct ?? '—'}%</td>
        <td class="num">${r.rul_hours ?? '—'} h</td>
        <td style="font-size:11.6px">${esc(r.main_contributor)}</td>
        <td><button class="btn btn-sm btn-primary" onclick="App.navigate('observatory',{machineId:'${esc(r.machine_id)}',obsTab:'replay'})">Inspect</button></td>
      </tr>`).join('');
    const actHtml = (d.activity_timeline || []).slice(0, 7).map(a => `
      <div class="timeline-item"><span class="timeline-dot ${esc(a.severity)}"></span>
      <div class="timeline-meta">${esc(a.time || '')} • <strong>${esc(a.type)}</strong> • ${esc(a.machine_id)}</div>
      <div class="timeline-desc">${esc(a.text)}</div></div>`).join('');

    $('#viewContainer').innerHTML = `
      <div class="notice"><div><strong>Dataset:</strong> ${esc(d.dataset.name)} (${d.dataset.row_count.toLocaleString()} snapshots • ${d.dataset.machine_count} bearings) • <strong>Updated:</strong> ${esc(d.last_updated)} • <strong>RUL Unit:</strong> Operating hours (shutdown gaps excluded).</div></div>
      <div class="kpi-grid">
        <div class="kpi-card slate"><div class="kpi-label">Total Machines</div><div class="kpi-value">${s.total_machines}</div><div class="kpi-sub">Active dataset</div></div>
        <div class="kpi-card green"><div class="kpi-label">Healthy</div><div class="kpi-value">${s.healthy}</div><div class="kpi-sub">Within thresholds</div></div>
        <div class="kpi-card amber"><div class="kpi-label">Warning</div><div class="kpi-value">${s.warning}</div><div class="kpi-sub">Monitor closely</div></div>
        <div class="kpi-card red"><div class="kpi-label">Critical</div><div class="kpi-value">${s.critical}</div><div class="kpi-sub">Urgent action</div></div>
        <div class="kpi-card red"><div class="kpi-label">Need Inspection</div><div class="kpi-value">${s.warning + s.critical}</div><div class="kpi-sub">Warn + Critical</div></div>
        <div class="kpi-card"><div class="kpi-label">Avg Failure Prob</div><div class="kpi-value">${s.avg_failure_prob_pct ?? '—'}%</div><div class="kpi-sub">${d.prediction_horizon_hours}h horizon</div></div>
        <div class="kpi-card"><div class="kpi-label">Avg Est. RUL</div><div class="kpi-value">${s.avg_rul_hours ?? '—'} h</div><div class="kpi-sub">Max ${d.rul_cap_hours} op hrs</div></div>
        <div class="kpi-card green"><div class="kpi-label">Fleet Health Avg</div><div class="kpi-value">${s.avg_health_index ?? '—'}</div><div class="kpi-sub">Composite HI /100</div></div>
        <div class="kpi-card red"><div class="kpi-label">Open Alerts</div><div class="kpi-value">${s.open_alerts ?? 0}</div><div class="kpi-sub">Unacknowledged</div></div>
        <div class="kpi-card amber"><div class="kpi-label">Open Tasks</div><div class="kpi-value">${s.pending_inspections}</div><div class="kpi-sub">Pending inspections</div></div>
      </div>

      <div class="grid-3">
        <div class="card"><div class="card-header"><div><h3 class="card-title">Machine Health Overview</h3></div></div><div class="chart-box" id="ccDonut"></div></div>
        <div class="card"><div class="card-header"><div><h3 class="card-title">Failure Probability Overview</h3></div></div><div class="chart-box" id="ccProb"></div></div>
        <div class="card"><div class="card-header"><div><h3 class="card-title">RUL Overview (op hrs)</h3></div></div><div class="chart-box" id="ccRul"></div></div>
      </div>

      <div class="grid-2-1">
        <div class="card">
          <div class="card-header"><div><h3 class="card-title">Machine Risk Ranking</h3><p class="card-desc">${esc(d.risk_ranking?.formula_note || '')}</p></div><button class="btn btn-sm" onclick="App.navigate('risk')">Full Risk Forecast</button></div>
          <div class="table-wrap"><table><thead><tr><th class="num">#</th><th>Machine</th><th>Risk</th><th class="num">Score</th><th class="num">Prob</th><th class="num">RUL</th><th>Driver</th><th></th></tr></thead><tbody>${rankRows}</tbody></table></div>
        </div>
        <div class="card">
          <div class="card-header"><div><h3 class="card-title">Recent Activity</h3></div></div>
          <div class="timeline-list">${actHtml || '<p style="color:#94A3B8">No activity yet.</p>'}</div>
        </div>
      </div>

      <div class="card mt-16">
        <div class="card-header"><div><h3 class="card-title">Explore All 8 Platform Modules</h3><p class="card-desc">Direct visual launcher for every predictive maintenance workspace</p></div></div>
        <div class="launcher-grid">${buildModuleCardsHtml('command')}</div>
      </div>`;

    Charts.donut($('#ccDonut'), d.health_distribution.map(x => ({ label: x.label, value: x.count, color: x.color })), { centerValue: s.total_machines, centerLabel: 'Bearings', height: 215 });
    Charts.bars($('#ccProb'), d.machines.map(m => m.machine_id), [{ name: 'Fail Prob', data: d.machines.map(m => m.failure_prob_pct), unit: '%', colors: d.machines.map(m => STATUS_COLOR[m.status]) }], { yMax: 100, height: 215 });
    Charts.bars($('#ccRul'), d.machines.map(m => m.machine_id), [{ name: 'RUL', data: d.machines.map(m => m.rul_hours), unit: ' h', colors: d.machines.map(m => (m.rul_hours ?? 99) <= 20 ? '#EF4444' : (m.rul_hours ?? 99) <= 48 ? '#F59E0B' : '#3B82F6') }], { yMax: d.rul_cap_hours, height: 215 });
  }

  /* =================================================================
     2. ASSET OBSERVATORY (Inventory, Replay, Digital Twin, Compare)
     ================================================================= */
  async function renderObservatory() {
    const ml = await api('/api/machines');
    state.machines = ml.machines || [];
    if (!state.selectedMachine && state.machines.length) state.selectedMachine = [...state.machines].sort((a, b) => (b.failure_prob || 0) - (a.failure_prob || 0))[0].machine_id;
    if (state.compareIds.length < 2 && state.machines.length >= 2) state.compareIds = [...state.machines].sort((a, b) => (b.failure_prob || 0) - (a.failure_prob || 0)).slice(0, 2).map(x => x.machine_id);
    const tabs = [['inventory', 'Machine Inventory'], ['replay', 'Machine Replay'], ['twin', 'Digital Twin'], ['compare', 'Compare Machines']];
    const opts = state.machines.map(x => `<option value="${esc(x.machine_id)}" ${x.machine_id === state.selectedMachine ? 'selected' : ''}>${esc(x.machine_label)} [${esc(x.status)}]</option>`).join('');
    $('#viewContainer').innerHTML = `
      <div class="toolbar">
        <div class="subtabs" style="margin-bottom:0">${tabs.map(([k, l]) => `<button class="subtab ${state.obsTab === k ? 'active' : ''}" onclick="App.switchObsTab('${k}')">${l}</button>`).join('')}</div>
        <div class="toolbar-spacer"></div>
        ${state.obsTab !== 'inventory' ? `<div class="toolbar-group">Machine: <select onchange="App.selectObsMachine(this.value)">${opts}</select></div>` : ''}
      </div>
      <div id="obsBody"><div class="loading-state"><div class="spinner"></div></div></div>`;

    if (state.obsTab === 'inventory') {
      const cards = state.machines.map(m => `
        <div class="m-mini-card ${esc(m.status)}" onclick="App.selectObsMachine('${esc(m.machine_id)}','replay')">
          <div class="m-mini-top"><strong>${esc(m.machine_label)}</strong>${badge(m.status)}</div>
          <div class="m-mini-stats">
            <span>Fail Prob: <strong>${m.failure_prob_pct ?? '—'}%</strong></span>
            <span>RUL: <strong>${m.rul_hours ?? '—'} h</strong></span>
            <span>RMS: <strong>${m.rms ?? '—'}</strong></span>
            <span>HI: <strong>${m.health_index ?? '—'}</strong></span>
          </div>
          <div style="margin-top:7px;font-size:11px;color:#94A3B8">${esc(m.axes_available)} • ${esc(m.defect_type)}</div>
        </div>`).join('');
      $('#obsBody').innerHTML = `
        <div class="card mb-18"><div class="card-header"><div><h3 class="card-title">All Monitored Bearings (${state.machines.length})</h3><p class="card-desc">Click any asset to inspect historical replay, sensors &amp; Digital Twin</p></div></div>
        <div class="machine-cards-grid">${cards}</div></div>`;
    } else if (state.obsTab === 'replay') await renderObsReplay();
    else if (state.obsTab === 'twin') await renderObsTwin();
    else await renderObsCompare();
  }
  function switchObsTab(t) { stopReplay(); state.obsTab = t; renderObservatory(); }
  function selectObsMachine(mid, tab) { stopReplay(); state.selectedMachine = mid; if (tab) state.obsTab = tab; renderObservatory(); }

  async function renderObsReplay() {
    const q = new URLSearchParams();
    if (state.replayStart) q.set('start', state.replayStart);
    if (state.replayEnd) q.set('end', state.replayEnd);
    const data = await api(`/api/machine/${encodeURIComponent(state.selectedMachine)}?${q.toString()}`);
    state.replayData = data;
    state.replayIdx = Math.max(0, data.series.timestamps.length - 1);
    const m = data.machine, cap = data.capabilities;
    $('#obsBody').innerHTML = `
      <div class="toolbar">
        <div class="toolbar-group">From: <input type="date" id="rStart" value="${esc(data.time_bounds.start_selected)}" min="${esc(data.time_bounds.min)}" max="${esc(data.time_bounds.max)}"></div>
        <div class="toolbar-group">To: <input type="date" id="rEnd" value="${esc(data.time_bounds.end_selected)}" min="${esc(data.time_bounds.min)}" max="${esc(data.time_bounds.max)}"></div>
        <button class="btn btn-primary btn-sm" onclick="App.applyReplayDates()">Apply</button>
        <button class="btn btn-sm" onclick="App.resetReplayDates()">Full Run</button>
        <div class="toolbar-spacer"></div>
        <span class="badge badge-blue">${data.filtered_points.toLocaleString()} snapshots</span>
      </div>
      <div class="scrubber-bar">
        <button class="btn btn-sm" onclick="App.stepReplay(-1)" title="Step Back">◀</button>
        <button class="btn btn-primary btn-sm" id="playBtn" onclick="App.toggleReplayPlay()">Play</button>
        <button class="btn btn-sm" onclick="App.stepReplay(1)" title="Step Forward">▶</button>
        <select onchange="App.setReplaySpeed(this.value)" title="Playback Speed" style="padding:4px 8px">
          ${[0.5, 1, 2, 4].map(sp => `<option value="${sp}" ${state.replaySpeed === sp ? 'selected' : ''}>${sp}x</option>`).join('')}
        </select>
        <input type="range" id="replaySlider" min="0" max="${Math.max(0, data.series.timestamps.length - 1)}" value="${state.replayIdx}" oninput="App.scrubReplay(this.value)">
        <span class="mono" id="replayTimestampLbl"></span>
        <span class="badge badge-neutral" id="replayOpHrLbl"></span>
      </div>
      <div class="kpi-grid" id="replayKpis"></div>
      <div class="notice warn"><div><strong>Sensor Coverage:</strong> Axes: <strong>${esc(m.axes_available)}</strong>. ${cap.has_fft ? `FFT &amp; Hilbert envelope @ ${cap.sampling_rate_hz} Hz.` : 'No FFT (sampling rate unavailable).'} ${cap.has_temperature ? '' : 'Temperature: <strong>N/A</strong> (absent in NASA IMS).'}</div></div>
      <div class="grid-2">
        <div class="card"><div class="card-header"><div><h3 class="card-title">Vibration RMS &amp; Rolling Means</h3></div></div><div class="chart-box" id="cRms"></div></div>
        <div class="card"><div class="card-header"><div><h3 class="card-title">Failure Probability &amp; Health Index</h3></div></div><div class="chart-box" id="cProb"></div></div>
      </div>
      <div class="grid-2">
        <div class="card"><div class="card-header"><div><h3 class="card-title">Remaining Useful Life (80% CI)</h3></div></div><div class="chart-box" id="cRul"></div></div>
        <div class="card"><div class="card-header"><div><h3 class="card-title">${cap.has_xy ? 'X vs Y Axis Vibration' : 'Kurtosis &amp; Peak-to-Peak'}</h3></div></div><div class="chart-box" id="cXy"></div></div>
      </div>`;
    drawObsFrame();
  }
  function drawObsFrame() {
    const d = state.replayData; if (!d) return;
    const s = d.series, idx = Math.max(0, Math.min(s.timestamps.length - 1, state.replayIdx));
    $('#replayTimestampLbl').textContent = s.timestamps[idx] || '';
    $('#replayOpHrLbl').textContent = `${s.operating_hours[idx] ?? '—'} op hrs`;
    const prob = s.failure_prob_pct[idx], rul = s.rul_hours[idx], hi = s.health_index[idx], rms = s.rms[idx];
    $('#replayKpis').innerHTML = `
      <div class="kpi-card red"><div class="kpi-label">Failure Prob</div><div class="kpi-value">${prob ?? '—'}%</div><div class="kpi-sub">24h horizon</div></div>
      <div class="kpi-card"><div class="kpi-label">Est. RUL</div><div class="kpi-value">${rul ?? '—'} h</div><div class="kpi-sub">CI: ${s.rul_low[idx] ?? '—'}–${s.rul_high[idx] ?? '—'} h</div></div>
      <div class="kpi-card green"><div class="kpi-label">Health Index</div><div class="kpi-value">${hi ?? '—'}</div><div class="kpi-sub">/100</div></div>
      <div class="kpi-card slate"><div class="kpi-label">RMS</div><div class="kpi-value">${rms ?? '—'}</div><div class="kpi-sub">${esc(d.machine.defect_type)}</div></div>`;
    const L = s.timestamps;
    Charts.line($('#cRms'), { labels: L, markerIdx: idx, anomalyFlags: s.abnormal_vibration, clampZero: true, height: 220, series: [{ name: 'RMS', data: s.rms, color: '#64748B', width: 1.2 }, { name: '1h Mean', data: s.rms_roll6, color: '#3B82F6', width: 2.1 }, { name: '3h Mean', data: s.rms_roll18, color: '#fff', width: 1.7 }] });
    Charts.line($('#cProb'), { labels: L, markerIdx: idx, yMin: 0, yMax: 100, height: 220, thresholds: [{ value: 70, color: '#EF4444', label: 'Crit' }, { value: 30, color: '#F59E0B', label: 'Warn' }], series: [{ name: 'Prob %', data: s.failure_prob_pct, color: '#EF4444', unit: '%' }, { name: 'HI', data: s.health_index, color: '#22C55E' }] });
    const rs = [{ name: 'Pred RUL', data: s.rul_hours, color: '#3B82F6', unit: ' h' }];
    if (d.machine.failed_bearing) rs.push({ name: 'True RUL (cap)', data: s.true_rul_hours.map(v => v === null ? null : Math.min(120, v)), color: '#22C55E', dashed: true, unit: ' h' });
    Charts.line($('#cRul'), { labels: L, markerIdx: idx, yMin: 0, yMax: 125, height: 220, band: { low: s.rul_low, high: s.rul_high }, series: rs });
    Charts.line($('#cXy'), d.capabilities.has_xy ? { labels: L, markerIdx: idx, clampZero: true, height: 220, series: [{ name: 'X RMS', data: s.rms_x, color: '#3B82F6' }, { name: 'Y RMS', data: s.rms_y, color: '#F59E0B' }] } : { labels: L, markerIdx: idx, height: 220, series: [{ name: 'Kurtosis', data: s.kurtosis, color: '#A855F7' }, { name: 'P2P', data: s.peak_to_peak, color: '#F59E0B' }] });
  }
  function applyReplayDates() { state.replayStart = $('#rStart')?.value || ''; state.replayEnd = $('#rEnd')?.value || ''; renderObsReplay(); }
  function resetReplayDates() { state.replayStart = ''; state.replayEnd = ''; renderObsReplay(); }
  function scrubReplay(v) { state.replayIdx = Number(v); drawObsFrame(); }
  function stepReplay(delta) {
    if (!state.replayData) return;
    state.replayIdx = Math.max(0, Math.min(state.replayData.series.timestamps.length - 1, state.replayIdx + delta * 3));
    const sl = $('#replaySlider'); if (sl) sl.value = state.replayIdx;
    drawObsFrame();
  }
  function setReplaySpeed(v) { state.replaySpeed = Number(v) || 1; if (state.replayTimer) { stopReplay(); toggleReplayPlay(); } }
  function toggleReplayPlay() {
    if (state.replayTimer) { stopReplay(); return; }
    if (!state.replayData) return;
    if (state.replayIdx >= state.replayData.series.timestamps.length - 1) state.replayIdx = 0;
    $('#playBtn').textContent = 'Pause';
    state.replayTimer = setInterval(() => {
      if (state.replayIdx >= state.replayData.series.timestamps.length - 1) { stopReplay(); return; }
      state.replayIdx = Math.min(state.replayData.series.timestamps.length - 1, state.replayIdx + Math.max(1, Math.round(state.replaySpeed * 2)));
      const sl = $('#replaySlider'); if (sl) sl.value = state.replayIdx;
      drawObsFrame();
    }, 150);
  }

  async function renderObsTwin() {
    const twin = await api(`/api/machine/${encodeURIComponent(state.selectedMachine)}/twin`);
    const cmap = Object.fromEntries(twin.components.map(c => [c.id, c]));
    const col = id => STATUS_COLOR[cmap[id]?.status] || '#64748B';
    const sel = cmap[state.twinComp] || twin.components[0];
    const rollers = Array.from({ length: 10 }, (_, i) => {
      const a = (i / 10) * Math.PI * 2;
      return `<circle cx="${(230 + Math.cos(a) * 86).toFixed(1)}" cy="${(160 + Math.sin(a) * 86).toFixed(1)}" r="17" fill="${col('rollers')}33" stroke="${col('rollers')}" stroke-width="3.2"/>`;
    }).join('');
    $('#obsBody').innerHTML = `
      <div class="notice warn"><div><strong>Data-Driven Digital Representation:</strong> ${esc(twin.disclaimer)}</div></div>
      <div class="grid-2-1">
        <div class="card"><div class="card-header"><div><h3 class="card-title">Rexnord ZA-2115 Bearing Digital Twin (${esc(twin.machine_id)})</h3></div></div>
          <div class="twin-stage">
            <svg class="twin-svg" viewBox="0 0 460 320">
              <g class="twin-part ${sel.id === 'housing' ? 'selected' : ''}" onclick="App.selectTwinComp('housing')"><rect x="64" y="28" width="332" height="264" rx="22" fill="#0F1A2E" stroke="${col('housing')}" stroke-width="3.5"/><rect x="206" y="6" width="48" height="24" rx="5" fill="${col('housing')}44" stroke="${col('housing')}" stroke-width="2"/><text x="230" y="22" text-anchor="middle" fill="#fff" font-size="9.5" font-weight="700">ICP</text></g>
              <g class="twin-part ${sel.id === 'outer_race' ? 'selected' : ''}" onclick="App.selectTwinComp('outer_race')"><circle cx="230" cy="160" r="118" fill="none" stroke="${col('outer_race')}" stroke-width="22"/></g>
              <g class="twin-part ${sel.id === 'cage' ? 'selected' : ''}" onclick="App.selectTwinComp('cage')"><circle cx="230" cy="160" r="86" fill="none" stroke="${col('cage')}" stroke-width="4" stroke-dasharray="10 7"/></g>
              <g class="twin-part ${sel.id === 'rollers' ? 'selected' : ''}" onclick="App.selectTwinComp('rollers')">${rollers}</g>
              <g class="twin-part ${sel.id === 'inner_race' ? 'selected' : ''}" onclick="App.selectTwinComp('inner_race')"><circle cx="230" cy="160" r="56" fill="none" stroke="${col('inner_race')}" stroke-width="20"/></g>
              <circle cx="230" cy="160" r="44" fill="#172338" stroke="#64748B" stroke-width="2"/>
              <text x="230" y="156" text-anchor="middle" fill="#fff" font-size="13" font-weight="700">${esc(twin.machine_id)}</text>
              <text x="230" y="173" text-anchor="middle" fill="#94A3B8" font-size="10">HI ${twin.health_index ?? '—'} | RUL ${twin.rul_hours ?? '—'}h</text>
            </svg>
          </div>
        </div>
        <div class="card">
          <div class="card-header"><div><h3 class="card-title">Component Diagnostics</h3></div></div>
          <div class="twin-comp-list">${twin.components.map(c => `<button class="twin-comp-btn ${c.id === sel.id ? 'active' : ''}" onclick="App.selectTwinComp('${c.id}')"><div><strong>${esc(c.name)}</strong><div style="font-size:11px;color:#94A3B8">${esc(c.indicator)}</div></div>${badge(c.status)}</button>`).join('')}</div>
          <div class="card mt-16" style="background:#0F1A2E;padding:14px">
            <strong>${esc(sel.name)}</strong> ${badge(sel.status)}
            <p style="font-size:12px;color:#CBD5E1">${esc(sel.description)}</p>
            <div class="mono" style="color:#93C5FD;font-size:11.6px">Value: ${sel.value ?? 'N/A'} | Z-Score: ${sel.z_score ?? 'N/A'}σ</div>
            <div style="font-size:12px;margin-top:6px"><strong>Action:</strong> ${esc(sel.action)}</div>
          </div>
        </div>
      </div>`;
  }
  function selectTwinComp(c) { state.twinComp = c; renderObsTwin(); }

  async function renderObsCompare() {
    const checks = state.machines.map(m => `<label class="compare-chip"><input type="checkbox" ${state.compareIds.includes(m.machine_id) ? 'checked' : ''} onchange="App.toggleCmp('${esc(m.machine_id)}',this.checked)">${esc(m.machine_id)} ${badge(m.status)}</label>`).join('');
    if (state.compareIds.length < 2) { $('#obsBody').innerHTML = `<div class="card"><div class="compare-checks">${checks}</div><p class="mt-12">Select at least 2 machines.</p></div>`; return; }
    const q = encodeURIComponent(state.compareIds.join(','));
    const comp = await api(`/api/compare?ids=${q}`);
    $('#obsBody').innerHTML = `
      <div class="card mb-18"><div class="compare-checks">${checks}</div></div>
      <div class="notice ok"><div><strong>Priority Recommendation:</strong> ${esc(comp.priority_recommendation)}</div></div>
      <div class="card mb-18">
        <div class="card-header"><div><h3 class="card-title">Side-by-Side Comparison</h3></div><div class="quick-links"><a class="btn btn-sm" href="/api/reports/comparison.pdf?ids=${q}">PDF</a><a class="btn btn-sm" href="/api/reports/comparison.csv?ids=${q}">CSV</a></div></div>
        <div class="table-wrap"><table><thead><tr><th>Bearing</th><th>Status</th><th class="num">Rank</th><th class="num">Prob</th><th class="num">RUL</th><th class="num">HI</th><th class="num">RMS</th><th class="num">Alerts</th></tr></thead>
        <tbody>${comp.machines.map(m => `<tr><td><strong>${esc(m.machine_id)}</strong></td><td>${badge(m.status)}</td><td class="num">#${m.risk_rank}</td><td class="num"><strong>${m.failure_prob_pct}%</strong></td><td class="num">${m.rul_hours} h</td><td class="num">${m.health_index}</td><td class="num mono">${m.rms}</td><td class="num">${m.alert_count}</td></tr>`).join('')}</tbody></table></div>
      </div>
      <div class="grid-3">
        <div class="card"><h3 class="card-title">Health Index (% Life)</h3><div class="chart-box" id="cmpHI"></div></div>
        <div class="card"><h3 class="card-title">Failure Prob (% Life)</h3><div class="chart-box" id="cmpProb"></div></div>
        <div class="card"><h3 class="card-title">RMS (% Life)</h3><div class="chart-box" id="cmpRms"></div></div>
      </div>`;
    const pal = ['#EF4444', '#3B82F6', '#22C55E', '#F59E0B'];
    Charts.line($('#cmpHI'), { labels: comp.life_labels, yMin: 0, yMax: 100, height: 215, series: comp.trends.health_index.map((s, i) => ({ name: s.machine_id, data: s.data, color: pal[i % pal.length] })) });
    Charts.line($('#cmpProb'), { labels: comp.life_labels, yMin: 0, yMax: 100, height: 215, series: comp.trends.failure_prob_pct.map((s, i) => ({ name: s.machine_id, data: s.data, color: pal[i % pal.length], unit: '%' })) });
    Charts.line($('#cmpRms'), { labels: comp.life_labels, clampZero: true, height: 215, series: comp.trends.rms.map((s, i) => ({ name: s.machine_id, data: s.data, color: pal[i % pal.length] })) });
  }
  function toggleCmp(id, on) {
    if (on) { if (!state.compareIds.includes(id) && state.compareIds.length < 4) state.compareIds.push(id); }
    else state.compareIds = state.compareIds.filter(x => x !== id);
    renderObsCompare();
  }

  /* =================================================================
     3. RISK FORECAST
     ================================================================= */
  async function renderRiskForecast() {
    const [d, res] = await Promise.all([api('/api/dashboard'), api('/api/results')]);
    const t = d.thresholds;
    const rank = d.risk_ranking?.rankings || [];
    const globalImp = Object.entries(res.classification.feature_importance[res.classification.best_model] || {}).slice(0, 10).map(([k, v]) => ({ label: res.feature_labels[k] || k, value: v }));
    $('#viewContainer').innerHTML = `
      <div class="notice"><div><strong>Thresholds:</strong> Healthy &lt; ${(t.prob_warning*100).toFixed(0)}% | Warning ${(t.prob_warning*100).toFixed(0)}–${(t.prob_critical*100).toFixed(0)}% | Critical ≥ ${(t.prob_critical*100).toFixed(0)}% (24 operating-hour horizon). Probabilities indicate model-estimated risk, not certainty. <button class="btn btn-sm" style="margin-left:8px" onclick="App.openSettingsModal()">Edit Thresholds</button></div></div>
      <div class="grid-2">
        <div class="card"><div class="card-header"><div><h3 class="card-title">Failure-Risk Distribution</h3></div></div><div class="chart-box" id="rfDist"></div></div>
        <div class="card"><div class="card-header"><div><h3 class="card-title">Global Model Feature Importance (${esc(res.classification.best_model)})</h3><p class="card-desc">Global predictive importance (not necessarily physical cause)</p></div></div><div class="chart-box" id="rfImp"></div></div>
      </div>
      <div class="card">
        <div class="card-header"><div><h3 class="card-title">Prioritised Machine Risk Forecast</h3><p class="card-desc">${esc(d.risk_ranking?.formula_note || '')}</p></div></div>
        <div class="table-wrap"><table><thead><tr><th class="num">Rank</th><th>Machine</th><th>Risk Tier</th><th class="num">Score</th><th class="num">Fail Prob</th><th class="num">RUL</th><th>Main Risk Contributor</th><th>Recommended Action</th><th></th></tr></thead>
        <tbody>${rank.map(r => `<tr><td class="num"><strong>#${r.rank}</strong></td><td><strong>${esc(r.machine_id)}</strong></td><td>${badge(r.risk_category)}</td><td class="num"><strong>${r.risk_score}</strong>/100</td><td class="num">${r.failure_prob_pct}%</td><td class="num">${r.rul_hours} h</td><td>${esc(r.main_contributor)}</td><td style="font-size:11.6px;max-width:220px">${esc(r.recommended_action)}</td><td><button class="btn btn-sm btn-primary" onclick="App.navigate('observatory',{machineId:'${esc(r.machine_id)}',obsTab:'replay'})">Replay</button></td></tr>`).join('')}</tbody></table></div>
      </div>`;
    Charts.bars($('#rfDist'), d.risk_distribution.map(b => b.label), [{ name: 'Machines', data: d.risk_distribution.map(b => b.count), colors: ['#22C55E', '#4ADE80', '#F59E0B', '#FB923C', '#EF4444'] }], { height: 225 });
    Charts.horizontalBars($('#rfImp'), globalImp, { color: '#3B82F6' });
  }

  /* =================================================================
     4. LIFECYCLE INTELLIGENCE (Stages, Degradation, RUL, Timeline)
     ================================================================= */
  async function renderLifecycle() {
    const lc = await api('/api/lifecycle');
    state.machines = lc.machines || [];
    if (!state.selectedMachine && state.machines.length) state.selectedMachine = state.machines[0].machine_id;
    const tabs = [['stages', 'Degradation Stages & RUL'], ['features', 'Signal & FFT Analysis'], ['timeline', 'Failure Event Timeline']];
    $('#viewContainer').innerHTML = `
      <div class="toolbar">
        <div class="subtabs" style="margin-bottom:0">${tabs.map(([k, l]) => `<button class="subtab ${state.lcTab === k ? 'active' : ''}" onclick="App.switchLcTab('${k}')">${l}</button>`).join('')}</div>
        <div class="toolbar-spacer"></div>
        ${state.lcTab !== 'stages' ? `<div class="toolbar-group">Machine: <select onchange="App.selectLcMachine(this.value)">${state.machines.map(m => `<option value="${esc(m.machine_id)}" ${m.machine_id === state.selectedMachine ? 'selected' : ''}>${esc(m.machine_label)}</option>`).join('')}</select></div>` : ''}
      </div>
      <div id="lcBody"><div class="loading-state"><div class="spinner"></div></div></div>`;

    if (state.lcTab === 'stages') {
      $('#lcBody').innerHTML = `
        <div class="notice"><div><strong>Methodology:</strong> ${esc(lc.methodology)}</div></div>
        <div class="grid-1-2">
          <div class="card"><div class="card-header"><div><h3 class="card-title">Fleet Degradation Stages</h3></div></div><div class="chart-box" id="lcStageBars"></div></div>
          <div class="card"><div class="card-header"><div><h3 class="card-title">Estimated RUL (Separate Regression Model)</h3><p class="card-desc">Operating hours remaining with 80% uncertainty intervals &amp; EOL estimate</p></div></div>
            <div class="table-wrap"><table><thead><tr><th>Bearing</th><th>Stage</th><th class="num">Est. RUL</th><th class="num">80% CI</th><th class="num">HI</th><th>Est. EOL</th></tr></thead>
            <tbody>${lc.machines.map(m => `<tr><td><strong>${esc(m.machine_id)}</strong></td><td>${badge(m.degradation_stage === 'Near failure' || m.degradation_stage === 'Severe degradation' ? 'Critical' : m.degradation_stage === 'Healthy' ? 'Healthy' : 'Warning')} <span style="font-size:11.5px">${esc(m.degradation_stage)}</span></td><td class="num"><strong>${m.rul_hours} h</strong></td><td class="num mono">${m.rul_low}–${m.rul_high} h</td><td class="num">${m.health_index}</td><td class="mono" style="font-size:11px">${esc(m.eol_estimate || '—')}</td></tr>`).join('')}</tbody></table></div>
          </div>
        </div>`;
      Charts.bars($('#lcStageBars'), lc.stage_counts.map(x => x.stage.replace(' degradation', '')), [{ name: 'Machines', data: lc.stage_counts.map(x => x.count), colors: ['#22C55E', '#4ADE80', '#F59E0B', '#FB923C', '#EF4444'] }], { height: 245 });
    } else if (state.lcTab === 'features') {
      const data = await api(`/api/machine/${encodeURIComponent(state.selectedMachine)}`);
      const s = data.series;
      $('#lcBody').innerHTML = `
        <div class="grid-2">
          <div class="card"><h3 class="card-title">Statistical Features (Crest / Kurtosis / Skew)</h3><div class="chart-box" id="lcStat"></div></div>
          <div class="card"><h3 class="card-title">${data.capabilities.has_fft ? 'Bearing Fault-Frequency Envelope (20 kHz)' : 'RMS Std Dev'}</h3><div class="chart-box" id="lcFft"></div></div>
        </div>
        <div class="card"><h3 class="card-title">Baseline vs Current Degradation Table</h3>
          <div class="table-wrap"><table><thead><tr><th>Metric</th><th class="num">Baseline</th><th class="num">Current</th><th class="num">Δ%</th></tr></thead>
          <tbody>${data.comparison.map(c => `<tr><td><strong>${esc(c.metric)}</strong></td><td class="num mono">${c.baseline} ${esc(c.unit)}</td><td class="num mono"><strong>${c.current} ${esc(c.unit)}</strong></td><td class="num">${c.change_pct !== null ? (c.change_pct > 0 ? '+' : '') + c.change_pct + '%' : '—'}</td></tr>`).join('')}</tbody></table></div>
        </div>`;
      Charts.line($('#lcStat'), { labels: s.timestamps, height: 225, series: [{ name: 'Crest', data: s.crest_factor, color: '#3B82F6' }, { name: 'Kurtosis', data: s.kurtosis, color: '#EF4444' }, { name: 'Skew', data: s.skewness, color: '#22C55E' }] });
      Charts.line($('#lcFft'), data.capabilities.has_fft ? { labels: s.timestamps, clampZero: true, height: 225, series: [{ name: 'BPFO', data: s.bpfo_amp, color: '#EF4444' }, { name: 'BPFI', data: s.bpfi_amp, color: '#3B82F6' }, { name: 'BSF', data: s.bsf_amp, color: '#F59E0B' }] } : { labels: s.timestamps, clampZero: true, height: 225, series: [{ name: 'Std Dev', data: s.std, color: '#3B82F6' }] });
    } else {
      const q = state.timelineFilter !== 'All' ? `?category=${encodeURIComponent(state.timelineFilter)}` : '';
      const tl = await api(`/api/machine/${encodeURIComponent(state.selectedMachine)}/timeline${q}`);
      const cats = ['All', 'Failure Event', 'Risk Shift', 'RUL Milestone', 'Abnormality', 'Alert', 'Inspection', 'Maintenance'];
      $('#lcBody').innerHTML = `
        <div class="card"><div class="card-header"><div><h3 class="card-title">Failure &amp; Lifecycle Event Timeline (${esc(state.selectedMachine)})</h3><p class="card-desc">Distinguishes Actual Recorded events vs Model-Inferred milestones</p></div>
        <select onchange="App.setTlFilter(this.value)">${cats.map(c => `<option ${state.timelineFilter === c ? 'selected' : ''}>${c}</option>`).join('')}</select></div>
        <div class="timeline-list">${tl.events.map(e => `<div class="timeline-item"><span class="timeline-dot ${esc(e.severity)}"></span><div class="timeline-meta">${esc(e.timestamp)} • ${badge(e.severity)} • <span class="badge badge-blue">${esc(e.category)}</span> ${e.source_kind ? `<span class="badge badge-neutral">${esc(e.source_kind)}</span>` : ''}</div><div class="timeline-title">${esc(e.title)}</div><div class="timeline-desc">${esc(e.description)}</div></div>`).join('') || '<p style="color:#94A3B8">No events for this filter.</p>'}</div></div>`;
    }
  }
  function switchLcTab(t) { state.lcTab = t; renderLifecycle(); }
  function selectLcMachine(m) { state.selectedMachine = m; renderLifecycle(); }
  function setTlFilter(v) { state.timelineFilter = v; renderLifecycle(); }

  /* =================================================================
     5. MAINTENANCE OPERATIONS
     ================================================================= */
  async function renderMaintenance() {
    const q = new URLSearchParams();
    if (state.inspFilter.status) q.set('status', state.inspFilter.status);
    if (state.inspFilter.priority) q.set('priority', state.inspFilter.priority);
    if (state.inspFilter.search) q.set('search', state.inspFilter.search);
    const [res, ml, cost] = await Promise.all([api('/api/inspections?' + q.toString()), api('/api/machines'), api('/api/cost-analysis')]);
    state.inspections = res.inspections; state.machines = ml.machines;
    const c = res.counts;
    const statuses = ['Pending', 'Scheduled', 'In Progress', 'Completed', 'Overdue'];
    const cur = esc(cost.settings.currency);

    $('#viewContainer').innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card slate"><div class="kpi-label">Total</div><div class="kpi-value">${c.total}</div></div>
        <div class="kpi-card red"><div class="kpi-label">Critical / Overdue</div><div class="kpi-value">${c.critical} / ${c.overdue || 0}</div></div>
        <div class="kpi-card amber"><div class="kpi-label">Pending / Active</div><div class="kpi-value">${c.pending + (c.in_progress || 0)}</div></div>
        <div class="kpi-card"><div class="kpi-label">Scheduled</div><div class="kpi-value">${c.scheduled}</div></div>
        <div class="kpi-card green"><div class="kpi-label">Completed</div><div class="kpi-value">${c.completed}</div></div>
      </div>

      <div class="card mb-18">
        <div class="card-header"><div><h3 class="card-title">Maintenance Cost Analysis</h3><p class="card-desc">${esc(cost.disclaimer)}</p></div><button class="btn btn-sm" onclick="App.openCostModal()">Configure Assumptions</button></div>
        <div class="kpi-grid" style="margin-bottom:0">
          <div class="kpi-card amber"><div class="kpi-label">Preventive Total</div><div class="kpi-value" style="font-size:20px">${cost.preventive.total_cost.toLocaleString()} ${cur}</div></div>
          <div class="kpi-card red"><div class="kpi-label">Expected Corrective</div><div class="kpi-value" style="font-size:20px">${cost.corrective.total_cost.toLocaleString()} ${cur}</div></div>
          <div class="kpi-card green"><div class="kpi-label">Illustrative Delta</div><div class="kpi-value" style="font-size:20px">${cost.potential_savings_est >= 0 ? '+' : ''}${cost.potential_savings_est.toLocaleString()} ${cur}</div></div>
        </div>
      </div>

      <div class="toolbar">
        <input type="text" placeholder="Search machine, technician, notes…" value="${esc(state.inspFilter.search)}" style="min-width:220px" oninput="App.debInsp(this.value)">
        <select onchange="App.filtInsp('status',this.value)"><option value="">All Statuses</option>${statuses.map(s => `<option ${state.inspFilter.status === s ? 'selected' : ''}>${s}</option>`).join('')}</select>
        <select onchange="App.filtInsp('priority',this.value)"><option value="">All Priorities</option>${['Critical', 'High', 'Medium', 'Low'].map(p => `<option ${state.inspFilter.priority === p ? 'selected' : ''}>${p}</option>`).join('')}</select>
        <div class="toolbar-spacer"></div>
        <a class="btn btn-sm" href="/api/reports/maintenance.pdf">PDF</a>
        <a class="btn btn-sm" href="/api/reports/inspections.csv">CSV</a>
        <button class="btn" onclick="App.openMaintModal()">Log Maintenance</button>
        <button class="btn btn-primary" onclick="App.openInspModal(null)">+ Add Inspection</button>
      </div>

      <div class="card mb-18">
        <div class="table-wrap"><table><thead><tr><th>Machine</th><th>Priority</th><th>Status</th><th class="num">Risk</th><th class="num">RUL</th><th>Technician</th><th>Target Date</th><th>Notes</th><th>Actions</th></tr></thead>
        <tbody>${res.inspections.map(i => `<tr><td><strong>${esc(i.machine_id)}</strong></td><td>${badge(i.priority)}</td><td><select onchange="App.quickInspStatus(${i.id},this.value)" style="padding:3px 6px;font-size:11.6px">${statuses.map(s => `<option ${i.status === s ? 'selected' : ''}>${s}</option>`).join('')}</select></td><td class="num">${i.risk_score !== null ? (i.risk_score*100).toFixed(1)+'%' : '—'}</td><td class="num">${i.rul_hours ?? '—'} h</td><td>${esc(i.technician)}</td><td class="mono">${esc(i.scheduled_date || i.suggested_date || '—')}</td><td style="max-width:200px;font-size:11.6px">${esc(i.notes || i.recommended_action || '')}</td><td style="white-space:nowrap"><button class="btn btn-sm" onclick="App.openInspModal(${i.id})">Edit</button> <button class="btn btn-sm btn-danger" onclick="App.delInsp(${i.id})">Del</button></td></tr>`).join('') || '<tr><td colspan="9" style="text-align:center;color:#94A3B8;padding:20px">No matching inspections.</td></tr>'}</tbody></table></div>
      </div>

      <div class="grid-2">
        <div class="card"><div class="card-header"><div><h3 class="card-title">Maintenance History</h3></div></div>
          <div class="table-wrap"><table><thead><tr><th>Time</th><th>Machine</th><th>Type</th><th>By</th><th class="num">Cost</th></tr></thead><tbody>${res.maintenance_history.map(m => `<tr><td class="mono">${esc(m.performed_at)}</td><td><strong>${esc(m.machine_id)}</strong></td><td>${esc(m.action_type)}</td><td>${esc(m.performed_by)}</td><td class="num">${(m.cost || 0).toFixed(2)}</td></tr>`).join('') || '<tr><td colspan="5" style="text-align:center;color:#94A3B8">None logged.</td></tr>'}</tbody></table></div>
        </div>
        <div class="card"><div class="card-header"><div><h3 class="card-title">Human Override Audit Log</h3></div></div>
          <div class="toolbar"><select id="ovM">${state.machines.map(m => `<option>${esc(m.machine_id)}</option>`).join('')}</select><select id="ovD"><option>Accept</option><option>Inspect anyway</option><option>Dismiss</option></select><input id="ovR" placeholder="Reason…" style="flex:1"><button class="btn btn-primary btn-sm" onclick="App.submitOv()">Record</button></div>
          <div class="table-wrap"><table><thead><tr><th>Time</th><th>Machine</th><th>Decision</th><th>Reason</th></tr></thead><tbody>${res.audit_log.map(a => `<tr><td class="mono">${esc(a.recorded_at)}</td><td><strong>${esc(a.machine_id)}</strong></td><td>${badge('Neutral').replace('Neutral', esc(a.decision))}</td><td>${esc(a.reason)}</td></tr>`).join('') || '<tr><td colspan="4" style="text-align:center;color:#94A3B8">None yet.</td></tr>'}</tbody></table></div>
        </div>
      </div>`;
  }
  let _di = null;
  function debInsp(v) { clearTimeout(_di); _di = setTimeout(() => { state.inspFilter.search = v; renderMaintenance(); }, 250); }
  function filtInsp(k, v) { state.inspFilter[k] = v; renderMaintenance(); }
  function openInspModal(id) {
    const ex = id ? state.inspections.find(x => x.id === id) : null;
    const sts = ['Pending', 'Scheduled', 'In Progress', 'Completed', 'Overdue'];
    openModal(ex ? `Edit Inspection #${id}` : 'New Inspection', `
      <form onsubmit="App.saveInsp(event,${id || 'null'})"><div class="form-grid">
        <div class="form-field"><label>Machine</label><select name="machine_id" ${ex ? 'disabled' : ''}>${state.machines.map(m => `<option value="${esc(m.machine_id)}" ${ex && ex.machine_id === m.machine_id ? 'selected' : ''}>${esc(m.machine_label)}</option>`).join('')}</select></div>
        <div class="form-field"><label>Priority</label><select name="priority">${['Critical', 'High', 'Medium', 'Low'].map(p => `<option ${ex && ex.priority === p ? 'selected' : ''}>${p}</option>`).join('')}</select></div>
        <div class="form-field"><label>Status</label><select name="status">${sts.map(s => `<option ${ex && ex.status === s ? 'selected' : ''}>${s}</option>`).join('')}</select></div>
        <div class="form-field"><label>Technician</label><input name="technician" value="${esc(ex?.technician || 'Unassigned')}" required></div>
        <div class="form-field"><label>Suggested Date</label><input type="date" name="suggested_date" value="${esc(ex?.suggested_date || '')}"></div>
        <div class="form-field"><label>Scheduled Date</label><input type="date" name="scheduled_date" value="${esc(ex?.scheduled_date || '')}"></div>
        <div class="form-field full"><label>Notes</label><textarea name="notes">${esc(ex?.notes || '')}</textarea></div>
        <div class="form-field full"><label style="display:flex;align-items:center;gap:8px"><input type="checkbox" name="reset_baseline"> Maintenance reset on completion</label></div>
      </div><div class="modal-actions"><button type="button" class="btn" onclick="App.closeModal()">Cancel</button><button type="submit" class="btn btn-primary">Save</button></div></form>`);
  }
  async function saveInsp(evt, id) {
    evt.preventDefault(); const fd = new FormData(evt.target);
    const body = { machine_id: fd.get('machine_id'), priority: fd.get('priority'), status: fd.get('status'), technician: fd.get('technician'), suggested_date: fd.get('suggested_date') || null, scheduled_date: fd.get('scheduled_date') || null, notes: fd.get('notes'), reset_baseline: fd.get('reset_baseline') === 'on' };
    try { await api(id ? `/api/inspections/${id}` : '/api/inspections', { method: id ? 'PUT' : 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }); closeModal(); toast('Saved.', 'ok'); renderMaintenance(); } catch (e) { toast(e.message, 'err'); }
  }
  async function quickInspStatus(id, status) { await api(`/api/inspections/${id}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ status }) }); toast(`Status: ${status}`, 'ok'); renderMaintenance(); }
  async function delInsp(id) { if (!confirm('Delete inspection?')) return; await api(`/api/inspections/${id}`, { method: 'DELETE' }); renderMaintenance(); }
  function openMaintModal() {
    openModal('Log Maintenance Record', `<form onsubmit="App.saveMaint(event)"><div class="form-grid">
      <div class="form-field"><label>Machine</label><select name="machine_id">${state.machines.map(m => `<option>${esc(m.machine_id)}</option>`).join('')}</select></div>
      <div class="form-field"><label>Action</label><select name="action_type"><option>Bearing Replacement</option><option>Lubrication</option><option>Calibration</option><option>Inspection</option><option>Reset</option></select></div>
      <div class="form-field"><label>Performed By</label><input name="performed_by" value="Technician" required></div>
      <div class="form-field"><label>Cost</label><input type="number" step="0.01" min="0" name="cost" value="0"></div>
      <div class="form-field full"><label>Notes</label><textarea name="notes"></textarea></div>
      <div class="form-field full"><label style="display:flex;align-items:center;gap:8px"><input type="checkbox" name="reset_baseline" checked> Acknowledge open alerts (baseline reset)</label></div>
    </div><div class="modal-actions"><button type="button" class="btn" onclick="App.closeModal()">Cancel</button><button type="submit" class="btn btn-primary">Record</button></div></form>`);
  }
  async function saveMaint(evt) { evt.preventDefault(); const fd = new FormData(evt.target); await api('/api/maintenance', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ machine_id: fd.get('machine_id'), action_type: fd.get('action_type'), performed_by: fd.get('performed_by'), cost: Number(fd.get('cost') || 0), notes: fd.get('notes'), reset_baseline: fd.get('reset_baseline') === 'on' }) }); closeModal(); toast('Logged.', 'ok'); renderMaintenance(); }
  async function submitOv() { const r = $('#ovR')?.value.trim(); if (!r) return toast('Reason required', 'warn'); await api('/api/log', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ machine: $('#ovM').value, decision: $('#ovD').value, reason: r }) }); toast('Logged.', 'ok'); renderMaintenance(); }
  async function openCostModal() {
    const c = await api('/api/cost-analysis'); const s = c.settings;
    openModal('Maintenance Cost Assumptions', `<form onsubmit="App.saveCost(event)"><div class="form-grid">
      <div class="form-field"><label>Currency</label><input name="currency" value="${esc(s.currency)}"></div>
      <div class="form-field"><label>Inspection Cost</label><input type="number" step="0.01" min="0" name="inspection_cost" value="${s.inspection_cost}"></div>
      <div class="form-field"><label>Preventive Cost</label><input type="number" step="0.01" min="0" name="preventive_cost" value="${s.preventive_cost}"></div>
      <div class="form-field"><label>Emergency Repair</label><input type="number" step="0.01" min="0" name="emergency_repair_cost" value="${s.emergency_repair_cost}"></div>
      <div class="form-field"><label>Downtime / hr</label><input type="number" step="0.01" min="0" name="downtime_cost_per_hour" value="${s.downtime_cost_per_hour}"></div>
      <div class="form-field"><label>Planned DT (h)</label><input type="number" step="0.1" min="0" name="planned_downtime_hours" value="${s.planned_downtime_hours}"></div>
      <div class="form-field full"><label>Emergency DT (h)</label><input type="number" step="0.1" min="0" name="emergency_downtime_hours" value="${s.emergency_downtime_hours}"></div>
    </div><div class="modal-actions"><button type="button" class="btn" onclick="App.closeModal()">Cancel</button><button type="submit" class="btn btn-primary">Save</button></div></form>`);
  }
  async function saveCost(evt) { evt.preventDefault(); await api('/api/cost-settings', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.fromEntries(new FormData(evt.target).entries())) }); closeModal(); toast('Saved.', 'ok'); navigate(state.section); }

  /* =================================================================
     6. SCENARIO LAB (What-If + Save / Rename / Delete)
     ================================================================= */
  async function renderScenarioLab() {
    const [ml, sc] = await Promise.all([api('/api/machines'), api('/api/scenarios')]);
    state.machines = ml.machines || [];
    if (!state.selectedMachine && state.machines.length) state.selectedMachine = state.machines[0].machine_id;
    const res = state.whatIfResult;
    $('#viewContainer').innerHTML = `
      <div class="notice warn"><div><strong>Scenario Simulation Disclaimer:</strong> Outputs reflect simplified perturbation sensitivity of the trained models on a cloned row. Original dataset records are never altered.</div></div>
      <div class="grid-1-2">
        <div class="card">
          <div class="card-header"><div><h3 class="card-title">Scenario Controls</h3></div></div>
          <form onsubmit="App.runLabSim(event)">
            <div class="form-field"><label>Target Bearing</label><select id="slMach" onchange="App.state.selectedMachine=this.value">${state.machines.map(m => `<option value="${esc(m.machine_id)}" ${m.machine_id === state.selectedMachine ? 'selected' : ''}>${esc(m.machine_label)}</option>`).join('')}</select></div>
            <div class="form-field"><label>Scenario Name</label><input id="slName" value="Load & vibration test"></div>
            <div class="slider-field"><label>Inspection Delay <strong id="slDV">24 h</strong></label><input type="range" id="slD" min="0" max="120" step="4" value="24" oninput="$('#slDV').textContent=this.value+' h'"></div>
            <div class="slider-field"><label>Vibration RMS Δ <strong id="slVV">+25%</strong></label><input type="range" id="slV" min="-30" max="150" step="5" value="25" oninput="$('#slVV').textContent=(this.value>=0?'+':'')+this.value+'%'"></div>
            <div class="slider-field"><label>Radial Load Δ <strong id="slLV">+10%</strong></label><input type="range" id="slL" min="-30" max="60" step="5" value="10" oninput="$('#slLV').textContent=(this.value>=0?'+':'')+this.value+'%'"></div>
            <div class="form-field"><label style="display:flex;align-items:center;gap:8px"><input type="checkbox" id="slPM"> Simulate Preventive Maintenance Now</label></div>
            <button type="submit" class="btn btn-primary" style="width:100%">Run &amp; Save Scenario</button>
          </form>
        </div>
        <div class="card">
          <div class="card-header"><div><h3 class="card-title">Baseline vs Simulated Output</h3><p class="card-desc">${res ? esc(res.summary) : 'Run a scenario to compare metrics'}</p></div></div>
          ${res ? `<div class="kpi-grid">
            <div class="kpi-card red"><div class="kpi-label">Failure Prob</div><div class="kpi-value" style="font-size:20px">${res.baseline.failure_prob_pct}% → ${res.simulated.failure_prob_pct}%</div></div>
            <div class="kpi-card"><div class="kpi-label">RUL Impact</div><div class="kpi-value" style="font-size:20px">${res.baseline.rul_hours}h → ${res.simulated.rul_hours}h</div></div>
            <div class="kpi-card green"><div class="kpi-label">Health Index</div><div class="kpi-value" style="font-size:20px">${res.baseline.health_index} → ${res.simulated.health_index}</div></div>
          </div><div class="chart-box" id="slChart"></div>` : `<div class="empty-state" style="padding:36px">Configure inputs on the left and click <strong>Run &amp; Save Scenario</strong>.</div>`}
        </div>
      </div>
      <div class="card">
        <div class="card-header"><div><h3 class="card-title">Saved Scenario History</h3></div></div>
        <div class="table-wrap"><table><thead><tr><th>Name</th><th>Bearing</th><th>Parameters</th><th class="num">Prob Δ</th><th class="num">RUL Δ</th><th>Actions</th></tr></thead>
        <tbody>${(sc.scenarios || []).map(x => `<tr><td><strong>${esc(x.scenario_name)}</strong></td><td>${esc(x.machine_id)}</td><td class="mono" style="font-size:11px">D:${x.parameters.delay_hours}h V:${x.parameters.vibration_change_pct}% L:${x.parameters.load_change_pct}%</td><td class="num">${x.baseline.failure_prob_pct}% → ${x.simulated.failure_prob_pct}%</td><td class="num">${x.baseline.rul_hours}h → ${x.simulated.rul_hours}h</td><td style="white-space:nowrap"><button class="btn btn-sm" onclick="App.renameSc(${x.id},'${esc(x.scenario_name)}')">Rename</button> <button class="btn btn-sm btn-danger" onclick="App.delSc(${x.id})">Delete</button></td></tr>`).join('') || '<tr><td colspan="6" style="text-align:center;color:#94A3B8">No saved scenarios yet.</td></tr>'}</tbody></table></div>
      </div>`;
    if (res) {
      Charts.bars($('#slChart'), ['Fail Prob %', 'Est. RUL (h)', 'Health Index'], [
        { name: 'Baseline', data: [res.baseline.failure_prob_pct, res.baseline.rul_hours, res.baseline.health_index], color: '#3B82F6' },
        { name: 'Simulated', data: [res.simulated.failure_prob_pct, res.simulated.rul_hours, res.simulated.health_index], color: '#F59E0B' },
      ], { yMax: 125, height: 225 });
    }
  }
  async function runLabSim(evt) {
    evt.preventDefault();
    const mid = $('#slMach').value; state.selectedMachine = mid;
    state.whatIfResult = await api(`/api/machine/${encodeURIComponent(mid)}/what-if`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scenario_name: $('#slName').value, delay_hours: Number($('#slD').value), vibration_change_pct: Number($('#slV').value), load_change_pct: Number($('#slL').value), perform_maintenance: $('#slPM').checked, save: true }),
    });
    toast('Scenario saved.', 'ok'); renderScenarioLab();
  }
  async function renameSc(id, oldName) {
    const n = prompt('Rename scenario:', oldName); if (!n || !n.trim()) return;
    await api(`/api/scenarios/${id}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ scenario_name: n.trim() }) });
    renderScenarioLab();
  }
  async function delSc(id) { if (!confirm('Delete scenario?')) return; await api(`/api/scenarios/${id}`, { method: 'DELETE' }); renderScenarioLab(); }

  /* =================================================================
     7. DATA & MODEL STUDIO (Upload | Models | Drift | Versions)
     ================================================================= */
  let _pickedFile = null;
  async function renderStudio() {
    const tabs = [['upload', 'Dataset Upload & Registry'], ['models', 'Model Evaluation'], ['drift', 'Model Drift (PSI)'], ['versions', 'Model Versions & History']];
    $('#viewContainer').innerHTML = `
      <div class="subtabs">${tabs.map(([k, l]) => `<button class="subtab ${state.studioTab === k ? 'active' : ''}" onclick="App.switchStudioTab('${k}')">${l}</button>`).join('')}</div>
      <div id="studioBody"><div class="loading-state"><div class="spinner"></div></div></div>`;

    if (state.studioTab === 'upload') {
      const ds = await api('/api/datasets');
      $('#studioBody').innerHTML = `
        <div class="grid-2">
          <div class="card"><div class="card-header"><div><h3 class="card-title">Upload CSV / TSV / TXT</h3><p class="card-desc">Max ${ds.max_upload_mb} MB • Strictly validated before processing</p></div></div>
            <div class="dropzone" id="dz" onclick="$('#fi').click()"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg><div class="dropzone-title">Drag &amp; drop or click to choose file</div><div class="dropzone-sub" id="fpn">No file selected</div><input type="file" id="fi" accept=".csv,.tsv,.txt" hidden onchange="App.onFilePicked(this.files[0])"></div>
            <div class="toolbar mt-16" style="margin-bottom:0"><button class="btn btn-primary" onclick="App.validateFile()">Validate &amp; Preview</button><button class="btn" onclick="App.clearFile()">Clear</button><div class="toolbar-spacer"></div><a class="btn btn-sm" href="/api/reports/dataset-quality.csv">Quality CSV</a></div>
          </div>
          <div class="card"><h3 class="card-title">Supported Schemas</h3><ul class="clean-list mt-12"><li><strong>IMS Features CSV:</strong> <span class="mono">timestamp, machine_id, rms, kurtosis, peak_to_peak</span></li><li><strong>Vibration CSV:</strong> <span class="mono">timestamp, machine_id, rms</span> (or <span class="mono">vibration</span>)</li><li><strong>Legacy PdM CSV:</strong> <span class="mono">datetime, machineID, volt, rotate, pressure, vibration</span></li></ul></div>
        </div>
        <div id="valBox" class="mt-16"></div>
        <div class="card mt-16"><h3 class="card-title">Registered Datasets</h3><div class="table-wrap mt-12"><table><thead><tr><th>Name</th><th>Schema</th><th class="num">Rows</th><th class="num">Machines</th><th>Action</th></tr></thead><tbody>${ds.datasets.map(d => `<tr><td><strong>${esc(d.name)}</strong> ${d.is_active ? badge('Healthy').replace('Healthy', 'Active') : ''}</td><td>${esc(d.schema_type)}</td><td class="num">${d.row_count.toLocaleString()}</td><td class="num">${d.machine_count}</td><td>${d.is_active ? 'Loaded' : `<button class="btn btn-sm btn-primary" onclick="App.activateDs(${d.id})">Activate</button>`}</td></tr>`).join('')}</tbody></table></div></div>`;
      const dz = $('#dz'); dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); }); dz.addEventListener('dragleave', () => dz.classList.remove('drag')); dz.addEventListener('drop', e => { e.preventDefault(); dz.classList.remove('drag'); if (e.dataTransfer.files[0]) onFilePicked(e.dataTransfer.files[0]); });
    } else if (state.studioTab === 'models') {
      const r = await api('/api/results');
      const isClf = state.modelSubTab === 'classification';
      const models = isClf ? r.classification.models : r.rul_regression.models;
      const sel = models.find(m => m.model === state.selectedModelName) || models[0];
      state.selectedModelName = sel.model;
      $('#studioBody').innerHTML = `
        <div class="toolbar"><div class="subtabs" style="margin-bottom:0"><button class="subtab ${isClf ? 'active' : ''}" onclick="App.state.modelSubTab='classification';App.renderStudio()">Classification</button><button class="subtab ${!isClf ? 'active' : ''}" onclick="App.state.modelSubTab='rul';App.renderStudio()">RUL Regression</button></div><div class="toolbar-spacer"></div><a class="btn btn-sm" href="/api/reports/models.pdf">PDF Report</a></div>
        <div class="card mb-18"><table><thead>${isClf ? '<tr><th>Model</th><th class="num">Test2 F1</th><th class="num">LOEO Acc</th><th class="num">Prec</th><th class="num">Rec</th><th class="num">F1</th><th class="num">ROC</th><th class="num">PR-AUC</th><th class="num">FA</th></tr>' : '<tr><th>Model</th><th class="num">Train MAE</th><th class="num">Val MAE</th><th class="num">Test MAE</th><th class="num">LOBO MAE</th><th class="num">RMSE</th><th class="num">R²</th></tr>'}</thead>
        <tbody>${models.map(m => isClf ? `<tr><td><strong>${esc(m.model)}</strong> ${m.model === r.classification.best_model ? badge('Healthy') : ''}</td><td class="num">${(m.test.f1*100).toFixed(1)}%</td><td class="num">${(m.loeo_cv.accuracy*100).toFixed(1)}%</td><td class="num">${(m.loeo_cv.precision*100).toFixed(1)}%</td><td class="num">${(m.loeo_cv.recall*100).toFixed(1)}%</td><td class="num"><strong>${(m.loeo_cv.f1*100).toFixed(1)}%</strong></td><td class="num">${m.loeo_cv.roc_auc}</td><td class="num">${m.loeo_cv.pr_auc}</td><td class="num">${m.loeo_cv.false_alarms}</td></tr>` : `<tr><td><strong>${esc(m.model)}</strong> ${m.model === r.rul_regression.best_model ? badge('Healthy') : ''}</td><td class="num">${m.train.mae}h</td><td class="num">${m.val.mae}h</td><td class="num">${m.test.mae}h</td><td class="num"><strong>${m.lobo_cv.mae}h</strong></td><td class="num">${m.lobo_cv.rmse}h</td><td class="num">${m.lobo_cv.r2}</td></tr>`).join('')}</tbody></table></div>
        <div class="grid-2"><div class="card"><h3 class="card-title">${isClf ? 'ROC Curve (LOEO CV)' : 'Actual vs Predicted RUL'}</h3><div class="chart-box" id="stC1"></div></div><div class="card"><h3 class="card-title">Top Feature Importance (${esc(sel.model)})</h3><div class="chart-box" id="stC2"></div></div></div>`;
      if (isClf) {
        Charts.curve($('#stC1'), [{ points: r.classification.curves[sel.model]?.loeo_roc || [], color: '#3B82F6' }], { diagonal: true, xLabel: 'FPR', height: 225 });
        Charts.horizontalBars($('#stC2'), Object.entries(r.classification.feature_importance[sel.model] || {}).slice(0, 10).map(([k, v]) => ({ label: r.feature_labels[k] || k, value: v })), { color: '#3B82F6' });
      } else {
        Charts.scatter($('#stC1'), r.rul_regression.scatter[sel.model] || [], { maxVal: r.dataset.rul_cap_hours, height: 255 });
        Charts.horizontalBars($('#stC2'), Object.entries(r.rul_regression.feature_importance[sel.model] || {}).slice(0, 10).map(([k, v]) => ({ label: r.feature_labels[k] || k, value: v })), { color: '#22C55E' });
      }
    } else if (state.studioTab === 'drift') {
      const dr = await api('/api/drift');
      $('#studioBody').innerHTML = `
        <div class="notice warn"><div>${esc(dr.distinction_note)}</div></div>
        <div class="kpi-grid"><div class="kpi-card"><div class="kpi-label">Overall PSI</div><div class="kpi-value">${dr.overall_psi}</div></div><div class="kpi-card amber"><div class="kpi-label">Severity</div><div class="kpi-value" style="font-size:20px">${badge(dr.severity)}</div></div><div class="kpi-card"><div class="kpi-label">Shifted Features</div><div class="kpi-value">${dr.drifted_features_count}</div></div><div class="kpi-card slate"><div class="kpi-label">Missing Δ</div><div class="kpi-value">${dr.missing_rate_delta_pct}%</div></div></div>
        <div class="card mb-18"><div class="card-header"><div><h3 class="card-title">PSI Drift by Feature</h3><p class="card-desc">${esc(dr.recommendation)}</p></div><button class="btn btn-sm btn-primary" onclick="App.saveDrift()">Record Snapshot</button></div><div class="chart-box" id="drPsi"></div></div>`;
      const items = (dr.features || []).filter(f => f.psi !== null).map(f => ({ label: f.label, value: f.psi, color: f.psi >= 0.25 ? '#EF4444' : f.psi >= 0.1 ? '#F59E0B' : '#22C55E' }));
      Charts.horizontalBars($('#drPsi'), items, { rawValue: true, tipLabel: 'PSI', maxVal: Math.max(0.35, ...items.map(x => x.value)) });
    } else {
      const r = await api('/api/results');
      $('#studioBody').innerHTML = `
        <div class="card mb-18"><h3 class="card-title">Active Model Versions</h3><div class="table-wrap mt-12"><table><thead><tr><th>Version</th><th>Role</th><th>Algorithm</th><th>Dataset</th><th>Trained</th><th>Status</th></tr></thead><tbody>${(r.model_versions || []).map(v => `<tr><td class="mono">${esc(v.version)}</td><td><strong>${esc(v.role)}</strong></td><td>${esc(v.algorithm)}</td><td>${esc(v.dataset)}</td><td class="mono">${esc(v.trained_at)}</td><td>${badge('Healthy').replace('Healthy', esc(v.status))}</td></tr>`).join('')}</tbody></table></div></div>
        <div class="card"><h3 class="card-title">Training History</h3><div class="table-wrap mt-12"><table><thead><tr><th>Type</th><th>Model</th><th>Metric</th><th class="num">Value</th><th class="num">Rows</th><th>Trained</th></tr></thead><tbody>${(r.training_history || []).map(h => `<tr><td><strong>${esc(h.model_type)}</strong></td><td>${esc(h.selected_model)}</td><td>${esc(h.primary_metric_name)}</td><td class="num mono">${h.primary_metric_value}</td><td class="num">${h.dataset_rows}</td><td class="mono">${esc(h.trained_at)}</td></tr>`).join('')}</tbody></table></div></div>`;
    }
  }
  function switchStudioTab(t) { state.studioTab = t; renderStudio(); }
  function onFilePicked(f) { _pickedFile = f || null; $('#fpn').textContent = f ? `${f.name} (${(f.size/1024).toFixed(1)} KB)` : 'No file selected'; }
  function clearFile() { _pickedFile = null; state.stagedUpload = null; if ($('#fi')) $('#fi').value = ''; if ($('#valBox')) $('#valBox').innerHTML = ''; }
  async function validateFile() {
    if (!_pickedFile) return toast('Pick a CSV first.', 'warn');
    const fd = new FormData(); fd.append('file', _pickedFile);
    try {
      const rep = await api('/api/upload/validate', { method: 'POST', body: fd });
      state.stagedUpload = rep;
      $('#valBox').innerHTML = `<div class="card"><div class="notice ok"><div><strong>Valid (${esc(rep.schema_type)})</strong> — ${rep.row_count} rows, ${rep.column_count} cols, ${rep.missing_values_total} missing, ${rep.duplicate_rows} duplicates, ${rep.invalid_timestamps} bad timestamps.</div></div><div class="toolbar"><input id="upName" value="${esc(rep.filename.replace(/\.[^.]+$/, ''))}"><button class="btn btn-primary" onclick="App.commitUpload()">Confirm &amp; Process</button></div></div>`;
    } catch (e) { $('#valBox').innerHTML = `<div class="card"><div class="notice err"><div><strong>Validation Failed:</strong> ${esc(e.message)}</div></div></div>`; }
  }
  async function commitUpload() {
    if (!state.stagedUpload?.token) return;
    const res = await api('/api/upload/process', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ token: state.stagedUpload.token, name: $('#upName')?.value || '' }) });
    toast(res.message, 'ok'); refreshStatusAndBadge(); loadAssistantSuggestions(); navigate('command');
  }
  async function activateDs(id) { await api(`/api/datasets/activate/${id}`, { method: 'POST' }); toast('Dataset activated.', 'ok'); refreshStatusAndBadge(); loadAssistantSuggestions(); navigate('command'); }
  async function saveDrift() { await api('/api/drift?record=true'); toast('Drift snapshot saved.', 'ok'); renderStudio(); }

  /* =================================================================
     8. INSIGHTS & REPORTS
     ================================================================= */
  async function renderReports() {
    const ins = await api('/api/insights');
    const wh = ins.workshop_health, mt = ins.maintenance;
    $('#viewContainer').innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card slate"><div class="kpi-label">Fleet Health Avg</div><div class="kpi-value">${wh.avg_health_index ?? '—'}</div></div>
        <div class="kpi-card red"><div class="kpi-label">Critical Units</div><div class="kpi-value">${wh.critical}</div></div>
        <div class="kpi-card green"><div class="kpi-label">Completion Rate</div><div class="kpi-value">${mt.completion_rate_pct}%</div></div>
        <div class="kpi-card"><div class="kpi-label">Unread Alerts</div><div class="kpi-value">${ins.alerts_summary.unread}</div></div>
        <div class="kpi-card amber"><div class="kpi-label">Drift PSI</div><div class="kpi-value">${ins.model_summary.drift_psi ?? '—'}</div><div class="kpi-sub">${esc(ins.model_summary.drift_severity)}</div></div>
      </div>

      <div class="card mb-18">
        <div class="card-header"><div><h3 class="card-title">Downloadable Reports Center (PDF, CSV &amp; Excel)</h3><p class="card-desc">All reports are generated dynamically from actual live data</p></div></div>
        <div class="launcher-grid">
          <a class="module-card" href="/api/reports/health.pdf"><div class="mod-title">Workshop Health Report</div><div class="mod-desc">KPIs, risk ranking, alerts &amp; cost snapshot</div><div class="mod-cta">Download PDF →</div></a>
          <a class="module-card" href="/api/reports/models.pdf"><div class="mod-title">Model Performance Report</div><div class="mod-desc">Classifier, RUL regressor &amp; drift summary</div><div class="mod-cta">Download PDF →</div></a>
          <a class="module-card" href="/api/reports/maintenance.pdf"><div class="mod-title">Maintenance Report</div><div class="mod-desc">Inspections, maintenance logs &amp; cost model</div><div class="mod-cta">Download PDF →</div></a>
          <a class="module-card" href="/api/reports/workbook.xlsx"><div class="mod-title">Full Excel Workbook</div><div class="mod-desc">Multi-sheet .xlsx (Fleet, Inspections, Alerts)</div><div class="mod-cta">Download XLSX →</div></a>
          <a class="module-card" href="/api/reports/predictions.csv"><div class="mod-title">Failure Predictions</div><div class="mod-desc">Risk scores, probabilities &amp; main drivers</div><div class="mod-cta">Download CSV →</div></a>
          <a class="module-card" href="/api/reports/rul.csv"><div class="mod-title">RUL Forecast Export</div><div class="mod-desc">Remaining life &amp; 80% confidence bounds</div><div class="mod-cta">Download CSV →</div></a>
          <a class="module-card" href="/api/reports/inspections.csv"><div class="mod-title">Inspection Schedule</div><div class="mod-desc">All planned, pending &amp; completed tasks</div><div class="mod-cta">Download CSV →</div></a>
          <a class="module-card" href="/api/reports/dataset-quality.csv"><div class="mod-title">Dataset Quality Report</div><div class="mod-desc">Column completeness, mean, std &amp; bounds</div><div class="mod-cta">Download CSV →</div></a>
        </div>
      </div>

      <div class="grid-2">
        <div class="card"><div class="card-header"><div><h3 class="card-title">Degradation Stages Breakdown</h3></div></div><div class="chart-box" id="rpStages"></div></div>
        <div class="card"><div class="card-header"><div><h3 class="card-title">Alerts by Severity</h3></div></div><div class="chart-box" id="rpAlerts"></div></div>
      </div>`;
    Charts.bars($('#rpStages'), ins.degradation_stages.map(x => x.stage.replace(' degradation', '')), [{ name: 'Bearings', data: ins.degradation_stages.map(x => x.count), colors: ['#22C55E', '#4ADE80', '#F59E0B', '#FB923C', '#EF4444'] }], { height: 225 });
    Charts.bars($('#rpAlerts'), ins.alerts_summary.by_severity.map(x => x.severity), [{ name: 'Alerts', data: ins.alerts_summary.by_severity.map(x => x.count), colors: ['#EF4444', '#F59E0B', '#3B82F6', '#22C55E'] }], { height: 225 });
  }

  /* ---------------- Global AI Assistant (Upgraded) ---------------- */
  function formatInlineMarkdown(escapedLine) {
    return escapedLine
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>')
      .replace(/`([^`]+)`/g, '<span class="mono">$1</span>');
  }

  function formatChatMarkdown(rawText) {
    const escaped = esc(rawText || '');
    const lines = escaped.split(/\r?\n/);
    let html = '';
    let inList = false;

    const closeList = () => { if (inList) { html += '</ul>'; inList = false; } };
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        closeList();
        continue;
      }
      if (line.startsWith('### ') || line.startsWith('## ')) {
        closeList();
        html += `<div class="chat-heading">${formatInlineMarkdown(line.replace(/^#{2,3}\s+/, ''))}</div>`;
      } else if (line.startsWith('- ') || line.startsWith('* ')) {
        if (!inList) { html += '<ul class="chat-list">'; inList = true; }
        html += `<li>${formatInlineMarkdown(line.slice(2))}</li>`;
      } else {
        closeList();
        html += `<p class="chat-para">${formatInlineMarkdown(line)}</p>`;
      }
    }
    closeList();
    return html || `<p class="chat-para">${escaped}</p>`;
  }

  function setAssistantBusy(busy) {
    state.assistantBusy = busy;
    const sendBtn = $('#assistantSendBtn');
    const inp = $('#assistantInput');
    if (sendBtn) {
      sendBtn.disabled = busy;
      sendBtn.textContent = busy ? '…' : 'Send';
    }
    if (inp) inp.disabled = busy;
  }

  function appendChatWelcome() {
    const box = $('#assistantMessages');
    if (!box) return;
    box.innerHTML = '';
    const welcome = document.createElement('div');
    welcome.className = 'chat-msg bot';
    welcome.innerHTML = formatChatMarkdown(
      "### Welcome to AI Maintenance Assistant\n" +
      "I answer questions directly from your **active dataset**, ML predictions, alerts, inspections, maintenance records, cost assumptions, and PSI drift metrics.\n" +
      "- Choose a suggested question above or type your own below.\n" +
      "- Mode defaults to the offline **Local Data Engine** (no external API key required)."
    );
    box.appendChild(welcome);
  }

  function renderAssistantChips(items) {
    const wrap = $('#assistantChips');
    if (!wrap) return;
    const list = (items && items.length) ? items : [
      { label: 'Inspect first?', question: 'Which machine requires inspection first?' },
      { label: 'Lowest RUL?', question: 'Which bearing has the lowest RUL?' },
      { label: 'Highest prob?', question: 'Which machine has the highest failure probability?' },
      { label: 'Compare top 2', question: 'Compare the two highest-risk machines' },
      { label: 'Current alerts', question: 'Summarize the current alerts' },
      { label: 'Pending tasks', question: 'Which inspections are pending?' },
      { label: 'Model metrics', question: 'Explain the model performance' },
      { label: 'Cost summary', question: 'Show the maintenance cost summary' },
      { label: 'Fleet health', question: 'Explain the overall fleet condition' },
    ];
    state.assistantSuggestions = list;
    wrap.innerHTML = list.map((item, idx) =>
      `<button type="button" data-chip-idx="${idx}" onclick="App.askSuggestion(${idx})">${esc(item.label)}</button>`
    ).join('');
  }

  async function loadAssistantSuggestions() {
    try {
      const res = await api('/api/assistant/suggestions');
      renderAssistantChips(res.suggestions || []);
    } catch {
      renderAssistantChips([]);
    }
  }

  function askSuggestion(idx) {
    const item = state.assistantSuggestions[idx];
    if (item && item.question) askAssistant(item.question);
  }

  function clearAssistantChat() {
    appendChatWelcome();
    const inp = $('#assistantInput');
    if (inp && !state.assistantBusy) inp.focus();
  }

  function appendChat(role, text, opts = {}) {
    const box = $('#assistantMessages');
    if (!box) return null;
    const div = document.createElement('div');
    const kind = opts.isError ? 'error' : '';
    div.className = `chat-msg ${role} ${kind}`.trim();
    if (role === 'user') {
      div.textContent = String(text ?? '');
    } else {
      const refs = Array.isArray(opts.refs) ? opts.refs : [];
      const fallbackHtml = opts.fallbackNotice ? `<div class="chat-fallback">${esc(opts.fallbackNotice)}</div>` : '';
      const refsHtml = refs.length
        ? `<div class="chat-refs">${refs.map(m => `<button type="button" class="chat-ref-btn" onclick="App.toggleAssistant(false);App.navigate('observatory',{machineId:'${esc(m)}',obsTab:'replay'})">Open ${esc(m)}</button>`).join('')}</div>`
        : '';
      const metaHtml = opts.modeLabel ? `<div class="chat-meta"><span>${esc(opts.modeLabel)}</span></div>` : '';
      div.innerHTML = formatChatMarkdown(text) + fallbackHtml + refsHtml + metaHtml;
    }
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
    return div;
  }

  function appendTypingIndicator() {
    const box = $('#assistantMessages');
    if (!box) return null;
    const div = document.createElement('div');
    div.className = 'chat-msg bot';
    div.innerHTML = '<div class="typing-dots" aria-label="Thinking"><span></span><span></span><span></span></div>';
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
    return div;
  }

  async function askAssistant(q) {
    const question = String(q || '').trim();
    if (!question) {
      toast('Please enter a question.', 'warn');
      return;
    }
    if (state.assistantBusy) return;
    toggleAssistant(true);
    appendChat('user', question);
    setAssistantBusy(true);
    const typingEl = appendTypingIndicator();
    try {
      const res = await api('/api/assistant', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      });
      if (typingEl) typingEl.remove();
      const modeLabel = res.mode_label || (res.mode === 'external_llm' ? 'OpenAI' : 'Local Data Engine');
      const sub = $('#assistantModeSub');
      if (sub) sub.textContent = `${modeLabel} • Live dataset grounded`;
      appendChat('bot', res.answer || 'No answer was returned.', {
        refs: res.machines_referenced || [],
        modeLabel,
        fallbackNotice: res.fallback_notice || '',
      });
    } catch (e) {
      if (typingEl) typingEl.remove();
      appendChat('bot', `Unable to process your question: ${e.message}`, { isError: true });
    } finally {
      setAssistantBusy(false);
      const inp = $('#assistantInput');
      if (inp) inp.focus();
    }
  }

  function submitAssistant(evt) {
    evt.preventDefault();
    if (state.assistantBusy) return;
    const i = $('#assistantInput');
    if (!i) return;
    const q = i.value.trim();
    if (!q) {
      toast('Please enter a question.', 'warn');
      i.focus();
      return;
    }
    i.value = '';
    askAssistant(q);
  }

  async function init() {
    updateClock(); setInterval(updateClock, 1000);
    let savedExpanded = false;
    try { savedExpanded = localStorage.getItem('wmff_rail_expanded') === '1'; } catch {}
    applyRailState(savedExpanded);
    renderNavRail('command');
    appendChatWelcome();
    renderAssistantChips([]);

    document.addEventListener('click', e => {
      if (!e.target.closest('.global-search-wrap')) {
        const sr = $('#globalSearchResults');
        if (sr) sr.hidden = true;
      }
    });
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape') {
        toggleMobileNav(false);
        closeModal();
        const sr = $('#globalSearchResults');
        if (sr) sr.hidden = true;
      }
    });
    window.addEventListener('popstate', () => {
      const h = (location.hash || '#command').slice(1);
      navigate(MOD_MAP[h] ? h : 'command', {}, false);
    });
    await refreshStatusAndBadge();
    loadAssistantSuggestions();
    const startSec = (location.hash || '#command').slice(1);
    await navigate(MOD_MAP[startSec] ? startSec : 'command', {}, false);
  }

  return {
    init, state, navigate, toggleNavRail, toggleMobileNav, toggleMegaMenu, toggleAlertCentre, toggleAssistant, closeModal,
    onGlobalSearch, pickSearch, openSettingsModal, saveSettings, openProfileModal,
    loadAlertCentre, markAlertRead, markAllAlertsRead, ackAlert,
    switchObsTab, selectObsMachine, applyReplayDates, resetReplayDates, scrubReplay, stepReplay, setReplaySpeed, toggleReplayPlay, selectTwinComp, toggleCmp,
    switchLcTab, selectLcMachine, setTlFilter,
    debInsp, filtInsp, openInspModal, saveInsp, quickInspStatus, delInsp, openMaintModal, saveMaint, submitOv, openCostModal, saveCost,
    runLabSim, renameSc, delSc,
    switchStudioTab, onFilePicked, clearFile, validateFile, commitUpload, activateDs, saveDrift, renderStudio,
    askAssistant, askSuggestion, clearAssistantChat, submitAssistant, loadAssistantSuggestions,
  };
})();

document.addEventListener('DOMContentLoaded', () => App.init());
