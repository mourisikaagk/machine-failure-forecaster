/* =====================================================================
   Offline-ready High-DPI Canvas Chart Engine — Dark Industrial Theme
   Zero external CDN dependency.
   ===================================================================== */
const Charts = (() => {
  const tt = () => document.getElementById('chartTooltip');
  const GRID = '#24334D';
  const AXIS_TEXT = '#94A3B8';
  const MAIN_TEXT = '#F8FAFC';

  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function showTip(evt, title, rows) {
    const el = tt(); if (!el) return;
    el.innerHTML = `<div class="tt-title">${esc(title)}</div>` +
      rows.map(r => `<div class="tt-row"><span style="color:${r.color || '#CBD5E1'}">${esc(r.label)}</span><strong>${esc(r.value)}</strong></div>`).join('');
    el.hidden = false;
    el.style.left = Math.max(8, Math.min(window.innerWidth - 280, evt.clientX + 14)) + 'px';
    el.style.top = Math.max(8, Math.min(window.innerHeight - 140, evt.clientY + 14)) + 'px';
  }
  function hideTip() { const el = tt(); if (el) el.hidden = true; }

  function setupCanvas(container, heightPx = 235) {
    if (!container) return null;
    container.innerHTML = '';
    const w = Math.max(250, Math.floor(container.clientWidth || container.getBoundingClientRect().width || 560));
    const h = heightPx;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const canvas = document.createElement('canvas');
    canvas.width = w * dpr; canvas.height = h * dpr;
    canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
    container.appendChild(canvas);
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    return { canvas, ctx, w, h };
  }

  function fmtNum(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return '—';
    const a = Math.abs(v);
    if (a === 0) return '0';
    if (a < 0.001) return v.toExponential(2);
    if (a < 1) return v.toFixed(4);
    if (a < 100) return v.toFixed(2);
    if (a >= 10000) return (v / 1000).toFixed(1) + 'k';
    return v.toFixed(1);
  }

  function niceRange(lo, hi) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
    if (lo === hi) return [lo === 0 ? 0 : lo * 0.9, hi === 0 ? 1 : hi * 1.1];
    const pad = (hi - lo) * 0.08;
    return [lo - pad, hi + pad];
  }

  function drawGrid(ctx, pad, pw, ph, yMin, yMax, ticks = 4) {
    ctx.strokeStyle = GRID; ctx.lineWidth = 1;
    ctx.fillStyle = AXIS_TEXT; ctx.font = '11px Inter, Segoe UI, system-ui, sans-serif';
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (let i = 0; i <= ticks; i++) {
      const f = i / ticks;
      const y = pad.t + ph - f * ph;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.fillText(fmtNum(yMin + f * (yMax - yMin)), pad.l - 7, y);
    }
  }

  function line(container, opts) {
    const sc = setupCanvas(container, opts.height || 230);
    if (!sc) return;
    const { canvas, ctx, w, h } = sc;
    const labels = opts.labels || [];
    const series = (opts.series || []).filter(s => s && Array.isArray(s.data));
    const pad = { l: opts.padLeft || 54, r: 16, t: 16, b: 28 };
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

    const allVals = [];
    series.forEach(s => s.data.forEach(v => { if (v !== null && v !== undefined && Number.isFinite(v)) allVals.push(v); }));
    if (opts.band) {
      (opts.band.low || []).forEach(v => { if (Number.isFinite(v)) allVals.push(v); });
      (opts.band.high || []).forEach(v => { if (Number.isFinite(v)) allVals.push(v); });
    }
    if (opts.thresholds) opts.thresholds.forEach(t => allVals.push(t.value));

    if (!allVals.length || !labels.length) {
      ctx.fillStyle = AXIS_TEXT; ctx.font = '13px Inter, Segoe UI, sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(opts.emptyText || 'No data available for this metric.', w / 2, h / 2);
      return;
    }

    let yMin = opts.yMin !== undefined ? opts.yMin : Math.min(...allVals);
    let yMax = opts.yMax !== undefined ? opts.yMax : Math.max(...allVals);
    if (opts.yMin === undefined || opts.yMax === undefined) {
      const nr = niceRange(yMin, yMax);
      if (opts.yMin === undefined) yMin = Math.max(opts.clampZero ? 0 : -Infinity, nr[0]);
      if (opts.yMax === undefined) yMax = nr[1];
    }

    const n = Math.max(labels.length, 2);
    const xAt = i => pad.l + (i / (n - 1)) * pw;
    const yAt = v => pad.t + ph - ((v - yMin) / (yMax - yMin || 1)) * ph;

    function render(hoverIdx = -1) {
      ctx.clearRect(0, 0, w, h);
      drawGrid(ctx, pad, pw, ph, yMin, yMax, 4);

      ctx.fillStyle = AXIS_TEXT; ctx.font = '10.5px Inter, Segoe UI, sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      const maxTicks = Math.min(6, labels.length);
      for (let t = 0; t < maxTicks; t++) {
        const idx = Math.round((t / Math.max(maxTicks - 1, 1)) * (labels.length - 1));
        const txt = String(labels[idx] ?? '');
        ctx.fillText(txt.length > 16 ? txt.slice(0, 16) : txt, xAt(idx), pad.t + ph + 8);
      }

      if (opts.band && opts.band.low && opts.band.high) {
        ctx.beginPath(); let started = false;
        for (let i = 0; i < labels.length; i++) {
          const hi = opts.band.high[i];
          if (!Number.isFinite(hi)) continue;
          if (!started) { ctx.moveTo(xAt(i), yAt(hi)); started = true; } else ctx.lineTo(xAt(i), yAt(hi));
        }
        for (let i = labels.length - 1; i >= 0; i--) {
          const lo = opts.band.low[i];
          if (!Number.isFinite(lo)) continue;
          ctx.lineTo(xAt(i), yAt(lo));
        }
        ctx.closePath();
        ctx.fillStyle = opts.band.color || 'rgba(59, 130, 246, 0.18)';
        ctx.fill();
      }

      if (opts.thresholds) {
        opts.thresholds.forEach(tr => {
          const y = yAt(tr.value);
          if (y < pad.t || y > pad.t + ph) return;
          ctx.save(); ctx.setLineDash([5, 4]);
          ctx.strokeStyle = tr.color || '#EF4444'; ctx.lineWidth = 1.25;
          ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
          ctx.fillStyle = tr.color || '#EF4444'; ctx.font = '10px Inter, Segoe UI, sans-serif';
          ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
          ctx.fillText(tr.label || '', pad.l + pw - 2, y - 3);
          ctx.restore();
        });
      }

      series.forEach(s => {
        ctx.save();
        ctx.strokeStyle = s.color || '#3B82F6';
        ctx.lineWidth = s.width || 2.1;
        if (s.dashed) ctx.setLineDash([5, 4]);
        ctx.beginPath(); let moved = false;
        s.data.forEach((v, i) => {
          if (v === null || v === undefined || !Number.isFinite(v)) { moved = false; return; }
          if (!moved) { ctx.moveTo(xAt(i), yAt(v)); moved = true; } else ctx.lineTo(xAt(i), yAt(v));
        });
        ctx.stroke();
        ctx.restore();
      });

      if (opts.anomalyFlags) {
        opts.anomalyFlags.forEach((f, i) => {
          if (!f) return;
          const v = series[0]?.data[i];
          if (!Number.isFinite(v)) return;
          ctx.beginPath(); ctx.arc(xAt(i), yAt(v), 2.8, 0, Math.PI * 2);
          ctx.fillStyle = '#EF4444'; ctx.fill();
        });
      }

      if (opts.markerIdx !== undefined && opts.markerIdx >= 0 && opts.markerIdx < labels.length) {
        const mx = xAt(opts.markerIdx);
        ctx.save(); ctx.strokeStyle = '#F8FAFC'; ctx.lineWidth = 1.3; ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(mx, pad.t); ctx.lineTo(mx, pad.t + ph); ctx.stroke(); ctx.restore();
      }

      if (hoverIdx >= 0 && hoverIdx < labels.length) {
        const hx = xAt(hoverIdx);
        ctx.strokeStyle = 'rgba(59, 130, 246, 0.7)'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + ph); ctx.stroke();
        series.forEach(s => {
          const v = s.data[hoverIdx];
          if (Number.isFinite(v)) {
            ctx.beginPath(); ctx.arc(hx, yAt(v), 4, 0, Math.PI * 2);
            ctx.fillStyle = '#0B1220'; ctx.fill();
            ctx.strokeStyle = s.color || '#3B82F6'; ctx.lineWidth = 2.2; ctx.stroke();
          }
        });
      }
    }

    render();
    canvas.onmousemove = evt => {
      const rect = canvas.getBoundingClientRect();
      const mx = evt.clientX - rect.left;
      if (mx < pad.l || mx > pad.l + pw) { render(); hideTip(); return; }
      const idx = Math.max(0, Math.min(labels.length - 1, Math.round(((mx - pad.l) / pw) * (labels.length - 1))));
      render(idx);
      const rows = series.map(s => ({ label: s.name, value: fmtNum(s.data[idx]) + (s.unit || ''), color: s.color }));
      if (opts.band && Number.isFinite(opts.band.low[idx]) && Number.isFinite(opts.band.high[idx])) {
        rows.push({ label: '80% CI', value: `${fmtNum(opts.band.low[idx])}–${fmtNum(opts.band.high[idx])}`, color: '#93C5FD' });
      }
      showTip(evt, labels[idx], rows);
    };
    canvas.onmouseleave = () => { render(); hideTip(); };
  }

  function donut(container, items, opts = {}) {
    const sc = setupCanvas(container, opts.height || 220);
    if (!sc) return;
    const { canvas, ctx, w, h } = sc;
    const total = items.reduce((a, b) => a + (b.value || 0), 0);
    const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.36, thick = r * 0.42;
    if (total === 0) {
      ctx.fillStyle = AXIS_TEXT; ctx.textAlign = 'center'; ctx.fillText('No machines loaded', cx, cy); return;
    }
    const slices = []; let angle = -Math.PI / 2;
    items.forEach(it => {
      const span = ((it.value || 0) / total) * Math.PI * 2;
      if (span > 0) {
        ctx.beginPath(); ctx.arc(cx, cy, r, angle, angle + span);
        ctx.strokeStyle = it.color; ctx.lineWidth = thick; ctx.stroke();
        slices.push({ ...it, start: angle, end: angle + span });
      }
      angle += span;
    });
    ctx.fillStyle = MAIN_TEXT; ctx.font = '700 24px Inter, Segoe UI, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(String(opts.centerValue ?? total), cx, cy - 6);
    ctx.fillStyle = AXIS_TEXT; ctx.font = '11.5px Inter, Segoe UI, sans-serif';
    ctx.fillText(opts.centerLabel || 'Bearings', cx, cy + 14);
    canvas.onmousemove = evt => {
      const rect = canvas.getBoundingClientRect();
      const dx = evt.clientX - rect.left - cx, dy = evt.clientY - rect.top - cy;
      const dist = Math.hypot(dx, dy);
      if (dist < r - thick / 2 || dist > r + thick / 2) { hideTip(); return; }
      let a = Math.atan2(dy, dx); if (a < -Math.PI / 2) a += Math.PI * 2;
      const hit = slices.find(s => a >= s.start && a <= s.end);
      if (hit) showTip(evt, hit.label, [{ label: 'Count', value: `${hit.value}` }, { label: 'Share', value: `${((hit.value / total) * 100).toFixed(1)}%` }]);
      else hideTip();
    };
    canvas.onmouseleave = hideTip;
  }

  function bars(container, labels, series, opts = {}) {
    const sc = setupCanvas(container, opts.height || 230);
    if (!sc) return;
    const { canvas, ctx, w, h } = sc;
    const pad = { l: 48, r: 16, t: 18, b: 36 };
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    const allVals = [0];
    series.forEach(s => s.data.forEach(v => { if (Number.isFinite(v)) allVals.push(v); }));
    const yMax = opts.yMax !== undefined ? opts.yMax : Math.max(1, Math.max(...allVals) * 1.15);
    ctx.clearRect(0, 0, w, h);
    drawGrid(ctx, pad, pw, ph, 0, yMax, 4);

    const groupW = pw / Math.max(labels.length, 1);
    const barGap = 4;
    const bw = Math.max(8, Math.min(44, (groupW * 0.72 - barGap * (series.length - 1)) / Math.max(series.length, 1)));
    const rects = [];

    labels.forEach((lbl, gi) => {
      const totalGW = series.length * bw + (series.length - 1) * barGap;
      const gx = pad.l + gi * groupW + (groupW - totalGW) / 2;
      series.forEach((s, si) => {
        const val = s.data[gi];
        if (!Number.isFinite(val)) return;
        const bh = Math.max(1, (val / yMax) * ph);
        const bx = gx + si * (bw + barGap), by = pad.t + ph - bh;
        ctx.fillStyle = Array.isArray(s.colors) ? s.colors[gi] : (s.color || '#3B82F6');
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(bx, by, bw, bh, [4, 4, 0, 0]) : ctx.rect(bx, by, bw, bh);
        ctx.fill();
        rects.push({ x: bx, y: by, w: bw, h: bh, group: lbl, name: s.name, value: val, unit: s.unit || '' });
      });
      ctx.fillStyle = AXIS_TEXT; ctx.font = '10.8px Inter, Segoe UI, sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      const shortLbl = String(lbl).length > 14 ? String(lbl).slice(0, 13) + '…' : String(lbl);
      ctx.fillText(shortLbl, pad.l + gi * groupW + groupW / 2, pad.t + ph + 8);
    });
    canvas.onmousemove = evt => {
      const rect = canvas.getBoundingClientRect();
      const mx = evt.clientX - rect.left, my = evt.clientY - rect.top;
      const hit = rects.find(r => mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h);
      if (hit) showTip(evt, hit.group, [{ label: hit.name, value: `${fmtNum(hit.value)}${hit.unit}` }]);
      else hideTip();
    };
    canvas.onmouseleave = hideTip;
  }

  function horizontalBars(container, items, opts = {}) {
    const height = Math.max(200, items.length * 25 + 26);
    const sc = setupCanvas(container, height);
    if (!sc) return;
    const { canvas, ctx, w, h } = sc;
    const pad = { l: 175, r: 52, t: 10, b: 14 };
    const pw = Math.max(80, w - pad.l - pad.r);
    const maxV = opts.maxVal || Math.max(...items.map(x => x.value), 0.001);
    const rowH = (h - pad.t - pad.b) / Math.max(items.length, 1);
    const rects = [];

    items.forEach((it, i) => {
      const y = pad.t + i * rowH + rowH * 0.18;
      const bh = Math.max(9, rowH * 0.64);
      const bw = Math.min(pw, (it.value / maxV) * pw);
      ctx.fillStyle = '#CBD5E1'; ctx.font = '11.4px Inter, Segoe UI, sans-serif';
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      const lbl = String(it.label).length > 24 ? String(it.label).slice(0, 23) + '…' : String(it.label);
      ctx.fillText(lbl, pad.l - 10, y + bh / 2);
      ctx.fillStyle = '#0F1A2E'; ctx.fillRect(pad.l, y, pw, bh);
      ctx.fillStyle = it.color || opts.color || '#3B82F6'; ctx.fillRect(pad.l, y, bw, bh);
      ctx.fillStyle = AXIS_TEXT; ctx.font = '11px JetBrains Mono, Consolas, monospace';
      ctx.textAlign = 'left';
      const txt = opts.rawValue ? fmtNum(it.value) : (it.value * 100).toFixed(1) + '%';
      ctx.fillText(txt, pad.l + bw + 6, y + bh / 2);
      rects.push({ x: pad.l, y, w: pw, h: bh, label: it.label, value: txt });
    });
    canvas.onmousemove = evt => {
      const rect = canvas.getBoundingClientRect();
      const mx = evt.clientX - rect.left, my = evt.clientY - rect.top;
      const hit = rects.find(r => mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h);
      if (hit) showTip(evt, hit.label, [{ label: opts.tipLabel || 'Value', value: hit.value }]);
      else hideTip();
    };
    canvas.onmouseleave = hideTip;
  }

  function scatter(container, points, opts = {}) {
    const sc = setupCanvas(container, opts.height || 265);
    if (!sc) return;
    const { canvas, ctx, w, h } = sc;
    const pad = { l: 52, r: 20, t: 16, b: 36 };
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    if (!points || !points.length) {
      ctx.fillStyle = AXIS_TEXT; ctx.textAlign = 'center'; ctx.fillText('No scatter points available', w / 2, h / 2); return;
    }
    const maxV = opts.maxVal || Math.max(120, ...points.map(p => Math.max(p.actual, p.predicted)));
    const xAt = v => pad.l + (v / maxV) * pw;
    const yAt = v => pad.t + ph - (v / maxV) * ph;
    drawGrid(ctx, pad, pw, ph, 0, maxV, 4);

    ctx.fillStyle = AXIS_TEXT; ctx.font = '11px Inter, Segoe UI, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let i = 0; i <= 4; i++) ctx.fillText(fmtNum((i / 4) * maxV), xAt((i / 4) * maxV), pad.t + ph + 7);
    ctx.fillText(opts.xLabel || 'Actual RUL (h)', pad.l + pw / 2, h - 14);

    ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = '#EF4444'; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(xAt(0), yAt(0)); ctx.lineTo(xAt(maxV), yAt(maxV)); ctx.stroke(); ctx.restore();

    const palette = ['#3B82F6', '#22C55E', '#F59E0B', '#A855F7', '#06B6D4'];
    const ids = [...new Set(points.map(p => p.machine_id))];
    const dots = points.map(p => {
      const c = palette[ids.indexOf(p.machine_id) % palette.length];
      const px = xAt(p.actual), py = yAt(p.predicted);
      ctx.beginPath(); ctx.arc(px, py, 3.6, 0, Math.PI * 2);
      ctx.fillStyle = c + 'cc'; ctx.fill();
      return { px, py, ...p, c };
    });
    canvas.onmousemove = evt => {
      const rect = canvas.getBoundingClientRect();
      const mx = evt.clientX - rect.left, my = evt.clientY - rect.top;
      let best = null, bestD = 12;
      dots.forEach(d => { const dist = Math.hypot(d.px - mx, d.py - my); if (dist < bestD) { bestD = dist; best = d; } });
      if (best) showTip(evt, best.machine_id, [
        { label: 'Actual RUL', value: `${fmtNum(best.actual)} h` },
        { label: 'Predicted RUL', value: `${fmtNum(best.predicted)} h` },
        { label: 'Error', value: `${fmtNum(best.predicted - best.actual)} h` },
      ]); else hideTip();
    };
    canvas.onmouseleave = hideTip;
  }

  function curve(container, curves, opts = {}) {
    const sc = setupCanvas(container, opts.height || 225);
    if (!sc) return;
    const { canvas, ctx, w, h } = sc;
    const pad = { l: 46, r: 16, t: 14, b: 34 };
    const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
    drawGrid(ctx, pad, pw, ph, 0, 1, 4);
    const xAt = v => pad.l + v * pw, yAt = v => pad.t + ph - v * ph;
    ctx.fillStyle = AXIS_TEXT; ctx.font = '10.5px Inter, Segoe UI, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let i = 0; i <= 4; i++) ctx.fillText((i / 4).toFixed(2), xAt(i / 4), pad.t + ph + 6);
    ctx.fillText(opts.xLabel || 'X', pad.l + pw / 2, h - 13);
    if (opts.diagonal) {
      ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = '#64748B';
      ctx.beginPath(); ctx.moveTo(xAt(0), yAt(0)); ctx.lineTo(xAt(1), yAt(1)); ctx.stroke(); ctx.restore();
    }
    curves.forEach(c => {
      if (!c.points || !c.points.length) return;
      ctx.beginPath(); ctx.strokeStyle = c.color || '#3B82F6'; ctx.lineWidth = 2.2;
      c.points.forEach((p, i) => { if (i === 0) ctx.moveTo(xAt(p.x), yAt(p.y)); else ctx.lineTo(xAt(p.x), yAt(p.y)); });
      ctx.stroke();
    });
    canvas.onmouseleave = hideTip;
  }

  return { line, donut, bars, horizontalBars, scatter, curve, fmtNum };
})();
