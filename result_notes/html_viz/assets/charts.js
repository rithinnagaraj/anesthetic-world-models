// Small, dependency-free SVG charts for the experiment notes.
//   AWM.dots(id, cfg)   dot plot with optional intervals (rows = models, up to 3 series)
//   AWM.lines(id, cfg)  line chart over time (up to 3 series) with a hover crosshair
//   AWM.heat(id, cfg)   heatmap (one blue ramp: darker = larger)
// Every chart gets a hover tooltip and a "Show as table" view.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const COLORS = ["var(--s1)", "var(--s2)", "var(--s3)"];
  const RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
                "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"];

  function svgEl(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, s, attrs) {
    const t = svgEl("text", Object.assign({ x, y, "font-size": 12, fill: "var(--text1)" }, attrs || {}), parent);
    t.textContent = s;
    return t;
  }
  function niceTicks(min, max, n) {
    const span = max - min || 1;
    const raw = span / (n || 5);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const e = raw / mag;
    const step = mag * (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1);
    const out = [];
    for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function fmtTick(v) {
    const a = Math.abs(v);
    if (a >= 1000) return v.toLocaleString("en-US");
    return String(+v.toFixed(a < 1 && a > 0 ? 2 : 1));
  }
  function fmtNum(v, d) {
    if (v === null || v === undefined || Number.isNaN(v)) return "–";
    return (typeof d === "function") ? d(v) : v.toFixed(d === undefined ? 2 : d);
  }

  // ---------------------------------------------------------------- tooltip
  let tip;
  function tipBox() {
    if (!tip) { tip = document.createElement("div"); tip.className = "tip"; document.body.appendChild(tip); }
    return tip;
  }
  function place(x, y) {
    const t = tipBox();
    const w = t.offsetWidth, h = t.offsetHeight;
    let left = x + 14, top = y + 14;
    if (left + w > window.innerWidth - 8) left = x - w - 14;
    if (top + h > window.innerHeight - 8) top = y - h - 14;
    t.style.left = Math.max(8, left) + "px";
    t.style.top = Math.max(8, top) + "px";
  }
  function showTip(html, x, y) { const t = tipBox(); t.innerHTML = html; t.style.display = "block"; place(x, y); }
  function hideTip() { if (tip) tip.style.display = "none"; }
  function bindTip(node, html) {
    node.setAttribute("tabindex", "0");
    node.setAttribute("class", "hit");
    node.addEventListener("mousemove", e => showTip(html, e.clientX, e.clientY));
    node.addEventListener("mouseleave", hideTip);
    node.addEventListener("focus", () => { const r = node.getBoundingClientRect(); showTip(html, r.right, r.top); });
    node.addEventListener("blur", hideTip);
  }
  const key = c => `<span class="k" style="background:${c}"></span>`;

  // ---------------------------------------------------------------- frame
  function frame(id, cfg) {
    const host = document.getElementById(id);
    host.classList.add("chart");
    host.innerHTML = "";
    if (cfg.title) { const d = document.createElement("div"); d.className = "ctitle"; d.textContent = cfg.title; host.appendChild(d); }
    if (cfg.subtitle) { const d = document.createElement("div"); d.className = "csub"; d.innerHTML = cfg.subtitle; host.appendChild(d); }
    const items = (cfg.series && cfg.series.length > 1 ? cfg.series.map((s, i) => `<span><i style="background:${COLORS[i]}"></i>${s}</span>`) : [])
      .concat((cfg.refs || []).filter(r => r.legend).map(r => `<span><i class="dash"></i>${r.legend}</span>`));
    if (items.length) { const lg = document.createElement("div"); lg.className = "legend"; lg.innerHTML = items.join(""); host.appendChild(lg); }
    const plot = document.createElement("div"); plot.className = "plot"; host.appendChild(plot);
    if (cfg.table) {
      const d = document.createElement("details"); d.className = "tbl";
      const head = cfg.table.cols.map((c, i) => `<th class="${i ? "n" : ""}">${c}</th>`).join("");
      const body = cfg.table.rows.map(r => "<tr>" + r.map((c, i) => `<td class="${i ? "n" : ""}">${c}</td>`).join("") + "</tr>").join("");
      d.innerHTML = `<summary>Show as table</summary><div class="scroll"><table class="data"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
      host.appendChild(d);
    }
    return plot;
  }
  function redrawOnResize(fn, plot) {
    let w = plot.clientWidth, timer;
    fn();
    const again = () => { clearTimeout(timer); timer = setTimeout(() => { if (plot.clientWidth !== w) { w = plot.clientWidth; fn(); } }, 100); };
    if (window.ResizeObserver) new ResizeObserver(again).observe(plot);
    window.addEventListener("resize", again);
  }

  // ---------------------------------------------------------------- dot plot
  // cfg: series [names], rows [{label, note?, v: [{s, v, lo, hi, tip?}]}], xLabel, refs [{x, label, legend?}],
  //      domain [min,max], d (decimals or fn), values (bool: print value next to dot), intervalName, table
  function dots(id, cfg) {
    if (!cfg.table) {
      const multi = cfg.series && cfg.series.length > 1;
      const cols = ["", ...(multi ? cfg.series : [cfg.valueName || "Value"])];
      const rows = cfg.rows.map(r => {
        const cells = (multi ? cfg.series.map((_, si) => r.v.find(p => p.s === si)) : [r.v[0]]).map(p => p ?
          fmtNum(p.v, cfg.d) + (p.lo !== undefined ? ` [${fmtNum(p.lo, cfg.d)}, ${fmtNum(p.hi, cfg.d)}]` : "") : "–");
        return [r.label + (r.note ? ` (${r.note})` : ""), ...cells];
      });
      cfg.table = { cols, rows };
    }
    const plot = frame(id, cfg);
    redrawOnResize(() => {
      plot.innerHTML = "";
      const W = Math.max(280, plot.clientWidth);
      const narrow = W < 540;
      const L = cfg.labelWidth ? (narrow ? Math.min(cfg.labelWidth, 120) : cfg.labelWidth) : (narrow ? 112 : 170);
      const R = cfg.values ? 58 : 18;
      const nRefLabels = (cfg.refs || []).filter(r => r.label).length;
      const T = nRefLabels ? 10 + 13 * nRefLabels : 6;
      const per = Math.max(...cfg.rows.map(r => r.v.length));
      const rowH = per > 1 ? 12 + per * 11 : 30;
      const H = T + cfg.rows.length * rowH + 40;
      let lo = Infinity, hi = -Infinity;
      cfg.rows.forEach(r => r.v.forEach(p => {
        [p.v, p.lo, p.hi].forEach(x => { if (x !== undefined && x !== null && !Number.isNaN(x)) { lo = Math.min(lo, x); hi = Math.max(hi, x); } });
      }));
      (cfg.refs || []).forEach(r => { lo = Math.min(lo, r.x); hi = Math.max(hi, r.x); });
      let [d0, d1] = cfg.domain || [lo - (hi - lo) * 0.06, hi + (hi - lo) * 0.06];
      if (!cfg.domain && lo >= 0 && lo < (hi - lo) * 0.35) d0 = 0;
      const ticks = niceTicks(d0, d1, narrow ? 4 : 6);
      if (!cfg.domain) { d0 = Math.min(d0, ticks[0]); d1 = Math.max(d1, ticks[ticks.length - 1]); }
      const X = v => L + (v - d0) / (d1 - d0) * (W - L - R);
      const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": cfg.title || "chart" }, plot);
      const yBot = T + cfg.rows.length * rowH;
      ticks.forEach(t => {
        svgEl("line", { x1: X(t), x2: X(t), y1: T, y2: yBot, stroke: t === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }, svg);
        text(svg, X(t), yBot + 15, fmtTick(t), { "text-anchor": "middle", "font-size": 11, fill: "var(--muted)" });
      });
      if (d0 < 0 && d1 > 0 && !ticks.includes(0)) svgEl("line", { x1: X(0), x2: X(0), y1: T, y2: yBot, stroke: "var(--axis)" }, svg);
      if (cfg.xLabel) text(svg, L + (W - L - R) / 2, yBot + 33, cfg.xLabel, { "text-anchor": "middle", "font-size": 12, fill: "var(--text2)" });
      let lab = 0;
      (cfg.refs || []).forEach(r => {
        const row = r.label ? lab++ : 0;
        const yTop = T - 4 - 13 * (nRefLabels - 1 - row);
        svgEl("line", { x1: X(r.x), x2: X(r.x), y1: r.label ? yTop : T - 4, y2: yBot, stroke: "var(--text2)", "stroke-width": 1, "stroke-dasharray": "4 3" }, svg);
        if (r.label) {
          const anchor = X(r.x) > W - 90 ? "end" : X(r.x) < L + 60 ? "start" : "middle";
          text(svg, X(r.x), yTop - 4, r.label, { "text-anchor": anchor, "font-size": 11, fill: "var(--text2)" });
        }
      });
      cfg.rows.forEach((r, i) => {
        const yc = T + i * rowH + rowH / 2;
        if (r.band) svgEl("rect", { x: 0, y: T + i * rowH, width: W, height: rowH, fill: "var(--wash)", opacity: 0.6 }, svg);
        const lab = text(svg, L - 10, yc + 4, r.label, { "text-anchor": "end", "font-size": narrow ? 11 : 12, fill: "var(--text1)", "font-weight": r.bold ? 600 : 400 });
        if (r.note && !narrow) text(svg, L - 10, yc + 16, r.note, { "text-anchor": "end", "font-size": 10, fill: "var(--muted)" });
        void lab;
        r.v.forEach((p, k) => {
          const y = r.v.length > 1 ? yc + (k - (r.v.length - 1) / 2) * 11 : yc;
          const c = COLORS[p.s || 0];
          if (p.lo !== undefined && p.lo !== null) {
            svgEl("line", { x1: X(p.lo), x2: X(p.hi), y1: y, y2: y, stroke: c, "stroke-width": 2, "stroke-linecap": "round", opacity: 0.55 }, svg);
          }
          if (p.v !== undefined && p.v !== null) {
            svgEl("circle", { cx: X(p.v), cy: y, r: 5, fill: c, stroke: "var(--surface)", "stroke-width": 2 }, svg);
            if (cfg.values) text(svg, X(Math.max(p.v, p.hi ?? p.v)) + 9, y + 4, fmtNum(p.v, cfg.d), { "font-size": 11, fill: "var(--text2)" });
          }
        });
        const hit = svgEl("rect", { x: 0, y: T + i * rowH, width: W, height: rowH, fill: "transparent" }, svg);
        const lines = r.v.map(p => {
          const name = cfg.series && cfg.series.length > 1 ? cfg.series[p.s || 0] : (cfg.valueName || "Value");
          const iv = p.lo !== undefined && p.lo !== null ? ` <span class="muted">${cfg.intervalName || "95% CI"} ${fmtNum(p.lo, cfg.d)} to ${fmtNum(p.hi, cfg.d)}</span>` : "";
          return `${key(COLORS[p.s || 0])}${name}: <b>${fmtNum(p.v, cfg.d)}</b>${iv}${p.tip ? `<br><span class="muted">${p.tip}</span>` : ""}`;
        });
        bindTip(hit, `<b>${r.label}</b>${r.note ? ` <span class="muted">${r.note}</span>` : ""}<br>${lines.join("<br>")}`);
      });
    }, plot);
  }

  // ---------------------------------------------------------------- lines
  // cfg: x [values], series [{name, y: []}], xLabel, yLabel, vline {x, label}, d, xFmt
  function lines(id, cfg) {
    const names = cfg.series.map(s => s.name);
    if (!cfg.table) {
      cfg.table = { cols: [cfg.xLabel || "x", ...names],
        rows: cfg.x.map((x, i) => [cfg.xFmt ? cfg.xFmt(x) : x, ...cfg.series.map(s => fmtNum(s.y[i], cfg.d))]) };
    }
    const plot = frame(id, Object.assign({}, cfg, { series: names }));
    redrawOnResize(() => {
      plot.innerHTML = "";
      const W = Math.max(280, plot.clientWidth), H = cfg.height || 240;
      const L = 46, R = 16, T = 18, B = 40;
      const xs = cfg.x;
      const allY = cfg.series.flatMap(s => s.y).filter(v => v !== null);
      let y0 = Math.min(...allY), y1 = Math.max(...allY);
      const pad = (y1 - y0) * 0.12 || 1; y0 -= pad; y1 += pad;
      const yt = niceTicks(y0, y1, 4); y0 = Math.min(y0, yt[0]); y1 = Math.max(y1, yt[yt.length - 1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs);
      const X = v => L + (v - x0) / (x1 - x0) * (W - L - R);
      const Y = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
      const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": cfg.title || "chart" }, plot);
      yt.forEach(t => {
        svgEl("line", { x1: L, x2: W - R, y1: Y(t), y2: Y(t), stroke: "var(--grid)" }, svg);
        text(svg, L - 6, Y(t) + 4, fmtTick(t), { "text-anchor": "end", "font-size": 11, fill: "var(--muted)" });
      });
      svgEl("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: "var(--axis)" }, svg);
      xs.forEach(x => text(svg, X(x), H - B + 15, cfg.xFmt ? cfg.xFmt(x) : x, { "text-anchor": "middle", "font-size": 11, fill: "var(--muted)" }));
      if (cfg.xLabel) text(svg, L + (W - L - R) / 2, H - 6, cfg.xLabel, { "text-anchor": "middle", "font-size": 12, fill: "var(--text2)" });
      if (cfg.yLabel) text(svg, L, 10, cfg.yLabel, { "font-size": 12, fill: "var(--text2)" });
      if (cfg.vline) {
        svgEl("line", { x1: X(cfg.vline.x), x2: X(cfg.vline.x), y1: T, y2: H - B, stroke: "var(--text2)", "stroke-dasharray": "4 3" }, svg);
        text(svg, X(cfg.vline.x) + 5, T + 10, cfg.vline.label, { "font-size": 11, fill: "var(--text2)" });
      }
      cfg.series.forEach((s, si) => {
        const pts = xs.map((x, i) => [X(x), Y(s.y[i])]);
        svgEl("path", { d: "M" + pts.map(p => p.join(",")).join("L"), fill: "none", stroke: COLORS[si], "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
        pts.forEach(p => svgEl("circle", { cx: p[0], cy: p[1], r: 4, fill: COLORS[si], stroke: "var(--surface)", "stroke-width": 2 }, svg));
      });
      const cross = svgEl("line", { y1: T, y2: H - B, stroke: "var(--axis)", visibility: "hidden" }, svg);
      const hit = svgEl("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
      const html = i => `<b>${cfg.xLabel ? cfg.xLabel + ": " : ""}${cfg.xFmt ? cfg.xFmt(xs[i]) : xs[i]}</b><br>` +
        cfg.series.map((s, si) => `${key(COLORS[si])}${s.name}: <b>${fmtNum(s.y[i], cfg.d)}</b>`).join("<br>");
      hit.addEventListener("mousemove", e => {
        const r = svg.getBoundingClientRect();
        const mx = e.clientX - r.left;
        let best = 0; xs.forEach((x, i) => { if (Math.abs(X(x) - mx) < Math.abs(X(xs[best]) - mx)) best = i; });
        cross.setAttribute("x1", X(xs[best])); cross.setAttribute("x2", X(xs[best])); cross.setAttribute("visibility", "visible");
        showTip(html(best), e.clientX, e.clientY);
      });
      hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
    }, plot);
  }

  // ---------------------------------------------------------------- heatmap
  // cfg: rows [names], cols [names], data [[...]], d, scale [min, cap], diag [[r, c]...], magnitude (fn), cellNote
  function heat(id, cfg) {
    if (!cfg.table) cfg.table = { cols: ["", ...cfg.cols], rows: cfg.rows.map((r, i) => [r, ...cfg.data[i].map(v => fmtNum(v, cfg.d))]) };
    const plot = frame(id, cfg);
    const mag = cfg.magnitude || (v => Math.abs(v));
    const all = cfg.data.flat().map(mag);
    const [m0, m1] = cfg.scale || [Math.min(...all), Math.max(...all)];
    const lum = hex => {
      const c = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).map(v => v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));
      return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    };
    const isDiag = (r, c) => (cfg.diag || []).some(([a, b]) => a === r && b === c);
    redrawOnResize(() => {
      plot.innerHTML = "";
      const W = Math.max(300, plot.clientWidth);
      const narrow = W < 560;
      const L = narrow ? 100 : 140, T = 30, ch = narrow ? 26 : 30;
      const cw = (W - L) / cfg.cols.length;
      const H = T + cfg.rows.length * ch + 4;
      const svg = svgEl("svg", { width: W, height: H, role: "img", "aria-label": cfg.title || "heatmap" }, plot);
      cfg.cols.forEach((c, j) => text(svg, L + j * cw + cw / 2, T - 10, c, { "text-anchor": "middle", "font-size": narrow ? 10 : 12, fill: "var(--text2)" }));
      cfg.rows.forEach((r, i) => {
        text(svg, L - 8, T + i * ch + ch / 2 + 4, r, { "text-anchor": "end", "font-size": narrow ? 11 : 12, fill: "var(--text1)" });
        cfg.data[i].forEach((v, j) => {
          const t = Math.max(0, Math.min(1, (mag(v) - m0) / (m1 - m0)));
          const fill = RAMP[Math.round(t * (RAMP.length - 1))];
          const x = L + j * cw, y = T + i * ch;
          svgEl("rect", { x: x + 1, y: y + 1, width: cw - 2, height: ch - 2, rx: 3, fill }, svg);
          if (isDiag(i, j)) svgEl("rect", { x: x + 0.5, y: y + 0.5, width: cw - 1, height: ch - 1, rx: 4, fill: "none", stroke: "var(--text1)", "stroke-width": 2 }, svg);
          const over = mag(v) > m1;
          text(svg, x + cw / 2, y + ch / 2 + 4, fmtNum(v, cfg.d) + (over ? "*" : ""), {
            "text-anchor": "middle", "font-size": narrow ? 10 : 12, fill: lum(fill) > 0.32 ? "#0b0b0b" : "#ffffff",
            "font-weight": isDiag(i, j) ? 700 : 400 });
          const hit = svgEl("rect", { x, y, width: cw, height: ch, fill: "transparent" }, svg);
          bindTip(hit, `<b>${r}</b> → ${cfg.colName || "column"} <b>${cfg.cols[j]}</b><br>${cfg.valueName || "Value"}: <b>${fmtNum(v, cfg.d)}</b>` +
            (isDiag(i, j) ? `<br><span class="muted">${cfg.diagNote || "own model"}</span>` : "") +
            (over ? `<br><span class="muted">beyond the color scale (capped)</span>` : ""));
        });
      });
    }, plot);
  }

  window.AWM = { dots, lines, heat };
})();
