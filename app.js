/* Interactive Customer Segmentation Dashboard (Deterministic K-Means++) */

(function () {
  "use strict";

  // Calm, high-contrast muted palette readable on both light and dark canvases
  const PALETTE = [
    "#2563eb", // cobalt
    "#059669", // emerald
    "#d97706", // amber
    "#dc2626", // crimson
    "#7c3aed", // violet
    "#0891b2", // teal
    "#db2777", // rose
    "#65a30d", // moss
  ];

  const K_MIN = 2;
  const K_MAX = 8;

  const AXIS_META = {
    "income-score": {
      x: "income",
      y: "score",
      xLabel: "Annual Income (k$)",
      yLabel: "Spending Score (1–100)",
      title: "Annual Income vs Spending Score",
    },
    "age-score": {
      x: "age",
      y: "score",
      xLabel: "Age (years)",
      yLabel: "Spending Score (1–100)",
      title: "Age vs Spending Score",
    },
    "age-income": {
      x: "age",
      y: "income",
      xLabel: "Age (years)",
      yLabel: "Annual Income (k$)",
      title: "Age vs Annual Income",
    },
  };

  const state = {
    datasetName: "Mall_Customers.csv",
    rawRows: [],
    k: 5,
    featureMode: "2d", // "2d" | "3d"
    axisPair: "income-score",
    gender: "All",
    activeSegment: null,
    search: "",
    sortKey: "id",
    sortDir: "asc",
    modelCache: new Map(), // key: `${featureMode}:${k}` -> model
    diagnostics: [],
    currentModel: null,
  };

  const el = {};

  function cacheElements() {
    [
      "dataset-badge",
      "csv-upload",
      "export-csv",
      "theme-toggle",
      "theme-icon",
      "kpi-count",
      "kpi-count-meta",
      "kpi-income",
      "kpi-income-meta",
      "kpi-score",
      "kpi-score-meta",
      "kpi-silhouette",
      "kpi-sil-meta",
      "k-selector",
      "axis-select",
      "feature-select",
      "gender-filter",
      "reset-filters",
      "status-banner",
      "scatter-title",
      "scatter-legend",
      "scatter-chart",
      "tooltip",
      "elbow-chart",
      "silhouette-chart",
      "inertia-readout",
      "best-k-readout",
      "persona-grid",
      "pred-age",
      "pred-age-val",
      "pred-income",
      "pred-income-val",
      "pred-score",
      "pred-score-val",
      "prediction-result",
      "table-count",
      "table-search",
      "table-body",
    ].forEach((id) => {
      el[id] = document.getElementById(id);
    });
  }

  /* -------------------- Math & K-Means++ -------------------- */

  function createRng(seed) {
    let s = seed >>> 0;
    return function () {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function sqDist(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
      const d = a[i] - b[i];
      sum += d * d;
    }
    return sum;
  }

  function getFeatureCols(featureMode) {
    return featureMode === "3d" ? ["age", "income", "score"] : ["income", "score"];
  }

  function computeScaler(rows, cols) {
    const means = cols.map(
      (c) => rows.reduce((acc, r) => acc + r[c], 0) / rows.length
    );
    const stds = cols.map((c, idx) => {
      const variance =
        rows.reduce((acc, r) => acc + (r[c] - means[idx]) ** 2, 0) /
        rows.length;
      return Math.sqrt(variance) || 1;
    });
    return { cols, means, stds };
  }

  function scaleRow(row, scaler) {
    return scaler.cols.map((c, i) => (row[c] - scaler.means[i]) / scaler.stds[i]);
  }

  function kmeansPlusPlusInit(points, k, rng) {
    const centroids = [points[Math.floor(rng() * points.length)].slice()];
    while (centroids.length < k) {
      const dists = points.map((p) =>
        Math.min(...centroids.map((c) => sqDist(p, c)))
      );
      const total = dists.reduce((a, b) => a + b, 0);
      if (total === 0) {
        centroids.push(points[Math.floor(rng() * points.length)].slice());
        continue;
      }
      let r = rng() * total;
      let chosen = points.length - 1;
      for (let i = 0; i < dists.length; i++) {
        r -= dists[i];
        if (r <= 0) {
          chosen = i;
          break;
        }
      }
      centroids.push(points[chosen].slice());
    }
    return centroids;
  }

  function runSingleKMeans(points, k, seed) {
    const rng = createRng(seed);
    let centroids = kmeansPlusPlusInit(points, k, rng);
    const labels = new Array(points.length).fill(0);
    const dim = points[0].length;

    for (let iter = 0; iter < 60; iter++) {
      let changed = false;
      for (let i = 0; i < points.length; i++) {
        let best = 0;
        let bestD = Infinity;
        for (let c = 0; c < k; c++) {
          const d = sqDist(points[i], centroids[c]);
          if (d < bestD) {
            bestD = d;
            best = c;
          }
        }
        if (labels[i] !== best) {
          labels[i] = best;
          changed = true;
        }
      }

      const sums = Array.from({ length: k }, () => new Array(dim).fill(0));
      const counts = new Array(k).fill(0);
      for (let i = 0; i < points.length; i++) {
        const c = labels[i];
        counts[c]++;
        for (let d = 0; d < dim; d++) sums[c][d] += points[i][d];
      }

      for (let c = 0; c < k; c++) {
        if (counts[c] > 0) {
          for (let d = 0; d < dim; d++) centroids[c][d] = sums[c][d] / counts[c];
        } else {
          centroids[c] = points[Math.floor(rng() * points.length)].slice();
        }
      }

      if (!changed) break;
    }

    let inertia = 0;
    for (let i = 0; i < points.length; i++) {
      inertia += sqDist(points[i], centroids[labels[i]]);
    }
    return { labels, centroids, inertia };
  }

  function computeSilhouette(points, labels, k) {
    const n = points.length;
    if (k <= 1 || n <= k) return 0;
    const clusters = Array.from({ length: k }, () => []);
    for (let i = 0; i < n; i++) clusters[labels[i]].push(i);

    let total = 0;
    for (let i = 0; i < n; i++) {
      const own = clusters[labels[i]];
      if (own.length <= 1) continue;

      let a = 0;
      for (let j = 0; j < own.length; j++) {
        if (own[j] !== i) a += Math.sqrt(sqDist(points[i], points[own[j]]));
      }
      a /= own.length - 1;

      let b = Infinity;
      for (let c = 0; c < k; c++) {
        if (c === labels[i] || clusters[c].length === 0) continue;
        let avg = 0;
        for (let j = 0; j < clusters[c].length; j++) {
          avg += Math.sqrt(sqDist(points[i], points[clusters[c][j]]));
        }
        avg /= clusters[c].length;
        if (avg < b) b = avg;
      }

      const denom = Math.max(a, b);
      total += denom > 0 ? (b - a) / denom : 0;
    }
    return total / n;
  }

  function labelPersona(stats, overall) {
    const incHigh = stats.avgIncome > overall.income * 1.12;
    const incLow = stats.avgIncome < overall.income * 0.82;
    const scoreHigh = stats.avgScore > overall.score * 1.15;
    const scoreLow = stats.avgScore < overall.score * 0.78;
    const younger = stats.avgAge < overall.age * 0.86;
    const older = stats.avgAge > overall.age * 1.16;

    if (incHigh && scoreHigh) {
      return {
        name: "Prime VIPs",
        action: "Prioritize loyalty perks, early launches, and high-margin bundles.",
      };
    }
    if (incHigh && scoreLow) {
      return {
        name: "Cautious Earners",
        action: "Use value-driven messaging, quality guarantees, and targeted retargeting.",
      };
    }
    if (incLow && scoreHigh) {
      return {
        name: "Active Spenders",
        action: "Engage with social campaigns, flash promos, and entry-tier rewards.",
      };
    }
    if (incLow && scoreLow) {
      return {
        name: "Budget Conscious",
        action: "Offer essential bundles, seasonal discounts, and low-friction promos.",
      };
    }
    if (younger) {
      return {
        name: "Emerging Shoppers",
        action: "Nurture repeat habits with mobile-first offers and referral incentives.",
      };
    }
    if (older) {
      return {
        name: "Steady Regulars",
        action: "Maintain retention through reliability, clear pricing, and email digests.",
      };
    }
    return {
      name: "Core Mainstream",
      action: "Cross-sell complementary categories to lift average order frequency.",
    };
  }

  function fitModel(rows, k, featureMode) {
    const cols = getFeatureCols(featureMode);
    const scaler = computeScaler(rows, cols);
    const points = rows.map((r) => scaleRow(r, scaler));

    // Deterministic multi-start K-Means++ (12 restarts)
    let best = null;
    for (let r = 0; r < 12; r++) {
      const candidate = runSingleKMeans(points, k, 42 + r * 997 + k * 31);
      if (!best || candidate.inertia < best.inertia) best = candidate;
    }

    const overall = {
      age: rows.reduce((a, r) => a + r.age, 0) / rows.length,
      income: rows.reduce((a, r) => a + r.income, 0) / rows.length,
      score: rows.reduce((a, r) => a + r.score, 0) / rows.length,
    };

    // Order clusters deterministically by average income descending, then score descending
    const rawOrder = Array.from({ length: k }, (_, c) => {
      const idxs = [];
      for (let i = 0; i < best.labels.length; i++) {
        if (best.labels[i] === c) idxs.push(i);
      }
      const avgIncome = idxs.length
        ? idxs.reduce((a, i) => a + rows[i].income, 0) / idxs.length
        : 0;
      const avgScore = idxs.length
        ? idxs.reduce((a, i) => a + rows[i].score, 0) / idxs.length
        : 0;
      return { oldId: c, avgIncome, avgScore };
    }).sort((a, b) => b.avgIncome - a.avgIncome || b.avgScore - a.avgScore);

    const remap = {};
    rawOrder.forEach((entry, newId) => {
      remap[entry.oldId] = newId;
    });

    const labels = best.labels.map((l) => remap[l]);
    const centroidsScaled = rawOrder.map((entry) => best.centroids[entry.oldId]);
    const silhouette = computeSilhouette(points, labels, k);

    // Build segment summaries & deduplicate persona names
    const usedNames = {};
    const segments = Array.from({ length: k }, (_, segId) => {
      const members = rows.filter((_, idx) => labels[idx] === segId);
      const count = members.length;
      const avgAge = count ? members.reduce((a, r) => a + r.age, 0) / count : 0;
      const avgIncome = count
        ? members.reduce((a, r) => a + r.income, 0) / count
        : 0;
      const avgScore = count
        ? members.reduce((a, r) => a + r.score, 0) / count
        : 0;
      const femaleCount = members.filter((r) => r.gender === "Female").length;
      const persona = labelPersona({ avgAge, avgIncome, avgScore }, overall);
      usedNames[persona.name] = (usedNames[persona.name] || 0) + 1;
      const displayName =
        usedNames[persona.name] > 1
          ? `${persona.name} ${usedNames[persona.name]}`
          : persona.name;

      return {
        id: segId,
        name: displayName,
        action: persona.action,
        color: PALETTE[segId % PALETTE.length],
        count,
        share: rows.length ? (count / rows.length) * 100 : 0,
        avgAge,
        avgIncome,
        avgScore,
        femalePct: count ? (femaleCount / count) * 100 : 0,
        centroidScaled: centroidsScaled[segId],
      };
    });

    return {
      k,
      featureMode,
      scaler,
      labels,
      inertia: best.inertia,
      silhouette,
      segments,
    };
  }

  function recomputeDiagnostics() {
    state.diagnostics = [];
    const maxK = Math.min(K_MAX, Math.max(K_MIN, state.rawRows.length - 1));
    for (let k = K_MIN; k <= maxK; k++) {
      const key = `${state.featureMode}:${k}`;
      if (!state.modelCache.has(key)) {
        state.modelCache.set(key, fitModel(state.rawRows, k, state.featureMode));
      }
      const m = state.modelCache.get(key);
      state.diagnostics.push({
        k,
        inertia: m.inertia,
        silhouette: m.silhouette,
      });
    }
    state.currentModel = state.modelCache.get(`${state.featureMode}:${state.k}`);
  }

  /* -------------------- Filtering -------------------- */

  function getClusteredRows() {
    const m = state.currentModel;
    return state.rawRows.map((row, idx) => {
      const segId = m.labels[idx];
      const seg = m.segments[segId];
      return {
        ...row,
        segId,
        label: seg.name,
        color: seg.color,
      };
    });
  }

  function getFilteredRows() {
    return getClusteredRows().filter((r) => {
      if (state.gender !== "All" && r.gender !== state.gender) return false;
      if (state.activeSegment !== null && r.segId !== state.activeSegment) {
        return false;
      }
      return true;
    });
  }

  /* -------------------- SVG Helpers -------------------- */

  function svgEl(tag, attrs = {}) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, String(v)));
    return node;
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function renderScatter() {
    const svg = el["scatter-chart"];
    svg.innerHTML = "";
    const meta = AXIS_META[state.axisPair];
    el["scatter-title"].textContent = meta.title;

    const allRows = getClusteredRows();
    const m = state.currentModel;
    const W = 760;
    const H = 410;
    const pad = { top: 20, right: 24, bottom: 48, left: 56 };
    const iw = W - pad.left - pad.right;
    const ih = H - pad.top - pad.bottom;

    const xVals = allRows.map((r) => r[meta.x]);
    const yVals = allRows.map((r) => r[meta.y]);
    const xMin = Math.floor(Math.min(...xVals) * 0.92);
    const xMax = Math.ceil(Math.max(...xVals) * 1.05);
    const yMin = Math.max(0, Math.floor(Math.min(...yVals) - 4));
    const yMax = Math.ceil(Math.max(...yVals) + 6);

    const sx = (v) => pad.left + ((v - xMin) / Math.max(1, xMax - xMin)) * iw;
    const sy = (v) => pad.top + ih - ((v - yMin) / Math.max(1, yMax - yMin)) * ih;

    const border = cssVar("--border");
    const muted = cssVar("--text-muted");
    const textCol = cssVar("--text");
    const bgCol = cssVar("--surface");

    // Gridlines & ticks
    for (let i = 0; i <= 4; i++) {
      const yVal = yMin + ((yMax - yMin) * i) / 4;
      const y = sy(yVal);
      svg.appendChild(
        svgEl("line", {
          x1: pad.left,
          x2: W - pad.right,
          y1: y,
          y2: y,
          stroke: border,
          "stroke-dasharray": i === 0 ? "none" : "3 4",
        })
      );
      const t = svgEl("text", {
        x: pad.left - 10,
        y: y + 4,
        "text-anchor": "end",
        fill: muted,
        "font-size": 11,
        "font-family": "JetBrains Mono, monospace",
      });
      t.textContent = Math.round(yVal);
      svg.appendChild(t);

      const xVal = xMin + ((xMax - xMin) * i) / 4;
      const x = sx(xVal);
      const tx = svgEl("text", {
        x,
        y: H - pad.bottom + 20,
        "text-anchor": "middle",
        fill: muted,
        "font-size": 11,
        "font-family": "JetBrains Mono, monospace",
      });
      tx.textContent = Math.round(xVal);
      svg.appendChild(tx);
    }

    // Axis titles
    const xLabel = svgEl("text", {
      x: pad.left + iw / 2,
      y: H - 8,
      "text-anchor": "middle",
      fill: muted,
      "font-size": 11.5,
    });
    xLabel.textContent = meta.xLabel;
    svg.appendChild(xLabel);

    const yLabel = svgEl("text", {
      x: 16,
      y: pad.top + ih / 2,
      "text-anchor": "middle",
      fill: muted,
      "font-size": 11.5,
      transform: `rotate(-90 16 ${pad.top + ih / 2})`,
    });
    yLabel.textContent = meta.yLabel;
    svg.appendChild(yLabel);

    // Data points
    allRows.forEach((r) => {
      const genderMatch = state.gender === "All" || r.gender === state.gender;
      const segMatch = state.activeSegment === null || r.segId === state.activeSegment;
      const visible = genderMatch && segMatch;
      const circle = svgEl("circle", {
        cx: sx(r[meta.x]),
        cy: sy(r[meta.y]),
        r: visible ? 5.2 : 3.6,
        fill: r.color,
        "fill-opacity": visible ? 0.84 : 0.14,
        stroke: visible ? bgCol : "none",
        "stroke-width": 1.2,
        style: "cursor:pointer; transition: fill-opacity 150ms ease, r 150ms ease;",
      });

      circle.addEventListener("mouseenter", (evt) => {
        showTooltip(evt, r);
        circle.setAttribute("r", "7.2");
        circle.setAttribute("fill-opacity", "1");
      });
      circle.addEventListener("mousemove", (evt) => moveTooltip(evt));
      circle.addEventListener("mouseleave", () => {
        el["tooltip"].hidden = true;
        circle.setAttribute("r", visible ? "5.2" : "3.6");
        circle.setAttribute("fill-opacity", visible ? "0.84" : "0.14");
      });
      circle.addEventListener("click", () => toggleSegment(r.segId));
      svg.appendChild(circle);
    });

    // Centroids (+)
    m.segments.forEach((seg) => {
      const cxKey =
        meta.x === "age" ? "avgAge" : meta.x === "income" ? "avgIncome" : "avgScore";
      const cyKey =
        meta.y === "age" ? "avgAge" : meta.y === "income" ? "avgIncome" : "avgScore";
      const cx = sx(seg[cxKey]);
      const cy = sy(seg[cyKey]);
      const active = state.activeSegment === null || state.activeSegment === seg.id;
      const g = svgEl("g", { opacity: active ? 1 : 0.25 });
      g.appendChild(
        svgEl("circle", {
          cx,
          cy,
          r: 9,
          fill: bgCol,
          stroke: textCol,
          "stroke-width": 1.6,
        })
      );
      g.appendChild(
        svgEl("line", {
          x1: cx - 4,
          x2: cx + 4,
          y1: cy,
          y2: cy,
          stroke: seg.color,
          "stroke-width": 2,
        })
      );
      g.appendChild(
        svgEl("line", {
          x1: cx,
          x2: cx,
          y1: cy - 4,
          y2: cy + 4,
          stroke: seg.color,
          "stroke-width": 2,
        })
      );
      svg.appendChild(g);
    });

    // Inline legend chips
    el["scatter-legend"].innerHTML = "";
    m.segments.forEach((seg) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "legend-chip";
      if (state.activeSegment === seg.id) btn.classList.add("is-active");
      if (state.activeSegment !== null && state.activeSegment !== seg.id) {
        btn.classList.add("is-dimmed");
      }
      btn.innerHTML = `<span class="dot" style="background:${seg.color}"></span>${seg.name}`;
      btn.addEventListener("click", () => toggleSegment(seg.id));
      el["scatter-legend"].appendChild(btn);
    });
  }

  function showTooltip(evt, r) {
    el["tooltip"].hidden = false;
    el["tooltip"].innerHTML = `
      <div class="tooltip-title">
        <span class="dot" style="background:${r.color}"></span>
        Customer #${r.id}
      </div>
      <div class="tooltip-row"><span>Segment</span><span>${r.label}</span></div>
      <div class="tooltip-row"><span>Gender</span><span>${r.gender}</span></div>
      <div class="tooltip-row"><span>Age</span><span>${r.age} yrs</span></div>
      <div class="tooltip-row"><span>Income</span><span>$${r.income}k</span></div>
      <div class="tooltip-row"><span>Score</span><span>${r.score} / 100</span></div>
    `;
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    const t = el["tooltip"];
    const offset = 14;
    let left = evt.clientX + offset;
    let top = evt.clientY + offset;
    if (left + 200 > window.innerWidth) left = evt.clientX - 200;
    if (top + 140 > window.innerHeight) top = evt.clientY - 140;
    t.style.left = `${left}px`;
    t.style.top = `${top}px`;
  }

  function renderMiniLineChart(svg, metricKey, decimals) {
    svg.innerHTML = "";
    const pts = state.diagnostics;
    if (!pts.length) return;

    const W = 360;
    const H = 150;
    const pad = { top: 14, right: 16, bottom: 26, left: 44 };
    const iw = W - pad.left - pad.right;
    const ih = H - pad.top - pad.bottom;

    const vals = pts.map((p) => p[metricKey]);
    const vMin = Math.min(...vals) * (metricKey === "silhouette" ? 0.92 : 0.85);
    const vMax = Math.max(...vals) * (metricKey === "silhouette" ? 1.06 : 1.08);
    const kMin = pts[0].k;
    const kMax = pts[pts.length - 1].k;

    const sx = (k) =>
      pad.left + ((k - kMin) / Math.max(1, kMax - kMin)) * iw;
    const sy = (v) =>
      pad.top + ih - ((v - vMin) / Math.max(1e-6, vMax - vMin)) * ih;

    const border = cssVar("--border");
    const muted = cssVar("--text-muted");
    const textCol = cssVar("--text");
    const surface = cssVar("--surface");

    for (let i = 0; i <= 2; i++) {
      const val = vMin + ((vMax - vMin) * i) / 2;
      const y = sy(val);
      svg.appendChild(
        svgEl("line", {
          x1: pad.left,
          x2: W - pad.right,
          y1: y,
          y2: y,
          stroke: border,
          "stroke-dasharray": i === 0 ? "none" : "2 3",
        })
      );
      const t = svgEl("text", {
        x: pad.left - 8,
        y: y + 4,
        "text-anchor": "end",
        fill: muted,
        "font-size": 10,
        "font-family": "JetBrains Mono, monospace",
      });
      t.textContent = decimals === 0 ? Math.round(val) : val.toFixed(decimals);
      svg.appendChild(t);
    }

    const d = pts
      .map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.k)},${sy(p[metricKey])}`)
      .join(" ");
    svg.appendChild(
      svgEl("path", {
        d,
        fill: "none",
        stroke: textCol,
        "stroke-width": 1.8,
      })
    );

    pts.forEach((p) => {
      const active = p.k === state.k;
      const c = svgEl("circle", {
        cx: sx(p.k),
        cy: sy(p[metricKey]),
        r: active ? 5.8 : 4,
        fill: active ? textCol : surface,
        stroke: textCol,
        "stroke-width": 1.6,
        style: "cursor:pointer",
      });
      c.addEventListener("click", () => {
        state.k = p.k;
        state.activeSegment = null;
        renderAll();
      });
      svg.appendChild(c);

      const lbl = svgEl("text", {
        x: sx(p.k),
        y: H - 7,
        "text-anchor": "middle",
        fill: active ? textCol : muted,
        "font-weight": active ? "600" : "400",
        "font-size": 10.5,
        "font-family": "JetBrains Mono, monospace",
      });
      lbl.textContent = `K=${p.k}`;
      svg.appendChild(lbl);
    });
  }

  function renderDiagnostics() {
    const m = state.currentModel;
    el["inertia-readout"].textContent = `WCSS ${m.inertia.toFixed(1)}`;
    const best = state.diagnostics.reduce(
      (a, b) => (b.silhouette > a.silhouette ? b : a),
      state.diagnostics[0]
    );
    el["best-k-readout"].textContent = `Best K=${best.k} (${best.silhouette.toFixed(2)})`;
    renderMiniLineChart(el["elbow-chart"], "inertia", 0);
    renderMiniLineChart(el["silhouette-chart"], "silhouette", 2);
  }

  function renderKPIs() {
    const rows = getFilteredRows();
    const total = state.rawRows.length;
    el["kpi-count"].textContent = rows.length;
    el["kpi-count-meta"].textContent =
      rows.length === total
        ? `${state.k} segments active`
        : `${Math.round((rows.length / total) * 100)}% of ${total} records`;

    const avgInc = rows.length
      ? rows.reduce((a, r) => a + r.income, 0) / rows.length
      : 0;
    const avgScore = rows.length
      ? rows.reduce((a, r) => a + r.score, 0) / rows.length
      : 0;

    el["kpi-income"].textContent = rows.length ? `$${avgInc.toFixed(1)}k` : "—";
    el["kpi-score"].textContent = rows.length ? avgScore.toFixed(1) : "—";

    const sil = state.currentModel.silhouette;
    el["kpi-silhouette"].textContent = sil.toFixed(3);
    el["kpi-sil-meta"].textContent =
      sil >= 0.5
        ? "Strong separation"
        : sil >= 0.35
        ? "Moderate separation"
        : "Overlapping clusters";
  }

  function renderPersonas() {
    el["persona-grid"].innerHTML = "";
    state.currentModel.segments.forEach((seg) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "persona-card";
      if (state.activeSegment === seg.id) btn.classList.add("is-active");
      if (state.activeSegment !== null && state.activeSegment !== seg.id) {
        btn.classList.add("is-dimmed");
      }

      btn.innerHTML = `
        <div class="persona-top">
          <div class="persona-name-row">
            <span class="dot" style="background:${seg.color}"></span>
            <span class="persona-name">${seg.name}</span>
          </div>
          <span class="persona-share">${seg.count} (${seg.share.toFixed(0)}%)</span>
        </div>
        <div class="share-bar">
          <div class="share-bar-fill" style="width:${seg.share}%; background:${seg.color}"></div>
        </div>
        <div class="persona-stats">
          <div>
            <span class="p-stat-label">Avg Age</span>
            <span class="p-stat-value">${seg.avgAge.toFixed(1)}</span>
          </div>
          <div>
            <span class="p-stat-label">Income</span>
            <span class="p-stat-value">$${seg.avgIncome.toFixed(0)}k</span>
          </div>
          <div>
            <span class="p-stat-label">Score</span>
            <span class="p-stat-value">${seg.avgScore.toFixed(0)}</span>
          </div>
        </div>
        <p class="persona-note">${seg.action}</p>
      `;
      btn.addEventListener("click", () => toggleSegment(seg.id));
      el["persona-grid"].appendChild(btn);
    });
  }

  function renderPrediction() {
    const sample = {
      age: Number(el["pred-age"].value),
      income: Number(el["pred-income"].value),
      score: Number(el["pred-score"].value),
    };
    el["pred-age-val"].textContent = `${sample.age} yrs`;
    el["pred-income-val"].textContent = `$${sample.income}k`;
    el["pred-score-val"].textContent = `${sample.score} / 100`;

    const m = state.currentModel;
    const vec = scaleRow(sample, m.scaler);
    const ranked = m.segments
      .map((seg) => {
        const dist = Math.sqrt(sqDist(vec, seg.centroidScaled));
        const affinity = Math.exp(-dist * 1.15);
        return { seg, dist, affinity };
      })
      .sort((a, b) => a.dist - b.dist);

    const sumAff = ranked.reduce((a, r) => a + r.affinity, 0) || 1;
    const top = ranked[0];

    el["prediction-result"].innerHTML = `
      <div class="pred-heading">
        <span class="dot" style="background:${top.seg.color}"></span>
        ${top.seg.name}
      </div>
      <p class="pred-desc">${top.seg.action}</p>
      <div class="dist-list">
        ${ranked
          .slice(0, 4)
          .map((item) => {
            const pct = Math.round((item.affinity / sumAff) * 100);
            return `
              <div class="dist-row">
                <span class="dist-name">${item.seg.name}</span>
                <div class="dist-track">
                  <div class="dist-fill" style="width:${pct}%; background:${item.seg.color}"></div>
                </div>
                <span class="dist-pct">${pct}%</span>
              </div>
            `;
          })
          .join("")}
      </div>
    `;
  }

  function renderTable() {
    const query = state.search.trim().toLowerCase();
    const rows = getFilteredRows().filter((r) => {
      if (!query) return true;
      return (
        String(r.id).includes(query) ||
        r.gender.toLowerCase().includes(query) ||
        r.label.toLowerCase().includes(query)
      );
    });

    const dir = state.sortDir === "asc" ? 1 : -1;
    rows.sort((a, b) => {
      const av = a[state.sortKey];
      const bv = b[state.sortKey];
      if (typeof av === "string") return av.localeCompare(bv) * dir;
      return (av - bv) * dir;
    });

    el["table-count"].textContent = `Showing ${rows.length} customer${
      rows.length === 1 ? "" : "s"
    }`;

    el["table-body"].innerHTML = rows
      .slice(0, 200)
      .map(
        (r) => `
          <tr>
            <td class="mono">#${r.id}</td>
            <td>${r.gender}</td>
            <td class="mono">${r.age}</td>
            <td class="mono">$${r.income}k</td>
            <td class="mono">${r.score}</td>
            <td>
              <span class="seg-pill">
                <span class="dot" style="background:${r.color}"></span>
                ${r.label}
              </span>
            </td>
          </tr>
        `
      )
      .join("");
  }

  function renderKButtons() {
    el["k-selector"].innerHTML = "";
    const maxK = Math.min(K_MAX, Math.max(K_MIN, state.rawRows.length - 1));
    for (let k = K_MIN; k <= maxK; k++) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "pill" + (k === state.k ? " is-active" : "");
      b.textContent = String(k);
      b.addEventListener("click", () => {
        state.k = k;
        state.activeSegment = null;
        renderAll();
      });
      el["k-selector"].appendChild(b);
    }
  }

  function renderAll() {
    recomputeDiagnostics();
    el["dataset-badge"].textContent = `${state.datasetName} · ${state.rawRows.length} records`;
    el["reset-filters"].hidden = state.activeSegment === null;
    renderKButtons();
    renderKPIs();
    renderScatter();
    renderDiagnostics();
    renderPersonas();
    renderPrediction();
    renderTable();
  }

  function toggleSegment(segId) {
    state.activeSegment = state.activeSegment === segId ? null : segId;
    el["reset-filters"].hidden = state.activeSegment === null;
    renderKPIs();
    renderScatter();
    renderPersonas();
    renderTable();
  }

  function showStatus(msg) {
    el["status-banner"].textContent = msg;
    el["status-banner"].hidden = false;
  }

  /* -------------------- CSV Import & Export -------------------- */

  function parseCsv(text) {
    const lines = text
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    if (lines.length < 4) throw new Error("CSV must contain a header and at least 3 rows.");

    const headers = lines[0].split(",").map((h) => h.trim().toLowerCase());
    const findIdx = (patterns) =>
      headers.findIndex((h) => patterns.some((p) => h.includes(p)));

    const idIdx = findIdx(["customerid", "id"]);
    const genderIdx = findIdx(["gender", "sex"]);
    const ageIdx = findIdx(["age"]);
    const incomeIdx = findIdx(["income"]);
    const scoreIdx = findIdx(["spending", "score"]);

    if (ageIdx < 0 || incomeIdx < 0 || scoreIdx < 0) {
      throw new Error(
        "CSV must include Age, Annual Income, and Spending Score columns."
      );
    }

    const parsed = [];
    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(",").map((c) => c.trim());
      const age = Number(cols[ageIdx]);
      const income = Number(cols[incomeIdx]);
      const score = Number(cols[scoreIdx]);
      if (!Number.isFinite(age) || !Number.isFinite(income) || !Number.isFinite(score)) {
        continue;
      }
      parsed.push({
        id: idIdx >= 0 && cols[idIdx] ? cols[idIdx] : i,
        gender: genderIdx >= 0 && cols[genderIdx] ? cols[genderIdx] : "Unknown",
        age,
        income,
        score,
      });
    }

    if (parsed.length < 3) throw new Error("Could not parse enough valid numeric rows.");
    return parsed;
  }

  function exportCsv() {
    const rows = getFilteredRows();
    const header = "CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100),SegmentID,Segment";
    const body = rows.map(
      (r) => `${r.id},${r.gender},${r.age},${r.income},${r.score},${r.segId},"${r.label}"`
    );
    const blob = new Blob([[header, ...body].join("\n")], {
      type: "text/csv;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `segmented_customers_k${state.k}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  /* -------------------- Theme & Events -------------------- */

  function syncThemeIcon() {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    el["theme-icon"].textContent = dark ? "☀" : "☾";
  }

  function bindEvents() {
    el["theme-toggle"].addEventListener("click", () => {
      const dark = document.documentElement.getAttribute("data-theme") === "dark";
      const next = dark ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("cs-theme", next);
      syncThemeIcon();
      renderScatter();
      renderDiagnostics();
    });

    el["axis-select"].addEventListener("change", (e) => {
      state.axisPair = e.target.value;
      renderScatter();
    });

    el["feature-select"].addEventListener("change", (e) => {
      state.featureMode = e.target.value;
      state.activeSegment = null;
      renderAll();
    });

    el["gender-filter"].addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-gender]");
      if (!btn) return;
      state.gender = btn.dataset.gender;
      el["gender-filter"]
        .querySelectorAll(".pill")
        .forEach((p) => p.classList.toggle("is-active", p === btn));
      renderKPIs();
      renderScatter();
      renderTable();
    });

    el["reset-filters"].addEventListener("click", () => {
      state.activeSegment = null;
      renderKPIs();
      renderScatter();
      renderPersonas();
      renderTable();
      el["reset-filters"].hidden = true;
    });

    ["pred-age", "pred-income", "pred-score"].forEach((id) => {
      el[id].addEventListener("input", renderPrediction);
    });

    el["table-search"].addEventListener("input", (e) => {
      state.search = e.target.value;
      renderTable();
    });

    document.querySelectorAll(".data-table thead th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (state.sortKey === key) {
          state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        } else {
          state.sortKey = key;
          state.sortDir = "asc";
        }
        renderTable();
      });
    });

    el["export-csv"].addEventListener("click", exportCsv);

    el["csv-upload"].addEventListener("change", async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      try {
        const text = await file.text();
        const rows = parseCsv(text);
        state.rawRows = rows;
        state.datasetName = file.name;
        state.modelCache.clear();
        state.activeSegment = null;
        state.k = Math.min(5, Math.max(K_MIN, rows.length - 1));
        showStatus(`Loaded ${rows.length} customers from ${file.name}.`);
        renderAll();
      } catch (err) {
        showStatus(`Upload failed: ${err.message}`);
      } finally {
        e.target.value = "";
      }
    });
  }

  async function loadDefaultDataset() {
    try {
      const res = await fetch("./Mall_Customers.csv");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const text = await res.text();
      return parseCsv(text);
    } catch {
      if (Array.isArray(window.MALL_CUSTOMERS_DATA) && window.MALL_CUSTOMERS_DATA.length) {
        return window.MALL_CUSTOMERS_DATA.slice();
      }
      throw new Error("Unable to load Mall_Customers.csv");
    }
  }

  async function init() {
    cacheElements();
    syncThemeIcon();
    bindEvents();

    try {
      state.rawRows = await loadDefaultDataset();
      renderAll();
    } catch (err) {
      showStatus(`Error: ${err.message}`);
    }
  }

  init();
})();
