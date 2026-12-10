// Hyperparameter tuning: polynomial degree as a hyperparameter (under- vs overfitting).
(function () {
  const root = document.getElementById('vc-demo');
  if (!root || !window.Plotly) return;

  const $ = (sel) => root.querySelector(sel);
  const fitDiv = $('[data-fit]');
  const curveDiv = $('[data-curve]');
  const degSlider = $('[data-degree]');
  const degLabel = $('[data-degree-value]');
  const verdict = $('[data-verdict]');
  const MAX_DEG = 12;

  let seed = 11;
  const rand = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
  const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
  const truth = (x) => Math.sin(1.6 * Math.PI * x) + 0.6 * x;

  let train, valid, fits, trainErr, validErr, best;

  // Least squares with a tiny ridge term, solved by Gaussian elimination.
  function polyFit(pts, deg) {
    const n = deg + 1;
    const A = Array.from({ length: n }, () => new Array(n).fill(0));
    const b = new Array(n).fill(0);
    pts.forEach(({ x, y }) => {
      const t = 2 * x - 1;
      const pw = [1];
      for (let k = 1; k < n; k++) pw.push(pw[k - 1] * t);
      for (let i = 0; i < n; i++) {
        b[i] += pw[i] * y;
        for (let j = 0; j < n; j++) A[i][j] += pw[i] * pw[j];
      }
    });
    for (let i = 0; i < n; i++) A[i][i] += 1e-9;
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      [A[c], A[p]] = [A[p], A[c]];
      [b[c], b[p]] = [b[p], b[c]];
      for (let r = c + 1; r < n; r++) {
        const f = A[r][c] / A[c][c];
        for (let k = c; k < n; k++) A[r][k] -= f * A[c][k];
        b[r] -= f * b[c];
      }
    }
    const w = new Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
      let s = b[i];
      for (let k = i + 1; k < n; k++) s -= A[i][k] * w[k];
      w[i] = s / A[i][i];
    }
    return (x) => { const t = 2 * x - 1; let v = 0, p = 1; for (let k = 0; k < n; k++) { v += w[k] * p; p *= t; } return v; };
  }
  const mse = (f, pts) => pts.reduce((s, { x, y }) => s + (f(x) - y) ** 2, 0) / pts.length;

  function newData() {
    const sample = (k) => Array.from({ length: k }, () => { const x = rand(); return { x, y: truth(x) + 0.28 * gauss() }; });
    train = sample(16);
    valid = sample(40);
    fits = [];
    trainErr = [];
    validErr = [];
    for (let d = 1; d <= MAX_DEG; d++) {
      const f = polyFit(train, d);
      fits[d] = f;
      trainErr.push(mse(f, train));
      validErr.push(mse(f, valid));
    }
    best = validErr.indexOf(Math.min(...validErr)) + 1;
    draw(true);
  }

  function draw(full) {
    const d = parseInt(degSlider.value, 10);
    degLabel.textContent = d;
    const f = fits[d];
    const grid = Array.from({ length: 200 }, (_, i) => i / 199);
    const cfg = { displayModeBar: false, responsive: true };
    const font = { size: 11, family: 'Inter, sans-serif' };

    const fitTraces = [
      { x: grid, y: grid.map(truth), mode: 'lines', line: { color: '#94a3b8', dash: 'dot', width: 2 }, name: 'True relationship', hoverinfo: 'skip' },
      { x: valid.map((p) => p.x), y: valid.map((p) => p.y), mode: 'markers', marker: { color: 'rgba(0,0,0,0)', size: 7, line: { color: '#f59e0b', width: 1.5 } }, name: 'Validation data', hoverinfo: 'skip' },
      { x: train.map((p) => p.x), y: train.map((p) => p.y), mode: 'markers', marker: { color: '#0ea5e9', size: 8 }, name: 'Training data', hoverinfo: 'skip' },
      { x: grid, y: grid.map(f), mode: 'lines', line: { color: '#e11d48', width: 3 }, name: `Degree ${d} model`, hoverinfo: 'skip' },
    ];
    const fitLayout = {
      margin: { t: 10, r: 10, b: 80, l: 40 }, font,
      legend: { orientation: 'h', x: 0, y: -0.22, yanchor: 'top', font: { size: 10 } },
      xaxis: { title: { text: 'Feature x' }, range: [0, 1], fixedrange: true },
      yaxis: { range: [-1.8, 2.4], fixedrange: true },
    };

    const degrees = Array.from({ length: MAX_DEG }, (_, i) => i + 1);
    const curveTraces = [
      { x: degrees, y: trainErr, mode: 'lines+markers', name: 'Training', line: { color: '#0ea5e9', width: 2.5 }, marker: { size: 6 } },
      { x: degrees, y: validErr, mode: 'lines+markers', name: 'Validation', line: { color: '#f59e0b', width: 2.5 }, marker: { size: 6 } },
      { x: [d], y: [validErr[d - 1]], mode: 'markers', marker: { size: 14, color: '#fff', line: { color: '#e11d48', width: 3 } }, showlegend: false, hoverinfo: 'skip' },
    ];
    const curveLayout = {
      margin: { t: 22, r: 10, b: 80, l: 50 }, font,
      legend: { orientation: 'h', x: 0, y: -0.22, yanchor: 'top', font: { size: 10 } },
      xaxis: { title: { text: 'Polynomial degree (hyperparameter)' }, dtick: 1, range: [0.5, MAX_DEG + 0.5], fixedrange: true },
      yaxis: { title: { text: 'Mean squared error' }, type: 'log', dtick: 1, fixedrange: true },
      shapes: [{ type: 'rect', xref: 'x', yref: 'paper', x0: best - 0.5, x1: best + 0.5, y0: 0, y1: 1, fillcolor: 'rgba(16,185,129,.12)', line: { width: 0 } }],
      annotations: [{ x: best, y: 1, xref: 'x', yref: 'paper', yanchor: 'bottom', text: 'best on validation', showarrow: false, font: { size: 10, color: '#047857' } }],
    };
    if (full) {
      Plotly.newPlot(fitDiv, fitTraces, fitLayout, cfg);
      Plotly.newPlot(curveDiv, curveTraces, curveLayout, cfg);
    } else {
      Plotly.react(fitDiv, fitTraces, fitLayout, cfg);
      Plotly.react(curveDiv, curveTraces, curveLayout, cfg);
    }

    const tr = trainErr[d - 1].toFixed(3), va = validErr[d - 1].toFixed(3);
    let html;
    if (d < best - 1 || (d < best && validErr[d - 1] > 1.5 * validErr[best - 1])) {
      html = `<span class="font-semibold text-sky-700">Underfitting (high bias).</span> The model is too simple to follow the pattern: training <em>and</em> validation error are both high (${tr} / ${va}).`;
    } else if (d > best + 1 && validErr[d - 1] > 1.3 * validErr[best - 1]) {
      html = `<span class="font-semibold text-rose-700">Overfitting (high variance).</span> The curve wiggles through the training points (train error ${tr}) but generalises poorly (validation error ${va}).`;
    } else {
      html = `<span class="font-semibold text-emerald-700">Sweet spot.</span> Low validation error (${va}): complex enough to capture the pattern, simple enough to generalise. The best degree on this data is <strong>${best}</strong>.`;
    }
    verdict.innerHTML = html;
  }

  degSlider.addEventListener('input', () => draw(false));
  $('[data-new]').addEventListener('click', newData);
  newData();
})();
