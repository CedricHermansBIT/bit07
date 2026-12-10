// Linear regression: gradient descent on the cost surface, with and without feature scaling.
(function () {
  const root = document.getElementById('gd-demo');
  if (!root || !window.Plotly) return;

  const $ = (sel) => root.querySelector(sel);
  const contourDiv = $('[data-contour]');
  const fitDiv = $('[data-fit]');
  const lrSlider = $('[data-lr]');
  const lrLabel = $('[data-lr-value]');
  const scaleBox = $('[data-scale]');
  const playBtn = $('[data-play]');
  const stats = $('[data-stats]');
  const message = $('[data-message]');

  // Fixed data set: gene expression vs drug dose
  let seed = 3;
  const rand = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
  const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
  const xs = Array.from({ length: 30 }, () => 0.5 + rand() * 9.5);
  const ys = xs.map((x) => 2 + 0.8 * x + gauss() * 0.9);
  const m = xs.length;
  const xMean = xs.reduce((a, b) => a + b, 0) / m;
  const xStd = Math.sqrt(xs.reduce((a, b) => a + (b - xMean) ** 2, 0) / m);

  const START = { raw: [-3, 2.4], scaled: [-3, 4.6] };
  const RANGE = { raw: { t0: [-6, 10], t1: [-1, 3] }, scaled: { t0: [-6, 14], t1: [-2, 6] } };

  let scaled = false;
  let theta, path, costs, timer = null;

  const feature = (x) => (scaled ? (x - xMean) / xStd : x);
  const cost = (t0, t1) => {
    let s = 0;
    for (let i = 0; i < m; i++) { const e = t0 + t1 * feature(xs[i]) - ys[i]; s += e * e; }
    return s / (2 * m);
  };
  // Map slider (0..100) to a learning rate on a log scale
  const lrFromSlider = (v) => Math.pow(10, -3 + (v / 100) * 3.2);
  const lr = () => lrFromSlider(parseFloat(lrSlider.value));

  function grid() {
    const r = scaled ? RANGE.scaled : RANGE.raw;
    const n = 60;
    const t0 = Array.from({ length: n }, (_, i) => r.t0[0] + (i * (r.t0[1] - r.t0[0])) / (n - 1));
    const t1 = Array.from({ length: n }, (_, i) => r.t1[0] + (i * (r.t1[1] - r.t1[0])) / (n - 1));
    // z[row = t1][col = t0]; log scale makes the valley visible
    const z = t1.map((b) => t0.map((a) => Math.log10(cost(a, b) + 1e-3)));
    return { t0, t1, z, r };
  }
  let g;

  function reset() {
    stop();
    theta = [...(scaled ? START.scaled : START.raw)];
    path = [[...theta]];
    costs = [cost(...theta)];
    message.textContent = '';
    g = grid();
    drawAll(true);
  }

  function step() {
    let g0 = 0, g1 = 0;
    for (let i = 0; i < m; i++) {
      const f = feature(xs[i]);
      const e = theta[0] + theta[1] * f - ys[i];
      g0 += e; g1 += e * f;
    }
    const a = lr();
    theta = [theta[0] - (a * g0) / m, theta[1] - (a * g1) / m];
    path.push([...theta]);
    const c = cost(...theta);
    costs.push(c);
    if (!isFinite(c) || c > 1e6) {
      stop();
      message.innerHTML = '💥 <strong>Diverged!</strong> The learning rate is too large: every step overshoots the valley and the cost explodes.';
      return false;
    }
    const prev = costs[costs.length - 2];
    if (Math.abs(prev - c) < 1e-7 * Math.max(1, prev)) {
      stop();
      message.innerHTML = `✅ <strong>Converged</strong> after ${path.length - 1} steps.`;
      return false;
    }
    if (path.length > 400) {
      stop();
      message.innerHTML = '⏱️ Stopped after 400 steps without converging. Try a larger learning rate, or scale the feature.';
      return false;
    }
    return true;
  }

  function drawAll(full) {
    const { t0, t1, z, r } = g;
    const clip = (v, [lo, hi]) => Math.max(lo, Math.min(hi, v));
    const px = path.map((p) => clip(p[0], r.t0));
    const py = path.map((p) => clip(p[1], r.t1));
    const contour = [
      { x: t0, y: t1, z, type: 'contour', colorscale: 'Blues', reversescale: true, showscale: false, contours: { coloring: 'heatmap' }, line: { width: 0.5, color: 'rgba(255,255,255,.5)' }, hoverinfo: 'skip' },
      { x: px, y: py, type: 'scatter', mode: 'lines+markers', line: { color: '#e11d48', width: 2 }, marker: { size: 4, color: '#e11d48' }, hoverinfo: 'skip' },
      { x: [px[px.length - 1]], y: [py[py.length - 1]], type: 'scatter', mode: 'markers', marker: { size: 11, color: '#fff', line: { color: '#e11d48', width: 3 } }, hoverinfo: 'skip' },
    ];
    const cl = {
      margin: { t: 10, r: 10, b: 44, l: 50 }, showlegend: false, font: { size: 11, family: 'Inter, sans-serif' },
      xaxis: { title: { text: 'θ₀ (intercept)' }, range: r.t0, fixedrange: true },
      yaxis: { title: { text: scaled ? 'θ₁ (slope, scaled x)' : 'θ₁ (slope)' }, range: r.t1, fixedrange: true },
    };

    const [a, b] = theta;
    const line = (x) => (scaled ? a + b * ((x - xMean) / xStd) : a + b * x);
    const fit = [
      { x: xs, y: ys, type: 'scatter', mode: 'markers', marker: { color: '#0ea5e9', size: 7, opacity: 0.8 }, hoverinfo: 'skip' },
      { x: [0, 10], y: [line(0), line(10)], type: 'scatter', mode: 'lines', line: { color: '#e11d48', width: 3 }, hoverinfo: 'skip' },
    ];
    const fl = {
      margin: { t: 10, r: 10, b: 44, l: 44 }, showlegend: false, font: { size: 11, family: 'Inter, sans-serif' },
      xaxis: { title: { text: 'Drug dose (μM)' }, range: [0, 10], fixedrange: true },
      yaxis: { title: { text: 'Gene expression' }, range: [-2, 14], fixedrange: true },
    };
    const cfg = { displayModeBar: false, responsive: true };
    if (full) {
      Plotly.newPlot(contourDiv, contour, cl, cfg);
      Plotly.newPlot(fitDiv, fit, fl, cfg);
    } else {
      Plotly.react(contourDiv, contour, cl, cfg);
      Plotly.react(fitDiv, fit, fl, cfg);
    }
    const c = costs[costs.length - 1];
    stats.innerHTML = `Step <strong>${path.length - 1}</strong> · θ₀ = <strong>${fmt(a)}</strong> · θ₁ = <strong>${fmt(b)}</strong> · cost J(θ) = <strong>${fmt(c)}</strong>`;
  }
  const fmt = (v) => (!isFinite(v) ? '∞' : Math.abs(v) >= 1e4 ? v.toExponential(1) : v.toFixed(3));

  function stop() {
    if (timer) { clearInterval(timer); timer = null; }
    playBtn.textContent = '▶ Run';
  }
  function play() {
    if (timer) { stop(); return; }
    if (message.textContent) reset();
    playBtn.textContent = '⏸ Pause';
    timer = setInterval(() => {
      const more = step();
      drawAll(false);
      if (!more) stop();
    }, 60);
  }

  function updateLrLabel() { lrLabel.textContent = lr() < 0.01 ? lr().toFixed(4) : lr().toFixed(3); }

  lrSlider.addEventListener('input', () => { updateLrLabel(); reset(); });
  scaleBox.addEventListener('change', () => { scaled = scaleBox.checked; reset(); });
  playBtn.addEventListener('click', play);
  $('[data-step]').addEventListener('click', () => { stop(); if (message.textContent) reset(); step(); drawAll(false); });
  $('[data-reset]').addEventListener('click', reset);

  updateLrLabel();
  reset();
})();
