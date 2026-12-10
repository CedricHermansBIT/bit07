// Introduction: the same samples seen through a supervised and an unsupervised lens.
(function () {
  const root = document.getElementById('paradigm-demo');
  if (!root) return;

  const svg = root.querySelector('svg');
  const NS = 'http://www.w3.org/2000/svg';
  const W = 420, H = 300, PAD = { l: 44, r: 14, t: 14, b: 40 };
  const DOMAIN = [0, 10];
  const sx = (v) => PAD.l + ((v - DOMAIN[0]) / (DOMAIN[1] - DOMAIN[0])) * (W - PAD.l - PAD.r);
  const sy = (v) => H - PAD.b - ((v - DOMAIN[0]) / (DOMAIN[1] - DOMAIN[0])) * (H - PAD.t - PAD.b);
  const ix = (px) => DOMAIN[0] + ((px - PAD.l) / (W - PAD.l - PAD.r)) * (DOMAIN[1] - DOMAIN[0]);
  const iy = (py) => DOMAIN[0] + ((H - PAD.b - py) / (H - PAD.t - PAD.b)) * (DOMAIN[1] - DOMAIN[0]);

  const COLORS = { healthy: '#0ea5e9', tumor: '#e11d48', grey: '#94a3b8', c0: '#7c3aed', c1: '#f59e0b' };

  // Seeded random numbers so the picture is the same for everyone
  let seed = 7;
  const rand = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
  const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
  const clamp = (v) => Math.max(0.3, Math.min(9.7, v));
  const points = [];
  for (let i = 0; i < 28; i++) points.push({ x: clamp(3.2 + 1.1 * gauss()), y: clamp(3.4 + 1.1 * gauss()), label: 'healthy' });
  for (let i = 0; i < 28; i++) points.push({ x: clamp(6.9 + 1.1 * gauss()), y: clamp(6.6 + 1.1 * gauss()), label: 'tumor' });

  // Nearest-centroid classifier learned from the labels
  const mean = (arr, k) => arr.reduce((s, p) => s + p[k], 0) / arr.length;
  const cH = { x: mean(points.filter((p) => p.label === 'healthy'), 'x'), y: mean(points.filter((p) => p.label === 'healthy'), 'y') };
  const cT = { x: mean(points.filter((p) => p.label === 'tumor'), 'x'), y: mean(points.filter((p) => p.label === 'tumor'), 'y') };
  const predict = (p) => ((p.x - cH.x) ** 2 + (p.y - cH.y) ** 2 <= (p.x - cT.x) ** 2 + (p.y - cT.y) ** 2 ? 'healthy' : 'tumor');

  let mode = 'supervised';
  let probe = null;
  let km = null; // { centroids, assign, iter, done }
  let timer = null;

  const el = (name, attrs, parent = svg) => {
    const n = document.createElementNS(NS, name);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    parent.appendChild(n);
    return n;
  };

  function boundaryPolygon(side) {
    // Perpendicular bisector between the two centroids, as a half-plane clipped to the plot.
    const mx = (cH.x + cT.x) / 2, my = (cH.y + cT.y) / 2;
    const nx = cT.x - cH.x, ny = cT.y - cH.y;
    const corners = [[0, 0], [10, 0], [10, 10], [0, 10]];
    const f = (x, y) => (x - mx) * nx + (y - my) * ny;
    const poly = [];
    for (let i = 0; i < 4; i++) {
      const a = corners[i], b = corners[(i + 1) % 4];
      const fa = f(...a), fb = f(...b);
      const inA = side === 'tumor' ? fa > 0 : fa <= 0;
      if (inA) poly.push(a);
      if ((fa > 0) !== (fb > 0)) {
        const t = fa / (fa - fb);
        poly.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
      }
    }
    return poly.map(([x, y]) => `${sx(x)},${sy(y)}`).join(' ');
  }

  function draw() {
    svg.innerHTML = '';
    // Axes
    el('rect', { x: PAD.l, y: PAD.t, width: W - PAD.l - PAD.r, height: H - PAD.t - PAD.b, fill: '#f8fafc', stroke: '#e2e8f0' });
    el('text', { x: (W + PAD.l) / 2, y: H - 10, 'text-anchor': 'middle', class: 'fill-slate-500', 'font-size': 12 }).textContent = 'Gene A expression';
    const yl = el('text', { x: 14, y: (H - PAD.b + PAD.t) / 2, 'text-anchor': 'middle', class: 'fill-slate-500', 'font-size': 12, transform: `rotate(-90 14 ${(H - PAD.b + PAD.t) / 2})` });
    yl.textContent = 'Gene B expression';

    if (mode === 'supervised') {
      el('polygon', { points: boundaryPolygon('healthy'), fill: COLORS.healthy, 'fill-opacity': 0.07 });
      el('polygon', { points: boundaryPolygon('tumor'), fill: COLORS.tumor, 'fill-opacity': 0.07 });
    }

    points.forEach((p, i) => {
      let fill = COLORS.grey;
      if (mode === 'supervised') fill = COLORS[p.label];
      else if (km && km.assign) fill = km.assign[i] === 0 ? COLORS.c0 : COLORS.c1;
      el('circle', { cx: sx(p.x), cy: sy(p.y), r: 5, fill, 'fill-opacity': 0.85, stroke: '#fff', 'stroke-width': 1.2 });
    });

    if (mode === 'supervised' && probe) {
      const cls = predict(probe);
      el('circle', { cx: sx(probe.x), cy: sy(probe.y), r: 9, fill: '#fff', stroke: COLORS[cls], 'stroke-width': 3 });
      el('text', { x: sx(probe.x), y: sy(probe.y) + 4, 'text-anchor': 'middle', 'font-size': 11, 'font-weight': 700, fill: COLORS[cls] }).textContent = '?';
    }

    if (mode === 'unsupervised' && km) {
      km.centroids.forEach((c, k) => {
        const g = el('g', { transform: `translate(${sx(c.x)},${sy(c.y)})` });
        el('path', { d: 'M-8,-8L8,8M8,-8L-8,8', stroke: '#0f172a', 'stroke-width': 5, 'stroke-linecap': 'round' }, g);
        el('path', { d: 'M-8,-8L8,8M8,-8L-8,8', stroke: k === 0 ? COLORS.c0 : COLORS.c1, 'stroke-width': 3, 'stroke-linecap': 'round' }, g);
      });
    }
    updateText();
  }

  const status = root.querySelector('[data-status]');
  const legend = root.querySelector('[data-legend]');
  function updateText() {
    if (mode === 'supervised') {
      legend.innerHTML = `<span class="inline-flex items-center gap-1.5"><span class="h-2.5 w-2.5 rounded-full" style="background:${COLORS.healthy}"></span>Healthy</span>
        <span class="inline-flex items-center gap-1.5"><span class="h-2.5 w-2.5 rounded-full" style="background:${COLORS.tumor}"></span>Tumour</span>`;
      status.innerHTML = probe
        ? `The model predicts <strong style="color:${COLORS[predict(probe)]}">${predict(probe) === 'tumor' ? 'tumour' : 'healthy'}</strong> for your new sample, because it falls on that side of the boundary it learned from the labelled examples.`
        : 'Every sample comes with a <strong>label</strong>. The model learns a boundary between the classes. <strong>Click anywhere in the plot</strong> to add a new, unlabelled sample and let the model classify it.';
    } else {
      legend.innerHTML = km && km.assign
        ? `<span class="inline-flex items-center gap-1.5"><span class="h-2.5 w-2.5 rounded-full" style="background:${COLORS.c0}"></span>Group 1</span>
           <span class="inline-flex items-center gap-1.5"><span class="h-2.5 w-2.5 rounded-full" style="background:${COLORS.c1}"></span>Group 2</span>`
        : `<span class="inline-flex items-center gap-1.5"><span class="h-2.5 w-2.5 rounded-full" style="background:${COLORS.grey}"></span>Unlabelled sample</span>`;
      if (!km) status.innerHTML = 'Same samples, but now <strong>without labels</strong>. We cannot learn "healthy vs tumour", but we can still ask: <em>are there natural groups?</em> Press <strong>Find groups</strong>.';
      else if (!km.done) status.innerHTML = `k-means, iteration ${km.iter}: assign every sample to the nearest centre (✕), then move each centre to the mean of its group.`;
      else status.innerHTML = `Converged after ${km.iter} iterations. The algorithm discovered two groups on its own. Whether they mean "healthy" and "tumour" is up to <em>you</em> to interpret.`;
    }
  }

  function kmStep() {
    const assign = points.map((p) => {
      const d = km.centroids.map((c) => (p.x - c.x) ** 2 + (p.y - c.y) ** 2);
      return d[0] <= d[1] ? 0 : 1;
    });
    const moved = km.centroids.map((c, k) => {
      const members = points.filter((_, i) => assign[i] === k);
      return members.length ? { x: mean(members, 'x'), y: mean(members, 'y') } : c;
    });
    const shift = moved.reduce((s, c, k) => s + Math.hypot(c.x - km.centroids[k].x, c.y - km.centroids[k].y), 0);
    km.assign = assign;
    km.centroids = moved;
    km.iter += 1;
    km.done = shift < 1e-6 || km.iter > 20;
  }

  function stop() { if (timer) { clearInterval(timer); timer = null; } }

  root.querySelectorAll('[data-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      stop();
      mode = btn.dataset.mode;
      probe = null;
      km = null;
      root.querySelectorAll('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      root.querySelector('[data-run]').classList.toggle('hidden', mode !== 'unsupervised');
      draw();
    });
  });

  root.querySelector('[data-run]').addEventListener('click', () => {
    stop();
    // Deliberately poor start: both centres in the lower-left corner
    km = { centroids: [{ x: 1.5, y: 8.5 }, { x: 2.5, y: 7.5 }], assign: null, iter: 0, done: false };
    draw();
    timer = setInterval(() => {
      kmStep();
      draw();
      if (km.done) stop();
    }, 700);
  });

  svg.addEventListener('click', (e) => {
    if (mode !== 'supervised') return;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX; pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    const x = ix(p.x), y = iy(p.y);
    if (x < 0 || x > 10 || y < 0 || y > 10) return;
    probe = { x, y };
    draw();
  });

  draw();
})();
