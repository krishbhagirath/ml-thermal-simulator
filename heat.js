/* Heat engine for the chip heat map tool. No dependencies; runs in a browser or in Node.

   The chip is a thin sheet that spreads heat sideways (sheet, W/K) and passes it down to a cooler
   (contact, W/m2/K). The cooler is one temperature: air + total watts * coolingResistance (C per W).
       sheet * laplacian(T) - contact * (T - Tcooler) + q = 0,   no heat leaves through the sides
   Solved exactly on the grid with a 2-D cosine transform. Same equations as src/thermal_research/physics. */
(function (root) {
  "use strict";
  const cache = new Map();
  function dct(n) {
    if (!cache.has(n)) {
      const C = new Float64Array(n * n);
      for (let k = 0; k < n; k++) for (let i = 0; i < n; i++)
        C[k * n + i] = Math.cos((Math.PI * k * (2 * i + 1)) / (2 * n)) * Math.sqrt((k ? 2 : 1) / n);
      cache.set(n, C);
    }
    return cache.get(n);
  }
  function transform(X, h, w, inverse) {
    const A = dct(h), B = dct(w), Y = new Float64Array(h * w), Z = new Float64Array(h * w);
    for (let i = 0; i < h; i++) for (let k = 0; k < h; k++) {
      const a = inverse ? A[k * h + i] : A[i * h + k];
      for (let j = 0; j < w; j++) Y[i * w + j] += a * X[k * w + j];
    }
    for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) {
      let s = 0;
      for (let k = 0; k < w; k++) s += Y[i * w + k] * (inverse ? B[k * w + j] : B[j * w + k]);
      Z[i * w + j] = s;
    }
    return Z;
  }

  /* chip: {width, height (mm), sheet, contact}; blocks: [{x, y, w, h (mm), watts}] with x, y from the top left */
  function solve(chip, blocks, cooling, cells = 96) {
    const px = Math.max(chip.width, chip.height) / cells;
    const w = Math.max(8, Math.round(chip.width / px)), h = Math.max(8, Math.round(chip.height / px));
    const dx = chip.width / w, dy = chip.height / h, area = dx * dy * 1e-6;
    const q = new Float64Array(w * h);
    let total = 0;
    for (const b of blocks) {
      const watts = Math.max(0, +b.watts || 0);
      const x0 = Math.max(0, b.x), x1 = Math.min(chip.width, b.x + b.w), y0 = Math.max(0, b.y), y1 = Math.min(chip.height, b.y + b.h);
      if (x1 <= x0 || y1 <= y0) continue;
      total += watts;
      const density = watts / ((x1 - x0) * (y1 - y0));
      for (let i = Math.floor(y0 / dy); i < Math.min(h, Math.ceil(y1 / dy)); i++) {
        const oy = Math.min(y1, (i + 1) * dy) - Math.max(y0, i * dy);
        for (let j = Math.floor(x0 / dx); j < Math.min(w, Math.ceil(x1 / dx)); j++) {
          const ox = Math.min(x1, (j + 1) * dx) - Math.max(x0, j * dx);
          if (ox > 0 && oy > 0) q[i * w + j] += (density * ox * oy) / area;
        }
      }
    }
    const Q = transform(q, h, w, false);
    const kx = chip.sheet / (dx * dx * 1e-6), ky = chip.sheet / (dy * dy * 1e-6);
    for (let i = 0; i < h; i++) for (let j = 0; j < w; j++)
      Q[i * w + j] /= ky * 4 * Math.sin((Math.PI * i) / (2 * h)) ** 2 + kx * 4 * Math.sin((Math.PI * j) / (2 * w)) ** 2 + chip.contact;
    const T = transform(Q, h, w, true);
    const base = cooling.cooler ?? cooling.air + total * cooling.resistance; // cooling.cooler: a cooler still warming up
    let hot = 0, sum = 0, cold = 0;
    for (let k = 0; k < T.length; k++) {
      T[k] += base;
      sum += T[k];
      if (T[k] > T[hot]) hot = k;
      if (T[k] < T[cold]) cold = k;
    }
    return { T, w, h, dx, dy, total, cooler: base, mean: sum / T.length, max: T[hot], min: T[cold],
             hot: { x: ((hot % w) + 0.5) * dx, y: (Math.floor(hot / w) + 0.5) * dy } };
  }
  function at(r, x, y) {
    const u = Math.min(r.w - 1, Math.max(0, x / r.dx - 0.5)), v = Math.min(r.h - 1, Math.max(0, y / r.dy - 0.5));
    const j = Math.min(r.w - 2, Math.floor(u)), i = Math.min(r.h - 2, Math.floor(v)), a = u - j, b = v - i, W = r.w;
    return (1 - b) * ((1 - a) * r.T[i * W + j] + a * r.T[i * W + j + 1]) + b * ((1 - a) * r.T[(i + 1) * W + j] + a * r.T[(i + 1) * W + j + 1]);
  }

  /* Learn a laptop's cooling from its own log: watts and hottest reported temperature over time.
       hottest(t) = air + resistance * smoothed(t) + own * watts(t)
     `own` is how much hotter than the cooler the hottest sensor gets per watt (known from the layout) and is
     immediate. The cooler warms up slowly: smoothed(t) follows the watts with a delay `tau`, and the delay that explains
     the log best is used. `cooler` is its temperature when the log ends; `settled` is the share of its final
     temperature it had reached, so callers can tell a finished recording from one cut short. */
  function learnCooling(log, own) {
    const { seconds, watts, hottest } = log, n = watts.length;
    if (n < 20) throw new Error("This log has fewer than 20 readings. Record for at least 10 minutes.");
    let lowW = Infinity, highW = -Infinity, best = null;
    for (const w of watts) { lowW = Math.min(lowW, w); highW = Math.max(highW, w); }
    if (highW - lowW < 3) throw new Error("Power barely changed in this log. Record a few minutes idle, then a few minutes of heavy work.");
    for (let tau = 1; tau < 2000; tau *= 1.5) {
      let s = watts[0], sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0, m = 0;
      const skip = Math.floor(n * 0.05);
      for (let i = 0; i < n; i++) {
        const dt = i ? Math.max(0, seconds[i] - seconds[i - 1]) : 0;
        s += (1 - Math.exp(-dt / tau)) * (watts[i] - s);
        if (i < skip) continue;
        const y = hottest[i] - own * watts[i];
        m++; sx += s; sy += y; sxx += s * s; sxy += s * y; syy += y * y;
      }
      const vx = sxx - (sx * sx) / m, cxy = sxy - (sx * sy) / m, vy = syy - (sy * sy) / m;
      if (vx <= 1e-6) continue;
      const slope = cxy / vx, air = (sy - slope * sx) / m, error = Math.sqrt(Math.max(0, vy - slope * cxy) / m);
      if (!best || error < best.error) best = { resistance: slope, air, error, tau, end: s };
    }
    if (!best || best.resistance <= 0.02) throw new Error("Temperature did not rise with power in this log, so the cooling cannot be worked out from it.");
    const k = Math.max(1, Math.round(n * 0.03));
    let now = 0;
    for (let i = n - k; i < n; i++) now += watts[i] / k;
    const reached = Math.min(1, Math.max(0, (best.end - lowW) / Math.max(now - lowW, 1e-6)));
    let i = n - 1; // how long the chip had been working this hard when the log ended
    const level = 0.6 * now + 0.4 * lowW;
    while (i > 0 && (watts[i] >= level || (i > 2 && watts[i - 1] >= level) || (i > 2 && watts[i - 2] >= level))) i--;
    return { heavySeconds: seconds[n - 1] - seconds[i], resistance: best.resistance, air: best.air, error: best.error, tau: best.tau, watts: now,
             cooler: best.air + best.resistance * best.end, settled: now - lowW < 0.3 * (highW - lowW) ? 1 : reached };
  }
  /* Work backwards: which watts in each block explain the temperatures its sensors report?
     sensors: [{block, celsius}]; total: watts shared by the blocks listed in `free`; other blocks keep their watts.
     Non-negative least squares, with a light pull towards the current split for blocks that have no sensor. */
  function inferWatts(chip, blocks, cooler, sensors, total, free, cells = 64) {
    const K = free.length, unit = free.map((b) => solve(chip, [{ ...blocks[b], watts: 1 }], { cooler: 0 }, cells));
    const fixed = solve(chip, blocks.map((b, i) => (free.includes(i) ? { ...b, watts: 0 } : b)), { cooler }, cells);
    const mid = (b) => [blocks[b].x + blocks[b].w / 2, blocks[b].y + blocks[b].h / 2];
    const rows = [], rhs = [];
    for (const s of sensors) {
      const [x, y] = mid(s.block);
      rows.push(unit.map((u) => at(u, x, y)));
      rhs.push(s.celsius - at(fixed, x, y));
    }
    const typical = Math.max(1e-6, ...rows.flat()), was = free.reduce((a, b) => a + Math.max(0, +blocks[b].watts || 0), 0);
    rows.push(new Array(K).fill(typical * 3)); // the shares must add up to the measured total
    rhs.push(total * typical * 3);
    free.forEach((b, k) => {
      const r = new Array(K).fill(0);
      r[k] = typical * 0.03;
      rows.push(r);
      rhs.push(r[k] * total * (was > 0 ? Math.max(0, +blocks[b].watts || 0) / was : 1 / K));
    });
    const G = free.map((_, a) => free.map((_, b) => rows.reduce((s, r) => s + r[a] * r[b], 0)));
    const c = free.map((_, a) => rows.reduce((s, r, i) => s + r[a] * rhs[i], 0));
    const w = new Array(K).fill(total / K);
    for (let it = 0; it < 2000; it++) for (let k = 0; k < K; k++) {
      let g = c[k];
      for (let j = 0; j < K; j++) if (j !== k) g -= G[k][j] * w[j];
      w[k] = Math.max(0, g / G[k][k]);
    }
    return w;
  }

  const api = { solve, at, learnCooling, inferWatts };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Heat = api;
})(typeof self !== "undefined" ? self : this);
