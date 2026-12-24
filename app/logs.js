/* Reads sensor logs saved by HWiNFO or Intel PCM into {seconds, watts, hottest, cores, split, source}. */
(function (root) {
  "use strict";
  function splitLine(line, sep) {
    const out = [];
    let cur = "", quoted = false;
    for (const ch of line) {
      if (ch === '"') quoted = !quoted;
      else if (ch === sep && !quoted) { out.push(cur.trim()); cur = ""; }
      else cur += ch;
    }
    out.push(cur.trim());
    return out;
  }
  const num = (v) => {
    const s = String(v ?? "").trim().replace(",", ".");
    return /^-?\d+(\.\d+)?(e-?\d+)?$/i.test(s) ? parseFloat(s) : NaN;
  };
  function clock(date, time) {
    const t = /(\d+):(\d+):(\d+(?:[.,]\d+)?)/.exec(time || "");
    if (!t) return NaN;
    const d = /(\d+)\D(\d+)\D(\d+)/.exec(date || "");
    const day = d ? Math.floor(Date.UTC(2000, +d[2] - 1, +d[1]) / 864e5) || 0 : 0;
    return day * 86400 + +t[1] * 3600 + +t[2] * 60 + parseFloat(t[3].replace(",", "."));
  }
  function median(a) {
    const s = [...a].sort((x, y) => x - y);
    return s[Math.floor(s.length / 2)];
  }

  function read(text) {
    const lines = text.replace(/^\ufeff/, "").split(/\r?\n/).filter((l) => l.trim());
    if (lines.length < 3) throw new Error("This file is empty or is not a sensor log.");
    const pcmHead = lines.slice(0, 3).findIndex((l) => /TIME\(ticks\)/i.test(l) && /Proc Energy/i.test(l));
    return pcmHead >= 1 ? pcm(lines, pcmHead) : hwinfo(lines);
  }

  function hwinfo(lines) {
    const sep = [",", ";", "\t"].sort((a, b) => lines[0].split(b).length - lines[0].split(a).length)[0];
    const head = splitLine(lines[0], sep);
    const find = (...res) => { for (const re of res) { const i = head.findIndex((h) => re.test(h)); if (i >= 0) return i; } return -1; };
    const deg = "\\s*\\[[^\\]]*C\\]", W = "\\s*\\[W\\]";
    const watts = find(new RegExp(`^(Total )?CPU Package Power.*${W}`, "i"), new RegExp(`Package Power.*${W}`, "i"));
    const pack = find(new RegExp(`^CPU Package${deg}`, "i"), new RegExp(`^(CPU|Core Max|Core Temperatures).*${deg}`, "i"));
    if (watts < 0) throw new Error("No processor power column was found. In HWiNFO, keep \"CPU Package Power\" visible, then log again.");
    const cores = [];
    head.forEach((h, i) => { // "Core 0 [C]", "P-core 0 [C]", "E-core 4 [C]", "LP E-core 12 [C]"; skips limits, averages and distances
      const m = new RegExp(`^((?:LP |P-|E-|LP-)*(?:E-)?core)\\s*#?(\\d+)(?: Temperature)?${deg}`, "i").exec(h);
      if (m && !cores.some((c) => c.name.toLowerCase() === `${m[1]} ${m[2]}`.toLowerCase())) cores.push({ name: `${m[1]} ${m[2]}`, i });
    });
    if (!cores.length && pack < 0) throw new Error("No processor temperature column was found. In HWiNFO, keep \"CPU Package\" temperature visible, then log again.");
    const part = { cores: find(new RegExp(`^IA Cores Power.*${W}`, "i")), graphics: find(new RegExp(`^(GT|GPU) Cores Power.*${W}`, "i"), new RegExp(`^GT.*Power.*${W}`, "i")) };
    const iD = find(/^Date$/i), iT = find(/^Time$/i), rows = [];
    for (const l of lines.slice(1)) {
      const r = splitLine(l, sep), w = num(r[watts]);
      const c = cores.map((k) => num(r[k.i])), p = num(r[pack]);
      // Newer Intel chips log two different "CPU Package" columns, so the core sensors are used when present.
      const good = (v) => Number.isFinite(v) && v > 0 && v < 130, hot = Math.max(...(c.some(good) ? c : [p]).filter(good));
      if (Number.isFinite(w) && w >= 0 && w < 1000 && Number.isFinite(hot)) rows.push({ t: clock(r[iD], r[iT]), w, hot, c, ia: num(r[part.cores]), gt: num(r[part.graphics]) });
    }
    return finish(rows, cores.map((c) => c.name), "HWiNFO");
  }

  function pcm(lines, k) {
    const sep = lines[k].split(";").length > lines[k].split(",").length ? ";" : ",";
    const names = splitLine(lines[k], sep), group = splitLine(lines[k - 1], sep);
    for (let i = 1; i < names.length; i++) group[i] = group[i] || group[i - 1];
    const temps = [];
    names.forEach((n, i) => { const g = /^Core\s*(\d+)/i.exec(group[i] || ""); if (/^TEMP$/i.test(n) && g) temps.push({ name: `Thread ${g[1]}`, i }); });
    const e = names.findIndex((n) => /^Proc Energy/i.test(n)), iD = names.indexOf("Date"), iT = names.indexOf("Time");
    if (!temps.length || e < 0) throw new Error("This Intel PCM log has no core temperatures or energy readings.");
    const raw = lines.slice(k + 1).map((l) => splitLine(l, sep)), clocks = raw.map((r) => clock(r[iD], r[iT]));
    const gaps = clocks.slice(1).map((t, i) => t - clocks[i]).filter((d) => d > 0), gap = gaps.length ? median(gaps) : 1;
    const rows = raw.map((r, i) => {
      const c = temps.map((x) => 100 - num(r[x.i])); // PCM reports degrees below the limit (100 C on most laptops)
      return { t: clocks[i], w: num(r[e]) / gap, hot: Math.max(...c.filter(Number.isFinite)), c, ia: NaN, gt: NaN };
    }).filter((r) => Number.isFinite(r.w) && Number.isFinite(r.hot));
    return finish(rows, temps.map((x) => x.name), "Intel PCM");
  }

  function finish(rows, names, source) {
    if (rows.length < 20) throw new Error("This log has fewer than 20 usable readings. Record for at least 10 minutes.");
    const gaps = rows.slice(1).map((r, i) => r.t - rows[i].t).filter((d) => d > 0 && d < 600), gap = gaps.length ? median(gaps) : 2;
    let t = 0;
    const seconds = rows.map((r, i) => { if (i) { const d = r.t - rows[i - 1].t; t += d > 0 && d < 600 ? d : gap; } return t; });
    const tail = rows.slice(-Math.max(3, Math.round(rows.length * 0.03)));
    const avg = (f) => { const v = tail.map(f).filter(Number.isFinite); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN; };
    return { source, seconds, watts: rows.map((r) => r.w), hottest: rows.map((r) => r.hot),
             cores: names.map((name, i) => ({ name, now: avg((r) => r.c[i]) })),
             split: { total: avg((r) => r.w), cores: avg((r) => r.ia), graphics: avg((r) => r.gt) } };
  }
  const api = { read };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Logs = api;
})(typeof self !== "undefined" ? self : this);
