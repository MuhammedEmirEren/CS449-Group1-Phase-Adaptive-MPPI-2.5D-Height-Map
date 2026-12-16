// Shared helpers: DOM creation, number formatting and small dependency-free SVG charts.

export const METHOD_ORDER = ["replay", "fresh_oft", "original", "readiness", "gemini"];

export function el(tag, attrs = {}, ...children) {
  const svgTags = new Set(["svg", "g", "path", "line", "circle", "rect", "text", "polyline", "title"]);
  const node = svgTags.has(tag) ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) {
    if (c === undefined || c === null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

export function fmt(value, digits = 1) {
  if (value === undefined || value === null || Number.isNaN(value)) return "–";
  return Number(value).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function outcomeLabel(run) {
  if (!run) return "no run";
  const steps = run.steps != null ? ` · ${run.steps} steps` : "";
  return `${run.success ? "Success" : "Failure"}${steps}`;
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// Horizontal bar chart. items: [{label, value, color, text}]
export function barChart(host, items, { max = 100, title = "" } = {}) {
  const W = 760, row = 34, left = 190, right = 150, top = title ? 30 : 8;
  const H = top + items.length * row + 26;
  const x = (v) => left + (W - left - right) * v / max;
  const ticks = [0, 25, 50, 75, 100].filter((t) => t <= max);
  let svg = `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="${esc(title)}">`;
  if (title) svg += `<text x="0" y="16" class="label" style="font-weight:600">${esc(title)}</text>`;
  for (const t of ticks) {
    svg += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H - 22}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${t}%</text>`;
  }
  items.forEach((it, i) => {
    const y = top + i * row;
    svg += `<text x="${left - 10}" y="${y + row / 2 + 4}" text-anchor="end" class="label">${esc(it.label)}</text>`;
    svg += `<rect x="${left}" y="${y + 7}" width="${Math.max(1, x(it.value) - left)}" height="${row - 14}" rx="3" fill="${it.color}"><title>${esc(it.label)}: ${esc(it.text)}</title></rect>`;
    svg += `<text x="${x(it.value) + 8}" y="${y + row / 2 + 4}" class="value">${esc(it.text)}</text>`;
  });
  host.innerHTML = svg + "</svg>";
}

// Line chart over shared x values. series: [{label, color, values}]
export function lineChart(host, { xs, series, xLabel = "", yLabel = "", yMin = 0, yMax, format = (v) => String(v) }) {
  const W = 760, H = 300, l = 70, r = 170, t = 16, b = 46;
  const all = series.flatMap((s) => s.values).filter((v) => v != null);
  const hi = yMax ?? niceMax(Math.max(...all));
  const lo = yMin;
  const x = (i) => l + (W - l - r) * i / (xs.length - 1);
  const y = (v) => H - b - (H - t - b) * (v - lo) / (hi - lo);
  let svg = `<svg viewBox="0 0 ${W} ${H}" class="chart" role="img" aria-label="${esc(yLabel)} by ${esc(xLabel)}">`;
  for (let k = 0; k <= 4; k++) {
    const v = lo + (hi - lo) * k / 4;
    svg += `<line class="grid" x1="${l}" x2="${W - r}" y1="${y(v)}" y2="${y(v)}"/><text x="${l - 8}" y="${y(v) + 4}" text-anchor="end">${esc(format(v))}</text>`;
  }
  xs.forEach((xv, i) => { svg += `<text x="${x(i)}" y="${H - b + 18}" text-anchor="middle">${esc(xv)}</text>`; });
  svg += `<text x="${(l + W - r) / 2}" y="${H - 6}" text-anchor="middle">${esc(xLabel)}</text>`;
  svg += `<text x="14" y="${(t + H - b) / 2}" transform="rotate(-90 14 ${(t + H - b) / 2})" text-anchor="middle">${esc(yLabel)}</text>`;
  series.forEach((s, si) => {
    const pts = s.values.map((v, i) => `${x(i)},${y(v)}`).join(" ");
    svg += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="2.4" ${si ? "" : 'stroke-dasharray="6 4"'}/>`;
    s.values.forEach((v, i) => {
      svg += `<circle cx="${x(i)}" cy="${y(v)}" r="4.5" fill="${s.color}"><title>${esc(s.label)}, K=${esc(xs[i])}: ${esc(format(v))}</title></circle>`;
    });
    const last = s.values[s.values.length - 1];
    svg += `<text x="${W - r + 10}" y="${y(last) + 4 + (si ? 8 : -8)}" style="fill:${s.color};font-weight:600">${esc(s.label)}</text>`;
  });
  host.innerHTML = svg + "</svg>";
}

function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v * 1.05) return m * p;
  return 10 * p;
}

// Keep --nav-h equal to the height the sticky bar covers: it grows when its links wrap,
// and is zero on phones, where the bar is not sticky. Anchor offsets and the explorer's
// sticky sidebar read it.
const nav = document.querySelector(".nav");
if (nav) {
  const update = () => {
    const covered = getComputedStyle(nav).position === "sticky" ? nav.offsetHeight : 0;
    document.documentElement.style.setProperty("--nav-h", `${covered}px`);
  };
  new ResizeObserver(update).observe(nav);
}
