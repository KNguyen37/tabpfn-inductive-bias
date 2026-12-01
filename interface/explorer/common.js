// Shared helpers for every page: labels, model colours, tooltip, small chart utilities.
window.TB = (() => {
  const ORDER = ["tabpfn_v35", "tabpfn_v2", "gp", "svm", "logreg", "mlp", "knn", "rf", "gbdt"];
  const LABEL = { logreg: "Logistic reg.", svm: "SVM (RBF)", gp: "Gaussian process", mlp: "MLP", knn: "k-NN",
    rf: "Random forest", gbdt: "Gradient boosting", tabpfn_v2: "TabPFN v2", tabpfn_v35: "TabPFN 3.5" };
  const FAMILY = { gp: "smooth", svm: "smooth", mlp: "smooth", logreg: "linear", knn: "local", rf: "tree", gbdt: "tree",
    tabpfn_v2: "TabPFN", tabpfn_v35: "TabPFN" };
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = v => v == null ? "n/a" : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3);
  const mc = m => `var(--${m})`;
  function resolve(v) {
    const t = document.createElement("i"); t.style.color = v.startsWith("var") ? v : `var(${v})`;
    document.body.appendChild(t); const c = getComputedStyle(t).color; t.remove(); return c;
  }
  let tip;
  function showTip(e, html) {
    if (!tip) { tip = document.createElement("div"); tip.className = "tip"; document.body.appendChild(tip); }
    tip.innerHTML = html; tip.style.opacity = 1;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(innerWidth - w - 8, e.clientX + 14)) + "px";
    tip.style.top = Math.max(8, e.clientY - h - 12 < 0 ? e.clientY + 18 : e.clientY - h - 12) + "px";
  }
  const hideTip = () => { if (tip) tip.style.opacity = 0; };
  function svgIn(el, H) {
    const W = el.clientWidth;
    const svg = d3.select(el).selectAll("svg").data([0]).join("svg").attr("viewBox", `0 0 ${W} ${H}`).attr("height", H);
    svg.selectAll("*").remove();
    return [svg, W];
  }
  const axisStyle = g => { g.select(".domain").attr("stroke", "var(--line)"); g.selectAll("line").attr("stroke", "var(--line)"); g.selectAll("text").attr("class", "soft"); };
  function chips(id, list, get, set, txt) {
    const el = d3.select("#" + id);
    el.selectAll("button").data(list).join("button").attr("type", "button").html(txt).on("click", (e, d) => set(d));
    return () => el.selectAll("button").attr("aria-pressed", d => d === get());
  }
  function onTheme(fn) {
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", fn);
    new MutationObserver(fn).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  }
  function onResize(fn) {
    let t; const ro = new ResizeObserver(() => { clearTimeout(t); t = setTimeout(fn, 80); }); ro.observe(document.body);
    let w = innerWidth; addEventListener("resize", () => { if (innerWidth !== w) { w = innerWidth; fn(); } });
  }
  return { ORDER, LABEL, FAMILY, $, esc, fmt, mc, resolve, showTip, hideTip, svgIn, axisStyle, chips, onTheme, onResize };
})();
