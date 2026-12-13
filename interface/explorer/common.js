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
  // Claim -> evidence: each frozen hypothesis opens the view that shows it. Numbers quoted here are seed means from
  // results/metrics (classic_synth.csv, tabpfn_synth.csv, resemblance.csv), read through explorer/data/summary.json.
  const EVIDENCE = {
    H1a: { h: "H1", page: "synthetic.html", q: { ds: "spirals_medium", vr: "clean", n: 60, a: "tabpfn_v35", b: "gp", met: "jump_share" },
      title: "H1 · sharper than a GP",
      text: "Both models separate the two spirals, but compare how fast the colour changes across each boundary. TabPFN 3.5 switches class in a thin band, while the GP fades slowly. Jump share puts a number on this: 0.56 against 0.00 here." },
    H1b: { h: "H1", page: "synthetic.html", q: { ds: "circles", vr: "clean", n: 60, a: "tabpfn_v35", b: "rf", met: "axis_alignment" },
      title: "H1 · but not boxy like a tree",
      text: "Random forest is about as sharp, but it builds the circle from horizontal and vertical steps. TabPFN draws a round boundary. Axis alignment: 0.79 for TabPFN, the value of a curve with no preferred direction, against 0.94 for RF." },
    H2: { h: "H2", page: "synthetic.html", q: { ds: "spirals_tight", vr: "clean", n: 200, a: "tabpfn_v35", b: "mlp", met: "accuracy" },
      title: "H2 · refuted: TabPFN does not under-fit tight spirals",
      text: "We expected TabPFN's prior to smooth over high-frequency targets. Instead it follows the tight spiral almost perfectly (accuracy 0.998 against 0.94 for the MLP, the best classic model). The right panel shows where the MLP goes wrong." },
    H3a: { h: "H3", page: "synthetic.html", q: { ds: "moons", vr: "clean", n: 10, a: "tabpfn_v35", b: "rf", met: "far_field_confidence" },
      title: "H3 · humbler than trees far from the data",
      text: "With 10 points, random forest keeps its full confidence all the way to the edge of the plane. TabPFN fades towards 0.5 away from the points. The point pinned in the corner shows all nine models' answers there." },
    H3b: { h: "H3", page: "synthetic.html", q: { ds: "moons", vr: "clean", n: 10, a: "tabpfn_v35", b: "gp", met: "far_field_confidence" },
      title: "H3 · but bolder than a GP",
      text: "The GP is the most cautious model: away from the points it is almost exactly 0.5 (far-field confidence 0.52). TabPFN keeps more of its decision (0.61), so its humility lies between trees and kernels." },
    H4: { h: "H4", page: "real.html", hash: "res", q: { ds: "run_or_walk", n: 100, tv: "tabpfn_v35" },
      title: "H4 · TabPFN leans towards the family each table favours",
      text: "Trees win on run_or_walk, and on the rows where the classic models disagree, TabPFN's answers are closest to a tree model most of the time. The chart below shows all eight tables; the frozen H4 test agrees in 18 of 24 cases, and no case leans clearly the wrong way." },
    H5: { h: "H5", page: "synthetic.html", q: { ds: "xor", vr: "rot45", n: 60, a: "tabpfn_v35", b: "tabpfn_v2", met: "jump_share" },
      title: "H5 · null: 3.5 and v2 share the same bias",
      text: "On rotated XOR the two versions draw nearly the same surface, and neither breaks under the 45° rotation. Overall, axis alignment and rotation drop are null and sharpness is inconclusive, so the new version did not change the shape of the bias." },
    H6: { h: "H6", page: "synthetic.html", q: { ds: "stripes", vr: "clean", n: 200, a: "tabpfn_v35", b: "tabpfn_v2", met: "accuracy" },
      title: "H6 · null: both versions already capture stripes",
      text: "We expected 3.5 to capture periodic stripes that v2 misses. Both reach 0.96 accuracy, and the difference panel is almost empty." }
  };
  const evidenceHref = k => { const e = EVIDENCE[k]; return `${e.page}?${new URLSearchParams({ ...e.q, ev: k })}${e.hash ? "#" + e.hash : ""}`; };
  const params = () => Object.fromEntries(new URLSearchParams(location.search));
  function banner(el, key) {
    const e = EVIDENCE[key]; if (!e || !el) return;
    const same = Object.keys(EVIDENCE).filter(k => EVIDENCE[k].h === e.h && k !== key);
    el.innerHTML = `<div class="evi"><span class="evtag">${esc(e.h)}</span><div><b>${esc(e.title)}</b><p>${esc(e.text)}</p>
      <p class="evnav"><a href="index.html#tests">← all hypotheses</a>${same.map(k => ` · <a href="${evidenceHref(k)}">${esc(EVIDENCE[k].title)}</a>`).join("")}</p></div>
      <button type="button" class="evx" aria-label="Close">×</button></div>`;
    el.querySelector(".evx").onclick = () => { el.innerHTML = ""; };
  }
  return { ORDER, LABEL, FAMILY, $, esc, fmt, mc, resolve, showTip, hideTip, svgIn, axisStyle, chips, onTheme, onResize, EVIDENCE, evidenceHref, params, banner };
})();
