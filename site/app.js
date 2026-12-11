"use strict";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => `${Math.round(x * 100)}%`;
let CHUNKS = [], BY_ID = {}, RUNS = [], RESULTS = null;

// ---------- passage dialog
function openPassage(id) {
  const c = BY_ID[id]; if (!c) return;
  $("#passage-body").innerHTML = `<h3 style="margin:0 0 4px">§ ${esc(c.section)} ${esc(c.title)}</h3>
    <div class="note" style="margin:0">${esc(c.path)}</div>
    ${c.context ? `<div class="ctx"><b>Context written at index time:</b> ${esc(c.context)}</div>` : ""}
    <div class="body">${esc(c.text)}</div>`;
  $("#passage").showModal();
}
document.addEventListener("click", (e) => { const b = e.target.closest("[data-id]"); if (b) openPassage(b.dataset.id); });

// ---------- tiny markdown for recorded answers: bold, lists, paragraphs, [n] citations
function md(text) {
  const out = []; let list = null;
  for (const raw of String(text).split("\n")) {
    let l = esc(raw.trim())
      .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
      .replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (_, n) => `<span class="cite">[${n}]</span>`);
    const ol = l.match(/^\d+\.\s+(.*)/), ul = l.match(/^[-*•]\s+(.*)/);
    if (ol || ul) {
      const tag = ol ? "ol" : "ul";
      if (list !== tag) { if (list) out.push(`</${list}>`); out.push(`<${tag}>`); list = tag; }
      out.push(`<li>${(ol || ul)[1]}</li>`); continue;
    }
    if (list && l) { out.push(`</${list}>`); list = null; }
    if (l) out.push(`<p>${l}</p>`);
  }
  if (list) out.push(`</${list}>`);
  return out.join("");
}

// ---------- recorded runs
function hitButton(id, extra = "", cls = "") {
  const c = BY_ID[id]; if (!c) return "";
  return `<button class="hit ${cls}" data-id="${esc(id)}">${extra}<span class="sec">§ ${esc(c.section)}</span><span class="ttl">${esc(c.title)}</span></button>`;
}
function renderRun(i) {
  document.querySelectorAll(".tab").forEach((t, j) => t.setAttribute("aria-selected", String(i === j)));
  const r = RUNS[i];
  const top = (ids) => ids.slice(0, 5).map((id) => hitButton(id)).join("");
  const rer = r.reranked.slice(0, 5).map((x) => hitButton(x.id, `<span class="grade g${x.relevance}">${x.relevance}/3</span>`, x.relevance >= 2 ? "final" : "")).join("");
  const srcs = r.sources.length ? `<div class="meta">Sources: ${r.sources.map((s) => `[${s.n}] § ${esc(s.section)} ${esc(s.title)}`).join(" · ")}</div>` : "";
  $("#run").innerHTML = `<div class="stages">
      <div class="stage"><h3>1 · BM25</h3><p class="sub">exact terms, stemmed</p>${top(r.bm25)}</div>
      <div class="stage"><h3>2 · Vectors</h3><p class="sub">EmbeddingGemma, by meaning</p>${top(r.dense)}</div>
      <div class="stage"><h3>3 · Fused</h3><p class="sub">Reciprocal Rank Fusion</p>${top(r.fused)}</div>
      <div class="stage"><h3>4 · Reranked</h3><p class="sub">${esc(r.models.rerank)} grades the top ${r.fused.length}</p>${rer}</div>
    </div>
    <div class="card answer"><p class="q">${esc(r.question)}</p>${md(r.answer)}${srcs}
      <div class="meta">Search ${r.seconds.search}s · answer ${r.seconds.answer}s (${esc(r.models.answer)}) · passages graded below 2 never reach the answer model</div></div>`;
}

// ---------- evals
function renderEvals() {
  const rows = RESULTS.rows, best = rows.reduce((a, b) => (b.hit1 > a.hit1 ? b : a));
  const base = rows.find((r) => r.key === "bm25");
  $("#kpis").innerHTML = `
    <div class="kpi"><b>${pct(base.hit1)} → ${pct(best.hit1)}</b><span>right passage ranked first: keyword search vs the full pipeline</span></div>
    <div class="kpi"><b>${pct(base.hit5)} → ${pct(best.hit5)}</b><span>right passage in the top 5</span></div>
    <div class="kpi"><b>${RESULTS.questions}</b><span>eval questions over ${RESULTS.chunks} chunks</span></div>`;
  const bars = rows.map((r) => `<div class="row${r === best ? " best" : ""}" tabindex="0"
      data-tip="${esc(r.name)}: hit@1 ${pct(r.hit1)}, hit@5 ${pct(r.hit5)}, section@5 ${pct(r.section5)}, MRR@10 ${r.mrr10.toFixed(2)}, ${fmtT(r.seconds)} per query">
      <div class="lbl">${esc(r.name)}</div><div class="track"><div class="b" style="width:${(r.hit1 * 85).toFixed(1)}%"></div><span class="v">${pct(r.hit1)}</span></div></div>`).join("");
  const table = `<table><thead><tr><th>Configuration</th><th>hit@1</th><th>hit@5</th><th>section@5</th><th>MRR@10</th><th>time / query</th></tr></thead><tbody>${
    rows.map((r) => `<tr><td>${esc(r.name)}</td><td>${pct(r.hit1)}</td><td>${pct(r.hit5)}</td><td>${pct(r.section5)}</td><td>${r.mrr10.toFixed(2)}</td><td>${fmtT(r.seconds)}</td></tr>`).join("")}</tbody></table>`;
  $("#evals").innerHTML = `<h3 style="margin:0 0 2px;font-size:16px">hit@1 by configuration (${RESULTS.questions} questions)</h3>
    <p class="note">Share of questions whose source passage is ranked first. hit@5 saturates near 100% once vectors are in, so hit@1 is the metric that still separates the configurations. Hover a bar for every metric.</p>
    <div class="bars">${bars}</div>${table}
    <p class="note" style="margin-top:12px">One question is worth ${(100 / RESULTS.questions).toFixed(1)} points, so differences of 2–3 points are within noise. Questions were written by Claude Opus from sampled chunks, in an operator's words; the chunk contexts were also written by Claude, which may make this set easier than real traffic.</p>`;
  document.querySelectorAll("[data-tip]").forEach((el) => {
    const tip = $("#tip");
    const show = (x, y) => { tip.textContent = el.dataset.tip; tip.style.left = Math.min(x + 14, innerWidth - 340) + "px"; tip.style.top = y + 14 + "px"; tip.style.opacity = 1; };
    el.addEventListener("mousemove", (e) => show(e.clientX, e.clientY));
    el.addEventListener("mouseleave", () => (tip.style.opacity = 0));
    el.addEventListener("focus", () => { const b = el.getBoundingClientRect(); show(b.left + 40, b.bottom); });
    el.addEventListener("blur", () => (tip.style.opacity = 0));
  });
}
const fmtT = (s) => (s < 1 ? `${Math.max(1, Math.round(s * 1000))} ms` : `${s.toFixed(1)} s`);

// ---------- live BM25 (a light English stemmer; the Python side uses Snowball, so ranks can differ slightly)
const STOP = new Set("a an and are as at be by for from has have if in into is it its of on or that the their then there these they this to was were will with what when where which who how do does can may must should shall not no i we you my our".split(" "));
function stem(w) {
  if (/\d/.test(w) || w.length < 4) return w;
  for (const [suf, rep] of [["ational", "ate"], ["ization", "ize"], ["ations", "ate"], ["ation", "ate"], ["iness", "y"], ["fulness", "ful"],
    ["ements", ""], ["ement", ""], ["ments", ""], ["ment", ""], ["ingly", ""], ["edly", ""], ["ing", ""], ["ies", "y"], ["ied", "y"],
    ["ers", ""], ["er", ""], ["ed", ""], ["es", ""], ["ly", ""], ["s", ""]]) {
    if (w.endsWith(suf) && w.length - suf.length >= 3) return w.slice(0, -suf.length) + rep;
  }
  return w;
}
const toks = (t) => (t.toLowerCase().match(/[a-z0-9]+(?:[.\-][a-z0-9]+)*/g) || []).filter((w) => !STOP.has(w) && w.length > 1).map(stem);
let BM = null;
function buildBM25() {
  const tf = CHUNKS.map((c) => { const m = new Map(); for (const w of toks(`§ ${c.section} ${c.title}\n${c.path}\n${c.context}\n${c.text}`)) m.set(w, (m.get(w) || 0) + 1); return m; });
  const len = tf.map((m) => [...m.values()].reduce((a, b) => a + b, 0)), avg = len.reduce((a, b) => a + b, 0) / len.length;
  const df = new Map(); tf.forEach((m) => m.forEach((_, w) => df.set(w, (df.get(w) || 0) + 1)));
  const n = CHUNKS.length, idf = new Map([...df].map(([w, f]) => [w, Math.log(1 + (n - f + 0.5) / (f + 0.5))]));
  BM = { tf, len, avg, idf };
}
function liveSearch(q) {
  const qt = toks(q); if (!qt.length) { $("#live").innerHTML = ""; return; }
  const k1 = 1.4, b = 0.75;
  const scored = BM.tf.map((m, i) => {
    const norm = k1 * (1 - b + (b * BM.len[i]) / BM.avg);
    let s = 0; for (const w of qt) { const f = m.get(w); if (f) s += BM.idf.get(w) * ((f * (k1 + 1)) / (f + norm)); }
    return [i, s];
  }).filter((x) => x[1] > 0).sort((a, b) => b[1] - a[1]).slice(0, 5);
  $("#live").innerHTML = scored.length ? scored.map(([i]) => { const c = CHUNKS[i];
    return `<div class="res"><div class="h"><a href="#" data-id="${esc(c.id)}" onclick="return false">§ ${esc(c.section)} ${esc(c.title)}</a></div>
      <div class="p">${esc(c.path)}</div>${c.context ? `<div class="c">${esc(c.context)}</div>` : ""}
      <div class="t">${esc(c.text.slice(0, 260))}${c.text.length > 260 ? "…" : ""}</div></div>`; }).join("")
    : `<p class="note">No passage contains those terms. That is the gap vectors and the reranker close: see the recorded runs.</p>`;
}

// ---------- boot
Promise.all(["data/chunks.json", "data/runs.json", "data/results.json"].map((u) => fetch(u).then((r) => r.json())))
  .then(([chunks, runs, results]) => {
    CHUNKS = chunks; RUNS = runs; RESULTS = results;
    for (const c of CHUNKS) BY_ID[c.id] = c;
    $("#tabs").innerHTML = RUNS.map((r, i) => `<button class="tab" role="tab" data-i="${i}">${esc(r.question.length > 48 ? r.question.slice(0, 46) + "…" : r.question)}</button>`).join("");
    document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => renderRun(+t.dataset.i)));
    renderRun(0); renderEvals(); buildBM25();
    let timer; $("#q").addEventListener("input", (e) => { clearTimeout(timer); timer = setTimeout(() => liveSearch(e.target.value), 120); });
  });
