const $ = (sel) => document.querySelector(sel);
const HISTORY_KEY = "aztu_qa_history";

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => `${Math.round(x * 100)}%`;
const safeUrl = (u) => (/^https?:\/\//i.test(u) ? u : null);

function sourceLink(unit) {
  const url = safeUrl(unit.url);
  const title = esc(unit.title);
  return url ? `<a href="${esc(url)}" target="_blank" rel="noopener">${title}</a>` : title;
}

function contextBlock(unit, label = "Cümləni sənəddəki kontekstdə göstər") {
  const c = unit.context;
  return `<details class="context"><summary>${label}</summary>
    <div class="context-text">${esc(c.before)} <mark>${esc(c.match)}</mark> ${esc(c.after)}</div></details>`;
}

function confidence(prob, thr) {
  return `<div class="confidence">
      <span>Ehtimal</span>
      <div class="bar" title="Qara xətt: threshold ${pct(thr)}">
        <div class="bar-fill" style="width:${Math.min(100, prob * 100)}%"></div>
        <div class="bar-thr" style="left:calc(${thr * 100}% - 1px)"></div>
      </div>
      <b>${pct(prob)}</b>
    </div>
    <div class="conf-note">Qara xətt cavab vermək üçün minimal həddi göstərir (${pct(thr)}).</div>`;
}

function renderResult(r) {
  const box = $("#result");
  const best = r.best;
  let html = `<article class="answer-card ${r.abstained ? "abstain" : ""}">
    <div class="answer-head">
      <span class="status">${r.abstained ? "Cavab tapılmadı" : "Cavab"}</span>
      <span class="elapsed">${r.elapsed_ms} ms</span>
    </div>
    <p class="question-echo">${esc(r.question)}</p>
    ${r.normalized ? `<p class="normalized">Sual belə başa düşüldü: <i>${esc(r.normalized)}</i></p>` : ""}
    <p class="answer-text">${esc(r.answer)}</p>`;

  if (best && !r.abstained) {
    html += `<div class="source">Mənbə: ${sourceLink(best)}</div>`;
    html += confidence(best.prob, r.threshold);
    html += contextBlock(best);
  } else if (best) {
    html += confidence(best.prob, r.threshold);
    html += `<div class="nearest"><b>Ən yaxın cümlə (model əmin deyil)</b>${esc(best.text)}
      <div class="source" style="margin:6px 0 0">Mənbə: ${sourceLink(best)}</div></div>`;
    html += contextBlock(best);
  }
  html += `</article>`;

  if (r.alternatives.length) {
    html += `<section class="alts"><h3>Digər ehtimal olunan cümlələr</h3>`;
    for (const a of r.alternatives) {
      html += `<div class="alt">
        <div class="alt-top"><span>${sourceLink(a)}</span><span class="alt-prob">${pct(a.prob)}</span></div>
        <p>${esc(a.text)}</p>
        ${contextBlock(a, "Kontekst")}
      </div>`;
    }
    html += `</section>`;
  }
  box.innerHTML = html;
}

// ---------- tarixçə ----------
function loadHistory() {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; } catch { return []; }
}
function saveHistory(item) {
  const h = loadHistory().filter((x) => x.q !== item.q);
  h.unshift(item);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(h.slice(0, 12)));
  renderHistory();
}
function renderHistory() {
  const h = loadHistory();
  const ul = $("#history");
  if (!h.length) { ul.innerHTML = `<li class="muted">Hələ sual verilməyib.</li>`; return; }
  ul.innerHTML = h.map((x) =>
    `<li data-q="${esc(x.q)}"><span class="dot ${x.ok ? "" : "warn"}"></span>${esc(x.q)}</li>`).join("");
}

// ---------- sorğu ----------
async function ask(question) {
  question = question.trim();
  if (!question) return;
  $("#question").value = question;
  $("#empty").hidden = true;
  const box = $("#result");
  box.hidden = false;
  box.innerHTML = `<div class="loading"><div class="spinner"></div>Sənədlərdə axtarılır…</div>`;
  $("#askBtn").disabled = true;
  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `Server xətası (${res.status})`);
    renderResult(data);
    saveHistory({ q: question, ok: !data.abstained });
  } catch (e) {
    box.innerHTML = `<div class="error">${esc(e.message || "Serverə qoşulmaq mümkün olmadı.")}</div>`;
  } finally {
    $("#askBtn").disabled = false;
  }
}

async function loadInfo() {
  try {
    const info = await (await fetch("/api/info")).json();
    $("#modelBadge").textContent =
      `${info.model} · ${info.retrieval} · ${info.n_units} cümlə · hədd ${pct(info.threshold)}`;
    $("#examples").innerHTML = info.examples.map((q) =>
      `<button type="button" class="chip" data-q="${esc(q)}">${esc(q)}</button>`).join("");
    $("#docCount").textContent = `(${info.docs.length})`;
    $("#docs").innerHTML = info.docs.map((d) => {
      const url = safeUrl(d.url);
      const t = esc(d.title);
      return `<li>${url ? `<a href="${esc(url)}" target="_blank" rel="noopener">${t}</a>` : t}
        <br><small>${d.chars.toLocaleString("az")} simvol</small></li>`;
    }).join("");
  } catch {
    $("#modelBadge").textContent = "Serverə qoşulmaq mümkün olmadı";
  }
}

// ---------- hadisələr ----------
$("#askForm").addEventListener("submit", (e) => { e.preventDefault(); ask($("#question").value); });
$("#question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(e.target.value); }
});
document.addEventListener("click", (e) => {
  const el = e.target.closest("[data-q]");
  if (el) ask(el.dataset.q);
});
$("#clearHistory").addEventListener("click", () => { localStorage.removeItem(HISTORY_KEY); renderHistory(); });

renderHistory();
loadInfo();
const initialQ = new URLSearchParams(location.search).get("q");
if (initialQ) ask(initialQ);
