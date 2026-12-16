// serve/web/app.js - the Strata web app: Chat, Monitor, About. No framework, no network beyond this server.
// The Monitor tab rebuilds PR #22's dashboard idea (code-martin) on the server's own /metrics.
"use strict";

const $ = (id) => document.getElementById(id);
const SPRITE = "web/sprite.svg";
const icon = (name, cls = "st-icon") => `<svg class="${cls}" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
const kfmt = (n) => (n == null ? "–" : n >= 1000 ? `${fmt(n / 1000, n >= 10000 ? 0 : 1)}k` : fmt(n));
// a context size: 32768 -> "32K" (powers of two), else like kfmt
const ctxfmt = (n) => (n && n % 1024 === 0 ? `${fmt(n / 1024)}K` : kfmt(n));
const gb = (b, d = 1) => (b == null ? "–" : fmt(b / 1073741824, d));   // memory: binary GB, as Windows shows it

const store = {
  get(k, d) { try { const v = localStorage.getItem("strata." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("strata." + k, JSON.stringify(v)); return true; } catch (e) { return false; } },
};

// ------------------------------------------------------------------ toasts
function toast(kind, title, text = "", ms = 3500, action = null) {
  const names = {info: "info", success: "check", warn: "warning", error: "error"};
  const el = document.createElement("div");
  el.className = `st-toast st-toast--${kind}`;
  el.innerHTML = `${icon(names[kind] || "info")}<div><div class="st-toast__title"></div><div class="t-text"></div></div>`;
  el.querySelector(".st-toast__title").textContent = title;
  el.querySelector(".t-text").textContent = text;
  if (action) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "st-btn st-btn--secondary st-btn--sm st-toast__action";
    b.setAttribute("data-testid", "toast-action-btn");
    b.style.marginLeft = "auto";
    b.textContent = action.label;
    b.onclick = () => { action.run(); el.remove(); };
    el.appendChild(b);
  }
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), ms);
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
  if (btn) {
    const use = btn.querySelector("use");
    use.setAttribute("href", `${SPRITE}#i-check`);
    setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
  }
  toast("success", tr("toast.copied", "Copied to clipboard"), "", 1800);
}

// ------------------------------------------------------------------ theme and tabs
// the system's theme until the user picks one (only a click is saved)
function setTheme(t, save) {
  document.documentElement.dataset.theme = t;
  if (save) try { localStorage.setItem("strata.theme", t); } catch (e) { /* ignore */ }
  $("theme-icon").setAttribute("href", `${SPRITE}#i-${t === "dark" ? "sun" : "moon"}`);
  $("dark-toggle").setAttribute("aria-checked", String(t === "dark"));
  refreshPreviews();                                  // the preview frames carry the page's colours
}
const flipTheme = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true);
$("theme-btn").onclick = flipTheme;
$("dark-toggle").onclick = flipTheme;
setTheme(document.documentElement.dataset.theme || "light", false);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
  let saved = null;
  try { saved = localStorage.getItem("strata.theme"); } catch (err) { /* ignore */ }
  if (!saved) setTheme(e.matches ? "dark" : "light", false);
});

let tab = "chat";
const bootHash = location.hash;                       // the tab asked for in the address, kept for a tab that shows later (Experts)
function syncOptionalTabVisibility(tabName, visible) {
  for (const el of document.querySelectorAll(`[data-tab="${tabName}"]`)) el.hidden = !visible;
}
function showTab(name) {
  tab = ["chat", "images", "monitor", "eval", "experts", "about"].includes(name) ? name : "chat";
  if (tab === "experts" && $("tab-btn-experts").hidden) tab = "chat";          // only when the model saves its expert profile (#5723)
  for (const b of document.querySelectorAll(".st-tab")) b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  for (const b of document.querySelectorAll(".st-rail-btn[data-tab], .st-dock-btn[data-tab]")) {
    if (b.dataset.tab === tab) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
  for (const v of ["chat", "images", "monitor", "eval", "experts", "about"]) $(`view-${v}`).hidden = v !== tab;
  if (tab === "experts") StrataExperts.start($("view-experts")); else StrataExperts.stop();
  if (tab === "images") $("img-prompt").focus();
  if (location.hash.slice(1) !== tab) history.replaceState(null, "", tab === "chat" ? location.pathname : `#${tab}`);
  if (tab === "chat" && window.innerWidth >= 768) $("input").focus();
  if (tab === "monitor") loadMcp();
  if (tab === "about") { loadMainModels(); loadConfig(); }
  if (tab === "eval") initEvalTab();
  if (lastMetrics) render(lastMetrics);
  window.dispatchEvent(new CustomEvent("strata:tab-changed", {detail: {tab}}));
}
for (const b of document.querySelectorAll(".st-tab, .st-rail-btn[data-tab], .st-dock-btn[data-tab]")) {
  b.onclick = () => showTab(b.dataset.tab);
}
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

// ------------------------------------------------------------------ server access
let apiKey = store.get("apikey", "");
function headers(json = false) {
  const h = {};
  if (apiKey) h.Authorization = "Bearer " + apiKey;
  if (json) h["Content-Type"] = "application/json";
  return h;
}
$("api-key").value = apiKey;
function saveApiKey(notify = false) {
  apiKey = $("api-key").value.trim();                // usable even when browser storage is blocked or full
  const saved = store.set("apikey", apiKey);
  if (notify) {
    if (saved) toast("success", tr("apiKey.saved", "API key saved"), tr("apiKey.savedNote", "Kept in this browser only."));
    else toast("warn", tr("apiKey.sessionOnly", "API key used for this page only"), tr("apiKey.sessionNote", "Browser storage is unavailable. Enter it again after reloading."));
  }
}
$("api-key").oninput = () => saveApiKey();
$("api-key").onchange = () => saveApiKey(true);

let health = {model: "strata", family: null, images: false, max_context: 0};
function thinkingForFamily(v, family = health && health.family) {
  if (family === "hy4") {
    if (v === "none" || v === "no_think" || v === "off") return "none";
    if (v === "max" || v === "xhigh") return "max";
    return "high";
  }
  if (family === "inkling2") return v === "max" ? "high" : (v || "low");     // the model's own levels: none (0), low (0.2), medium (0.7), high (0.9)
  return v === "max" ? "high" : (v || "high");
}
function syncThinkingUI() {
  const fam = health && health.family;
  const isHy4 = fam === "hy4";
  if ($("thinking-field")) $("thinking-field").hidden = false;
  if ($("show-thinking-row")) $("show-thinking-row").hidden = false;
  const seg = $("s-thinking");
  if (seg) {
    seg.classList.toggle("seg--3", isHy4);
    for (const b of seg.children) {
      const v = b.dataset.v;
      if (v === "low" || v === "medium") b.hidden = isHy4;
      else if (v === "max") b.hidden = !isHy4;
    }
  }
}
// the texts that depend on what this server offers: the empty chat's line and the attach button's hint
function renderEmptyChat() {
  $("attach-btn").title = health.images ? tr("composer.attachPictures", "Attach a text file or a picture (or drop it here)")
                                        : tr("composer.attach", "Attach a text file (or drop it here). Pictures are not available with this model.");
  $("chat-empty-sub").textContent = tr("chat.emptyModel", "{model} runs on this PC. Nothing leaves it.", {model: health.model});
}
async function loadHealth() {
  try {
    health = await (await fetch("health")).json();
    // Inkling-2-Mini: a page that never saved a thinking level starts at the server's own default level (low), not at the Qwen default (high)
    if (health.family === "inkling2" && typeof settings !== "undefined" && !(store.get("sampling", {}) || {}).thinking) settings.thinking = "low";
    renderEmptyChat();
    syncThinkingUI();
    syncOptionalTabVisibility("images", !!health.image_generation);
    if ($("ms-trigger-name") && health.model) $("ms-trigger-name").textContent = health.model;
    if (location.hash === "#images" && health.image_generation) showTab("images");
    StrataExperts.init({headers, timeStr});
    StrataExperts.probe().then((on) => { syncOptionalTabVisibility("experts", !!on); if (on && bootHash === "#experts" && tab === "chat") showTab("experts"); fitHeader(); });
  } catch (e) {
    setTimeout(loadHealth, 2000);
  }
}

// ------------------------------------------------------------------ Monitor
const METRICS = [
  {key: "model", label: tr("metric.model", "Model"), icon: "info", unit: ""},
  {key: "speed", label: tr("metric.speed", "Speed"), icon: "gauge", unit: "t/s", series: "tok_s"},
  // #5484: what the load is (NVML, amdgpu and the Mac report time busy, not compute in use)
  {key: "gpu", label: tr("metric.gpu", "GPU load"), icon: "gpu", unit: "%", series: "gpu_util", max: 100,
   hint: tr("metric.gpuHint", "Share of the time the GPU had work to do. It does not say how much of its compute is in use.")},
  {key: "vram", label: "VRAM", icon: "layers", unit: "GB", series: "gpu_mem_used"},
  {key: "temp", label: tr("metric.temp", "GPU temp"), icon: "thermometer", unit: "°C", series: "gpu_temp", tone: "warn"},
  {key: "power", label: tr("metric.power", "Power"), icon: "bolt", unit: "W", series: "gpu_power"},
  {key: "pcie", label: "PCIe", icon: "link", unit: "", series: "gpu_pcie_rx_mb", tone: "info"},
  {key: "cpu", label: "CPU", icon: "cpu", unit: "%", series: "cpu", max: 100},
  {key: "disk", label: tr("metric.disk", "Disk read"), icon: "disk", unit: "MB/s", series: "disk_read_mb", tone: "info"},
  {key: "kvcache", label: tr("metric.kvCache", "KV cache"), icon: "memory", unit: "%", max: 100, tone: "info",
   hint: tr("metric.kvCacheHint", "Prompt KV cache hit rate on the latest request (read vs newly written tokens) and overall conversation cache utilization.")},
  {key: "experts", label: tr("metric.expertHit", "Expert hit"), icon: "experts", unit: "%", max: 100,
   hint: tr("metric.expertHitHint", "Share of routed MoE experts served directly from VRAM cache (higher means less PCIe/CPU fallback).")},
  {key: "combo", label: tr("metric.prefillCombo", "Prefill Combo"), icon: "bolt", unit: "t/s", tone: "info",
   hint: tr("metric.prefillComboHint", "Dynamic RTX + CPU/iGPU work-stealing prefill (always active for both single and parallel requests).")},
];
$("metrics").innerHTML = METRICS.map((m) => `
  <div class="st-card metric-card${m.key === "model" ? " model-card" : ""}${m.key === "combo" ? " combo-card" : ""}" id="mc-${m.key}"${m.key === "experts" ? " hidden" : ""}><div class="st-metric">
    <span class="st-metric__label" id="ml-${m.key}"${m.hint ? ` title="${esc(m.hint)}"` : ""}>${icon(m.icon, "st-icon st-icon--sm")}${esc(m.label)}${m.key === "combo" ? `<span class="combo-badge" id="cb-combo"></span>` : ""}</span>
    ${m.key === "speed" ? `<div class="speed-values">
      <div><span class="st-metric__value" id="mv-speed">-</span><span class="st-metric__sub" id="ms-speed">Decode</span><span class="st-metric__sub speed-range" id="sr-speed"></span></div>
      <div class="speed-prefill"><span class="st-metric__value" id="mv-prefill">-</span><span class="st-metric__sub" id="ms-prefill">Prefill</span><span class="st-metric__sub speed-range" id="sr-prefill"></span></div>
    </div>` : m.key === "model" ? `<span class="st-metric__value model-card__name" id="mv-model">–</span>
    <span class="st-metric__sub" id="ms-model"></span>` : `<span class="st-metric__value" id="mv-${m.key}">–</span>
    <span class="st-metric__sub" id="ms-${m.key}"></span>${m.key === "temp" || m.key === "power" || m.key === "experts" || m.key === "kvcache" || m.key === "combo" ? `<span class="st-metric__sub speed-range" id="sr-${m.key}"></span>` : ""}`}
    ${m.key === "model" ? `<div class="model-card__facts" id="model-facts"></div>` : m.key === "combo" ? `<div class="combo-bar" id="bar-combo" aria-label="RTX vs Helper split">
      <div class="combo-bar__seg combo-bar__seg--res" id="bar-combo-res" style="width:50%"></div>
      <div class="combo-bar__seg combo-bar__seg--stream" id="bar-combo-stream" style="width:35%"></div>
      <div class="combo-bar__seg combo-bar__seg--helper" id="bar-combo-helper" style="width:15%"></div>
    </div>
    <div class="combo-legend" id="leg-combo"></div>` : `<svg class="st-metric__spark" id="sp-${m.key}" viewBox="0 0 100 32" preserveAspectRatio="none"${m.tone ? ` data-tone="${m.tone}"` : ""}>
      <path class="area" fill="currentColor" opacity=".12"/><path class="line" fill="none" stroke="currentColor"
      stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
      ${m.key === "speed" ? `<g id="sp-prefill" class="speed-prefill"><path class="area" fill="currentColor" opacity=".12"/>
      <path class="line" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"
      stroke-linecap="round" vector-effect="non-scaling-stroke"/></g>` : ""}</svg>`}</div></div>`).join("");

function spark(id, values, max) {
  const svg = $(id);
  const v = (values || []).map((x) => (x == null ? 0 : x));
  if (v.length < 2) { svg.querySelector(".line").setAttribute("d", ""); svg.querySelector(".area").setAttribute("d", ""); return; }
  const top = Math.max(max || 0, ...v, 1);
  const pts = v.map((x, i) => [(i / (v.length - 1)) * 100, 30 - (x / top) * 26]);
  const line = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join("");
  svg.querySelector(".line").setAttribute("d", line);
  svg.querySelector(".area").setAttribute("d", `${line}L100,32L0,32Z`);
}
function setMetric(key, value, unit, sub, why) {
  $(`mv-${key}`).innerHTML = value == null ? "–" : `${esc(value)}${unit ? `<small>${esc(unit)}</small>` : ""}`;
  $(`ms-${key}`).textContent = sub || "";
  // why a card has no reading (the server's gpu_note), on its line and as its tooltip (#5457)
  $(`ms-${key}`).title = why || "";
}

let lastMetrics = null, metricsFailures = 0, keyWarned = false, mcpTick = 0;
let metricsEpoch = 0;
// After Load or Unload returns, a poll that started earlier can still say the opposite. Hold the POST's state until a later
// poll agrees, or until the first poll that started after the POST arrives. (PR #3550 by sakuumomo)
let metricsHold = null;
let reqShowAll = false;   // the Monitor's request table: the last 12, or every one the server keeps (issue #35)
function metricsAgree(live, state) {
  const s = (live && live.state) || "";
  if (state === "unloaded") return s === "unloaded";
  return s !== "" && s !== "unloaded";
}
// #7063: the 401 messages say where the key comes from, in one more sentence
const keyFrom = () => tr("toast.keyFrom", "That is the key the server was started with: --api-key, STRATA_API_KEY, the run config's api_key, or the sk-strata- key that strata launch made when sharing beyond this computer.");
async function poll() {
  const epoch = ++metricsEpoch;
  try {
    const r = await fetch(reqShowAll ? "metrics?requests=all" : "metrics", {headers: headers()});
    if (r.status === 401) {
      setPill("error", tr("pill.keyNeeded", "API key needed"));
      if (!keyWarned) { keyWarned = true; toast("warn", tr("pill.keyNeeded", "API key needed"), tr("toast.keyAbout", "This server needs a key: add it under About > Settings.") + " " + keyFrom(), 12000); }
    } else if (r.ok) {
      const m = await r.json();
      if (metricsHold && epoch <= metricsHold.after && !metricsAgree(m.live, metricsHold.state)) {
        setTimeout(poll, 1000);
        return;
      }
      if (metricsHold && (metricsAgree(m.live, metricsHold.state) || epoch > metricsHold.after)) metricsHold = null;
      lastMetrics = m;
      metricsFailures = 0;
      render(lastMetrics);
    } else {
      throw new Error(`HTTP ${r.status}`);
    }
  } catch (e) {
    if (++metricsFailures === 3) setPill("error", tr("pill.unreachable", "Server not reachable"));
  }
  if (tab === "monitor" && ++mcpTick % 10 === 0) loadMcp();       // server states change rarely: every 10 s
  setTimeout(poll, 1000);
}

function setPill(state, text) {
  $("pill").dataset.state = state === "error" ? "queued" : state;
  $("pill-text").textContent = text;
  // a poll re-sets the sentence every second; refit only when its text changed
  if (text !== lastPillText) { lastPillText = text; fitHeader(); }
}
let lastPillText = null;
// The pill's sentence is the first thing the header row can spare when it runs out of room.
function fitHeader() {
  const header = document.querySelector(".st-header");
  if (!header) return;
  header.classList.remove("st-header--clip");
  if (header.scrollWidth > header.clientWidth) header.classList.add("st-header--clip");
}
window.addEventListener("resize", fitHeader);

// ------------------------------------------------------------------ Load / Unload (POST /load, /unload: the header button)
// Metrics stay "unloaded" until the engine is READY, so a turn or an image job on this page has to paint Loading itself.
// modelOp covers the button's own POST, which returns before the next poll can agree.
let modelOp = null;
let kvResetting = false;
let imageBusy = false;
function pageBusy() { return busy != null || imageBusy; }
// "generating an image" is the job a refresh can see. imageBusy is this page's POST before that phase is published. A chat
// phase already on the metrics wins, because Stop still stops that reply.
function imageLive(live) {
  if (live && live.phase === "generating an image") return true;
  const state = live && live.state;
  if (state === "reading" || state === "generating") return false;
  return imageBusy;
}
function paintLive() { if (lastMetrics) render(lastMetrics); }
function turnBlocksUnload(live) {
  const state = (live && live.state) || "";
  return pageBusy() || state === "reading" || state === "generating" || (live && live.queued > 0);
}
function updateKvResetButton(live) {
  const btn = $("kv-reset-btn");
  if (!btn) return;
  const state = (live && live.state) || "";
  const busyNow = state === "reading" || state === "generating" || (live && live.queued > 0) || pageBusy();
  btn.textContent = kvResetting ? "Resetting…" : "KV Reset";
  btn.disabled = kvResetting || !!modelOp || !state || state === "unloaded" || busyNow;
  btn.title = busyNow ? "推論完了後にKVキャッシュをリセットできます" : "KVキャッシュ（VRAM / RAM / ディスク）を手動リセット";
}
function setModelButton(text, title, disabled) {
  const btn = $("unload-btn");
  btn.textContent = text; btn.title = title; btn.disabled = disabled;
  updateKvResetButton((lastMetrics && lastMetrics.live) || {});
  fitHeader();
}
function modelButton(live) {
  if (modelOp === "load") return setModelButton(tr("model.loading", "Loading…"), tr("model.loadingTitle", "The model is loading"), true);
  if (modelOp === "unload") return setModelButton(tr("model.unloading", "Unloading…"), tr("model.unloadingTitle", "The model is unloading"), true);
  const state = (live && live.state) || "";
  const metricsBusy = state === "reading" || state === "generating" || (live && live.queued > 0);
  const imageNow = imageLive(live);
  const unload = tr("model.unload", "Unload");
  if (state === "unloaded") {
    if (imageNow) return setModelButton(tr("model.loading", "Loading…"), tr("model.imageLoading", "An image is already loading the model"), true);
    if (pageBusy()) return setModelButton(tr("model.loading", "Loading…"), tr("model.replyLoading", "A reply is already loading the model"), true);
    return setModelButton(tr("model.load", "Load"), tr("model.loadTitle", "Load the model now. A message also loads it."), false);
  }
  if (imageNow) return setModelButton(unload, tr("model.imageBusy", "An image is generating. It finishes on its own."), true);
  if (!state) return setModelButton("…", tr("model.waiting", "Waiting for the server"), true);
  if (metricsBusy || pageBusy()) return setModelButton(unload, tr("model.stopFirst", "Stop the reply, then unload"), true);
  return setModelButton(unload, tr("model.unloadTitle", "Unload the model and free the GPU"), false);
}
if ($("kv-reset-btn")) {
  $("kv-reset-btn").onclick = async () => {
    if (kvResetting || modelOp) return;
    const live = (lastMetrics && lastMetrics.live) || {};
    if (turnBlocksUnload(live)) {
      toast("warn", "推論中です", "推論が完了してからKVキャッシュをリセットしてください。");
      return;
    }
    kvResetting = true;
    updateKvResetButton(live);
    try {
      const r = await fetch("/api/cache/reset", {method: "POST", headers: headers(true), body: "{}"});
      let body = {};
      try { body = await r.json(); } catch (e) {}
      if (r.ok && body.ok) {
        const c = body.cleared || {};
        const detail = `VRAM: ${c.vram_entries ?? 0}件 (${c.vram_mib ?? 0} MiB)` +
          ((c.ram_entries || c.disk_files) ? ` / RAM: ${c.ram_entries ?? 0}件 / Disk: ${c.disk_files ?? 0}件` : "");
        toast("success", "KVキャッシュをリセットしました", detail);
      } else {
        const msg = body.error || `HTTP ${r.status}`;
        toast(r.status === 409 ? "warn" : "error", "KVキャッシュリセット失敗", msg);
      }
    } catch (e) {
      toast("error", "KVキャッシュリセット失敗", String(e));
    } finally {
      kvResetting = false;
      updateKvResetButton((lastMetrics && lastMetrics.live) || {});
    }
  };
}
$("unload-btn").onclick = async () => {
  if (modelOp) return;
  const live = (lastMetrics && lastMetrics.live) || {};
  const loading = live.state === "unloaded";
  const busyCopy = (sample, stillLoading) => stillLoading
    ? (imageLive(sample) ? tr("model.imageLoadingDot", "An image is already loading the model.") : tr("model.replyLoadingDot", "A reply is already loading the model."))
    : (imageLive(sample) ? tr("model.imageBusy", "An image is generating. It finishes on its own.") : tr("model.stopFirstDot", "Stop the reply, then unload."));
  if (loading ? pageBusy() : turnBlocksUnload(live)) {
    toast("warn", tr("model.busy", "Model is busy"), busyCopy(live, loading));
    return;
  }
  if (!loading && !(await strataConfirm({
    title: tr("model.unloadTitle", "モデルをアンロード"),
    message: tr("model.confirmUnload", "Unload the model and free the GPU? Load, or the next message, brings it back."),
    okLabel: tr("model.unload", "Unload"),
    danger: true
  }))) return;
  // confirm() blocks the poll. Yield so a sample that arrived during the dialog is applied. A confirmed Unload stays an unload.
  if (!loading) {
    modelOp = "unload";
    modelButton(live);
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  const now = (lastMetrics && lastMetrics.live) || {};
  const loadingNow = loading;
  if (loadingNow ? pageBusy() : turnBlocksUnload(now)) {
    modelOp = null;
    if (lastMetrics) render(lastMetrics); else modelButton(now);
    toast("warn", tr("model.busy", "Model is busy"), busyCopy(now, loadingNow));
    return;
  }
  modelOp = loadingNow ? "load" : "unload";
  modelButton(now);
  if (loadingNow) toast("info", tr("model.loadingToast", "Loading the model"), tr("model.fewMinutes", "This can take a few minutes."));
  const remember = (state) => {
    if (!lastMetrics) lastMetrics = {};
    lastMetrics.live = Object.assign({}, lastMetrics.live, {state, queued: 0});
    metricsHold = {state, after: metricsEpoch};
  };
  try {
    const r = await fetch(loadingNow ? "load" : "unload", {method: "POST", headers: headers(true), body: "{}"});
    let body = {};
    try { body = await r.json(); } catch (e) { /* the connection dropped */ }
    const status = body.status || "";
    const msg = (body.error && body.error.message) ||
                (r.status === 401 ? tr("toast.keyAbout2", "API key needed: add it under About > Settings.") + " " + keyFrom() : tr("toast.httpAnswer", "The server answered HTTP {code}.", {code: r.status}));
    const failTitle = loadingNow ? tr("model.loadFailed", "Load failed") : tr("model.unloadFailed", "Unload failed");
    if (loadingNow) {
      if (r.ok && status === "loaded") {
        remember("idle");
        toast("success", tr("model.loaded", "Model loaded"), tr("model.gpuInUse", "The GPU is in use."));
      } else {
        toast("error", failTitle, msg);
      }
    } else if (status === "unloaded" || status === "not loaded") {
      remember("unloaded");
      toast(status === "unloaded" ? "success" : "info",
            status === "unloaded" ? tr("model.unloaded", "Model unloaded") : tr("model.alreadyUnloaded", "Already unloaded"),
            tr("model.gpuFree", "The GPU is free. Load, or the next message, brings it back."));
    } else if (r.status === 409 || status === "busy") {
      let sample = (lastMetrics && lastMetrics.live) || {};
      try {
        const mr = await fetch("metrics", {headers: headers()});
        if (mr.ok) {
          const m = await mr.json();
          if (m && m.live) { sample = m.live; lastMetrics = m; }
        }
      } catch (e) { /* the 409 body has no phase */ }
      toast("warn", tr("model.busy", "Model is busy"), imageLive(sample)
        ? tr("model.imageBusy", "An image is generating. It finishes on its own.") : tr("model.stopFirstDot", "Stop the reply, then unload."));
    } else if (status === "unsupported") {
      toast("error", tr("model.unsupported", "Unload is not available"), "");
    } else {
      toast("error", failTitle, msg);
    }
  } catch (e) {
    toast("error", loadingNow ? tr("model.loadFailed", "Load failed") : tr("model.unloadFailed", "Unload failed"), tr("model.noAnswer", "The server did not answer."));
  } finally {
    modelOp = null;
    if (lastMetrics) render(lastMetrics); else modelButton({});
  }
};

function render(m) {
  const live = m.live || {}, hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
  const last = (m.requests || [])[0];
  // the header pill. modelOp and a local load win over "N queued": with parallel requests, queued stays up through
  // ensure_loaded(), and metrics stay "unloaded" until the engine is READY. An image POST in that window is still a load.
  const localLoad = live.state === "unloaded" && (busy != null || imageBusy);
  if (modelOp === "load") {
    setPill("idle", tr("model.loading", "Loading…"));
  } else if (modelOp === "unload") {
    setPill("idle", tr("model.unloading", "Unloading…"));
  } else if (localLoad) {
    setPill("idle", tr("model.loading", "Loading…"));
  } else if (imageLive(live)) {
    setPill("reading", tr("pill.image", "Generating image…"));
  } else if (live.state === "reading") {
    const pct = live.prompt_total ? Math.round((100 * live.prompt_read) / live.prompt_total) : null;
    setPill("reading", pct != null ? tr("pill.readingPct", "Reading prompt · {pct}%", {pct}) : tr("pill.reading", "Reading prompt"));
  } else if (live.state === "generating") {
    setPill("generating", tr("pill.generating", "Generating · {rate} tok/s", {rate: fmt(live.tok_s, 1)}));
  } else if (live.state === "unloaded") {
    setPill("idle", tr("pill.unloaded", "Unloaded"));
  } else {
    setPill("idle", tr("pill.idle", "Idle"));
  }
  modelButton(live);
  if (!modelOp && !localLoad && live.queued > 0) setPill("queued", tr("pill.queued", "{n} queued", {n: live.queued}));
  if (tab === "monitor") renderMonitor(live, hw, st, eng, h, last, m.requests || [], m.totals, m.requests_kept, m.conversation_cache);
  if (tab === "monitor") renderConvCache(m.conversation_cache);
  if (tab === "about") renderAbout(eng, hw, st);
}

// #596: the conversation cache - the prompt's state the engine keeps between requests (always), and the whole
// conversations it parks in RAM when "--conversation-cache-mib N" is in the run config's args (opt-in)
function since(t) {
  if (!t) return "";
  const s = Math.max(0, Date.now() / 1000 - t);
  return s < 60 ? tr("time.justNow", "just now") : s < 3600 ? tr("time.minAgo", "{n} min ago", {n: fmt(s / 60)}) : tr("time.hoursAgo", "{n} h ago", {n: fmt(s / 3600, 1)});
}
function renderConvCache(c) {
  $("cc-card").hidden = !c;
  if (!c) return;                                  // an older server
  const pct = (a, b) => (b ? `${Math.min(100, (100 * a) / b)}%` : "0%");
  $("cc-bars").hidden = !c.enabled;
  if (c.enabled) {
    $("cc-slots-text").textContent = `${fmt(c.parked)} / ${fmt(c.slots)}`;
    $("cc-slots-bar").style.width = pct(c.parked, c.slots);
    const budget = c.budget_mib * 1048576;
    $("cc-mem-text").textContent = `${gb(c.bytes)} / ${gb(budget)} GB`;
    $("cc-mem-bar").style.width = pct(c.bytes, budget);
  }
  $("cc-sum").textContent = c.requests ? tr("cc.sum", "{reused} of {total} requests reused part of their prompt", {reused: fmt(c.requests_reused), total: fmt(c.requests)}) : "";
  const share = c.prompt_tokens ? tr("cc.share", " ({pct}% of all prompt tokens)", {pct: fmt((100 * c.reused_tokens) / c.prompt_tokens)}) : "";
  const event = c.last_event ? tr("cc.event", "{action} {tokens} tokens, {when}", {action: c.last_event === "parked" ? tr("cc.parked", "Parked") : tr("cc.restored", "Restored"), tokens: fmt(c.last_tokens), when: since(c.last_at)}) : null;
  facts($("cc-facts"), [
    [tr("cc.lastRequest", "Last request"), c.last_prompt != null ? tr("cc.lastRequestVal", "{reused} of {total} prompt tokens reused", {reused: fmt(c.last_reused || 0), total: fmt(c.last_prompt)}) : null],
    [tr("cc.reusedSinceStart", "Reused since start"), c.requests ? `${tr("cc.tokens", "{n} tokens", {n: fmt(c.reused_tokens)})}${share}` : null],
    [tr("cc.parkedRestored", "Parked / restored"), c.enabled ? `${fmt(c.parks)} / ${fmt(c.restores)}${c.evictions ? tr("cc.evicted", " · {n} evicted", {n: fmt(c.evictions)}) : ""}` : null],
    [tr("cc.lastSwitch", "Last switch"), c.enabled ? event : null],
  ]);
  $("cc-note").textContent = c.enabled
    ? tr("cc.noteEnabled", "A request that continues a parked conversation gets its state back instead of reading it again; the oldest goes when the slots or the memory are full.")
    : tr("cc.noteDisabled", "The engine keeps the last conversation's state, so a follow-up reads only what is new. To keep several conversations (agents taking turns), add \"--conversation-cache-mib\", \"8192\" to the run config's args (docs/DETAILS.md).");
}

function renderTotals(t) {
  if (!t || !t.requests) return "";
  const since = new Date(t.since * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"});
  const read = t.prompt_tokens - t.reused;
  const pSpeed = t.prompt_ms > 0 && read > 0 ? tr("totals.atSpeed", " at {speed} tok/s", {speed: fmt(read / (t.prompt_ms / 1000))}) : "";
  const oSpeed = t.decode_ms > 0 && t.output_tokens > 0 ? tr("totals.atSpeed", " at {speed} tok/s", {speed: fmt(t.output_tokens / (t.decode_ms / 1000), 1)}) : "";
  return tr("totals.summary", "Since {since}: {requests} requests · {read} prompt tokens read{pSpeed} ({reused} reused) · {written} written{oSpeed}", {since, requests: fmt(t.requests), read: fmt(read), pSpeed, reused: fmt(t.reused), written: fmt(t.output_tokens), oSpeed});
}
/* The machine's PCIe link for the PCIe card: with several cards the one with the slowest link (gpu_pcie_bottleneck, which the server names
   from ONE card: its generation, width and the generation it can reach), else the top-level fields (one card, or a server from before it).
   gen is the generation the link can reach (NVML reports a lower one while a card is idle), cur the one it runs at now. */
function pcieLink(hw) {
  const b = hw && hw.gpu_pcie_bottleneck;
  if (b && (b.gen || b.gen_max) && b.width) return { gen: b.gen_max || b.gen, cur: b.gen || null, width: b.width, card: b.card };
  if (!hw) return { gen: null, cur: null, width: null, card: null };
  return { gen: hw.gpu_pcie_gen_max || hw.gpu_pcie_gen || null, cur: hw.gpu_pcie_gen || null, width: hw.gpu_pcie_width || null, card: null };
}

// The Speed card's min and max (#4968, from PR #4968 by noahark): the slowest and the fastest of the newest SPEED_KEPT requests, the same
// window the server keeps (GET /metrics?requests=all, newest last in its deque of 500). The page adds every polled request to its own
// map and drops the oldest past SPEED_KEPT, so an extreme the server has let go of is gone here too. A new totals window (a server
// restart) starts the map afresh from one full pull.
const SPEED_KEPT = 500;
let speedWin = new Map(), speedWinSince = null;
function keepNewest(map, cap) {
  if (map.size <= cap) return map;
  const rows = [...map.values()].sort((a, b) => (a.time || 0) - (b.time || 0));
  return new Map(rows.slice(-cap).map((r) => [r.id, r]));
}
const prefillOf = (r) => (r.prompt_ms > 0 && r.prompt_tokens != null && r.prompt_tokens - (r.reused || 0) > 0
                          ? (r.prompt_tokens - (r.reused || 0)) / (r.prompt_ms / 1000) : null);
function speedRange(rows) {
  const out = {};
  for (const [key, get] of [["decode", (r) => r.decode_tok_s], ["prefill", prefillOf]]) {
    const v = rows.map(get).filter((x) => x != null && x > 0);
    out[key] = v.length ? {min: Math.min(...v), max: Math.max(...v), n: v.length} : null;
  }
  return out;
}
async function pullSpeedWindow() {
  try {
    const r = await fetch("metrics?requests=all", {headers: headers()});
    if (r.ok) for (const q of ((await r.json()).requests || [])) if (q.id != null) speedWin.set(q.id, q);
    speedWin = keepNewest(speedWin, SPEED_KEPT);
    fillSpeedRange();
  } catch { /* the window stays as it is; the next polls add to it */ }
}
function fillSpeedRange() {
  const range = speedRange([...speedWin.values()]);
  for (const [id, key, d] of [["sr-speed", "decode", 1], ["sr-prefill", "prefill", 0]]) {
    const r = range[key], el = $(id);
    el.textContent = r ? tr("speed.range", "min {min} · max {max}", {min: fmt(r.min, d), max: fmt(r.max, d)}) : "";
    el.title = r ? tr("speed.rangeTip", "The slowest and the fastest of the last {n} requests. The server keeps up to 500.", {n: fmt(r.n)}) : "";
  }
}
// Power and temperature averages (#4968): a sample is taken at each poll while the server is working (queued, reading or generating;
// idle time is left out) and weighs the seconds since the poll before it, at most HW_GAP_S, so a page that polled less often (a
// background tab, another tab of this page) neither drops that time nor lets one sample stand for minutes. A new totals window or
// another model starts the averages afresh. They cover what this page has watched, and their tooltip says how long that was.
const HW_GAP_S = 2;
let hwWin = [], hwKey = null, hwLast = null;
function hwAverages(samples) {
  let secs = 0, pw = 0, ps = 0;
  const cols = samples.reduce((n, s) => Math.max(n, s.t.length), 0), tw = Array(cols).fill(0), ts = Array(cols).fill(0);
  for (const s of samples) {
    secs += s.w;
    if (s.p != null) { pw += s.w; ps += s.w * s.p; }
    s.t.forEach((x, c) => { if (x != null) { tw[c] += s.w; ts[c] += s.w * x; } });
  }
  return {seconds: secs, power: pw ? ps / pw : null, temps: tw.map((w, c) => (w ? ts[c] / w : null))};
}
function hwSample(win, last, now, hw, working) {
  const w = last == null ? 1 : Math.min(Math.max(now - last, 0), HW_GAP_S);
  if (!working || !w) return win;
  const g = [...(hw.gpus || [])].sort((a, b) => (a.index || 0) - (b.index || 0));
  const pVal = hw.system_power != null ? hw.system_power : hw.gpu_power;
  if (!g.length && pVal == null) return win;
  win.push({w, t: g.map((x) => x.temp), p: pVal, names: g.map((x) => x.name)});
  return win.length > 21600 ? win.slice(-18000) : win;
}
const spanText = (s) => (s < 90 ? `${fmt(s)} s` : s < 5400 ? `${fmt(s / 60)} min` : `${fmt(s / 3600, 1)} h`);
function sampleHw(hw, working, key) {
  const now = Date.now() / 1000;
  if (hwKey !== key) { hwWin = []; hwKey = key; hwLast = null; }
  hwWin = hwSample(hwWin, hwLast, now, hw, working);
  hwLast = now;
  const avg = hwAverages(hwWin), span = spanText(avg.seconds);
  const pe = $("sr-power");
  if (pe) {
    pe.textContent = avg.power != null ? tr("hw.avgPower", "avg {w} W", {w: fmt(avg.power)}) : "";
    pe.title = avg.power != null ? tr("hw.avgPowerTip", "Average power while the server was working, over the {span} this page has watched. Idle time is left out.", {span}) : "";
  }
  const te = $("sr-temp");
  if (te) {
    const any = avg.temps.some((x) => x != null);
    te.textContent = any ? tr("hw.avgTemp", "avg {temps}", {temps: avg.temps.map((x) => (x == null ? "–" : fmt(x))).join(" / ")}) : "";
    const names = hwWin.length ? hwWin[hwWin.length - 1].names : [];
    const detail = avg.temps.map((x, i) => (x == null || !names[i] ? null : `${names[i]}: ${fmt(x)} °C`)).filter(Boolean).join(" · ");
    te.title = any ? `${detail ? detail + "\n" : ""}${tr("hw.avgTempTip", "Average temperature of each card while the server was working, over the {span} this page has watched. Idle time is left out.", {span})}` : "";
  }
}

// The Context fill gauge (#4636, from PR #4636 by thisisspartan): the window split into what the engine already had cached, what is
// being read, the answer so far and what is free. While a request runs it reads the live row (reused is the RESUME prefix; prompt_read
// counts the reused part too); idle, the last request's prompt and answer show as cached, but only while that request's engine
// process is the one running now (after a restart the cache is gone). A request larger than the window scales the parts down and turns
// the percent red; 85 % and above is amber. `on` is the Model-state key: reading and generating light their row, a queued request says so.
function contextParts(live, eng, last, on) {
  const ctx = eng.max_context || 0;
  let cached = 0, read = 0, answer = 0;
  if (live.state === "reading" || live.state === "generating") {
    const p = live.prompt_tokens || 0;
    cached = Math.min(live.reused || 0, p);
    read = live.state === "generating" ? p - cached
         : Math.min(Math.max(0, (live.prompt_read || 0) - cached), p - cached);
    answer = live.state === "generating" ? Math.max(0, live.generated || 0) : 0;
  } else if (live.state === "idle" && last && !(eng.gen != null && last.gen != null && last.gen !== eng.gen)) {
    cached = (last.prompt_tokens || 0) + (last.output_tokens || 0);
  }
  const used = cached + read + answer, scale = ctx > 0 && used > ctx ? ctx / used : 1;
  const pct = ctx ? Math.round(Math.min(1, used / ctx) * 100) : null;
  return {ctx, cached, read, answer, used, free: Math.max(0, ctx - used), scale, pct,
          tone: ctx > 0 && used > ctx ? "danger" : pct != null && pct >= 85 ? "warn" : "",
          now: on === "reading" ? "read" : on === "generating" ? "answer" : null, queued: on === "queued"};
}
function renderContext(live, eng, last, on) {
  const c = contextParts(live, eng, last, on), ARC = 235.6;
  let at = 0;
  for (const k of ["cached", "read", "answer"]) {
    const len = c.ctx ? ARC * c[k] * c.scale / c.ctx : 0, el = $(`ctx-seg-${k}`);
    el.setAttribute("stroke-dasharray", `${len.toFixed(1)} 314.2`);
    el.setAttribute("stroke-dashoffset", `${(-at).toFixed(1)}`);
    el.style.opacity = len >= 1 ? "1" : "0";
    at += len;
  }
  $("ctx-pct").textContent = c.pct == null ? "–" : `${c.pct}%`;
  $("ctx-pct").dataset.tone = c.tone;
  $("ctx-sub").textContent = c.ctx ? `${kfmt(c.used)} / ${ctxfmt(c.ctx)}` : "–";
  for (const k of ["cached", "read", "answer", "free"]) {
    $(`ctx-leg-${k}`).textContent = c.ctx || k !== "free" ? kfmt(c[k]) : "–";
    $(`ctx-row-${k}`).classList.toggle("is-now", c.now === k);
  }
  $("ctx-note").hidden = !c.queued;
}
function renderMonitor(live, hw, st, eng, h, last, requests, totals, kept, convCache) {
  // model state
  // A local turn keeps metrics on "unloaded" for the whole engine start.
  const imageNow = imageLive(live);
  const starting = modelOp === "load" || imageNow || (busy != null && live.state === "unloaded");
  const on = !modelOp && live.queued > 0 ? "queued" : live.state;
  const stateCard = $("state-card");
  if (stateCard) stateCard.dataset.state = on || "idle";
  for (const b of document.querySelectorAll("#state-badges .st-badge")) {
    const lit = (b.dataset.s === on || b.dataset.s === live.state) && !(starting && b.dataset.s === "unloaded");
    b.classList.toggle("on", lit);
  }
  const prog = $("state-progress");
  const modePill = $("state-mode-pill");
  const phasePill = $("state-phase-pill");
  const ratePill = $("state-rate-pill");
  const parN = Number(live.parallel || 0);
  const isParallelDeck = !live.native && parN > 1;
  if (modePill) {
    if (isParallelDeck) {
      modePill.textContent = `${parN} 並列モード`;
      modePill.hidden = false;
    } else if (live.native && live.native.slots_capacity > 1) {
      modePill.textContent = `${live.native.slots_capacity} 並列 (CUDA)`;
      modePill.hidden = false;
    } else {
      modePill.hidden = true;
    }
  }
  let label = tr("engine.waiting", "Waiting for a request"), detail = "", pct = 0, cachedPct = 0, readNewPct = 0;
  let phaseTag = "", phaseKey = "", rateTag = "";
  if (modelOp === "load" || (busy != null && live.state === "unloaded" && !imageNow)) {
    label = tr("engine.loading", "Loading");
    delete prog.dataset.tone;
    detail = tr("engine.loadingDetail", "The model is loading.");
  } else if (imageNow && (live.state === "unloaded" || live.state === "reading" || live.state === "generating" || live.state === "idle")) {
    label = live.state === "unloaded" ? tr("engine.loading", "Loading") : tr("engine.generatingImage", "Generating image");
    delete prog.dataset.tone;
    detail = live.state === "unloaded" ? tr("engine.loadingDetail", "The model is loading.") : tr("engine.generatingImageDetail", "An image is generating. It finishes on its own.");
  } else if (modelOp === "unload") {
    label = tr("engine.unloading", "Unloading");
    delete prog.dataset.tone;
    detail = tr("engine.unloadingDetail", "Freeing the GPU.");
  } else if (live.state === "reading") {
    label = tr("engine.readingPrompt", "Reading prompt");
    phaseTag = "Prefill";
    phaseKey = "reading";
    prog.dataset.tone = "info";
    if (live.prompt_total) {
      const reused = Math.max(0, Number(live.reused || 0));
      const readTok = Math.max(reused, Number(live.prompt_read || 0));
      pct = Math.min(100, (100 * readTok) / live.prompt_total);
      cachedPct = Math.min(100, (100 * reused) / live.prompt_total);
      readNewPct = Math.min(100 - cachedPct, (100 * Math.max(0, readTok - reused)) / live.prompt_total);
      const hitSuffix = reused > 0 ? ` · KV HIT ${Math.round(cachedPct)}%` : "";
      detail = tr("engine.tokensPct", "{read} / {total} tokens · {pct}%", {read: fmt(readTok), total: fmt(live.prompt_total), pct: fmt(pct)}) + hitSuffix;
    } else {
      detail = tr("cc.tokens", "{n} tokens", {n: fmt(live.prompt_tokens)});
    }
    if (live.prefill_tok_s_mean != null) rateTag = `${fmt(live.prefill_tok_s_mean, 0)} tok/s`;
  } else if (live.state === "generating") {
    const rawPhase = String(live.phase || "").toLowerCase();
    label = live.phase ? live.phase[0].toUpperCase() + live.phase.slice(1) : tr("idx.generating", "Generating");
    if (rawPhase.includes("think")) { phaseTag = "Thinking"; phaseKey = "thinking"; }
    else if (rawPhase.includes("tool")) { phaseTag = "Tool Use"; phaseKey = "tool"; }
    else { phaseTag = "Decode"; phaseKey = "generating"; }
    delete prog.dataset.tone;
    pct = live.max_tokens ? Math.min(100, (100 * live.generated) / live.max_tokens) : 0;
    detail = `${fmt(live.generated)}${live.max_tokens ? ` / ${fmt(live.max_tokens)}` : ""} tokens`;
    if (live.tok_s != null) rateTag = `${fmt(live.tok_s, 1)} tok/s`;
  } else if (live.state === "unloaded") {
    label = tr("idx.unloaded", "Unloaded");
    delete prog.dataset.tone;
    detail = tr("engine.unloadedDetail", "Load brings it back. A message does too.");
  } else if (last) {
    delete prog.dataset.tone;
    detail = tr("engine.lastDetail", "last: {n} tokens{speed}", {n: fmt(last.output_tokens), speed: last.decode_tok_s ? tr("totals.atSpeed", " at {speed} tok/s", {speed: fmt(last.decode_tok_s, 1)}) : ""});
  }
  $("state-label").textContent = label;
  $("state-detail").textContent = detail;
  if (phasePill) {
    phasePill.textContent = phaseTag;
    phasePill.dataset.phase = phaseKey;
    phasePill.hidden = !phaseTag;
  }
  if (ratePill) {
    ratePill.textContent = rateTag;
    ratePill.hidden = !rateTag;
  }
  const barCached = $("state-bar-cached");
  if (barCached) barCached.style.width = live.state === "reading" ? `${cachedPct}%` : "0%";
  $("state-bar").style.width = live.state === "reading" ? `${readNewPct}%` : `${pct}%`;

  const singleRow = $("state-single-row");
  const pDeck = $("parallel-deck");
  if (singleRow) singleRow.hidden = isParallelDeck;
  if (prog) prog.hidden = isParallelDeck;
  if (pDeck) {
    pDeck.hidden = !isParallelDeck;
    if (isParallelDeck) {
      const slots = Array.isArray(live.slots) ? live.slots : [];
      const activeSlots = slots.filter(s => s.state && s.state !== "idle");
      const rawReqs = Array.isArray(live.active_requests) ? live.active_requests : [];
      const outsideReqs = rawReqs
        .filter(r => r && (r.slot == null || r.mode === "solo") && r.state && r.state !== "idle")
        .map(r => ({
          ...r,
          _isSolo: true,
          prompt_tokens: r.prompt_tokens ?? live.prompt_total ?? live.prompt_tokens,
          prompt_read: r.prompt_read ?? live.prompt_read,
          reused: r.reused ?? live.reused ?? 0,
          generated: r.generated ?? live.generated ?? 0,
          max_tokens: r.max_tokens ?? live.max_tokens,
          tok_s: r.tok_s ?? live.tok_s ?? live.tok_s_mean,
          prefill_tok_s: r.prefill_tok_s ?? live.prefill_tok_s_live ?? live.prefill_tok_s_mean,
          elapsed_s: r.elapsed_s ?? live.elapsed_s,
        }));
      if (activeSlots.length === 0 && outsideReqs.length === 0 && (live.state === "reading" || live.state === "generating")) {
        outsideReqs.push({
          _isSolo: true,
          mode: "solo",
          state: live.state,
          prompt_tokens: live.prompt_total ?? live.prompt_tokens,
          prompt_read: live.prompt_read,
          reused: live.reused ?? 0,
          generated: live.generated ?? 0,
          max_tokens: live.max_tokens,
          tok_s: live.tok_s ?? live.tok_s_mean,
          prefill_tok_s: live.prefill_tok_s_live ?? live.prefill_tok_s_mean,
          elapsed_s: live.elapsed_s,
        });
      }
      const displayItems = [...activeSlots, ...outsideReqs];
      const activeCnt = Math.max(Number(live.parallel_slots_active ?? activeSlots.length), displayItems.length);
      const idleCnt = Math.max(0, parN - activeSlots.length);
      const summaryEl = $("parallel-deck-summary");
      if (summaryEl) {
        if (activeSlots.length > 0) {
          summaryEl.textContent = `動的並列実行 · ${activeCnt} / ${parN} 稼働中`;
        } else if (outsideReqs.length > 0) {
          summaryEl.textContent = `単発高速実行中 · ${outsideReqs.length} 件稼働中 (最大 ${parN} 並列)`;
        } else {
          summaryEl.textContent = `動的並列待機 · 最大 ${parN} 並列 (オンデマンド確保)`;
        }
      }
      const aggEl = $("parallel-deck-agg");
      if (aggEl) {
        const agg = live.aggregate_tok_s != null ? Number(live.aggregate_tok_s)
          : displayItems.reduce((acc, s) => acc + (s.state === "generating" && s.tok_s ? Number(s.tok_s) : 0), 0);
        if (agg > 0) {
          aggEl.textContent = `合計 ${fmt(agg, 1)} tok/s`;
          aggEl.hidden = false;
        } else {
          aggEl.hidden = true;
        }
      }
      const ctxEl = $("parallel-deck-ctx");
      if (ctxEl) {
        const maxCtx = Number(eng?.max_context || 0);
        if (maxCtx >= 1024) {
          ctxEl.textContent = `各 ${Math.round(maxCtx / 1024)}K 弾性KV`;
          ctxEl.hidden = false;
        } else {
          ctxEl.hidden = true;
        }
      }
      const idleEl = $("parallel-deck-idle");
      if (idleEl) {
        if (idleCnt > 0 && activeCnt > 0) {
          idleEl.textContent = `空き ${idleCnt} スロット · 0 MiB 待機`;
          idleEl.hidden = false;
        } else {
          idleEl.hidden = true;
        }
      }
      const qEl = $("parallel-deck-queue");
      if (qEl) {
        const waitN = Number(live.queued || 0) + Number(live.waiting || 0);
        if (waitN > 0) {
          qEl.textContent = `${waitN} 件待機中`;
          qEl.hidden = false;
        } else {
          qEl.hidden = true;
        }
      }
      const mkP = (tag, cls, txt) => {
        const el = document.createElement(tag);
        if (cls) el.className = cls;
        if (txt != null) el.textContent = txt;
        return el;
      };
      if (displayItems.length === 0) {
        const empty = mkP("li", "parallel-deck__empty");
        const left = mkP("span");
        left.append(mkP("strong", null, "待機中"), document.createTextNode(" · リクエスト到着時にスロットを動的確保し、完了後に即時解放します"));
        const right = mkP("span", null, `アイドル KV 0 MiB · 最大 ${parN} 並列`);
        empty.append(left, right);
        $("parallel-slots").replaceChildren(empty);
      } else {
        $("parallel-slots").replaceChildren(...displayItems.map((slot, idx) => {
          const st = slot.state || "reading";
          const card = mkP("li", "nslot-card");
          card.dataset.state = st;
          const head = mkP("div", "nslot-head");
          const titleText = slot._isSolo ? "Solo (単発)" : `Slot ${(slot.slot ?? idx) + 1}`;
          const title = mkP("div", "nslot-title", titleText);
          let pillTxt = st === "reading" ? "読込中" : "生成中";
          if (st === "reading" && slot.prompt_tokens > 0 && slot.prompt_read != null) {
            const pPct = Math.min(100, Math.round(100 * Math.max(Number(slot.reused || 0), Number(slot.prompt_read || 0)) / slot.prompt_tokens));
            pillTxt = `読込中 ${pPct}%`;
          }
          title.append(mkP("span", `nslot-pill${st === "reading" ? " nslot-pill--reading" : " nslot-pill--generating"}`, pillTxt));
          if (slot.reused > 0 && slot.prompt_tokens > 0) {
            title.append(mkP("span", "nslot-hit", `KV HIT ${Math.round(100 * slot.reused / slot.prompt_tokens)}%`));
          }
          const elapsed = mkP("span", "muted", slot.elapsed_s != null ? `${fmt(slot.elapsed_s, 1)}s` : "–");
          head.append(title, elapsed);
          card.append(head);

          const bar = mkP("div", "nslot-bar");
          if (st === "reading" && slot.prompt_tokens > 0) {
            const reused = Math.max(0, Number(slot.reused || 0));
            const readTok = Math.max(reused, Number(slot.prompt_read || 0));
            const cPct = Math.min(100, 100 * reused / slot.prompt_tokens);
            const rPct = Math.min(100 - cPct, 100 * Math.max(0, readTok - reused) / slot.prompt_tokens);
            const bc = mkP("div", "nslot-bar__cached"); bc.style.width = `${cPct}%`;
            const ba = mkP("div", "nslot-bar__active"); ba.style.width = `${rPct}%`;
            bar.append(bc, ba);
          } else if (st === "generating") {
            const gPct = slot.max_tokens ? Math.min(100, 100 * (slot.generated || 0) / slot.max_tokens) : 100;
            const bg = mkP("div", "nslot-bar__gen"); bg.style.width = `${gPct}%`;
            bar.append(bg);
          }
          card.append(bar);

          const meta = mkP("div", "nslot-meta");
          const addM = (k, v) => {
            const sp = mkP("span");
            sp.append(document.createTextNode(`${k} `), mkP("strong", null, v));
            meta.append(sp);
          };
          if (slot.prompt_tokens != null) {
            const readTok = st === "reading" ? Math.max(Number(slot.reused || 0), Number(slot.prompt_read || 0)) : slot.prompt_tokens;
            addM("Prompt", `${fmt(readTok)} / ${fmt(slot.prompt_tokens)}`);
          }
          if (slot.reused > 0) addM("Cache", `${fmt(slot.reused)} tok`);
          if (st === "generating") {
            addM("Gen", slot.max_tokens ? `${fmt(slot.generated)} / ${fmt(slot.max_tokens)}` : fmt(slot.generated));
            if (slot.tok_s != null) addM("速度", `${fmt(slot.tok_s, 1)} tok/s`);
          } else if (slot.prefill_tok_s != null) {
            addM("Prefill", `${fmt(slot.prefill_tok_s, 0)} tok/s`);
          }
          card.append(meta);
          return card;
        }));
      }
    }
  }
  const native = live.native;
  $("native-status").hidden = !native;
  if (native) {
    const mib = bytes => bytes == null ? "–" : `${fmt(bytes / 1048576)} MiB`;
    const gib = bytes => bytes == null ? "–" : bytes >= 1073741824 ? `${fmt(bytes / 1073741824, 2)} GiB` : `${fmt(bytes / 1048576)} MiB`;
    const rate = x => x == null ? "–" : `${fmt(x, 1)} tok/s`;
    const cc = convCache || {};
    const totPrompt = (totals && totals.prompt_tokens) || cc.prompt_tokens || 0;
    const totReused = (totals && totals.reused) || cc.reused_tokens || 0;
    const tokHitPct = totPrompt > 0 ? (100 * totReused / totPrompt) : null;
    const reqTotal = cc.requests || (totals && totals.requests) || 0;
    const reqReused = cc.requests_reused || 0;
    const lastReused = cc.last_reused || 0;
    const lastPrompt = cc.last_prompt || 0;
    const lastHitPct = lastPrompt > 0 ? (100 * lastReused / lastPrompt) : null;

    const mk = (tag, cls, txt) => {
      const el = document.createElement(tag);
      if (cls) el.className = cls;
      if (txt != null) el.textContent = txt;
      return el;
    };
    const mkKpi = (label, val, sub, pctBar, blueBar) => {
      const box = mk("div", "native-kpi");
      box.append(mk("div", "native-kpi__label", label), mk("div", "native-kpi__val", val), mk("div", "native-kpi__sub", sub));
      if (pctBar != null) {
        const bar = mk("div", "native-kpi__bar");
        const fill = mk("div", "native-kpi__bar-fill" + (blueBar ? " native-kpi__bar-fill--blue" : ""));
        fill.style.width = `${Math.max(0, Math.min(100, pctBar))}%`;
        bar.append(fill);
        box.append(bar);
      }
      return box;
    };

    const kpis = mk("div", "native-kpis");
    const qNote = live.queued ? ` · ${fmt(live.queued)} queued` : "";
    const slotPct = native.slots_capacity ? (100 * native.active_slots / native.slots_capacity) : 0;
    kpis.append(mkKpi(
      tr("native.parallelSlots", "Parallel Slots"),
      tr("native.slotsActive", "{active} / {cap} active", {active: native.active_slots, cap: native.slots_capacity}),
      `Native CUDA · paged FP16${qNote}`,
      slotPct,
      true
    ));
    kpis.append(mkKpi(
      tr("native.aggregateSpeed", "Aggregate Speed"),
      tr("native.decodeRate", "Decode {rate}", {rate: rate(native.decode_aggregate_tok_s)}),
      tr("native.prefillRate", "Prefill {rate} (2s window)", {rate: rate(native.prefill_aggregate_tok_s)}),
      null,
      false
    ));
    const kvActivePct = native.kv_full_budget_bytes ? (100 * (native.kv_full_active_bytes || 0) / native.kv_full_budget_bytes) : 0;
    const ramPart = native.prefix_ram_limit_bytes
      ? ` · RAM ${gib(native.prefix_ram_bytes)} / ${gib(native.prefix_ram_limit_bytes)} (${native.prefix_ram_entries || 0})`
      : "";
    const pfxSub = native.prefix_cache_limit_bytes
      ? `VRAM ${mib(native.prefix_cache_bytes)} / ${mib(native.prefix_cache_limit_bytes)} (${native.prefix_cache_entries || 0})${ramPart} · NVMe ${native.prefix_disk_files || 0} (${gib(native.prefix_disk_bytes)})`
      : tr("native.activeKv", "Active {used} / {budget}", {used: mib(native.kv_full_active_bytes), budget: mib(native.kv_full_budget_bytes)});
    kpis.append(mkKpi(
      tr("native.kvPrefixCache", "KV & Prefix Cache"),
      `${mib(native.kv_full_active_bytes)} / ${mib(native.kv_full_budget_bytes)}`,
      pfxSub,
      kvActivePct,
      true
    ));
    const hitVal = tokHitPct == null ? "–" : `${fmt(tokHitPct, 1)}%`;
    const hitSub = totPrompt > 0
      ? `${fmt(totReused)} / ${fmt(totPrompt)} tok · ${fmt(reqReused)}/${fmt(reqTotal)} req` +
        (lastHitPct != null ? tr("native.lastHit", " · last {pct}%", {pct: fmt(lastHitPct, 0)}) : "")
      : tr("native.waitingRequests", "Waiting for requests");
    kpis.append(mkKpi(
      tr("native.kvHitRate", "KV Cache Hit Rate"),
      hitVal,
      hitSub,
      tokHitPct == null ? 0 : tokHitPct,
      false
    ));
    $("native-summary").replaceChildren(kpis);

    $("native-slots").replaceChildren(...(live.slots || []).map(slot => {
      const card = mk("li", "nslot-card");
      card.dataset.state = slot.state || "idle";
      const head = mk("div", "nslot-head");
      const title = mk("div", "nslot-title", tr("native.slotN", "Slot {n}", {n: slot.slot + 1}));
      const pill = mk("span", `nslot-pill${slot.state === "reading" ? " nslot-pill--reading" : slot.state === "generating" ? " nslot-pill--generating" : ""}`,
                      slot.state === "reading" ? tr("idx.reading", "Reading") : slot.state === "generating" ? tr("idx.generating", "Generating") : tr("idx.idle", "Idle"));
      title.append(pill);
      if (slot.reused > 0 && slot.prompt_tokens > 0) {
        const hitP = Math.round(100 * slot.reused / slot.prompt_tokens);
        title.append(mk("span", "nslot-hit", `KV HIT ${hitP}%`));
      }
      const elapsed = mk("span", "muted", slot.elapsed_s != null ? `${fmt(slot.elapsed_s, 1)}s` : "–");
      head.append(title, elapsed);
      card.append(head);

      const bar = mk("div", "nslot-bar");
      if (slot.state === "reading" && slot.prompt_tokens > 0) {
        const cPct = Math.min(100, 100 * (slot.reused || 0) / slot.prompt_tokens);
        const rPct = Math.min(100 - cPct, 100 * Math.max(0, (slot.prompt_read || 0) - (slot.reused || 0)) / slot.prompt_tokens);
        const bc = mk("div", "nslot-bar__cached"); bc.style.width = `${cPct}%`;
        const ba = mk("div", "nslot-bar__active"); ba.style.width = `${rPct}%`;
        bar.append(bc, ba);
      } else if (slot.state === "generating") {
        const gPct = slot.max_tokens ? Math.min(100, 100 * (slot.generated || 0) / slot.max_tokens) : 100;
        const bg = mk("div", "nslot-bar__gen"); bg.style.width = `${gPct}%`;
        bar.append(bg);
      }
      card.append(bar);

      const meta = mk("div", "nslot-meta");
      if (slot.state === "idle") {
        meta.append(mk("span", null, tr("native.readyNext", "Ready for next request")));
      } else {
        const addM = (k, v) => {
          const sp = mk("span");
          sp.append(document.createTextNode(`${k} `), mk("strong", null, v));
          meta.append(sp);
        };
        if (slot.prompt_tokens != null) {
          const reusedTxt = slot.reused ? tr("native.cachedN", " ({n} cached)", {n: fmt(slot.reused)}) : "";
          addM(tr("idx.prompt", "Prompt"), `${fmt(slot.prompt_read)} / ${fmt(slot.prompt_tokens)}${reusedTxt}`);
        }
        if (slot.prefill_tok_s != null) addM(tr("native.prefill", "Prefill"), rate(slot.prefill_tok_s));
        if (slot.state === "generating") {
          addM(tr("native.gen", "Gen"), slot.max_tokens ? `${fmt(slot.generated)} / ${fmt(slot.max_tokens)}` : fmt(slot.generated));
          if (slot.tok_s != null) addM(tr("native.decode", "Decode"), rate(slot.tok_s));
        }
        if (slot.kv_tokens != null) addM("KV", `${fmt(slot.kv_tokens)} tok`);
      }
      card.append(meta);
      return card;
    }));
  }

  // the eight cards
  // Idle: not the last request's speed (one request is noisy) but the run's average from the server's totals
  // (token-weighted, the same figure the engine's DONE lines and Prometheus report). Live stays live.
  const avgDecode = totals && totals.decode_ms > 0 && totals.output_tokens > 0 ? totals.output_tokens / (totals.decode_ms / 1000) : null;
  const readTokens = totals ? totals.prompt_tokens - (totals.reused || 0) : 0;
  const avgPrefill = totals && totals.prompt_ms > 0 && readTokens > 0 ? readTokens / (totals.prompt_ms / 1000) : null;
  const speed = live.state === "generating" ? live.tok_s : avgDecode != null ? avgDecode : last ? last.decode_tok_s : null;
  setMetric("speed", speed == null ? null : fmt(speed, 1), "t/s",
            live.state === "generating" ? tr("speed.decodeNow", "Decode now") : avgDecode != null ? tr("speed.decodeAvg", "Decode · run average") : last ? tr("speed.decodeLast", "Decode last request") : tr("native.decode", "Decode"));
  const prefill = live.state !== "idle" ? live.prefill_tok_s_mean
                : avgPrefill != null ? avgPrefill : last && last.prompt_ms > 0 ? Math.max(0, last.prompt_tokens - (last.reused || 0)) / (last.prompt_ms / 1000) : null;
  setMetric("prefill", prefill == null ? null : fmt(prefill), "t/s",
            live.state === "reading" ? tr("speed.prefillNow", "Prefill now") : live.state === "generating" ? tr("speed.prefillThis", "Prefill this request") : avgPrefill != null ? tr("speed.prefillAvg", "Prefill · run average") : last ? tr("speed.prefillLast", "Prefill last request") : tr("native.prefill", "Prefill"));
  spark("sp-speed", h.tok_s);
  spark("sp-prefill", h.prefill_tok_s_mean);
  if (speedWinSince !== (totals && totals.since)) { speedWin = new Map(); speedWinSince = totals && totals.since; pullSpeedWindow(); }
  for (const r of requests) if (r.id != null) speedWin.set(r.id, r);
  speedWin = keepNewest(speedWin, SPEED_KEPT);
  fillSpeedRange();
  // a model split across several cards (issue #112): the cards show their total / mean / hottest, and each card's own
  const per = (f) => (hw.gpus || []).map((g) => `GPU ${g.index} ${f(g)}`).join(" · ");
  const multi = (hw.gpus || []).length > 1;
  setMetric("gpu", hw.gpu_util == null ? null : fmt(hw.gpu_util), "%",
            multi ? per((g) => (g.util == null ? "–" : `${fmt(g.util)}%`)) : st.gpu_name || (st.gpu_note ? "not available" : ""));
  spark("sp-gpu", h.gpu_util, 100);
  setMetric("vram", hw.gpu_mem_used == null ? null : gb(hw.gpu_mem_used), hw.gpu_mem_total ? `/ ${gb(hw.gpu_mem_total, 0)} GB` : "GB",
            multi ? per((g) => (g.mem_used == null ? "–" : `${gb(g.mem_used)} GB`))
                  : eng.expert_slots ? `${fmt(eng.expert_slots)} experts cached` : (st.gpu_note ? "not available on Windows AMD yet" : ""));
  spark("sp-vram", h.gpu_mem_used, hw.gpu_mem_total);
  // #5457: a card the server cannot read (a Mac has no temperature or power without root and no PCIe link; a Windows AMD card)
  // says so, with the server's own reason, whether or not the GPU has a name
  const unread = (v) => v == null && !multi && !!st.gpu_note;
  setMetric("temp", hw.gpu_temp == null ? null : fmt(hw.gpu_temp), "°C",
            multi ? per((g) => (g.temp == null ? "–" : `${fmt(g.temp)}°`)) : unread(hw.gpu_temp) ? "not available" : "",
            unread(hw.gpu_temp) ? st.gpu_note : "");
  spark("sp-temp", h.gpu_temp, 90);
  const sysP = hw.system_power != null ? hw.system_power : hw.gpu_power;
  const estTag = hw.gpu_power_estimated ? " (推定)" : "";
  const pSub = multi
    ? per((g) => (g.power == null ? "–" : `${fmt(g.power)} W` + (g.power_limit ? ` of ${fmt(g.power_limit)} W limit` : "")))
    : (hw.apu_power != null && hw.gpu_power != null)
      ? `GPU ${fmt(hw.gpu_power)} W${estTag} · MiniPC ${fmt(hw.apu_power)} W`
      : hw.gpu_power_limit ? `of ${fmt(hw.gpu_power_limit)} W limit${estTag}`
      : unread(hw.gpu_power) ? "not available" : "";
  setMetric("power", sysP == null ? null : fmt(sysP), "W", pSub, unread(hw.gpu_power) ? st.gpu_note : "");
  const pSeries = (h.system_power && h.system_power.some((v) => v != null)) ? h.system_power : h.gpu_power;
  const pCap = (hw.gpu_power_limit || 180) + (hw.apu_power != null ? 65 : 0);
  spark("sp-power", pSeries, pCap);
  // each card trains its own link: with several cards the big number is the weakest card's and the line under it
  // names every card, because one card's "Gen5 x8" said nothing about a second card trained down to x4
  // (the per-card words follow the big number's rule: the link the card trained, not the lower one it idles at)
  // a card that runs narrower than it could - capped to x8 in a x16 slot, or trained down by the board - says both,
  // because the narrow number alone reads as a link someone chose
  const link = (g) => { const v = g.pcie_gen_max || g.pcie_gen;
                        return v ? `Gen${v}${g.pcie_width ? ` x${g.pcie_width}` +
                               (g.pcie_width_max > g.pcie_width ? ` of x${g.pcie_width_max}` : "") : ""}` : "–"; };
  // the big number with several cards: the one card whose link carries the least (gpu_pcie_bottleneck); the top-level fields are card 0's
  const slow = multi && hw.gpu_pcie_bottleneck ? hw.gpu_pcie_bottleneck : null;
  const one = slow ? { gen: slow.gen, gen_max: slow.gen_max, width: slow.width, width_max: slow.width_max }
                   : { gen: hw.gpu_pcie_gen, gen_max: hw.gpu_pcie_gen_max, width: hw.gpu_pcie_width, width_max: hw.gpu_pcie_width_max };
  const gen = one.gen_max || one.gen;
  const width = one.width ? `x${one.width}` + (one.width_max > one.width ? ` / x${one.width_max}` : "") : "";
  const rx = hw.gpu_pcie_rx_mb == null ? ""
           : `${fmt(hw.gpu_pcie_rx_mb, hw.gpu_pcie_rx_mb < 10 ? 1 : 0)} MB/s`;
  setMetric("pcie", gen ? `Gen${gen}` : null, width,
            multi ? `${per(link)}${rx ? ` · ${rx} ${tr("pcie.total", "total")}` : ""}`
                  : rx === "" ? (unread(gen || null) ? tr("pcie.unavailable", "not available") : "") : tr("pcie.toGpu", "to GPU {rx}", {rx}) +
                  (hw.gpu_pcie_gen && gen && hw.gpu_pcie_gen < gen ? tr("pcie.idleGen", " · idle Gen{gen}", {gen: hw.gpu_pcie_gen}) : ""),
            unread(gen || null) ? st.gpu_note : "");
  spark("sp-pcie", h.gpu_pcie_rx_mb);
  setMetric("cpu", hw.cpu == null ? null : fmt(hw.cpu), "%", st.threads ? `${st.cores ? tr("hw.cores", "{n} cores · ", {n: st.cores}) : ""}${tr("hw.threads", "{n} threads", {n: st.threads})}` : "");
  spark("sp-cpu", h.cpu, 100);
  if (hw.disk_read_mb == null) {
    setMetric("disk", null, "", st.psutil ? "" : tr("disk.needsPsutil", "needs psutil (setup installs it)"));
  } else {
    const big = hw.disk_read_mb >= 1000;
    setMetric("disk", big ? fmt(hw.disk_read_mb / 1024, 2) : fmt(hw.disk_read_mb, hw.disk_read_mb < 10 ? 1 : 0), big ? "GB/s" : "MB/s",
              hw.disk_write_mb == null ? "" : tr("disk.write", "write {rate} MB/s", {rate: fmt(hw.disk_write_mb, 1)}));
  }
  spark("sp-disk", h.disk_read_mb);
  // KV / Prompt cache card (overall weighted average as headline + latest single-request read/write + RAM/SSD spill)
  {
    const activePt = live.state && live.state !== "idle" && live.state !== "unloaded" && live.prompt_tokens > 0 ? live.prompt_tokens : null;
    const activeReused = activePt != null ? Math.min(live.reused || 0, activePt) : null;
    const lastReq = requests.find((r) => (r.prompt_tokens || 0) > 0) || null;
    const curPt = activePt != null ? activePt : (lastReq ? lastReq.prompt_tokens : (convCache && convCache.last_prompt > 0 ? convCache.last_prompt : null));
    const curReused = activePt != null ? activeReused : (lastReq ? Math.min(lastReq.reused || 0, curPt || 0) : (convCache && convCache.last_reused != null ? convCache.last_reused : null));
    const curWrite = curPt != null && curReused != null ? Math.max(0, curPt - curReused) : null;
    const curHitPct = curPt > 0 && curReused != null ? (100 * curReused) / curPt : null;
    const totPct = totals && totals.prompt_tokens > 0 ? (100 * (totals.reused || 0)) / totals.prompt_tokens : curHitPct;
    const subKv = curPt != null
      ? tr("kv.lastRw", "{tag} {pct}% · 読込 {read} / 書込 {write}", {
          tag: activePt != null ? tr("kv.now", "処理中") : tr("kv.last", "直近"),
          pct: curHitPct == null ? "–" : fmt(curHitPct, 1),
          read: fmt(curReused || 0),
          write: fmt(curWrite || 0),
        })
      : tr("kv.waiting", "Waiting for first request");
    setMetric("kvcache", totPct == null ? null : fmt(totPct, 1), "%", subKv,
              tr("metric.kvCacheHint", "Overall prompt KV cache reuse rate (headline), latest single-request hit/read/write, and RAM/SSD conversation cache utilization."));
    const srKv = $("sr-kvcache");
    if (srKv) {
      const parts = [];
      if (convCache && convCache.requests) {
        parts.push(tr("kv.hitCount", "ヒット {hit}/{tot}回", {hit: fmt(convCache.requests_reused || 0), tot: fmt(convCache.requests)}));
      }
      if (convCache && convCache.enabled) {
        const budget = (convCache.budget_mib || 0) * 1048576;
        parts.push(tr("kv.conv", "退避 {p}/{s}枠 ({used}/{tot} GB)", {p: fmt(convCache.parked || 0), s: fmt(convCache.slots || 0), used: gb(convCache.bytes || 0, 1), tot: gb(budget, 1)}));
      }
      if (convCache && convCache.disk_on) {
        parts.push(`SSD ${fmt(convCache.disk_files || 0)}件 (${fmt((convCache.disk_mib || 0) / 1024, 1)} GB)`);
      }
      srKv.textContent = parts.join(" · ");
    }
    const kvReqs = [...speedWin.values()].filter((r) => (r.prompt_tokens || 0) > 0).sort((a, b) => (a.time || 0) - (b.time || 0));
    const kvSeries = kvReqs.map((r) => (100 * Math.min(r.reused || 0, r.prompt_tokens)) / r.prompt_tokens);
    if (kvSeries.length === 1) kvSeries.push(kvSeries[0]);
    spark("sp-kvcache", kvSeries, 100);
  }
  // MoE expert cache hit rate card (shown automatically when an MoE model with expert cache is loaded)
  const isMoe = !!((eng.expert_slots || 0) > 0 || (eng.experts || 0) > 0);
  const mcExperts = $("mc-experts");
  if (mcExperts) mcExperts.hidden = !isMoe;
  if (isMoe) {
    const genFilter = (r) => r.hit_rate != null && (eng.gen == null || r.gen == null || r.gen === eng.gen);
    const hitReqs = [...speedWin.values()].filter(genFilter).sort((a, b) => (a.time || 0) - (b.time || 0));
    const latestHit = requests.find(genFilter) || (hitReqs.length ? hitReqs[hitReqs.length - 1] : null);
    const avgHit = totals && totals.expert_lookups > 0
      ? (100 * totals.expert_hits) / totals.expert_lookups
      : hitReqs.length ? (100 * hitReqs.reduce((s, r) => s + r.hit_rate, 0)) / hitReqs.length : null;
    const avgRouted = totals ? (totals.expert_lookups || 0) + (totals.expert_offloaded || 0) : 0;
    const avgPcie = avgRouted > 0 && totals.expert_offloaded != null
      ? (100 * totals.expert_offloaded) / avgRouted
      : latestHit && latestHit.pcie_share != null ? latestHit.pcie_share * 100 : null;
    const curHit = latestHit ? latestHit.hit_rate * 100 : avgHit;
    const subParts = [];
    if (avgHit != null) subParts.push(tr("experts.avg", "avg {pct}%", {pct: fmt(avgHit, 1)}));
    if (avgPcie != null && avgPcie > 0) subParts.push(`PCIe ${fmt(avgPcie, 1)}%`);
    if (!subParts.length && eng.expert_slots) {
      subParts.push(eng.experts
        ? tr("experts.cachedOf", "{n} / {total} cached", {n: fmt(eng.expert_slots), total: fmt(eng.experts)})
        : tr("experts.cached", "{n} cached", {n: fmt(eng.expert_slots)}));
    }
    setMetric("experts", curHit == null ? null : fmt(curHit, 1), "%", subParts.join(" · "),
              tr("metric.expertHitHint", "Share of routed MoE experts served directly from VRAM cache (higher means less PCIe/CPU fallback)."));
    const srExp = $("sr-experts");
    if (srExp) {
      const rangeParts = [];
      if (hitReqs.length >= 2) {
        const vals = hitReqs.map((r) => r.hit_rate * 100);
        rangeParts.push(tr("speed.range", "min {min} · max {max}", {min: `${fmt(Math.min(...vals), 1)}%`, max: `${fmt(Math.max(...vals), 1)}%`}));
      }
      if (eng.expert_slots && eng.experts) {
        rangeParts.push(`${fmt(eng.expert_slots)}/${fmt(eng.experts)} (${fmt((100 * eng.expert_slots) / eng.experts, 1)}%)`);
      }
      srExp.textContent = rangeParts.join(" · ");
    }
    const hitSeries = hitReqs.map((r) => r.hit_rate * 100);
    if (hitSeries.length === 1) hitSeries.push(hitSeries[0]);
    spark("sp-experts", hitSeries, 100);
  }
  // Prefill Combo (RTX + iGPU/AVX-512 dynamic work-stealing, always active for single & parallel)
  {
    const c = live.prefill_combo || null;
    const readingNow = live.state === "reading" || (c && c.active);
    const latestPfReq = requests.find((r) => r.prefill_tok_s != null && r.prefill_tok_s > 0);
    const livePfSpeed = (readingNow && live.prefill_tok_s_mean > 0)
      ? live.prefill_tok_s_mean
      : (c && c.tok_s > 0 ? c.tok_s : (latestPfReq ? latestPfReq.prefill_tok_s : null));
    const badge = $("cb-combo");
    if (badge) {
      badge.textContent = readingNow ? tr("combo.active", "ACTIVE") : tr("combo.ready", "READY");
      badge.className = "combo-badge " + (readingNow ? "combo-badge--active" : "combo-badge--idle");
    }
    const backendLabel = (c && c.backend) ? c.backend.replace("RTX+AVX512", "RTX + AVX-512") : "RTX + AVX-512";
    const modeNote = tr("combo.alwaysOn", "単発/並列 常時有効");
    const layerNote = (c && c.total_layers > 0) ? `Layer ${c.layer}/${c.total_layers}` : "";
    const subLine = [backendLabel, layerNote || modeNote].filter(Boolean).join(" · ");
    setMetric("combo", livePfSpeed == null ? null : fmt(livePfSpeed, livePfSpeed >= 100 ? 0 : 1), "t/s", subLine,
              tr("metric.prefillComboHint", "Dynamic RTX + CPU/iGPU work-stealing prefill (always active for both single and parallel requests)."));
    const srCombo = $("sr-combo");
    const legCombo = $("leg-combo");
    const bRes = $("bar-combo-res"), bStr = $("bar-combo-stream"), bHlp = $("bar-combo-helper");
    if (c && c.total_experts > 0) {
      const tot = c.total_experts;
      const pRes = (100 * c.rtx_res) / tot;
      const pStr = (100 * c.rtx_stream) / tot;
      const pHlp = (100 * c.helper) / tot;
      if (bRes) bRes.style.width = `${pRes.toFixed(1)}%`;
      if (bStr) bStr.style.width = `${pStr.toFixed(1)}%`;
      if (bHlp) bHlp.style.width = `${pHlp.toFixed(1)}%`;
      if (srCombo) {
        srCombo.textContent = `RTX ${fmt(c.rtx_pct, 1)}% · Helper ${fmt(c.helper_pct, 1)}% · ${modeNote}`;
      }
      if (legCombo) {
        legCombo.innerHTML =
          `<span class="combo-dot combo-dot--res"></span>VRAM ${fmt(c.rtx_res)}` +
          `<span class="combo-dot combo-dot--stream"></span>PCIe ${fmt(c.rtx_stream)}` +
          `<span class="combo-dot combo-dot--helper"></span>CPU/iGPU ${fmt(c.helper)}`;
      }
    } else {
      if (bRes) bRes.style.width = "45%";
      if (bStr) bStr.style.width = "35%";
      if (bHlp) bHlp.style.width = "20%";
      if (srCombo) srCombo.textContent = modeNote;
      if (legCombo) {
        legCombo.innerHTML =
          `<span class="combo-dot combo-dot--res"></span>VRAM` +
          `<span class="combo-dot combo-dot--stream"></span>PCIe` +
          `<span class="combo-dot combo-dot--helper"></span>CPU/iGPU`;
      }
    }
  }
  // power and temperature averages (#4968); after the cards block above so that block stays self-contained
  sampleHw(hw, !!live.state && live.state !== "idle" && live.state !== "unloaded", `${totals && totals.since}|${eng.model || ""}`);

  // the model card (#4968, from PR #4968 by noahark): which model this is (the name appears nowhere else on this tab) and the averages of
  // the server's own totals since it started. Tooltips are plain title= text, like the rest of this tab.
  $("ml-model").title = tr("modelCard.modelTip", "Which model this server runs. Apps ask for it by this exact name.");
  $("mv-model").textContent = eng.model || "–";
  $("mv-model").title = eng.model || "";
  $("ms-model").textContent = [eng.max_context ? tr("modelCard.context", "{n} context", {n: ctxfmt(eng.max_context)}) : null,
                               eng.version ? tr("modelCard.engineVer", "engine v{v}", {v: eng.version}) : null].filter(Boolean).join(" · ");
  $("ms-model").title = tr("modelCard.subTip", "The context window this model runs with, and the engine's version.");
  const avg = [];
  if (totals && totals.requests) {
    const read = totals.prompt_tokens - totals.reused;
    avg.push([tr("modelCard.decodeAvg", "Decode avg"), totals.decode_ms > 0 && totals.output_tokens ? `${fmt(totals.output_tokens / (totals.decode_ms / 1000), 1)} t/s` : "–",
              tr("modelCard.decodeAvgTip", "Average answer speed since the server started: answer tokens divided by the time spent writing them. Waiting in the queue and reading the prompt are not counted.")]);
    avg.push([tr("modelCard.prefillAvg", "Prefill avg"), totals.prompt_ms > 0 && read > 0 ? `${fmt(read / (totals.prompt_ms / 1000))} t/s` : "–",
              tr("modelCard.prefillAvgTip", "Average prompt speed since the server started, counting only the tokens that were really read. What came from the cache is left out.")]);
    avg.push([tr("modelCard.perRequest", "Per request"), tr("modelCard.perRequestVal", "{in} in · {out} out", {in: fmt(totals.prompt_tokens / totals.requests), out: fmt(totals.output_tokens / totals.requests, 1)}),
              tr("modelCard.perRequestTip", "The average prompt and answer length of one request.")]);
    avg.push([tr("modelCard.promptReused", "Prompt reused"), totals.prompt_tokens ? `${fmt((100 * totals.reused) / totals.prompt_tokens)}%` : "–",
              tr("modelCard.promptReusedTip", "How much of each prompt came from the engine's cache instead of being read again. High means follow-ups are fast.")]);
    const t0 = new Date(totals.since * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"});
    avg.push([tr("modelCard.since", "Since"), tr("modelCard.sinceVal", "{time} · {n} requests", {time: t0, n: fmt(totals.requests)}),
              tr("modelCard.sinceTip", "When this server began counting, and how many requests it has served. Loading or unloading the model does not reset it.")]);
  }
  $("model-facts").innerHTML = avg.length
    ? avg.map(([k, v, tip]) => `<span class="mf-k" title="${esc(tip)}">${esc(k)}</span><span class="mf-v">${esc(v)}</span>`).join("")
    : `<span class="mf-k mf-k--wide">${esc(tr("modelCard.averagesStart", "Averages start with the first request."))}</span>`;

  // context fill (#4636): the running request in its parts, else the last one
  renderContext(live, eng, last, on);
  const cacheBytes = (eng.expert_cache_mib || 0) * 1048576;
  $("slots-text").textContent = eng.expert_slots ? `${fmt(eng.expert_slots)} · ${gb(cacheBytes)} GB` : "–";
  $("slots-bar").style.width = hw.gpu_mem_total ? `${Math.min(100, (100 * cacheBytes) / hw.gpu_mem_total)}%` : "0%";
  $("ram-text").textContent = hw.ram_total ? `${gb(hw.ram_used)} / ${gb(hw.ram_total, 0)} GB` : "–";
  const ramPct = hw.ram_total ? (100 * hw.ram_used) / hw.ram_total : 0;
  $("ram-bar").style.width = `${ramPct}%`;
  if (ramPct > 92) $("ram-progress").dataset.tone = "danger"; else delete $("ram-progress").dataset.tone;
  $("temp-text").textContent = hw.gpu_temp == null ? "–" : `${fmt(hw.gpu_temp)} °C`;
  $("temp-bar").style.width = hw.gpu_temp == null ? "0%" : `${Math.min(100, hw.gpu_temp)}%`;

  // recent requests
  const body = $("req-body");
  // #5484: the VRAM hit rate column only when a request has one (a Mac and a model wholly in VRAM have no expert cache to hit)
  const anyHit = requests.some((r) => r.hit_rate != null);
  $("req-hit").hidden = !anyHit;
  if (!requests.length) {
    body.innerHTML = `<tr><td colspan="${anyHit ? 9 : 8}" class="muted">${esc(tr("idx.noRequests", "No requests yet"))}</td></tr>`;
  } else {
    const badge = {stop: ["", tr("req.done", "Done")], length: ["", tr("req.maxTokens", "Max tokens")], cancel: ["st-badge--queued", tr("req.stopped", "Stopped")],
                   disconnect: ["st-badge--queued", tr("req.closed", "Closed")], error: ["st-badge--error", tr("idx.error", "Error")],
                   timeout: ["st-badge--queued", tr("req.timeout", "Timeout")]};
    body.innerHTML = requests.slice(0, reqShowAll ? requests.length : 12).map((r) => {
      const [cls, text] = badge[r.finish] || ["", r.finish || "–"];
      const t = new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
      const proj = r.projection == null ? "" : ` <span class="st-badge${r.projection ? " st-badge--reading" : ""}" title="experimental speed projection ${r.projection ? "on" : "off"}">${r.projection ? "ESP" : "stock"}</span>`;
      // #588: the VRAM share; the PCIe share (--pcie-frac) beside it when there is one
      const hit = r.hit_rate == null ? "–" : `${(r.hit_rate * 100).toFixed(1)}%` +
        (r.pcie_share ? ` <span class="muted" title="routed experts the GPU read over PCIe (--pcie-frac) or another GPU computed">+${(r.pcie_share * 100).toFixed(1)}% PCIe</span>` : "");
      // Reused tokens are not prefetched again. Match the Monitor's existing Prefill metric.
      const fresh = r.prompt_tokens == null ? null : Math.max(0, r.prompt_tokens - (r.reused || 0));
      const prefillRate = fresh > 0 && r.prompt_ms > 0 ? fresh / (r.prompt_ms / 1000) : null;
      const kvPct = r.prompt_tokens > 0 && r.reused != null ? (100 * Math.min(r.reused, r.prompt_tokens)) / r.prompt_tokens : null;
      const reusedCell = r.reused == null ? "–" : `${fmt(r.reused)}` + (kvPct != null ? ` <span class="muted">(${fmt(kvPct, 1)}%)</span>` : "");
      return `<tr><td>${esc(t)}</td><td><span class="st-badge ${cls}">${esc(text)}</span>${proj}</td><td class="num">${fmt(r.prompt_tokens)}</td>
        <td class="num">${reusedCell}</td><td class="num">${fmt(r.output_tokens)}</td><td class="num">${fmt(prefillRate)}</td><td class="num">${fmt(r.decode_tok_s, 1)}</td>
        ${anyHit ? `<td class="num">${hit}</td>` : ""}<td class="num">${fmt(r.duration_s, 1)} s</td></tr>`;
    }).join("");
  }
  const all = $("req-all");
  kept = kept == null ? requests.length : kept;
  all.hidden = kept <= 12;
  all.textContent = reqShowAll ? tr("req.showFewer", "Show fewer") : tr("req.showAllN", "Show all ({n})", {n: kept});
  $("req-wrap").classList.toggle("all", reqShowAll);
  $("req-totals").textContent = renderTotals(totals);
}

function facts(el, rows) {
  el.innerHTML = rows.filter((r) => r[1] != null && r[1] !== "").map(([k, v, copy]) =>
    `<dt>${esc(k)}</dt><dd>${copy ? `<code>${esc(v)}</code><button class="st-btn st-btn--icon" data-copy="${esc(v)}" aria-label="${esc(tr("mon.copy", "Copy"))}">${icon("copy")}</button>` : esc(v)}</dd>`).join("");
}
// INFO cvec=project:4-44[:singleL] | add:A-B | 0
function projectionText(c) {
  if (!c || c === "0" || c === 0) return null;
  const [mode, range, single] = String(c).split(":");
  const [a, b] = (range || "").split("-");
  return `${mode === "project" ? "Projection" : "Additive"} control vector on layers ${a}–${b}` +
         `${single ? ` (layer ${single.replace("single", "")}'s direction)` : ""}. Per chat in Sampling. Its package ` +
         "describes the vector as a refusal-direction projection; measure the speed yourself";
}
function renderAbout(eng, hw, st) {
  const kv = {int8: "8-bit", q4_0: "4-bit (Hadamard-rotated)", fp16: "16-bit"}[eng.kv] || eng.kv;
  facts($("facts-engine"), [
    [tr("metric.model", "Model"), eng.model],
    [tr("about.engine", "Engine"), eng.version ? `v${eng.version}` : tr("about.builtFromSource", "built from source")],
    [tr("about.context", "Context"), eng.max_context ? tr("cc.tokens", "{n} tokens", {n: fmt(eng.max_context)}) : null],
    [tr("about.kvCache", "KV cache"), kv ? `${kv}${eng.kv_resident ? tr("about.kvStreamed", ", streamed: {n} positions per layer in VRAM, the rest in RAM", {n: fmt(eng.kv_resident)}) : tr("about.kvAllVram", ", all in VRAM")}` : null],
    [tr("idx.expertsVram", "Experts in VRAM"), eng.expert_slots ? `${fmt(eng.expert_slots)} (${gb((eng.expert_cache_mib || 0) * 1048576)} GB)` : null],
    // #5080: the MTP line only when the MTP is the drafter (eng.drafting, strata_control/drafting.py engine_info; an engine too old to say had only the MTP)
    [tr("about.speculation", "Speculation"), eng.spec && (eng.drafting == null || eng.drafting === "mtp") ? tr("about.specVal", "MTP drafts up to {n} tokens{lookup}", {n: Math.max(0, (eng.mtp_max || eng.spec) - 1), lookup: eng.lookup ? tr("about.promptLookupOn", ", prompt lookup on") : ""}) : null],
    [tr("about.images", "Images"), eng.images ? tr("about.on", "on") : tr("about.off", "off")],
    [tr("idx.esp", "Experimental speed projection"), projectionText(eng.cvec)],
  ]);
  facts($("facts-hw"), [
    // #5457: the server's reason for the readings it lacks is shown beside a named GPU too (a Mac always has a name)
    ["GPU", st.gpu_name ? `${st.gpu_name}${hw.gpu_mem_total ? `, ${gb(hw.gpu_mem_total, 0)} GB` : ""}${st.gpu_note ? ` · ${st.gpu_note}` : ""}` : (st.gpu_note || tr("about.notReadableNvml", "not readable (NVML)"))],
    ["CPU", st.cpu_name ? `${st.cpu_name}${st.threads ? `, ${tr("hw.threads", "{n} threads", {n: st.threads})}` : ""}` : null],
    ["RAM", hw.ram_total ? `${gb(hw.ram_total, 0)} GB` : null],
  ]);
  const base = location.origin;
  facts($("facts-api"), [
    [tr("about.openaiUrl", "OpenAI base URL"), `${base}/v1`, true],
    [tr("about.anthropicUrl", "Anthropic base URL"), base, true],
    [tr("about.modelName", "Model name"), eng.model, true],
  ]);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy]");
  if (b) copyText(b.dataset.copy, b);
});
$("req-all").addEventListener("click", () => { reqShowAll = !reqShowAll; if (lastMetrics) render(lastMetrics); });

// ------------------------------------------------------------------ MCP servers (GET /mcp)
// Tools from the MCP servers in the run config: the chat offers them to the model (opt-in per request,
// "strata_mcp": true, which only this page sends); the Monitor lists the servers and what they offer.
let mcpInfo = {servers: [], tools: 0}, mcpRetry = null;
async function loadMcp() {
  try {
    const r = await fetch("mcp", {headers: headers()});
    if (!r.ok) return;
    mcpInfo = await r.json();
  } catch (e) { return; /* an older server: no MCP */ }
  renderMcp();
  clearTimeout(mcpRetry);                          // right after the start, servers may still be starting (npx downloads)
  if ((mcpInfo.servers || []).some((s) => s.status === "starting")) mcpRetry = setTimeout(loadMcp, 3000);
}
const MCP_STATE = {ready: ["st-badge--generating", "mcp.connected", "Connected"], starting: ["st-badge--reading", "mcp.starting", "Starting"],
                   failed: ["st-badge--error", "mcp.failed", "Failed"], stopped: ["st-badge--queued", "req.stopped", "Stopped"], idle: ["", "mcp.waiting", "Waiting"]};
function renderMcp() {
  const servers = mcpInfo.servers || [];
  $("mcp-card").hidden = !servers.length;
  $("mcp-row").hidden = !servers.length;
  const ready = servers.filter((s) => s.status === "ready" || s.status === "stopped");
  $("mcp-sum").textContent = servers.length ? tr("mcp.sum", "{tools} tools · {ready} of {total} servers connected", {tools: fmt(mcpInfo.tools), ready: ready.length, total: servers.length}) : "";
  $("mcp-row-sub").textContent = mcpInfo.tools ? tr("mcp.toolsFrom", "{tools} tools from {names}; the model calls them when it decides to", {tools: fmt(mcpInfo.tools), names: ready.map((s) => s.name).join(", ")})
                                               : tr("mcp.noneConnected", "no server is connected yet (see the Monitor)");
  $("mcp-list").innerHTML = servers.map((s) => {
    const stEntry = MCP_STATE[s.status];
    const [cls, text] = stEntry ? [stEntry[0], tr(stEntry[1], stEntry[2])] : ["", s.status];
    const info = s.info && s.info.name ? ` · ${s.info.name}${s.info.version ? ` ${s.info.version}` : ""}` : "";
    return `<div class="mcp-server"><div class="mcp-server__head"><span class="st-badge ${cls}">${esc(text)}</span>` +
      `<strong>${esc(s.name)}</strong><span class="muted small">${esc(s.transport)} · ${esc(tr("mcp.toolsN", "{n} tools", {n: fmt(s.tools.length)}))}${esc(info)}</span></div>` +
      (s.error ? `<div class="msg-error">${esc(s.error)}</div>` : "") +
      (s.tools.length ? `<div class="mcp-server__tools">${s.tools.map((t) => `<span class="chip" title="${esc(t.description || "")}">${esc(t.tool)}</span>`).join("")}</div>` : "") +
      `</div>`;
  }).join("");
}

// ------------------------------------------------------------------ Model settings (GET / POST /config, #564)
// A few documented keys of the run config (strata-<model>.json), for every client, from the next start on.  The
// server lists them, checks every value and keeps every other key of the file as it is.
let cfgKeys = [];
let cfgPresets = [];
function updateCfgPresetHighlight() {
  const box = $("cfg-profile");
  if (!box) return;
  box.querySelectorAll(".cfg-preset").forEach((btn) => {
    const p = cfgPresets.find((x) => x.id === btn.dataset.preset);
    if (!p) return;
    const match = Object.entries(p.values || {}).every(([k, want]) => {
      const idx = cfgKeys.findIndex((x) => x.key === k);
      if (idx < 0) return true;
      const cur = configValue(cfgKeys[idx], $(`cfg-${idx}`));
      return JSON.stringify(cur) === JSON.stringify(want ?? null);
    });
    btn.classList.toggle("is-active", match);
  });
}
async function loadConfig() {
  let r;
  try { r = await fetch("config", {headers: headers()}); } catch (e) { return; }
  if (!r.ok) { $("cfg-card").hidden = true; return; }       // no run config, an older server, or no key yet
  const c = await r.json();
  if (c && c.available === false) { $("cfg-card").hidden = true; return; }
  cfgKeys = c.keys || [];
  cfgPresets = c.presets || [];
  $("cfg-file").textContent = c.file || "";
  const profEl = $("cfg-profile");
  if (profEl) {
    if (c.model) {
      const ctxTxt = c.model.context ? `${Math.round(c.model.context / 1024)}K ctx` : "";
      const parTxt = c.model.parallel ? `並列 ${c.model.parallel}` : "";
      const meta = [ctxTxt, parTxt].filter(Boolean).join(" · ");
      const presetsHtml = cfgPresets.length
        ? `<div class="cfg-presets"><span class="muted small">速度維持プリセット:</span>` +
          cfgPresets.map((p) => `<button type="button" class="cfg-preset" data-preset="${esc(p.id)}" title="${esc(p.desc || "")}">${esc(p.label)}</button>`).join("") +
          `</div>`
        : "";
      profEl.innerHTML =
        `<div class="cfg-profile__head">` +
          `<span class="cfg-profile__name">${esc(c.model.name || c.model.id)}</span>` +
          `<span class="st-badge st-badge--ok">${esc(c.model.badge || "速度最適化ロック済み")}</span>` +
          (meta ? `<span class="cfg-profile__meta">${esc(meta)}</span>` : "") +
        `</div>` +
        (c.model.summary ? `<div class="cfg-profile__summary">${esc(c.model.summary)}</div>` : "") +
        presetsHtml;
      profEl.hidden = false;
    } else {
      profEl.innerHTML = "";
      profEl.hidden = true;
    }
  }
  $("cfg-form").innerHTML = cfgKeys.map((k, i) => {
    const id = `cfg-${i}`, v = k.value;
    let input;
    if (k.kind === "bool" || k.kind === "enum") {
      const opts = k.kind === "bool" ? [["true", "on"], ["false", "off"]] : k.choices.map((x) => [x, x]);
      const cur = v == null ? "" : String(v);
      input = `<select class="st-input" id="${id}"><option value=""${cur === "" ? " selected" : ""}>default</option>` +
        opts.map(([val, text]) => `<option value="${esc(val)}"${cur === val ? " selected" : ""}>${esc(text)}</option>`).join("") + `</select>`;
    } else {
      const text = v == null ? "" : Array.isArray(v) ? v.join(", ") : String(v);
      input = `<input class="st-input" id="${id}" ${k.kind === "number" ? 'type="number" step="any" min="0"' : 'type="text"'} ` +
        `value="${esc(text)}" placeholder="default" autocomplete="off">`;
    }
    return `<label for="${id}" title="${esc(k.help)}">${esc(k.help)}<code>${esc(k.key)}</code></label>${input}`;
  }).join("");
  if (profEl && cfgPresets.length) {
    profEl.querySelectorAll(".cfg-preset").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = cfgPresets.find((x) => x.id === btn.dataset.preset);
        if (!p) return;
        Object.entries(p.values || {}).forEach(([k, val]) => {
          const idx = cfgKeys.findIndex((x) => x.key === k);
          if (idx < 0) return;
          const el = $(`cfg-${idx}`);
          if (!el) return;
          el.value = val == null ? "" : String(val);
        });
        updateCfgPresetHighlight();
        $("cfg-msg").textContent = `「${p.label}」をフォームに反映しました。「保存」で設定ファイルに書き込まれます。`;
      });
    });
    $("cfg-form").addEventListener("input", updateCfgPresetHighlight);
    $("cfg-form").addEventListener("change", updateCfgPresetHighlight);
    updateCfgPresetHighlight();
  }
  $("cfg-card").hidden = false;
}
function configValue(k, el) {
  const s = el.value.trim();
  if (s === "") return null;
  if (k.kind === "bool") return s === "true";
  if (k.kind === "number") return Number(s);
  return s;                                         // enum, or names (the server splits them at commas)
}
$("cfg-save").addEventListener("click", async () => {
  const set = {};
  cfgKeys.forEach((k, i) => {
    const v = configValue(k, $(`cfg-${i}`));
    const old = Array.isArray(k.value) ? k.value.join(", ") : k.value;
    if (JSON.stringify(v) !== JSON.stringify(old ?? null)) set[k.key] = v;
  });
  if (!Object.keys(set).length) { $("cfg-msg").textContent = tr("cfg.nothingChanged", "Nothing changed."); return; }
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    $("cfg-msg").textContent = b.changed.length
      ? tr("cfg.saved", "Saved ({changed}); the earlier file is {file}.bak. Start the model again to use it.", {changed: b.changed.join(", "), file: b.file}) : tr("cfg.nothingChanged", "Nothing changed.");
    loadConfig();
  } catch (e) {
    $("cfg-msg").textContent = "";
    toast("error", tr("cfg.notSaved", "Not saved"), String(e.message || e), 6000);
  }
});

// ------------------------------------------------------------------ Markdown (escaped first, then formatted)
function inline(s) {
  const codes = [];
  s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = esc(s)
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\n]+)\*(?![*\w])/g, "$1<em>$2</em>")
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code class="inline">${esc(codes[+i])}</code>`);
}
// An ```svg or ```html block that is complete gets a Preview button (serve/web/preview.js): the block's own code in a sandboxed
// frame, built when it is first opened and again when the theme changes. The state lives on the box (data-preview), so it
// resets if the answer is rebuilt. A page (html) can also be run WITH scripts, after a warning, one block at a time.
function pageTheme() {
  const root = document.documentElement;
  return {dark: root.dataset.theme === "dark", ink: getComputedStyle(root).getPropertyValue("--st-ink").trim()};
}
function fillPreview(fr, scripts, blank) {
  const box = fr.closest(".st-code");
  const doc = blank ? null : StrataPreview.previewDoc(fr.dataset.lang, box.querySelector("pre").textContent, scripts, pageTheme(), window);
  const nf = StrataPreview.makeFrame(doc, {scripts, title: fr.title, lang: fr.dataset.lang});
  fr.replaceWith(nf);
  box.classList.toggle("st-code--run", !!(doc && scripts));
  const rb = box.querySelector("[data-preview-scripts]");
  if (rb) {
    rb.setAttribute("aria-pressed", String(!!(doc && scripts)));
    rb.setAttribute("aria-label", doc && scripts ? tr("preview.stopScripts", "Stop scripts") : tr("preview.runScripts", "Run scripts"));
  }
}
function refreshPreviews() { for (const fr of document.querySelectorAll("iframe[data-opened]")) fillPreview(fr, fr.dataset.scripts === "1"); }
function codeBlock(lang, code, complete) {
  const ok = complete && StrataPreview.canPreview(lang || "", code);
  const kind = ok ? StrataPreview.kindOf(lang) : null;
  const label = kind === "svg" ? tr("preview.showSvg", "Preview the picture") : tr("preview.showPage", "Preview the page");
  const head = `<div class="st-code__head"><span>${esc(lang || tr("code.label", "code"))}</span><span class="st-code__btns">` +
    (kind === "page" ? `<button class="st-btn st-btn--icon" data-preview-scripts aria-label="${esc(tr("preview.runScripts", "Run scripts"))}" aria-pressed="false" title="${esc(tr("preview.runScripts", "Run scripts"))}">${icon("warning")}</button>` : "") +
    (ok ? `<button class="st-btn st-btn--icon" data-preview-toggle data-preview-label="${esc(label)}" aria-label="${esc(label)}" title="${esc(label)}" aria-pressed="false">${icon("image")}</button>` : "") +
    `<button class="st-code__wrap-btn" type="button" data-code-wrap aria-pressed="false" title="${esc(tr("code.wrapToggle", "折り返し切替"))}">${esc(tr("code.wrap", "折り返し"))}</button>` +
    `<button class="st-btn st-btn--icon" data-code-copy aria-label="${esc(tr("code.copy", "Copy code"))}">${icon("copy")}</button></span></div>`;
  const prev = ok ? `<div class="st-code__preview"><iframe sandbox="" title="${esc(kind === "svg" ? tr("preview.titleSvg", "Picture preview") : tr("preview.titlePage", "Page preview"))}" data-lang="${esc(lang)}"></iframe></div>` : "";
  return `<div class="st-code">${head}<pre><code>${esc(code)}</code></pre>${prev}</div>`;
}
function blocks(text) {
  const out = [], lines = text.split("\n");
  let para = [], list = null;
  const flushPara = () => { if (para.length) out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`); list = null; };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    let m;
    if (!l.trim()) { flushPara(); flushList(); continue; }
    if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { flushPara(); flushList(); out.push(`<${m[1].length <= 2 ? "h3" : "h4"}>${inline(m[2])}</${m[1].length <= 2 ? "h3" : "h4"}>`); continue; }
    if (/^\s*([-*_])\s*\1\s*\1[\s\1]*$/.test(l)) { flushPara(); flushList(); out.push("<hr>"); continue; }
    if ((m = l.match(/^>\s?(.*)$/))) { flushPara(); flushList(); out.push(`<blockquote>${inline(m[1])}</blockquote>`); continue; }
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      flushPara(); flushList();
      const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      let html = `<table><thead><tr>${cells(l).map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>`;
      i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) html += `<tr>${cells(lines[i++]).map((c) => `<td>${c}</td>`).join("")}</tr>`;
      i--;
      out.push(html + "</tbody></table>");
      continue;
    }
    if ((m = l.match(/^\s*(?:[-*+]|(\d+)[.)])\s+(.*)$/))) {
      flushPara();
      const tag = m[1] ? "ol" : "ul";
      if (!list || list.tag !== tag) { flushList(); list = {tag, items: []}; }
      list.items.push(m[2]);
      continue;
    }
    if (list && /^\s{2,}\S/.test(l)) { list.items[list.items.length - 1] += " " + l.trim(); continue; }
    flushList();
    para.push(l);
  }
  flushPara(); flushList();
  return out.join("");
}
function markdown(text) {
  let html = "", rest = text;
  for (;;) {
    const m = rest.match(/(^|\n)```([^\n`]*)\n/);
    if (!m) { html += blocks(rest); break; }
    html += blocks(rest.slice(0, m.index));
    rest = rest.slice(m.index + m[0].length);
    const end = rest.match(/(^|\n)```[ \t]*(\n|$)/);
    if (!end) { html += codeBlock(m[2].trim(), rest, false); break; }  // still streaming: no preview of a half-written block
    html += codeBlock(m[2].trim(), rest.slice(0, end.index), true);
    rest = rest.slice(end.index + end[0].length);
  }
  return html;
}

// ------------------------------------------------------------------ Chat
// The sampling shown until the user changes it is the model card's thinking set. Untouched, the page sends NO sampling
// fields: the server picks the card's set for the request's thinking state (thinking 1.0 / 0.95 / 20, not thinking
// 0.7 / 0.8 / 20 with a presence penalty). Before 0.1.45 the page sent 0.6 itself; a stored 0.6 with the other two
// values untouched counts as "not set" too.
const DEFAULTS = {thinking: "high", temperature: 1.0, top_p: 0.95, top_k: 20, max: "", seed: "", show: true, esp: true, mcp: true, math: false,
                  chatList: false, chatEdit: false, whileBusy: "wait"};
const OLD_DEFAULT_TEMPERATURE = 0.6;
function samplingUntouched(s) {
  const t = +s.temperature;
  return (t === DEFAULTS.temperature || t === OLD_DEFAULT_TEMPERATURE) && +s.top_p === DEFAULTS.top_p && +s.top_k === DEFAULTS.top_k;
}
let settings = {...DEFAULTS, ...store.get("sampling", {})};
if (samplingUntouched(settings)) settings.temperature = DEFAULTS.temperature;
let messages = store.get("chat", []);   // the open chat's messages (chats-ui.js: with the saved-chats list on, also that chat's own)
let attachments = [];                 // {name, url}
let busy = null;                      // {controller, msg, cut, cutAfterTool}
let pending = null;                   // a message parked while an answer is written: {text, images, files, mode}
function timeStr(t) { return new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}); }

function msgEl(m, i) {
  const el = document.createElement("div");
  el.className = `st-msg st-msg--${m.role}`;
  el.dataset.i = i;
  if (m.role === "user") {
    if (m.files && m.files.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const f of m.files) {
        const c = document.createElement("span");
        c.className = "chip";
        c.innerHTML = icon("attach", "st-icon st-icon--sm");
        c.append(f.name);
        wrap.appendChild(c);
      }
      el.appendChild(wrap);
    }
    if (m.images && m.images.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const im of m.images) {
        const shownSrc = im.url || (StrataHistory.validThumb(im.thumb) ? im.thumb : "");   // a stored preview only when it is one this page makes
        if (shownSrc) { const img = document.createElement("img"); img.src = shownSrc; img.alt = im.name || tr("chat.image", "image"); wrap.appendChild(img); }  // the session keeps the original, a reloaded chat shows the small preview
        else { const c = document.createElement("span"); c.className = "chip"; c.innerHTML = icon("image", "st-icon st-icon--sm"); c.append(im.name || tr("chat.image", "image")); wrap.appendChild(c); }
      }
      el.appendChild(wrap);
    }
    const b = document.createElement("div");
    b.className = "st-bubble";
    b.textContent = m.text;
    el.appendChild(b);
    const meta = document.createElement("div");
    meta.className = "st-msg__meta";
    meta.textContent = `${tr("chat.you", "You")} · ${timeStr(m.time)}`;
    el.appendChild(meta);
  } else {
    el.innerHTML = `<details class="st-collapse think" hidden><summary>${icon("thinking", "st-icon st-icon--sm")}<span class="think-title"></span>` +
      `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body thinking"></div></details>` +
      `<div class="st-bubble"></div><div class="st-msg__meta"><span class="meta-text"></span>` +
      `<button class="st-btn st-btn--secondary msg-finish" type="button" data-msg-finish hidden ` +
      `title="${esc(tr("chat.finishFromThinkingTitle", "Write an answer from what the model worked out before you stopped it. It doesn't think any further."))}">` +
      `${esc(tr("chat.finishFromThinking", "Answer from this thinking"))}</button>` +
      `<button class="st-btn st-btn--icon" data-msg-copy aria-label="${esc(tr("chat.copyAnswer", "Copy the answer"))}" title="${esc(tr("chat.copy", "Copy"))}">${icon("copy")}</button></div>`;
    updateAssistant(el, m, false);
  }
  const actions = msgActions(m, i);                 // edit / regenerate / rewind (chats-ui.js), when switched on
  if (actions) el.appendChild(actions);
  return el;
}
// One MCP tool call in the answer: a compact block (name, state, a one-line preview) that opens to the arguments and
// the result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const TOOL_STATE = {writing: ["st-badge--reading", () => tr("tool.writing", "Writing")], running: ["st-badge--generating", () => tr("tool.running", "Running")],
                    done: ["", () => tr("tool.done", "Done")], error: ["st-badge--error", () => tr("tool.error", "Error")],
                    skipped: ["st-badge--queued", () => tr("tool.skipped", "Not run")]};
function toolHtml(t, k) {
  const [cls, labelOf] = TOOL_STATE[t.state] || ["", () => t.state];
  const label = labelOf();
  const args = t.arguments == null ? "" : JSON.stringify(t.arguments, null, 2);
  const preview = t.result != null ? t.result : args.replace(/\s+/g, " ");
  let body = "";
  if (t.open) {
    body = `<div class="tool-call__label">${esc(tr("tool.arguments", "Arguments"))}</div><pre class="tool-call__pre">${esc(args || tr("tool.beingWritten", "(being written)"))}</pre>`;
    if (t.result != null) {
      body += `<div class="tool-call__label">${esc(t.ok ? tr("tool.result", "Result") : tr("tool.error", "Error"))}${t.chars ? ` · ${esc(tr("tool.chars", "{n} characters", {n: fmt(t.chars)}))}` : ""}` +
              `${t.truncated ? esc(tr("tool.cut", ", cut for the model")) : ""}</div><pre class="tool-call__pre">${esc(t.result)}</pre>`;
    }
  }
  return `<details class="st-collapse tool-call" data-tool="${k}" data-state="${esc(t.state)}"${t.open ? " open" : ""}>` +
    `<summary>${icon("tool", "st-icon st-icon--sm")}<span class="tool-call__name" title="${esc(t.name || "")}">${esc(t.tool || t.name || "tool")}</span>` +
    (t.server ? `<span class="muted small">${esc(t.server)}</span>` : "") +
    `<span class="tool-call__preview muted">${esc(preview.slice(0, 200))}</span>` +
    `<span class="st-badge ${cls}">${esc(label)}</span>${t.ms != null && t.state !== "skipped" ? `<span class="muted small">${fmt(t.ms / 1000, 1)} s</span>` : ""}` +
    `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body">${body}</div></details>`;
}
// Raster tool results are same-origin cached files; credentials stay in request headers.
const mediaBlobs = new Map();
let mediaEpoch = 0;
function clearToolMedia() {
  mediaEpoch++;
  for (const pending of mediaBlobs.values()) pending.then((url) => URL.revokeObjectURL(url), () => {});
  mediaBlobs.clear();
}
window.addEventListener("pagehide", clearToolMedia);
window.addEventListener("pageshow", (event) => { if (event.persisted) hydrateToolImages(document); });
function safeToolMedia(url) { return typeof url === "string" && /^tool-media\/[0-9a-f]{64}\.(png|jpg|webp)$/.test(url); }
function toolImages(t) {
  return (t.images || []).filter((im) => safeToolMedia(im.url)).map((im) =>
    `<figure class="tool-image"><img data-tool-image="${esc(im.url)}" alt="Tool image" loading="lazy">` +
    `<figcaption><a class="st-btn" data-tool-download="${esc(im.url)}" download="${esc(im.name || "generated-image.png")}">Download image</a></figcaption></figure>`).join("");
}
function hydrateToolImages(root) {
  root.querySelectorAll("[data-tool-image]").forEach((img) => {
    const url = img.dataset.toolImage, epoch = mediaEpoch;
    if (!safeToolMedia(url)) return;
    if (!mediaBlobs.has(url)) mediaBlobs.set(url, fetch(url, {headers: headers()}).then((r) => {
      if (!r.ok) throw new Error("Image unavailable");
      return r.blob();
    }).then((b) => URL.createObjectURL(b)).catch((e) => {if (epoch === mediaEpoch) mediaBlobs.delete(url); throw e;}));
    mediaBlobs.get(url).then((blob) => {
      if (epoch !== mediaEpoch || !img.isConnected) return;
      img.src = blob;
      const a = img.closest("figure").querySelector("[data-tool-download]");
      a.href = blob;
    }).catch(() => { img.alt = tr("chat.imageUnavailable", "Image unavailable; try refreshing"); });
  });
}
// the answer's text with the tool blocks where the model called them
// math (opt-in, serve/web/math.js): formulas become placeholders before the Markdown runs and are drawn after it
function answerMarkdown(text) {
  return settings.math ? StrataMath.markdown(text, markdown) : markdown(text);
}
function answerHtml(m) {
  if (!m.tools || !m.tools.length) return answerMarkdown(m.text || "");
  let html = "", pos = 0;
  m.tools.forEach((t, k) => {
    const at = Math.min(Math.max(t.at || 0, pos), m.text.length);
    if (at > pos) html += answerMarkdown(m.text.slice(pos, at));
    pos = at;
    html += toolHtml(t, k) + toolImages(t);
  });
  return html + answerMarkdown(m.text.slice(pos));
}
// a tool event from the stream (the `strata_mcp` field of a chunk)
function onTool(m, x) {
  if (x.event === "limit") { m.limit = x.max_rounds; return; }
  m.tools = m.tools || [];
  let t = m.tools.find((y) => y.id === x.id);
  if (!t) { t = {id: x.id, name: x.name, at: m.text.length, rat: m.reasoning.length, state: "writing"}; m.tools.push(t); }
  if (x.event === "call") {
    Object.assign(t, {name: x.name, server: x.server, tool: x.tool, arguments: x.arguments, round: x.round, state: "running"});
  } else if (x.event === "result") {
    Object.assign(t, {result: x.text, ok: x.ok, chars: x.chars, truncated: x.truncated, ms: x.ms, images: x.images || [], vision: x.vision === true,
                      state: x.skipped ? "skipped" : x.ok ? "done" : "error"});
  }
}
function updateAssistant(el, m, streaming) {
  const det = el.querySelector("details.think");
  if (m.reasoning) {
    det.hidden = false;
    const thinkingNow = streaming && !m.text && !m.fromThinking;   // finishing a stopped reply thinks no further (#5508)
    el.querySelector(".think-title").textContent = thinkingNow ? tr("think.now", "Thinking…") :
      m.thinkSecs != null ? tr("think.for", "Thought for {s} s", {s: fmt(m.thinkSecs, 1)}) : tr("think.done", "Thoughts");
    const body = el.querySelector(".thinking");
    if (det.open || thinkingNow) body.textContent = m.reasoning;
    else body.dataset.pending = "1";
    // open while it streams (if wanted), closed once the answer starts - unless the user toggled it themselves
    if (thinkingNow && settings.show && !det.dataset.touched && !det.open) { det._auto = true; det.open = true; }
    if (!thinkingNow && det.open && !det.dataset.touched) { det._auto = true; det.open = false; }
  }
  const bubble = el.querySelector(".st-bubble");
  if (m.error) {
    const partialHtml = (m.text || (m.tools && m.tools.length)) ? answerHtml(m) : "";
    const titleHtml = m.errorTitle ? `<div class="msg-error__title">${esc(m.errorTitle)}</div>` : "";
    const retryHtml = m.errorRetryable === false ? "" :
      `<div class="msg-error__actions"><button type="button" class="st-btn st-btn--secondary st-btn--sm" data-msg-retry data-testid="chat-retry-btn">${esc(tr("chat.retry", "再試行"))}</button></div>`;
    bubble.innerHTML = `${partialHtml}<div class="msg-error" role="alert" data-testid="chat-error-banner"><div class="msg-error__body">${titleHtml}<div class="msg-error__detail"></div></div>${retryHtml}</div>`;
    bubble.querySelector(".msg-error__detail").textContent = m.error;
    if (partialHtml) {
      hydrateToolImages(bubble);
      if (settings.math) StrataMath.hydrate(bubble);
    }
    bubble.classList.remove("cursor");
  } else if (!m.text && streaming && !(m.tools && m.tools.length)) {
    bubble.innerHTML = m.reasoning ? `<span class="muted cursor">${esc(tr("chat.writing", "Writing"))}</span>` : `<span class="cursor"></span>`;
  } else {
    bubble.innerHTML = answerHtml(m);
    hydrateToolImages(bubble);
    if (settings.math) StrataMath.hydrate(bubble);
    if (streaming) bubble.classList.add("cursor"); else bubble.classList.remove("cursor");
  }
  el.querySelector(".meta-text").textContent = m.meta || (streaming ? "" : m.stopped ? tr("chat.stopped", "Stopped") : "");
  el.querySelector("[data-msg-copy]").hidden = streaming || !m.text;
  const finish = el.querySelector("[data-msg-finish]");
  if (finish) finish.hidden = streaming || !canFinishFromThinking(m);
}
function renderChat() {
  const chat = $("chat");
  chat.querySelectorAll(".st-msg").forEach((e) => e.remove());
  $("chat-empty").hidden = messages.length > 0;
  messages.forEach((m, i) => chat.appendChild(msgEl(m, i)));
  renderSidebar();
  renderParent();
  renderUndoBar();
  scrollDown(true);
}
// Follow the answer while the reader has not left (#4014). Asking "am I within 120 px of the bottom?" on every frame pulled
// the view back after every wheel notch (a notch is about 100 px), so scrolling up during a long answer only worked by
// dragging the scrollbar. Now the reader's own input lets go (wheel up, a finger or a key moving up, the scrollbar), and a
// scroll back to the bottom follows again.
let stickToBottom = true, lastReaderInput = 0;
const FOLLOW_SLACK = 24, FAR_AWAY = 400, INPUT_WINDOW_MS = 400;
function followAfterScroll(distance, wasFollowing, msSinceInput) {
  if (distance <= FOLLOW_SLACK) return true;
  if (msSinceInput <= INPUT_WINDOW_MS || distance > FAR_AWAY) return false;
  return wasFollowing;
}
function scrollDown(force) {
  const s = $("chat-scroll");
  if (force) stickToBottom = true;
  if (stickToBottom) s.scrollTop = s.scrollHeight;
}
(function watchReader() {
  const s = $("chat-scroll");
  const touch = () => { lastReaderInput = Date.now(); };
  s.addEventListener("wheel", (e) => { touch(); if (e.deltaY < 0 && s.scrollTop > 0) stickToBottom = false; }, {passive: true});
  s.addEventListener("touchmove", touch, {passive: true});
  s.addEventListener("pointerdown", touch, {passive: true});
  s.addEventListener("keydown", (e) => {
    touch();
    if (["PageUp", "ArrowUp", "Home"].includes(e.key) && e.target === s && s.scrollTop > 0) stickToBottom = false;
  });
  s.addEventListener("scroll", () => {
    stickToBottom = followAfterScroll(s.scrollHeight - s.scrollTop - s.clientHeight, stickToBottom, Date.now() - lastReaderInput);
  }, {passive: true});
})();

$("chat").addEventListener("click", (e) => {
  const cw = e.target.closest("[data-code-wrap]");
  if (cw) {
    const box = cw.closest(".st-code");
    const isMobile = window.matchMedia && window.matchMedia("(max-width: 767px)").matches;
    const currentlyWrapped = box.classList.contains("st-code--wrap") || (isMobile && !box.classList.contains("st-code--nowrap"));
    if (currentlyWrapped) {
      box.classList.remove("st-code--wrap");
      box.classList.add("st-code--nowrap");
      cw.setAttribute("aria-pressed", "false");
    } else {
      box.classList.remove("st-code--nowrap");
      box.classList.add("st-code--wrap");
      cw.setAttribute("aria-pressed", "true");
    }
    return;
  }
  const cc = e.target.closest("[data-code-copy]");
  if (cc) { copyText(cc.closest(".st-code").querySelector("pre").textContent, cc); return; }
  // an svg/html block: flip between its code and its sandboxed preview. Closing the preview also turns scripts off.
  const pv = e.target.closest("[data-preview-toggle]");
  if (pv) {
    const box = pv.closest(".st-code");
    const on = box.dataset.preview === "true";
    if (on) delete box.dataset.preview; else box.dataset.preview = "true";
    pv.setAttribute("aria-pressed", String(!on));
    pv.setAttribute("aria-label", on ? pv.dataset.previewLabel : tr("preview.showCode", "Show the code"));
    const fr = box.querySelector("iframe");
    if (on) fillPreview(fr, false, true);
    else if (!fr.dataset.opened) fillPreview(fr, false);
    return;
  }
  const rs = e.target.closest("[data-preview-scripts]");
  if (rs) {
    const fr = rs.closest(".st-code").querySelector("iframe");
    const run = fr.dataset.scripts !== "1";
    if (run) {
      strataConfirm({
        title: tr("preview.confirmTitle", "スクリプトを有効にして実行"),
        message: tr("preview.confirm", "Run this code with scripts?\n\nIt runs in your browser, cut off from this chat and from the network, but it can still freeze the tab, and it is code the model wrote.\n\nOnly this block, and only until you close the preview."),
        okLabel: tr("preview.run", "実行する"),
        danger: true
      }).then((ok) => { if (ok) fillPreview(fr, true); });
      return;
    }
    fillPreview(fr, false);
    return;
  }
  const mc = e.target.closest("[data-msg-copy]");
  if (mc) { const i = +mc.closest(".st-msg").dataset.i; copyText(messages[i].text, mc); return; }
  const mr = e.target.closest("[data-msg-retry]");
  if (mr) { const m = messages[+mr.closest(".st-msg").dataset.i]; if (m) retryMessage(m); return; }
  const mf = e.target.closest("[data-msg-finish]");
  if (mf) { const m = messages[+mf.closest(".st-msg").dataset.i]; if (m) finishFromThinking(m); return; }
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const sum = e.target.closest(".tool-call > summary");
  if (sum) {
    e.preventDefault();
    const el = sum.closest(".st-msg"), m = messages[+el.dataset.i], t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    updateAssistant(el, m, !!busy && busy.msg === m);
  }
});
$("chat").addEventListener("toggle", (e) => {
  const d = e.target;
  if (d.tagName !== "DETAILS" || !d.classList.contains("think")) return;
  if (d._auto) { d._auto = false; return; }          // our own open/close, not the user's
  d.dataset.touched = "1";
  const body = d.querySelector(".thinking");
  if (d.open && body.dataset.pending) { body.textContent = messages[+d.closest(".st-msg").dataset.i].reasoning; delete body.dataset.pending; }
}, true);

function apiMessages() {
  const out = [];
  for (const m of messages) {
    if (m.role === "user") {
      const imgs = (m.images || []).filter((i) => i.url);
      const text = userText(m);
      out.push({role: "user", content: imgs.length ? [{type: "text", text},
        ...imgs.map((i) => ({type: "image_url", image_url: {url: i.url}}))] : text});
    } else if (!(busy && busy.msg === m)) {            // the answer being asked for now is not history yet
      out.push(...assistantMessages(m));
    }
  }
  return out;
}
// An answer that used MCP tools goes back as the model wrote it: per round the text before the calls, the calls and
// their results (as the model read them), then the rest - so the next question can build on what the tools found.
function assistantMessages(m) {
  const ran = (m.tools || []).filter((t) => t.round != null && t.result != null && t.state !== "skipped");
  // #1392: a turn with no answer text (only reasoning, a stop before the first content token, or an error) still goes
  // back as an assistant turn, so the history keeps alternating and a reasoning model sees that it already answered.
  // The server leaves such a turn out of the prompt itself (serve/frontend.py, #843); reasoning_content rides along.
  if (!ran.length) {
    const msg = {role: "assistant", content: m.text || ""};
    if (!m.text && m.reasoning) msg.reasoning_content = m.reasoning;
    return [msg];
  }
  const out = [];
  let pos = 0;
  for (const r of [...new Set(ran.map((t) => t.round))]) {
    const calls = ran.filter((t) => t.round === r);
    const at = Math.min(Math.max(pos, calls[0].at || 0), m.text.length);
    out.push({role: "assistant", content: m.text.slice(pos, at).trim(),
              tool_calls: calls.map((t) => ({id: t.id, type: "function", function: {name: t.name, arguments: JSON.stringify(t.arguments || {})}}))});
    for (const t of calls) {
      const pictures = t.vision ? (t.images || []).filter((im) => safeToolMedia(im.url)) : [];
      const content = pictures.length ? [{type: "text", text: t.result}, ...pictures.map((im) =>
        ({type: "image_url", image_url: {url: "strata-tool-media:" + im.url.split("/").pop()}}))] : t.result;
      out.push({role: "tool", tool_call_id: t.id, content});
    }
    pos = at;
  }
  const rest = m.text.slice(pos).trim();
  if (rest) out.push({role: "assistant", content: rest});
  return out;
}

function busyHint() {
  const mode = settings.whileBusy;
  return mode === "queue" ? tr("composer.hintQueue", "Enter sends when the answer is done")
       : mode === "interject" ? tr("composer.hintInterject", "Enter stops the answer here and sends now") : "";
}
// While an answer is written, Send is off ("wait", as always) or parks the message ("queue", "interject": Chat settings)
const parksWhileBusy = () => settings.whileBusy === "queue" || settings.whileBusy === "interject";
function setBusy(on) {
  $("stop-btn").hidden = !on;
  $("send-btn").disabled = (on && !parksWhileBusy()) || !!panel;
  $("input").disabled = !!panel;
  $("composer-hint").textContent = panel ? tr("composer.finishOpen", "Save or cancel what is open above to continue")
                                         : on ? busyHint() : tr("composer.newline", "Shift+Enter: new line");
  if (settings.chatEdit) syncActions();                 // the buttons follow the state: none under the answer being written
  $("s-list").disabled = $("s-edit").disabled = !!busy || !!panel;      // they change the messages on the screen
  renderUndoBar();
  renderPending();
}

// A message sent while an answer is being written (#4004). "queue": it waits and goes when the answer is done. "interject": the
// answer stops where it is (what is written stays, marked interrupted) and the message goes at once; if a tool is running, the
// tool finishes first. Only one message waits. Off by default: with "wait" the page does nothing, as before.
function park(p, own) {
  if (!parksWhileBusy()) return;
  if (pending) { toast("warn", tr("pending.one", "A message is already waiting"), tr("pending.oneText", "Take it back or wait until it is sent.")); return; }
  pending = {...p, mode: settings.whileBusy};
  if (own) { attachments = []; renderAttachments(); $("input").value = ""; autosize(); }
  if (pending.mode === "interject") requestCut();
  setBusy(!!busy);
}
function requestCut() {
  if (!busy || busy.cut) return;
  if ((busy.msg.tools || []).some((t) => t.state === "running")) { busy.cutAfterTool = true; return; }   // let the tool finish
  busy.cut = true;
  busy.controller.abort();
}
function renderPending() {
  let el = $("pending");
  if (!pending) { if (el) el.remove(); return; }
  if (!el) {
    el = node("div", "pending");
    el.id = "pending";
    el.setAttribute("role", "status");
    el.innerHTML = "<span class=\"pending__text\"></span><span class=\"pending__actions\"><button type=\"button\" class=\"st-btn st-btn--secondary\" data-pending-now></button>" +
      "<button type=\"button\" class=\"st-btn st-btn--secondary\" data-pending-back></button></span>";
    el.querySelector("[data-pending-now]").onclick = pendingNow;
    el.querySelector("[data-pending-back]").onclick = releasePending;
    $("composer").before(el);
  }
  const quote = (pending.text || (pending.files[0] || pending.images[0] || {}).name || "").replace(/\s+/g, " ").slice(0, 70);
  const text = !busy ? tr("pending.ready", "Not sent yet: “{text}”", {text: quote})
    : pending.mode === "queue" ? tr("pending.queued", "Sends when this answer is done: “{text}”", {text: quote})
    : busy.cutAfterTool ? tr("pending.afterTool", "Waiting for the tool to finish, then sending: “{text}”", {text: quote})
    : tr("pending.cutting", "Stopping the answer, then sending: “{text}”", {text: quote});
  el.querySelector(".pending__text").textContent = text;
  const now = el.querySelector("[data-pending-now]");
  now.textContent = busy ? tr("pending.sendNow", "Send now") : tr("pending.send", "Send");
  now.hidden = !!busy && pending.mode === "interject";            // already on its way
  el.querySelector("[data-pending-back]").textContent = tr("pending.takeBack", "Take back");
}
function pendingNow() {
  if (!pending) return;
  if (busy) { pending.mode = "interject"; requestCut(); setBusy(true); return; }
  const p = pending;
  pending = null;
  setBusy(false);
  send(p);
}
// the waiting message goes back into the message box (a chat switch or a new chat must not lose it)
function releasePending() {
  if (!pending) return;
  const p = pending;
  pending = null;
  if (!$("input").value.trim()) $("input").value = p.text;
  else $("input").value = `${p.text}\n\n${$("input").value}`;
  attachments = [...p.images, ...p.files, ...attachments];
  renderAttachments(); autosize();
  setBusy(!!busy);
}
// after an answer: an interrupted one sends an interjection, a finished one sends a queued message
function settlePending(cut, finished) {
  if (!pending) return;
  if ((pending.mode === "interject" && cut) || (pending.mode === "queue" && finished)) {
    const p = pending;
    pending = null;
    setBusy(false);
    send(p);
  }
}

// the message box (or a parked message, `payload`) becomes a user turn and a reply is asked for
async function send(payload) {
  const own = !payload;
  const p = payload || {text: $("input").value.trim(), images: attachments.filter((a) => a.kind !== "file"),
                        files: attachments.filter((a) => a.kind === "file")};
  if (!p.text && !p.images.length && !p.files.length) return;
  if (panel) return;                                  // something is open above (an edit): finish it first
  if (busy) { park(p, own); return; }
  clearUndo();
  messages.push({role: "user", text: p.text, images: p.images, files: p.files, time: Date.now()});
  if (own) {
    attachments = [];
    renderAttachments();
    $("input").value = "";
    autosize();
  }
  return generateReply();
}
// #5508: Stop stays a plain stop. When it left thinking but no answer, the reply offers "Answer from this thinking": one new request,
// with thinking off, that hands the model what it worked out and asks for the answer only (history.js finishTurn).
const canFinishFromThinking = (m) => StrataHistory.canFinishFromThinking(messages, m, !!busy);
const finishMessages = (m) => [...apiMessages(), StrataHistory.finishTurn(m.reasoning)];
function finishFromThinking(m) {
  if (!canFinishFromThinking(m)) return;
  clearUndo();
  return generateReply({into: m});
}
function classifyChatError(e, hadPartial) {
  const status = e && typeof e.status === "number" ? e.status : 0;
  const code = String((e && e.code) || "");
  const raw = String((e && e.message) || e || "");
  if (status === 401) {
    return {
      kind: "warn",
      title: tr("pill.keyNeeded", "API キーが必要です"),
      detail: tr("toast.keyNeeded", "This server needs an API key: add it under About > Settings.") + " " + keyFrom(),
      retryable: false,
    };
  }
  if (status === 409 || /ModelBusy/i.test(code) || /ModelBusy|\bbusy\b/i.test(raw)) {
    return {
      kind: "warn",
      title: tr("err.busyTitle", "モデルがビジー状態です (409)"),
      detail: tr("err.busyDetail", "モデル切替中または他の推論を実行中です。少し待ってから「再試行」を押してください。"),
      retryable: true,
    };
  }
  if (code === "STREAM_TIMEOUT") {
    return {
      kind: "warn",
      title: tr("err.timeoutTitle", "応答がタイムアウトしました"),
      detail: hadPartial
        ? tr("err.timeoutPartial", "サーバーからの応答が一定時間途絶えました。途中までの内容は保持されています。「再試行」でやり直せます。")
        : tr("err.timeoutDetail", "サーバーからの応答が一定時間途絶えました。接続を確認して「再試行」を押してください。"),
      retryable: true,
    };
  }
  if (code === "STREAM_DISCONNECT" || (hadPartial && (e instanceof TypeError || /network|fetch|aborted|reset|closed|stream|eof/i.test(raw)))) {
    return {
      kind: "warn",
      title: tr("err.disconnectTitle", "ストリーム接続が途中で切断されました"),
      detail: hadPartial
        ? tr("err.disconnectPartial", "回答の受信中にサーバーとの接続が切れました。途中までの内容は保持されています。「再試行」でやり直せます。")
        : tr("err.disconnectDetail", "サーバーとのストリーム接続が完了前に切断されました。「再試行」を押してください。"),
      retryable: true,
    };
  }
  if (status === 502 || status === 503 || status === 504) {
    return {
      kind: "error",
      title: tr("err.serverUnavailableTitle", "サーバーが一時的に応答できません"),
      detail: tr("err.serverUnavailableDetail", "サーバーが起動中または高負荷状態です (HTTP {code})。少し待ってから「再試行」を押してください。", { code: status }),
      retryable: true,
    };
  }
  if (e instanceof TypeError || /failed to fetch|networkerror|load failed|err_connection/i.test(raw)) {
    return {
      kind: "error",
      title: tr("err.networkTitle", "サーバーに接続できません"),
      detail: tr("err.networkDetail", "ネットワーク接続または Strata サーバーの稼働状態を確認して「再試行」を押してください。"),
      retryable: true,
    };
  }
  return {
    kind: "error",
    title: tr("toast.requestFailed", "リクエストに失敗しました"),
    detail: raw || tr("err.unknownDetail", "予期しないエラーが発生しました。「再試行」を押してください。"),
    retryable: true,
  };
}

function retryMessage(m) {
  if (busy) { stillWriting(); return; }
  const idx = messages.indexOf(m);
  if (idx < 0) return;
  if (idx === messages.length - 1 && m.role === "assistant") {
    messages.pop();
    generateReply();
  }
}

// an answer for the messages as they are: the last one is a user turn (opts.into: the stopped reply to finish, see finishFromThinking)
async function generateReply(opts = {}) {
  const finishing = !!opts.into;
  const m = opts.into || {role: "assistant", text: "", reasoning: "", time: Date.now()};
  if (finishing) { delete m.stopped; delete m.meta; delete m.error; delete m.errorTitle; m.fromThinking = true; }
  else messages.push(m);
  renderChat();
  const el = $("chat").lastElementChild;
  const controller = new AbortController();
  busy = {controller, msg: m, cut: false, cutAfterTool: false};
  setBusy(true);
  paintLive();

  const body = {model: health.model, messages: finishing ? finishMessages(m) : apiMessages(), stream: true,
                reasoning_effort: finishing ? "none" : settings.thinking};
  if (!finishing) body.reasoning_effort = thinkingForFamily(settings.thinking);
  if (!(settings.temperature > 0)) {
    body.temperature = 0;
  } else if (!samplingUntouched(settings)) {
    Object.assign(body, {temperature: +settings.temperature, top_p: +settings.top_p, top_k: +settings.top_k});
  }
  if (settings.seed) body.seed = +settings.seed;
  if (settings.max) body.max_tokens = +settings.max;
  if (finishing) {                                     // low and fixed: the answer is read off what was worked out (#5508)
    body.temperature = 0.2;
    delete body.top_p; delete body.top_k;
  }
  if (projectionLoaded()) body.experimental_speed_projection = !!settings.esp;
  if (settings.mcp !== false && mcpInfo.tools > 0) body.strata_mcp = true;   // this server may run MCP tools for it

  let firstAt = null, thinkStart = null, usage = null, frame = 0;
  let sawDone = false, timedOut = false, idleTimer = null;
  const streamTimeoutMs = Number(window.__strataStreamTimeoutMs) > 0 ? Number(window.__strataStreamTimeoutMs) : 120000;
  const clearIdleTimer = () => { if (idleTimer) { clearTimeout(idleTimer); idleTimer = null; } };
  const armIdleTimer = () => {
    clearIdleTimer();
    idleTimer = setTimeout(() => { timedOut = true; controller.abort(); }, streamTimeoutMs);
  };
  const paint = () => { frame = 0; updateAssistant(el, m, true); scrollDown(); };
  try {
    armIdleTimer();
    const r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), body: JSON.stringify(body),
                                                   signal: controller.signal});
    if (!r.ok) {
      let msg = `HTTP ${r.status}`, errCode = "";
      try {
        const eb = await r.json();
        msg = (eb && eb.error && eb.error.message) || (typeof eb.error === "string" ? eb.error : "") || msg;
        errCode = (eb && eb.error && eb.error.code) || "";
      } catch (e) { /* not json */ }
      const err = new Error(msg);
      err.status = r.status;
      err.code = errCode;
      throw err;
    }
    if (!r.body || typeof r.body.getReader !== "function") {
      throw Object.assign(new Error("Empty response stream"), { code: "STREAM_DISCONNECT" });
    }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      armIdleTimer();
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;              // ": keep-alive" comments while a long prompt is read
        const data = line.slice(5).trim();
        if (data === "[DONE]") { sawDone = true; continue; }
        let j;
        try { j = JSON.parse(data); } catch (e) { continue; }
        if (j.error) {
          const err = new Error(j.error.message || tr("toast.engineError", "the engine reported an error"));
          if (j.error.code) err.code = j.error.code;
          throw err;
        }
        if (j.usage) usage = j.usage;
        if (j.choices && j.choices[0] && j.choices[0].finish_reason) sawDone = true;
        if (j.strata_mcp) {
          onTool(m, j.strata_mcp);
          // an interjection waited for a running tool: it has its result now, so the answer can stop
          if (busy.cutAfterTool && !busy.cut && !(m.tools || []).some((t) => t.state === "running")) { busy.cut = true; controller.abort(); }
        }
        const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        const lastTool = m.tools && m.tools.length ? m.tools[m.tools.length - 1] : null;   // a new round after a tool
        if (d.reasoning_content) {
          if (!firstAt) firstAt = performance.now();
          if (!thinkStart) thinkStart = performance.now();
          if (lastTool && m.reasoning && lastTool.rat === m.reasoning.length) m.reasoning += "\n\n";
          m.reasoning += d.reasoning_content;
        }
        if (d.content) {
          if (!firstAt) firstAt = performance.now();
          if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
          if (lastTool && m.text && lastTool.at === m.text.length) m.text += "\n\n";
          m.text += d.content;
        }
        if (!frame) frame = requestAnimationFrame(paint);
      }
    }
    if (!sawDone && !busy.cut && !m.stopped) {
      throw Object.assign(new Error("SSE stream closed before completion"), { code: "STREAM_DISCONNECT" });
    }
  } catch (e) {
    if (e && e.name === "AbortError" && !timedOut) {
      m.stopped = true;
    } else {
      const errObj = timedOut ? Object.assign(new Error("Stream timed out"), { code: "STREAM_TIMEOUT" }) : e;
      const info = classifyChatError(errObj, Boolean(m.text || m.reasoning));
      m.errorTitle = info.title;
      m.error = info.detail;
      m.errorRetryable = info.retryable;
      toast(info.kind, info.title, info.detail, 8000, info.retryable ? { label: tr("chat.retry", "再試行"), run: () => retryMessage(m) } : null);
    }
  } finally {
    clearIdleTimer();
  }
  const cut = busy.cut;                                      // an interjection ended it: kept as written, marked interrupted
  if (cut) m.interrupted = true;
  if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
  const n = usage ? usage.completion_tokens : null;
  const ended = cut ? tr("chat.interruptedLower", "interrupted") : tr("chat.stoppedLower", "stopped");
  if (n && firstAt) {
    const secs = (performance.now() - firstAt) / 1000;
    m.meta = tr("chat.tokens", {one: "{n} token", other: "{n} tokens"}, {n: fmt(n), count: n}) + (secs > 0.25 ? ` · ${fmt(n / secs, 1)} tok/s` : "") + (m.stopped ? ` · ${ended}` : "") +
             (projectionLoaded() ? (settings.esp ? ` · ${tr("chat.projectionOn", "projection on")}` : ` · ${tr("chat.projectionOff", "projection off")}`) : "");
  } else if (m.stopped) {
    m.meta = cut ? tr("chat.interrupted", "Interrupted") : tr("chat.stopped", "Stopped");
  }
  for (const t of m.tools || []) if (t.state === "writing" || t.state === "running") { t.state = "skipped"; t.ms = null; }
  const ran = (m.tools || []).filter((t) => t.state === "done" || t.state === "error").length;
  if (ran) m.meta = `${m.meta ? `${m.meta} · ` : ""}${tr("chat.toolCalls", {one: "{n} tool call", other: "{n} tool calls"}, {n: ran})}`;
  if (m.limit) m.meta = `${m.meta || ""} · ${tr("chat.toolLimit", "stopped at the limit of {n} tool rounds (mcp.max_rounds)", {n: m.limit})}`;
  if (m.fromThinking) m.meta = `${m.meta ? `${m.meta} · ` : ""}${tr("chat.fromStoppedThinking", "answer from the stopped thinking")}`;
  busy = null;
  setBusy(false);
  paintLive();
  if (frame) cancelAnimationFrame(frame);
  updateAssistant(el, m, false);
  saveChat();
  scrollDown();
  settlePending(cut, !m.stopped && !m.error);
}

$("composer").onsubmit = (e) => { e.preventDefault(); send(); };
$("stop-btn").onclick = () => { if (busy) busy.controller.abort(); };
const composerIme = StrataIme.watch($("input"));    // the Enter that commits an IME conversion does not send (#5071; Safari)
$("input").addEventListener("keydown", (e) => {
  if (composerIme(e)) return;
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
function autosize() { const t = $("input"); t.style.height = "auto"; t.style.height = `${Math.min(t.scrollHeight, innerHeight * 0.4)}px`; }
$("input").addEventListener("input", autosize);

// one chat, as before: New chat clears it, with an Undo (with the saved-chats list on, its own New chat button does this job)
$("new-btn").onclick = () => {
  if (busy) { stillWriting(); return; }
  if (panel) { closePanel(); }
  clearUndo();
  releasePending();
  if (!messages.length) return;
  const backup = messages;
  clearToolMedia();
  messages = [];
  saveChat();
  renderChat();
  toast("info", tr("chat.newToast", "New chat"), tr("chat.clearedToast", "The last one was cleared."), 6000, {label: tr("undo", "Undo"), run: () => {
    if (busy || messages.length) return;                         // a new question since: the cleared chat is not put back over it
    messages = backup; saveChat(); renderChat();
  }});
};
$("export-btn").onclick = () => {
  if (!messages.length) { toast("info", tr("export.nothing", "Nothing to save yet")); return; }
  const tools = (m) => (m.tools || []).filter((t) => t.result != null).map((t) =>
    `<details><summary>Tool ${t.server ? `${t.server} / ` : ""}${t.tool || t.name}${t.ok ? "" : " (error)"}</summary>\n\n` +
    `\`\`\`json\n${JSON.stringify(t.arguments || {}, null, 2)}\n\`\`\`\n\n\`\`\`\n${t.result}\n\`\`\`\n\n</details>\n\n`).join("");
  const md = messages.map((m) => m.role === "user" ? `## You\n\n${m.text}\n` :
    `## ${health.model}\n\n${m.reasoning ? `<details><summary>Thinking</summary>\n\n${m.reasoning}\n\n</details>\n\n` : ""}${tools(m)}${m.text || m.error || ""}\n`).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], {type: "text/markdown"}));
  a.download = `strata-chat-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

// pictures and text files: the attach button, dropping them on the chat, or pasting a picture (issue #30)
const TEXT_EXT = /\.(txt|md|markdown|rst|tex|py|pyi|ipynb|js|mjs|cjs|ts|tsx|jsx|vue|svelte|json|jsonl|csv|tsv|log|ya?ml|toml|ini|cfg|conf|env|xml|html?|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|cu|cuh|rs|go|java|kt|kts|swift|rb|php|pl|lua|r|jl|scala|sql|sh|bash|zsh|fish|ps1|psm1|bat|cmd|diff|patch|gradle|cmake|mk|dockerfile|gitignore|proto|graphql)$/i;
const MAX_TEXT_FILE = 512 * 1024;
function isTextFile(f) {
  return f.type.startsWith("text/") || /json|xml|javascript|yaml|toml|x-sh|x-python/.test(f.type) ||
         TEXT_EXT.test(f.name) || /(^|[\\/])(makefile|dockerfile|readme|license)$/i.test(f.name);
}
// a small preview kept next to the name: the full data URL would fill the browser's store, the thumbnail does not. The rule is in
// history.js (StrataHistory.makeThumb, #5998 review): it never rejects and nothing waits for it, so a picture the browser cannot draw keeps its original.
const thumbDeps = {makeImage: () => new Image(), makeCanvas: () => document.createElement("canvas")};

function addFiles(files) {
  for (const f of files) {
    if (f.type.startsWith("image/")) {
      if (!health.images) { toast("warn", tr("file.picturesOff", "Pictures are off"), tr("file.picturesOffText", "This model can't read pictures. You can still attach text files.")); continue; }
      if (f.size > 20e6) { toast("warn", tr("file.pictureBig", "Picture too large"), tr("file.pictureBigText", "{name} is over 20 MB.", {name: f.name})); continue; }
      const r = new FileReader();
      r.onload = () => {
        const url = r.result;
        // the original goes in at once; the preview is added to the same entry when it is ready (a message sent before that keeps none)
        const entry = {kind: "image", name: f.name || tr("file.pasted", "pasted image"), url};
        attachments.push(entry);
        renderAttachments();
        StrataHistory.makeThumb(url, thumbDeps).then((thumb) => { if (thumb) entry.thumb = thumb; });
      };
      r.readAsDataURL(f);
      continue;
    }
    if (!isTextFile(f)) { toast("warn", tr("file.notText", "Not a text file"), health.images ? tr("file.notTextPictures", "{name}: attach text files (code, notes, logs, data) or pictures.", {name: f.name})
                                                              : tr("file.notTextOnly", "{name}: attach text files (code, notes, logs, data).", {name: f.name})); continue; }
    if (f.size > MAX_TEXT_FILE) { toast("warn", tr("file.big", "File too large"), tr("file.bigText", "{name} is over 512 KB.", {name: f.name})); continue; }
    const r = new FileReader();
    r.onload = () => {
      const text = String(r.result);
      if (text.includes("\u0000")) { toast("warn", tr("file.notText", "Not a text file"), tr("file.binaryText", "{name} looks like a binary file.", {name: f.name})); return; }
      attachments.push({kind: "file", name: f.name, text});
      renderAttachments();
    };
    r.readAsText(f);
  }
}
// a file's text in the message, fenced with more backticks than it contains itself
function fileBlock(f) {
  const longest = Math.max(2, ...(f.text.match(/`+/g) || []).map((s) => s.length));
  const fence = "`".repeat(longest + 1);
  return `File: ${f.name}\n${fence}\n${f.text}\n${fence}`;
}
function userText(m) {
  const files = (m.files || []).filter((f) => f.text != null);
  return [m.text, ...files.map(fileBlock)].filter((s) => s).join("\n\n");
}
function renderAttachments() {
  const box = $("attachments");
  box.hidden = !attachments.length;
  box.innerHTML = "";
  attachments.forEach((a, i) => {
    const c = document.createElement("span");
    c.className = "chip";
    c.innerHTML = icon(a.kind === "file" ? "attach" : "image", "st-icon st-icon--sm");
    c.append(a.name);
    const x = document.createElement("button");
    x.type = "button"; x.className = "st-btn st-btn--icon"; x.setAttribute("aria-label", tr("file.remove", "Remove"));
    x.innerHTML = icon("trash");
    x.onclick = () => { attachments.splice(i, 1); renderAttachments(); };
    c.appendChild(x);
    box.appendChild(c);
  });
}
$("attach-btn").onclick = () => $("file").click();
// drop files on the chat or the message box
for (const id of ["chat", "composer"]) {
  const el = $(id);
  el.addEventListener("dragover", (e) => {
    if (![...(e.dataTransfer || {}).types || []].includes("Files")) return;
    e.preventDefault();
    $("composer").classList.add("dragging");
  });
  el.addEventListener("dragleave", () => $("composer").classList.remove("dragging"));
  el.addEventListener("drop", (e) => {
    $("composer").classList.remove("dragging");
    if (!e.dataTransfer || !e.dataTransfer.files.length) return;
    e.preventDefault();
    addFiles(e.dataTransfer.files);
    $("input").focus();
  });
}
$("file").onchange = () => { addFiles($("file").files); $("file").value = ""; };
$("input").addEventListener("paste", (e) => {
  if (!health.images) return;
  const files = [...(e.clipboardData || {}).files || []].filter((f) => f.type.startsWith("image/"));
  if (files.length) { e.preventDefault(); addFiles(files); }
});

// ------------------------------------------------------------------ the chat settings drawer
function openDrawer(open) {
  $("drawer").dataset.open = String(open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("scrim").hidden = !open;
  if ($("ms-trigger")) $("ms-trigger").setAttribute("aria-expanded", String(open));
  if (typeof syncModalBodyLock === "function") syncModalBodyLock();
  if (open) { loadDrawer(); loadShared(); loadMcp(); loadMainModels(); if (typeof syncPresetButtons === "function") syncPresetButtons(); }
}
const checked = (id) => $(id).getAttribute("aria-checked") === "true";
const segValue = (id) => { const b = [...$(id).children].find((x) => x.getAttribute("aria-checked") === "true"); return b ? b.dataset.v : null; };
function loadDrawer(s = settings) {
  syncThinkingUI();
  const curThink = thinkingForFamily(s.thinking);
  for (const b of $("s-thinking").children) b.setAttribute("aria-checked", String(b.dataset.v === curThink));
  $("s-temp").value = s.temperature; $("s-topp").value = s.top_p; $("s-topk").value = s.top_k;
  $("s-max").value = s.max; $("s-seed").value = s.seed;
  $("s-math").setAttribute("aria-checked", String(!!s.math));
  $("s-show").setAttribute("aria-checked", String(!!s.show));
  $("s-esp").setAttribute("aria-checked", String(s.esp !== false));
  $("esp-row").hidden = !projectionLoaded();
  $("s-mcp").setAttribute("aria-checked", String(s.mcp !== false));
  $("s-share").setAttribute("aria-checked", String(sharedOn));
  $("s-list").setAttribute("aria-checked", String(!!s.chatList));
  $("s-edit").setAttribute("aria-checked", String(!!s.chatEdit));
  for (const b of $("s-busy").children) b.setAttribute("aria-checked", String(b.dataset.v === (s.whileBusy || "wait")));
  outputs();
}
// "Use for other apps too": the server keeps these settings as every client's defaults (GET/POST /settings)
let sharedOn = false;
async function loadShared() {
  try {
    const r = await fetch("settings", {headers: headers()});
    if (r.ok) sharedOn = !!(await r.json()).shared;
  } catch (e) { /* an older server: the switch just stays off */ }
  $("s-share").setAttribute("aria-checked", String(sharedOn));
}
function sharedDefaults(s) {
  const fam = typeof health !== "undefined" && health ? health.family : null;
  const eff = fam === "hy4"
    ? (s.thinking === "none" || s.thinking === "no_think" || s.thinking === "off" ? "none"
       : (s.thinking === "max" || s.thinking === "xhigh") ? "max" : "high")
    : (s.thinking === "max" ? "high" : s.thinking);
  const d = {reasoning_effort: eff};
  if (!(+s.temperature > 0)) d.temperature = 0;
  else if (!samplingUntouched(s)) Object.assign(d, {temperature: +s.temperature, top_p: +s.top_p, top_k: +s.top_k});
  if (s.seed) d.seed = +s.seed;
  if (s.max) d.max_tokens = +s.max;
  if (projectionLoaded()) d.experimental_speed_projection = s.esp !== false;
  return d;
}
async function saveShared(on, s) {
  const r = await fetch("settings", {method: "POST", headers: headers(true),
                                      body: JSON.stringify({defaults: on ? sharedDefaults(s) : null})});
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  sharedOn = !!(await r.json()).shared;
}
// the engine was started with the experimental-speed-projection control vector (INFO cvec=...)
function projectionLoaded() {
  const c = lastMetrics && lastMetrics.engine ? lastMetrics.engine.cvec : 0;
  return !!c && c !== "0";
}
function outputs() {
  const t = +$("s-temp").value;
  $("o-temp").textContent = t === 0 ? tr("drawer.greedy", "0 · greedy") : t.toFixed(2);
  $("o-topp").textContent = (+$("s-topp").value).toFixed(2);
  $("o-topk").textContent = $("s-topk").value;
  const sel = segValue("s-thinking");
  $("o-thinking").textContent = sel ? {none: tr("drawer.thinkNone", "answers right away"), low: tr("drawer.thinkLow", "short"),
    medium: tr("drawer.thinkMedium", "medium"), high: tr("drawer.thinkHigh", "thorough (default)"),
    max: tr("drawer.thinkMax", "maximum")}[sel] : "";
  const busyMode = segValue("s-busy");
  $("o-busy").textContent = {wait: tr("drawer.busyWaitNote", "Send is off until the answer is done, as before."),
    queue: tr("drawer.busyQueueNote", "Your message waits and goes as soon as the answer is done."),
    interject: tr("drawer.busyInterjectNote", "The answer stops where it is (what is written stays) and your message goes at once. A tool that is running finishes first.")}[busyMode] || "";
  for (const id of ["s-topp", "s-topk"]) $(id).disabled = t === 0;
}
for (const b of $("s-thinking").children) b.onclick = () => { for (const x of $("s-thinking").children) x.setAttribute("aria-checked", String(x === b)); outputs(); };
for (const b of $("s-busy").children) b.onclick = () => { for (const x of $("s-busy").children) x.setAttribute("aria-checked", String(x === b)); outputs(); };
for (const id of ["s-temp", "s-topp", "s-topk"]) $(id).oninput = outputs;
for (const id of ["s-math", "s-show", "s-esp", "s-mcp", "s-share", "s-list", "s-edit"]) {
  $(id).onclick = () => $(id).setAttribute("aria-checked", String($(id).getAttribute("aria-checked") !== "true"));
}
$("s-reset").onclick = () => loadDrawer(DEFAULTS);
$("s-apply").onclick = async () => {
  const prev = settings;
  // the list and the edit controls change the messages on the screen: not while an answer is written or something is open
  const locked = !!busy || !!panel;
  settings = {thinking: segValue("s-thinking") || "high", temperature: +$("s-temp").value, top_p: +$("s-topp").value,
              top_k: +$("s-topk").value, max: $("s-max").value.trim(), seed: $("s-seed").value.trim(),
              math: checked("s-math"), show: checked("s-show"), esp: checked("s-esp"), mcp: checked("s-mcp"),
              chatList: locked ? !!prev.chatList : checked("s-list"), chatEdit: locked ? !!prev.chatEdit : checked("s-edit"),
              whileBusy: segValue("s-busy") || "wait"};
  store.set("sampling", settings);
  StrataMath.reset();                                  // math on or off: every answer is drawn again
  if (settings.chatList !== !!prev.chatList) await setChatList(settings.chatList, true);
  if (settings.chatEdit !== !!prev.chatEdit) { clearUndo(); syncActions(); }
  if (settings.whileBusy === "wait" && pending) releasePending();    // "wait" parks nothing: a waiting message goes back to the box
  setBusy(!!busy);
  for (const el of $("chat").querySelectorAll(".st-msg--assistant")) {
    const m = messages[+el.dataset.i];
    updateAssistant(el, m, !!busy && busy.msg === m);  // the element send() holds stays the same while an answer streams
  }
  const share = checked("s-share");
  openDrawer(false);
  if (share || sharedOn) {
    try {
      await saveShared(share, settings);
      toast("success", tr("drawer.saved", "Chat settings saved"), share ? tr("drawer.savedShared", "Other apps (omp, API clients) use these settings from their next request.")
                                                                         : tr("drawer.savedOwn", "Other apps use their own settings again."));
    } catch (e) {
      toast("error", tr("drawer.savedHere", "Saved here, but not for other apps"), e.message, 6000);
    }
    return;
  }
  toast("success", tr("drawer.saved", "Chat settings saved"), settings.temperature === 0 ? tr("drawer.savedGreedy", "Greedy: the same question gives the same answer.") : "");
};
$("sampling-btn").onclick = () => openDrawer(true);
$("drawer-close").onclick = () => openDrawer(false);
$("scrim").onclick = () => openDrawer(false);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("drawer").dataset.open === "true") openDrawer(false); });

// ------------------------------------------------------------------ language (serve/web/i18n.js)
// The user's own choice, kept in this browser: English until they pick another. /?lang=de shows one for this visit only.
const urlLang = new URLSearchParams(location.search).get("lang");
$("lang").innerHTML = StrataI18n.LANGUAGES.map(([code, name]) => `<option value="${esc(code)}">${esc(name)}</option>`).join("");
function showLanguage() {
  $("lang").value = StrataI18n.lang;
  renderEmptyChat();
  setSidebar(sidebarOpen, false);
  outputs();
  renderChat();
  setBusy(!!busy);
  if (lastMetrics) render(lastMetrics);
}
$("lang").onchange = async () => {
  store.set("lang", $("lang").value);
  await StrataI18n.setLanguage($("lang").value);
  showLanguage();
};

// ------------------------------------------------------------------ start
async function start() {
  await StrataI18n.setLanguage(urlLang || store.get("lang", "en"));
  $("lang").value = StrataI18n.lang;
  renderEmptyChat();
  initChats();
  if (settings.chatList) await setChatList(true, false);       // the saved-chats list is read before the first draw
  setBusy(false);
  renderChat();
  // /?q=... fills the question in and focuses the box; it is never sent from the address (#4221): any page can link here,
  // and a send would go out with the API key and the MCP tools saved in this browser. The person presses Send.
  const startQuestion = new URLSearchParams(location.search).get("q");
  if (startQuestion) {
    history.replaceState(null, "", location.pathname + location.hash);
    $("input").value = startQuestion;
    autosize();
  }
  loadHealth().then(() => { loadMcp(); loadMainModels(); });
  showTab(location.hash.slice(1) || "chat");
  if (startQuestion && tab === "chat") $("input").focus();
  poll();
  requestAnimationFrame(fitHeader);
}
start();

// ------------------------------------------------------------------ images (POST /v1/images/generations)
$("img-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const prompt = $("img-prompt").value.trim();
  if (!prompt) return;
  const body = {prompt, size: $("img-size").value, response_format: "b64_json"};
  if ($("img-seed").value !== "") body.seed = Number($("img-seed").value);
  imageBusy = true;
  $("img-go").disabled = true;
  paintLive();
  const t0 = performance.now();
  $("img-hint").textContent = tr("img.generatingSlow", "Generating\u2026 (a minute or more on a small GPU)");
  try {
    const r = await fetch("v1/images/generations", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    for (const d of j.data) {
      const fig = document.createElement("figure");
      const img = document.createElement("img");
      img.src = "data:image/png;base64," + d.b64_json;
      img.alt = prompt;
      const cap = document.createElement("figcaption");
      cap.textContent = `${j.size}, seed ${d.seed}, ${((performance.now() - t0) / 1000).toFixed(0)} s: ${prompt}`;
      fig.append(img, cap);
      $("img-results").prepend(fig);
    }
    $("img-hint").textContent = tr("img.done", "Done. Right-click an image to save it.");
  } catch (e) {
    $("img-hint").textContent = "";
    toast("error", tr("img.failed", "No image"), String(e.message || e), 8000);
  } finally {
    imageBusy = false;
    $("img-go").disabled = false;
    paintLive();
  }
};

// ------------------------------------------------------------------ Main model switcher (GET /api/models/main, POST /api/models/switch)
let mainModelsState = null;
let mainModelSwitchBusy = false;

function populateParallelSelect(parSel, noteEl, modelObj, preferredParallel) {
  if (!parSel) return 1;
  const pOpt = Boolean(modelObj?.parallel_optimized);
  const rawOpts = Array.isArray(modelObj?.parallel_options) && modelObj.parallel_options.length
    ? modelObj.parallel_options.map(Number).filter(n => Number.isFinite(n) && n >= 1)
    : (pOpt ? [1, 2, 3, 4, 5] : [Number(modelObj?.parallel) || 1]);
  const opts = rawOpts.length ? rawOpts : [1];
  const defVal = Number(preferredParallel) || Number(modelObj?.parallel) || opts[0] || 1;
  parSel.replaceChildren(...opts.map(n => new Option(n === 1 ? "1 (単発)" : `${n} 並列`, String(n))));
  parSel.value = String(opts.includes(defVal) ? defVal : opts[0]);
  parSel.disabled = mainModelSwitchBusy || !pOpt;
  parSel.title = pOpt ? "MoE 並列最適化対応 (1〜5)" : "このモデルは単発固定（未最適化）です";
  if (noteEl) {
    noteEl.textContent = pOpt ? "並列最適化対応" : "単発固定 (未最適化)";
  }
  return Number(parSel.value) || 1;
}

function renderMainModelsUI() {
  const st = mainModelsState;
  const models = Array.isArray(st?.models) ? st.models : [];
  const show = models.length > 0 && st?.can_switch;
  const card = $("main-model-card");
  const drawerField = $("drawer-model-field");
  if (card) card.hidden = !show;
  if (drawerField) drawerField.hidden = !show;
  if (!show) return;

  const activeId = st.active_model || models[0].id;
  const activeParallel = Number(st.active_parallel) || 1;
  for (const selId of ["main-model-select", "drawer-main-model"]) {
    const sel = $(selId);
    if (!sel) continue;
    const prev = sel.value;
    sel.replaceChildren(...models.map(m => new Option(m.label || m.model_name || m.id, m.id)));
    if (mainModelSwitchBusy && prev && models.some(m => m.id === prev)) {
      sel.value = prev;
    } else {
      sel.value = models.some(m => m.id === activeId) ? activeId : models[0].id;
    }
    sel.disabled = mainModelSwitchBusy;
  }
  const activeObj = models.find(m => m.id === activeId) || models[0];
  const pickedAbout = models.find(m => m.id === $("main-model-select")?.value) || activeObj;
  const pickedDrawer = models.find(m => m.id === $("drawer-main-model")?.value) || activeObj;
  populateParallelSelect(
    $("main-model-parallel"),
    $("main-model-parallel-note"),
    pickedAbout,
    pickedAbout.id === activeId ? activeParallel : pickedAbout.parallel,
  );
  populateParallelSelect(
    $("drawer-main-parallel"),
    $("drawer-main-parallel-note"),
    pickedDrawer,
    pickedDrawer.id === activeId ? activeParallel : pickedDrawer.parallel,
  );
  const parBadge = activeObj?.parallel_optimized || activeParallel > 1 ? ` (並列 ${activeParallel})` : "";
  if ($("main-model-current")) $("main-model-current").textContent = `現在: ${st.current_model_name || activeObj.model_name}${parBadge}`;
  if ($("main-model-desc")) $("main-model-desc").textContent = pickedAbout?.description || "";
  if ($("o-drawer-model")) $("o-drawer-model").textContent = `${st.current_model_name || activeObj.model_name}${parBadge}`;
  if ($("ms-trigger-name")) $("ms-trigger-name").textContent = st.current_model_name || activeObj.model_name || health?.model || "Model";
  syncMainModelButtons();
  syncEvalParallelSelect();
  if (typeof syncSimpleModelCards === "function") syncSimpleModelCards();
}

function _canApplyModelChoice(selEl, parEl) {
  const st = mainModelsState;
  const activeId = st?.active_model;
  const activeParallel = Number(st?.active_parallel) || 1;
  const targetId = selEl?.value;
  if (mainModelSwitchBusy || !targetId) return false;
  if (targetId !== activeId) return true;
  const mObj = st?.models?.find(m => m.id === targetId);
  if (!mObj?.parallel_optimized || !parEl) return false;
  const pickedParallel = Number(parEl.value) || activeParallel;
  return pickedParallel !== activeParallel;
}

function syncMainModelButtons() {
  const aboutSel = $("main-model-select");
  const aboutPar = $("main-model-parallel");
  const aboutBtn = $("main-model-switch");
  if (aboutBtn && aboutSel) {
    aboutBtn.disabled = !_canApplyModelChoice(aboutSel, aboutPar);
    aboutBtn.textContent = mainModelSwitchBusy ? "切替中…" : "モデルを切り替え";
  }
  const drawerSel = $("drawer-main-model");
  const drawerPar = $("drawer-main-parallel");
  const drawerBtn = $("drawer-main-model-switch");
  if (drawerBtn && drawerSel) {
    drawerBtn.disabled = !_canApplyModelChoice(drawerSel, drawerPar);
    drawerBtn.textContent = mainModelSwitchBusy ? "切替中…" : "切替";
  }
}

async function loadMainModels() {
  try {
    const r = await fetch("api/models/main", {headers: headers()});
    if (!r.ok) return;
    mainModelsState = await r.json();
    renderMainModelsUI();
  } catch (e) { /* ignore */ }
}

async function switchMainModel(targetId, targetParallel) {
  if (mainModelSwitchBusy || !targetId) return;
  const mObj = mainModelsState?.models?.find(m => m.id === targetId);
  const pOpt = Boolean(mObj?.parallel_optimized);
  const sendParallel = pOpt ? (Number(targetParallel) || Number(mObj?.parallel) || 1) : null;
  mainModelSwitchBusy = true;
  const setMsg = (txt) => {
    if ($("main-model-msg")) $("main-model-msg").textContent = txt;
    if ($("drawer-main-model-msg")) $("drawer-main-model-msg").textContent = txt;
  };
  const label = mObj?.label || targetId;
  const parTxt = sendParallel ? ` (${sendParallel}並列)` : "";
  setMsg(`${label}${parTxt} へ切替中（VRAM 解放 → モデル起動）…`);
  syncMainModelButtons();
  try {
    const payload = sendParallel ? {id: targetId, parallel: sendParallel} : {id: targetId};
    const r = await fetch("api/models/switch", {
      method: "POST",
      headers: headers(true),
      body: JSON.stringify(payload),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok || j.ok === false) throw new Error(j.error?.message || j.error || `HTTP ${r.status}`);
    mainModelsState = j;
    const ap = Number(j.active_parallel) || 1;
    setMsg(`切り替え完了: ${j.current_model_name || label}${pOpt ? ` (並列 ${ap})` : ""}`);
    toast("success", "メインモデルを切り替えました", `${j.current_model_name || label}${pOpt ? ` (並列 ${ap})` : ""}`, 4500);
    await loadHealth();
    await poll();
    renderMainModelsUI();
    await loadConfig();
    if (tab === "eval") await pollEvalStatus();
  } catch (e) {
    const msg = String(e.message || e);
    setMsg(`切替失敗: ${msg}`);
    toast("error", "モデルの切り替えに失敗しました", msg, 6000);
    await loadMainModels();
  } finally {
    mainModelSwitchBusy = false;
    syncMainModelButtons();
  }
}

if ($("main-model-select")) {
  $("main-model-select").onchange = () => {
    const picked = mainModelsState?.models?.find(m => m.id === $("main-model-select").value);
    if ($("main-model-desc")) $("main-model-desc").textContent = picked?.description || "";
    populateParallelSelect(
      $("main-model-parallel"),
      $("main-model-parallel-note"),
      picked,
      picked?.id === mainModelsState?.active_model ? mainModelsState?.active_parallel : picked?.parallel,
    );
    syncMainModelButtons();
  };
}
if ($("main-model-parallel")) {
  $("main-model-parallel").onchange = () => syncMainModelButtons();
}
if ($("main-model-switch")) {
  $("main-model-switch").onclick = () => switchMainModel($("main-model-select")?.value, $("main-model-parallel")?.value);
}
if ($("drawer-main-model")) {
  $("drawer-main-model").onchange = () => {
    const picked = mainModelsState?.models?.find(m => m.id === $("drawer-main-model").value);
    populateParallelSelect(
      $("drawer-main-parallel"),
      $("drawer-main-parallel-note"),
      picked,
      picked?.id === mainModelsState?.active_model ? mainModelsState?.active_parallel : picked?.parallel,
    );
    syncMainModelButtons();
  };
}
if ($("drawer-main-parallel")) {
  $("drawer-main-parallel").onchange = () => syncMainModelButtons();
}
if ($("drawer-main-model-switch")) {
  $("drawer-main-model-switch").onclick = () => switchMainModel($("drawer-main-model")?.value, $("drawer-main-parallel")?.value);
}

// --- Eval (Main-model benchmark) ---
const EVAL_SET_MAX = 1024 * 1024;
let evalSetBusy = false;
let activeEvalSet = null;
let evalQuestions = [];
let evalMutation = false;
let evalHistoryStamp = null;

function setEvalNotice(message = "", error = false) {
  const note = $("eval-set-note");
  note.textContent = message;
  note.hidden = !message;
  note.dataset.error = String(error);
}
async function selectEvalSet(id) {
  const {question_set, questions} = await evalRequest("api/eval/questions?preset=" + encodeURIComponent(id));
  activeEvalSet = question_set;
  evalQuestions = questions;
  $("eval-question-set").value = id;
  closeEvalModal();
  syncEvalControls();
  renderEvalQuestions(lastEvalStatus);
}
async function refreshEvalSets(preferred) {
  const {presets} = await evalRequest("api/eval/presets");
  const picker = $("eval-question-set");
  const id = presets.some(p => p.id === preferred) ? preferred : "builtin";
  picker.replaceChildren(...presets.map(p => new Option(p.builtin ? p.name : `${p.name} (${p.count}問)`, p.id)));
  await selectEvalSet(id);
}
function saveEvalFile(contents, name, mime) {
  const url = URL.createObjectURL(new Blob([contents], {type: mime}));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function saveEvalJson(data, name) {
  saveEvalFile(JSON.stringify(data, null, 2) + "\n", name, "application/json;charset=utf-8");
}
async function initEvalGenerator() {
  const area = $("eval-generator-text");
  const copy = $("eval-generator-copy");
  const download = $("eval-generator-download");
  const note = $("eval-generator-note");
  const status = (message, error = false) => {
    note.textContent = message;
    note.hidden = !message;
    note.dataset.error = String(error);
  };
  try {
    const {prompt} = await evalRequest("api/eval/presets/generator");
    if (typeof prompt !== "string" || !prompt) throw new Error("生成プロンプトが見つかりません。");
    area.value = prompt;
    copy.disabled = download.disabled = false;
    status("");
  } catch(e) {
    status(String(e.message || e), true);
    return;
  }
  copy.onclick = async () => {
    if (window.isSecureContext && navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(area.value);
        status("プロンプトをコピーしました。");
        return;
      } catch {}
    }
    area.focus();
    area.select();
    area.setSelectionRange(0, area.value.length);
    let copied = false;
    try { copied = document.execCommand("copy"); } catch {}
    if (copied) {
      copy.focus();
      status("プロンプトをコピーしました。");
    } else {
      status("テキストを選択しました。Ctrl+C（Macは⌘C）でコピーできます。", true);
    }
  };
  download.onclick = () => saveEvalFile(area.value, "strata-question-generation-prompt.txt", "text/plain;charset=utf-8");
}
async function editEvalSet(work) {
  if (evalSetBusy) return;
  evalSetBusy = true;
  syncEvalControls();
  renderEvalQuestions(lastEvalStatus);
  try { await work(); }
  catch (e) {
    setEvalNotice(String(e.message || e), true);
    if (activeEvalSet) $("eval-question-set").value = activeEvalSet.id;
  } finally {
    evalSetBusy = false;
    syncEvalControls();
    renderEvalQuestions(lastEvalStatus);
  }
}

async function evalRequest(path, body) {
  const r = await fetch(path, body === undefined ? {headers: headers()} : {
    method: "POST", headers: headers(true), body: JSON.stringify(body)
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok || j.ok === false) throw new Error(j.error?.message || j.error || j.message || "HTTP " + r.status);
  return j;
}
function evalNotice(message = "", error = false) {
  const note = $("eval-adapter-note");
  note.textContent = message;
  note.hidden = !message;
  note.dataset.error = String(error);
}
function showEvalError(e) { evalNotice(String(e.message || e), true); }

function selectedEvalCategories() {
  const box = $("eval-cat-checks");
  if (!box) return null;
  const checked = [...box.querySelectorAll('input[type="checkbox"]:checked')].map(el => el.value);
  return checked;
}

function syncEvalParallelSelect() {
  const field = $("eval-parallel-field");
  const sel = $("eval-parallel");
  if (!field || !sel) return;
  const st = mainModelsState;
  const activeObj = st?.models?.find(m => m.id === st.active_model) || null;
  const pOpt = Boolean(activeObj?.parallel_optimized);
  const rawOpts = Array.isArray(activeObj?.parallel_options) && activeObj.parallel_options.length
    ? activeObj.parallel_options.map(Number).filter(n => Number.isFinite(n) && n >= 1)
    : (pOpt ? [1, 2, 3, 4, 5] : [Number(st?.active_parallel || activeObj?.parallel || 1)]);
  const opts = [...new Set(rawOpts)].sort((a, b) => a - b);
  const show = pOpt || opts.length > 1;
  field.hidden = !show;
  if (!show) return;
  const prev = Number(sel.value);
  const activePar = Number(st?.active_parallel || activeObj?.parallel || opts[0] || 1);
  sel.replaceChildren(...opts.map(n => new Option(n === 1 ? "1 (単発)" : `${n} 並列`, String(n))));
  if (Number.isFinite(prev) && opts.includes(prev)) {
    sel.value = String(prev);
  } else {
    sel.value = String(opts.includes(activePar) ? activePar : opts[0]);
  }
}

function getEvalRunOptions() {
  const cats = selectedEvalCategories();
  const effort = $("eval-effort") ? $("eval-effort").value : "default";
  const unlimited = !!($("eval-unlimited") && $("eval-unlimited").checked);
  const mtRaw = $("eval-max-tokens") ? Number($("eval-max-tokens").value) : 2048;
  const max_tokens = unlimited ? 0 : (Number.isFinite(mtRaw) && mtRaw >= 128 ? Math.round(mtRaw) : 2048);
  const opts = { unlimited, max_tokens };
  const parField = $("eval-parallel-field");
  const parSel = $("eval-parallel");
  if (parField && !parField.hidden && parSel) {
    const pVal = Number(parSel.value);
    if (Number.isFinite(pVal) && pVal >= 1) opts.parallel_slots = pVal;
  }
  if (effort && effort !== "default") opts.reasoning_effort = effort;
  if (cats && cats.length > 0 && cats.length < 5) opts.categories = cats;
  return opts;
}

function syncEvalControls() {
  syncEvalParallelSelect();
  const busy = !!lastEvalStatus?.running;
  const cats = selectedEvalCategories();
  const noCat = cats !== null && cats.length === 0;
  const unlimited = !!($("eval-unlimited") && $("eval-unlimited").checked);
  $("eval-run-btn").disabled = busy || evalSetBusy || mainModelSwitchBusy || !activeEvalSet || noCat;
  if (cats && activeEvalSet && evalQuestions.length) {
    const cnt = evalQuestions.filter(q => cats.includes(q.category)).length;
    $("eval-run-btn").textContent = cnt ? `ベンチマークを実行 (${cnt}問)` : "カテゴリを選択してください";
  }
  if ($("eval-parallel")) $("eval-parallel").disabled = busy || mainModelSwitchBusy;
  if ($("eval-effort")) $("eval-effort").disabled = busy;
  if ($("eval-unlimited")) $("eval-unlimited").disabled = busy;
  if ($("eval-max-tokens")) $("eval-max-tokens").disabled = busy || unlimited;
  if ($("eval-cat-checks")) {
    for (const el of $("eval-cat-checks").querySelectorAll('input[type="checkbox"]')) el.disabled = busy;
  }
  $("eval-question-set").disabled = evalSetBusy;
  $("eval-set-file").disabled = evalSetBusy;
  $("eval-set-delete").hidden = !activeEvalSet || activeEvalSet.builtin;
  $("eval-set-delete").disabled = evalSetBusy || (busy && lastEvalStatus.question_set?.id === activeEvalSet?.id);
  if ($("eval-history-clear")) $("eval-history-clear").disabled = busy;
  $("eval-stop-btn").hidden = !busy;
}

async function startEval(extra, suffix) {
  if (evalMutation || evalSetBusy || mainModelSwitchBusy || !activeEvalSet || lastEvalStatus?.running) return;
  evalMutation = true;
  try {
    const modelName = lastEvalStatus?.model || health?.model || "model";
    const opts = getEvalRunOptions();
    const isSingle = Array.isArray(extra?.question_ids) && extra.question_ids.length > 0;
    const parTag = opts.parallel_slots && opts.parallel_slots > 1 ? `-p${opts.parallel_slots}` : "";
    const payload = {
      ...opts,
      ...extra,
      label: modelName + suffix + parTag + (opts.unlimited ? "-unlim" : "") + (opts.reasoning_effort ? "-" + opts.reasoning_effort : ""),
      preset_id: activeEvalSet.id,
      parallel_slots: opts.parallel_slots || "all",
    };
    if (isSingle) delete payload.categories;
    if (lastEvalStatus) {
      const latest = (lastEvalStatus.history || []).findLast(h =>
        (h.question_set?.id || "builtin") === activeEvalSet.id && (!h.model_name || h.model_name === modelName)
      );
      const keepRows = isSingle && latest?.results?.length ? latest.results : [];
      lastEvalStatus = { ...lastEvalStatus, running: true, question_set: activeEvalSet, current_results: keepRows };
      renderEvalQuestions(lastEvalStatus);
    }
    await evalRequest("api/eval/run", payload);
    evalNotice();
    await pollEvalStatus();
  } catch (e) {
    await pollEvalStatus();
    showEvalError(e);
  } finally { evalMutation = false; }
}
let evalPollTimer = null;
let evalInited = false;

async function initEvalTab() {
  if (!evalInited) {
    evalInited = true;
    $("eval-generator").addEventListener("toggle", () => {
      if ($("eval-generator").open && !$("eval-generator-text").value) void initEvalGenerator();
    });
    $("eval-question-set").onchange = (e) => {
      const id = e.currentTarget.value;
      return editEvalSet(async () => { setEvalNotice(); await selectEvalSet(id); });
    };
    $("eval-set-file").onchange = (e) => {
      const input = e.currentTarget;
      const file = input.files[0];
      input.value = "";
      if (!file) return;
      return editEvalSet(async () => {
        if (!file.size || file.size > EVAL_SET_MAX) throw new Error("1 MiB以下のJSONを選んでください。");
        let body;
        try { body = JSON.parse(await file.text()); }
        catch { throw new Error("JSONを読み取れません。テンプレートと形式を確認してください。"); }
        const {preset} = await evalRequest("api/eval/presets", body);
        await refreshEvalSets(preset.id);
        setEvalNotice(`「${preset.name}」を追加しました（${preset.count}問）。`);
      });
    };
    $("eval-set-delete").onclick = async () => {
      const set = activeEvalSet;
      if (!set || set.builtin) return;
      const ok = await strataConfirm({
        title: "問題セットを削除",
        message: `「${set.name}」を問題セットから削除しますか？ テストレポートは残ります。`,
        okLabel: "削除する",
        danger: true
      });
      if (!ok) return;
      return editEvalSet(async () => {
        await evalRequest("api/eval/presets/delete", {id: set.id});
        await refreshEvalSets("builtin");
        setEvalNotice(`「${set.name}」を削除しました。`);
      });
    };
    $("eval-set-template").onclick = async () => {
      try { saveEvalJson(await evalRequest("api/eval/presets/template"), "strata-question-set-template.json"); }
      catch(e) { setEvalNotice(String(e.message || e), true); }
    };
    if ($("eval-unlimited")) $("eval-unlimited").onchange = () => syncEvalControls();
    if ($("eval-cat-checks")) $("eval-cat-checks").onchange = () => syncEvalControls();
    $("eval-run-btn").onclick = () => {
      const cats = selectedEvalCategories();
      const cnt = cats ? evalQuestions.filter(q => cats.includes(q.category)).length : evalQuestions.length;
      return startEval({}, "-" + cnt + "q");
    };
    $("eval-stop-btn").onclick = async () => {
      try { await evalRequest("api/eval/cancel", {}); await pollEvalStatus(); }
      catch(e) { showEvalError(e); }
    };
    if ($("eval-history-clear")) $("eval-history-clear").onclick = async () => {
      try {
        await evalRequest("api/eval/clear", {});
        evalHistoryStamp = null;
        evalNotice("テストレポートをクリアしました。");
        await pollEvalStatus();
      } catch(e) { showEvalError(e); }
    };
    await editEvalSet(() => refreshEvalSets(activeEvalSet?.id));
  } else {
    await editEvalSet(() => refreshEvalSets(activeEvalSet?.id));
  }
  await pollEvalStatus();
  if (!evalPollTimer) evalPollTimer = setInterval(() => { if (tab === "eval") pollEvalStatus(); }, 2000);
}

let lastEvalStatus = null;
function renderEvalModelBadge(modelName) {
  const badge = $("eval-model-badge");
  if (!badge) return;
  const name = modelName || health?.model || "–";
  badge.textContent = `メインモデル: ${name}`;
  badge.title = name;
}
async function pollEvalStatus() {
  try {
    const r = await fetch("api/eval/status", { headers: headers() });
    if (!r.ok) return;
    const st = await r.json();
    lastEvalStatus = st;
    renderEvalModelBadge(st.model);
    syncEvalControls();
    if (st.error) showEvalError(new Error(st.error));
    const prog = st.progress || {};
    const showProg = st.running || (prog.total > 0 && (st.current_results || []).length > 0);
    $("eval-progress").hidden = !showProg;
    if (showProg) {
      const done = prog.done || 0, tot = prog.total || 1;
      const curRows = st.current_results || [];
      const curScore = curRows.reduce((a, x) => a + (x.score || 0), 0);
      const curMax = curRows.reduce((a, x) => a + (x.max_score || 2), 0);
      const pctScore = curMax > 0 ? Math.round(1000 * curScore / curMax) / 10 : 0;
      $("eval-prog-text").textContent = st.running
        ? `実行中 [${prog.label}]: ${done}/${tot} 問 (現在: ${prog.current_id || "…"})`
        : `${st.error ? "失敗" : done < tot ? "停止" : "完了"} [${prog.label}]: ${done}/${tot} 問`;
      $("eval-prog-score").textContent = `${curScore} / ${curMax} 点 (${pctScore}%)`;
      $("eval-prog-fill").style.width = `${Math.round(100 * done / tot)}%`;
      // Live benchmark status dashboard (integrates live /metrics telemetry + recent question outcomes)
      const lm = lastMetrics || {};
      const lv = lm.live || {};
      const hw = lm.hardware || {};
      const req0 = (lm.requests || [])[0];
      if ($("ek-state")) {
        const phaseMap = { reading: "Prefill読込中", generating: "生成中", thinking: "思考中", idle: "待機中" };
        const stTxt = st.running
          ? `${phaseMap[lv.phase || lv.state] || lv.state || "実行中"} · ${prog.current_id || "…"}`
          : (st.error ? "エラー終了" : done < tot ? "キャンセル" : "完了");
        $("ek-state").textContent = stTxt;
      }
      if ($("ek-speed")) {
        const liveTps = lv.tok_s != null && st.running ? `${fmt(lv.tok_s, 1)} t/s` : null;
        const totOut = curRows.reduce((a, x) => a + (x.completion_tokens || 0), 0);
        const totSec = curRows.reduce((a, x) => a + (x.elapsed_s || 0), 0);
        const avgTps = totSec > 0 && totOut > 0 ? `${fmt(totOut / totSec, 1)} t/s` : "–";
        $("ek-speed").textContent = liveTps ? `現在 ${liveTps} · 平均 ${avgTps}` : `平均 ${avgTps}`;
      }
      if ($("ek-elapsed")) {
        const elS = prog.started_at ? Math.max(0, Date.now() / 1000 - prog.started_at) : curRows.reduce((a, x) => a + (x.elapsed_s || 0), 0);
        const mm = Math.floor(elS / 60), ss = Math.floor(elS % 60);
        const limTxt = prog.unlimited ? "無制限" : (prog.max_tokens ? `${prog.max_tokens}tok` : "既定");
        const effTxt = prog.reasoning_effort && prog.reasoning_effort !== "default" ? ` · ${prog.reasoning_effort}` : "";
        $("ek-elapsed").textContent = `${mm}m ${String(ss).padStart(2, "0")}s · ${limTxt}${effTxt}`;
      }
      if ($("ek-hw")) {
        const gpuTxt = hw.gpu_util != null ? `GPU ${fmt(hw.gpu_util)}%` : "GPU –";
        const hitTxt = req0 && req0.hit_rate != null ? ` · Exp ${fmt(req0.hit_rate * 100, 1)}%` : "";
        $("ek-hw").textContent = `${gpuTxt}${hitTxt}`;
      }
      if ($("eval-live-log")) {
        const recent = curRows.slice(-6).reverse();
        $("eval-live-log").innerHTML = recent.map((x) => {
          const ok = x.score === (x.max_score || 2);
          const part = !ok && x.score > 0;
          const bcls = ok ? "eval-log-pass" : part ? "eval-log-part" : "eval-log-fail";
          const tps = x.elapsed_s > 0 && x.completion_tokens ? `${fmt(x.completion_tokens / x.elapsed_s, 1)} t/s` : "–";
          return `<div class="eval-log-row"><span class="eval-log-badge ${bcls}">${x.score}/${x.max_score || 2}</span>` +
            `<span class="eval-log-id">${esc(x.id)}</span><span class="eval-log-meta">${fmt(x.completion_tokens || 0)}tok · ${tps} · ${fmt(x.elapsed_s || 0, 1)}s</span>` +
            `<span class="eval-log-reason">${esc((x.reason || "").slice(0, 90))}</span></div>`;
        }).join("");
      }
    }
    renderEvalHistory(st.history || []);
    renderEvalQuestions(st);
  } catch (e) { /* ignore */ }
}

function downloadEvalReport(report) {
  if (!Array.isArray(report?.results) || !report.results.length) return;
  const label = String(report.label || "benchmark").replace(/[^A-Za-z0-9_-]+/g, "-").slice(0,50);
  const date = new Date(Number(report.timestamp) * 1000);
  const stamp = (Number.isFinite(date.getTime()) ? date : new Date()).toISOString().replace(/[:.]/g, "-");
  saveEvalJson(report, "strata-eval-" + label + "-" + stamp + ".json");
}

function renderEvalHistory(hist) {
  const stamp = JSON.stringify(hist.map(h => [h.timestamp, h.label, h.model_name, h.results?.length, h.total_score, h.total_elapsed_s]));
  if (stamp === evalHistoryStamp) return;
  evalHistoryStamp = stamp;
  $("eval-history-card").hidden = !hist.length;
  const latest = hist.findLast(h => Array.isArray(h.results) && h.results.length);
  const latestBtn = $("eval-download-latest");
  latestBtn.disabled = !latest;
  latestBtn.onclick = () => downloadEvalReport(latest);
  const tb = $("eval-history-table").querySelector("tbody");
  const labels = ["ラベル", "モデル", "総合点", "数学", "知識", "Agent", "長文", "コード", "速度", "時間"];
  tb.replaceChildren(...hist.slice().reverse().map(h => {
    const tr = document.createElement("tr");
    const catMap = Object.fromEntries((h.categories || []).map(c => [c.id, `${c.score}/${c.max_score}`]));
    const modelTxt = h.model_name || health?.model || "–";
    const cells = [
      h.question_set ? `${h.question_set.name} · ${h.label}` : h.label, modelTxt, `${h.total_score}/${h.max_score} (${h.pct}%)`,
      catMap.math || "–", catMap.knowledge || "–", catMap.agent || "–",
      catMap.long_context || "–", catMap.code || "–",
      `${h.avg_tok_s} tok/s`, `${h.total_elapsed_s}s`
    ];
    cells.forEach((c, idx) => {
      const td = document.createElement("td");
      td.textContent = c;
      td.dataset.label = labels[idx];
      if (idx === 1) td.className = "eval-report-settings";
      if (idx === 2) td.className = "eval-hist-total";
      tr.append(td);
    });
    const td = document.createElement("td");
    td.dataset.label = "レポート";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "eval-mini-btn eval-report-download";
    button.textContent = "JSON";
    button.setAttribute("aria-label", (h.label || "ベンチマーク") + " のJSONをダウンロード");
    button.disabled = !Array.isArray(h.results) || !h.results.length;
    button.onclick = () => downloadEvalReport(h);
    td.append(button);
    tr.append(td);
    return tr;
  }));
}

let evalModalQuestion = null;

function _makeCopyCodeBlock(label, text, tone) {
  const wrap = document.createElement("div");
  wrap.className = "st-code" + (tone ? ` eval-code--${tone}` : "");
  const head = document.createElement("div");
  head.className = "st-code__head";
  const span = document.createElement("span");
  span.textContent = label;
  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "eval-copy-btn";
  copyBtn.textContent = "コピー";
  copyBtn.onclick = async () => {
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.textContent = "コピー済み";
      setTimeout(() => { copyBtn.textContent = "コピー"; }, 1400);
    } catch (e) {
      copyBtn.textContent = "失敗";
      setTimeout(() => { copyBtn.textContent = "コピー"; }, 1400);
    }
  };
  head.append(span, copyBtn);
  const pre = document.createElement("pre");
  pre.textContent = text;
  wrap.append(head, pre);
  return wrap;
}

function _makeCollapsible(summaryText, contentNode, openByDefault = false) {
  const det = document.createElement("details");
  det.className = "st-collapse eval-modal__collapse";
  if (openByDefault) det.open = true;
  const sum = document.createElement("summary");
  sum.textContent = summaryText;
  const body = document.createElement("div");
  body.className = "st-collapse__body";
  body.append(contentNode);
  det.append(sum, body);
  return det;
}

function openEvalModal(q, r) {
  evalModalQuestion = q;
  const modal = $("eval-modal");
  const tags = $("eval-modal-tags");
  const title = $("eval-modal-title");
  const summary = $("eval-modal-summary");
  const body = $("eval-modal-body");

  tags.replaceChildren();
  for (const [txt, cls] of [
    [q.id, "eval-tag eval-tag--id"],
    [q.category, "eval-tag"],
    [q.difficulty, "eval-tag"],
  ]) {
    const sp = document.createElement("span");
    sp.className = cls;
    sp.textContent = txt;
    tags.append(sp);
  }
  title.textContent = q.title;

  const tone = r.score === r.max_score ? "pass" : r.score > 0 ? "part" : "fail";
  const tokS = r.elapsed_s > 0 && r.completion_tokens ? `${(r.completion_tokens / r.elapsed_s).toFixed(1)} tok/s` : "";
  summary.replaceChildren();
  const pill = document.createElement("span");
  pill.className = `eval-modal__score eval-modal__score--${tone}`;
  pill.textContent = `${r.score} / ${r.max_score}`;
  const reasonEl = document.createElement("span");
  reasonEl.className = "eval-modal__reason";
  reasonEl.textContent = r.reason || "";
  const metaEl = document.createElement("div");
  metaEl.className = "eval-modal__meta";
  const metaParts = [`${r.elapsed_s}s`];
  if (r.prompt_tokens || r.completion_tokens) metaParts.push(`${r.prompt_tokens || 0} → ${r.completion_tokens || 0} tok`);
  if (tokS) metaParts.push(tokS);
  metaEl.textContent = metaParts.join(" · ");
  summary.append(pill, reasonEl, metaEl);

  body.replaceChildren();

  // 1. Test error / traceback / stdout / expected / tool calls
  if (r.test_stderr || r.error) {
    const sec = document.createElement("div");
    sec.className = "eval-modal__sec";
    const h = document.createElement("div");
    h.className = "eval-modal__sec-title";
    h.textContent = "エラー / テスト失敗詳細";
    sec.append(h, _makeCopyCodeBlock("stderr / traceback", r.test_stderr || r.error, "error"));
    body.append(sec);
  }
  if (r.test_stdout) {
    const sec = document.createElement("div");
    sec.className = "eval-modal__sec";
    const h = document.createElement("div");
    h.className = "eval-modal__sec-title";
    h.textContent = "テスト標準出力 (stdout)";
    sec.append(h, _makeCopyCodeBlock("stdout", r.test_stdout));
    body.append(sec);
  }
  if (r.expected !== undefined && r.expected !== null && r.expected !== "") {
    const sec = document.createElement("div");
    sec.className = "eval-modal__sec";
    const box = document.createElement("div");
    box.className = "eval-expected-box";
    box.textContent = `期待値: ${r.expected}`;
    sec.append(box);
    body.append(sec);
  }
  if (Array.isArray(r.tool_calls) && r.tool_calls.length) {
    const sec = document.createElement("div");
    sec.className = "eval-modal__sec";
    const h = document.createElement("div");
    h.className = "eval-modal__sec-title";
    h.textContent = `ツール呼び出し履歴 (${r.tool_calls.length}回)`;
    const list = document.createElement("div");
    list.className = "eval-tools-list";
    for (const tc of r.tool_calls) {
      const item = document.createElement("div");
      item.className = "eval-tool-item";
      const nm = document.createElement("div");
      nm.className = "eval-tool-item__name";
      nm.textContent = `${tc.tool}(${JSON.stringify(tc.args || {})})`;
      const rs = document.createElement("pre");
      rs.className = "eval-tool-item__res";
      rs.textContent = String(tc.result || "");
      item.append(nm, rs);
      list.append(item);
    }
    sec.append(h, list);
    body.append(sec);
  }

  // 2. Extracted Python code (for code_exec)
  if (r.extracted_code) {
    const sec = document.createElement("div");
    sec.className = "eval-modal__sec";
    const h = document.createElement("div");
    h.className = "eval-modal__sec-title";
    h.textContent = "生成されたコード (抽出済み Python)";
    sec.append(h, _makeCopyCodeBlock("python", r.extracted_code));
    body.append(sec);
  }

  // 3. Full model output
  const fullOut = r.output_text || r.output_preview || "(出力なし)";
  if (r.extracted_code) {
    body.append(_makeCollapsible("モデル生出力 (全文を表示)", _makeCopyCodeBlock("raw output", fullOut), false));
  } else {
    const sec = document.createElement("div");
    sec.className = "eval-modal__sec";
    const h = document.createElement("div");
    h.className = "eval-modal__sec-title";
    h.textContent = "モデル出力";
    sec.append(h, _makeCopyCodeBlock("output", fullOut));
    body.append(sec);
  }

  // 4. Test assertions (collapsible)
  if (r.test_code) {
    body.append(_makeCollapsible("実行されたテストコード (assert一覧)", _makeCopyCodeBlock("tests.py", r.test_code), false));
  }

  // 5. Prompt (collapsible)
  if (r.prompt) {
    const pPre = document.createElement("pre");
    pPre.className = "eval-prompt-pre";
    pPre.textContent = r.prompt;
    body.append(_makeCollapsible("問題文 (Prompt)", pPre, false));
  }

  $("eval-modal-rerun").disabled = !!(lastEvalStatus && lastEvalStatus.running);
  modal.hidden = false;
  if (typeof syncModalBodyLock === "function") syncModalBodyLock();
  $("eval-modal-close").focus();
}

function closeEvalModal() {
  $("eval-modal").hidden = true;
  evalModalQuestion = null;
  if (typeof syncModalBodyLock === "function") syncModalBodyLock();
}

$("eval-modal-close").onclick = closeEvalModal;
$("eval-modal-done").onclick = closeEvalModal;
$("eval-modal").onclick = (e) => { if (e.target === $("eval-modal")) closeEvalModal(); };
$("eval-modal-rerun").onclick = async () => {
  if (!evalModalQuestion) return;
  const q = evalModalQuestion;
  closeEvalModal();
  await startEval({question_ids: [q.id]}, "-" + q.id);
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("eval-modal").hidden) closeEvalModal();
});

function renderEvalQuestions(st) {
  const filtered = evalQuestions;
  $("eval-q-count").textContent = `${filtered.length}問 / 各2点・1問ずつテスト可能`;
  const id = activeEvalSet?.id;
  const curModel = st?.model || health?.model || "";
  const latest = (st?.history || []).findLast(h =>
    (h.question_set?.id || "builtin") === id && (!curModel || !h.model_name || h.model_name === curModel)
  );
  const here = (st?.question_set?.id || "builtin") === id;
  const rows = here && (st?.running || st?.current_results?.length) ? st.current_results : latest?.results;
  const resMap = new Map((rows || []).map(r => [r.id, r]));
  const tb = $("eval-q-table").querySelector("tbody");
  tb.replaceChildren(...filtered.map(q => {
    const tr = document.createElement("tr");
    const r = resMap.get(q.id);
    const tdId = document.createElement("td"); tdId.className = "eval-td-id"; tdId.textContent = q.id;
    const tdCat = document.createElement("td"); tdCat.className = "eval-td-cat"; tdCat.textContent = q.category;
    const tdTitle = document.createElement("td"); tdTitle.className = "eval-td-title"; tdTitle.textContent = q.title;
    const tdDiff = document.createElement("td"); tdDiff.className = "eval-td-diff"; tdDiff.textContent = q.difficulty;
    const tdRes = document.createElement("td"); tdRes.className = "eval-td-res";
    if (r) {
      const tone = r.score === r.max_score ? "pass" : r.score > 0 ? "part" : "fail";
      const rbtn = document.createElement("button");
      rbtn.type = "button";
      rbtn.className = `eval-res-btn eval-res-btn--${tone}`;
      rbtn.textContent = `${r.score}/${r.max_score} (${r.reason})`;
      rbtn.title = "クリックしてコード・出力・エラー詳細を表示";
      rbtn.onclick = () => openEvalModal(q, r);
      tdRes.append(rbtn);
    } else {
      const sp = document.createElement("span");
      sp.className = "muted";
      sp.textContent = "–";
      tdRes.append(sp);
    }
    const tdTime = document.createElement("td"); tdTime.className = "eval-td-time"; tdTime.textContent = r ? `${r.elapsed_s}s` : "–";
    const tdAct = document.createElement("td"); tdAct.className = "eval-td-act";
    const btn = document.createElement("button");
    btn.className = "eval-mini-btn";
    btn.type = "button";
    btn.textContent = "1問テスト";
    btn.disabled = evalSetBusy || mainModelSwitchBusy || !!st?.running;
    btn.onclick = () => startEval({question_ids: [q.id]}, "-" + q.id);
    tdAct.append(btn);
    tr.append(tdId, tdCat, tdTitle, tdDiff, tdRes, tdTime, tdAct);
    return tr;
  }));
}


// ============================================================================
// W23-07: Multi-Device Navigation, Unified Modal/Bottom-Sheet Manager,
//         Simple 1-Tap Preset & Model Switcher, Command Palette (Cmd/Ctrl+K),
//         and W23-08 StrataModelSwitcher Integration Hook
// ============================================================================

function syncModalBodyLock() {
  const anyOpen =
    ($("drawer") && $("drawer").dataset.open === "true") ||
    ($("cmd-modal") && !$("cmd-modal").hidden) ||
    ($("eval-modal") && !$("eval-modal").hidden) ||
    ($("confirm-modal") && !$("confirm-modal").hidden) ||
    ($("mobile-more-sheet") && !$("mobile-more-sheet").hidden);
  document.body.classList.toggle("st-modal-lock", !!anyOpen);
}

// ---- Unified Async Confirm Modal (replaces blocking window.confirm) ----
let _confirmResolver = null;
let _confirmPrevFocus = null;
function _closeConfirm(result) {
  const modal = $("confirm-modal");
  if (!modal || modal.hidden) return;
  modal.hidden = true;
  syncModalBodyLock();
  const resolve = _confirmResolver;
  _confirmResolver = null;
  const prev = _confirmPrevFocus;
  _confirmPrevFocus = null;
  if (prev && typeof prev.focus === "function") { try { prev.focus(); } catch (e) {} }
  if (resolve) resolve(!!result);
}
function strataConfirm(opts = {}) {
  const modal = $("confirm-modal");
  if (!modal) return Promise.resolve(window.confirm(opts.message || ""));
  if (_confirmResolver) _closeConfirm(false);
  _confirmPrevFocus = document.activeElement;
  $("confirm-title").textContent = opts.title || "確認";
  $("confirm-message").textContent = opts.message || "";
  const okBtn = $("confirm-ok");
  const cancelBtn = $("confirm-cancel");
  okBtn.textContent = opts.okLabel || "OK";
  cancelBtn.textContent = opts.cancelLabel || "キャンセル";
  okBtn.classList.toggle("st-btn--danger", !!opts.danger);
  okBtn.classList.toggle("st-btn--primary", !opts.danger);
  modal.hidden = false;
  syncModalBodyLock();
  okBtn.focus();
  return new Promise((resolve) => { _confirmResolver = resolve; });
}
if ($("confirm-ok")) $("confirm-ok").onclick = () => _closeConfirm(true);
if ($("confirm-cancel")) $("confirm-cancel").onclick = () => _closeConfirm(false);
if ($("confirm-close")) $("confirm-close").onclick = () => _closeConfirm(false);
if ($("confirm-modal")) $("confirm-modal").onclick = (e) => { if (e.target === $("confirm-modal")) _closeConfirm(false); };

// ---- Simple 1-Tap Operation Mode Presets (W23-08 compatible) ----
const SIMPLE_PRESETS = {
  fast:     { label: "高速",       thinking: "none",   show: false, temperature: DEFAULTS.temperature },
  balanced: { label: "標準",       thinking: "medium", show: true,  temperature: DEFAULTS.temperature },
  deep:     { label: "じっくり",   thinking: "high",   show: true,  temperature: DEFAULTS.temperature },
  exact:    { label: "厳密・再現", thinking: "low",    show: true,  temperature: 0 },
};

function detectActivePreset(s = settings) {
  if (!s) return "balanced";
  if (+s.temperature === 0) return "exact";
  const th = thinkingForFamily(s.thinking);
  if (th === "none") return "fast";
  if (th === "high" || th === "max") return "deep";
  return "balanced";
}

function syncPresetButtons() {
  const active = detectActivePreset(settings);
  const meta = SIMPLE_PRESETS[active] || SIMPLE_PRESETS.balanced;
  for (const btn of document.querySelectorAll("#ms-preset-group .st-preset-btn")) {
    const on = btn.dataset.preset === active;
    btn.setAttribute("aria-pressed", String(on));
    btn.classList.toggle("is-active", on);
  }
  if ($("ms-preset-active-label")) $("ms-preset-active-label").textContent = meta.label;
  if ($("ms-trigger-preset")) $("ms-trigger-preset").textContent = meta.label;
}

function applySimplePreset(presetKey, announce = true) {
  const p = SIMPLE_PRESETS[presetKey];
  if (!p) return;
  const fam = health && health.family;
  let thinking = p.thinking;
  if (fam === "hy4") {
    thinking = presetKey === "fast" ? "none" : (presetKey === "deep" ? "max" : "high");
  } else if (fam === "inkling2" && presetKey === "balanced") {
    thinking = "low";
  }
  settings = Object.assign({}, settings, {
    thinking,
    show: p.show,
    temperature: p.temperature,
    top_p: DEFAULTS.top_p,
    top_k: DEFAULTS.top_k,
  });
  store.set("sampling", settings);
  loadDrawer(settings);
  syncPresetButtons();
  window.dispatchEvent(new CustomEvent("strata:preset-changed", {detail: {preset: presetKey, settings}}));
  window.dispatchEvent(new CustomEvent("strata:settings-changed", {detail: {settings}}));
  if (announce) toast("success", `モードを「${p.label}」に切替`, "次のメッセージから即座に反映されます。", 2600);
}

for (const btn of document.querySelectorAll("#ms-preset-group .st-preset-btn")) {
  btn.onclick = () => applySimplePreset(btn.dataset.preset, true);
}

// ---- Simple 1-Tap Visual Model Cards (About + Drawer) ----
function syncSimpleModelCards() {
  const st = mainModelsState;
  const models = st && Array.isArray(st.models) ? st.models : [];
  const activeId = st?.active_model;
  const activeParallel = Number(st?.active_parallel) || 1;
  const aboutSel = $("main-model-select");
  const aboutPar = $("main-model-parallel");
  const selectedId = aboutSel?.value || activeId;

  const cardsHost = $("main-model-cards");
  if (cardsHost) {
    cardsHost.replaceChildren(...models.map((m) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "st-model-card" + (m.id === selectedId ? " is-selected" : "") + (m.id === activeId ? " is-active" : "");
      btn.dataset.testid = `ms-model-card-${m.id}`;
      btn.setAttribute("aria-pressed", String(m.id === selectedId));
      const top = document.createElement("div");
      top.className = "st-model-card__top";
      const name = document.createElement("span");
      name.className = "st-model-card__name";
      name.textContent = m.label || m.model_name || m.id;
      top.append(name);
      if (m.id === activeId) {
        const badge = document.createElement("span");
        badge.className = "st-badge st-badge--ok";
        badge.textContent = "稼働中";
        top.append(badge);
      }
      const desc = document.createElement("span");
      desc.className = "st-model-card__desc";
      desc.textContent = m.description || m.model_name || "";
      btn.append(top, desc);
      btn.onclick = () => {
        if (aboutSel) {
          aboutSel.value = m.id;
          aboutSel.dispatchEvent(new Event("change"));
        }
        syncSimpleModelCards();
      };
      return btn;
    }));
  }

  // Parallel pills for currently selected model
  const pillsHost = $("main-model-parallel-pills");
  if (pillsHost && aboutPar) {
    const picked = models.find(m => m.id === selectedId);
    const opts = [...aboutPar.options];
    if (picked?.parallel_optimized && opts.length > 1) {
      pillsHost.hidden = false;
      const lbl = document.createElement("span");
      lbl.className = "muted small";
      lbl.textContent = "並列数:";
      pillsHost.replaceChildren(lbl, ...opts.map((o) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "ms-parallel-pill" + (o.value === aboutPar.value ? " is-active" : "");
        b.dataset.testid = `ms-parallel-${o.value}`;
        b.textContent = o.textContent;
        b.onclick = () => {
          aboutPar.value = o.value;
          aboutPar.dispatchEvent(new Event("change"));
          syncSimpleModelCards();
        };
        return b;
      }));
    } else {
      pillsHost.hidden = true;
    }
  }

  // Compact 1-tap cards inside Settings Drawer
  const drawerCards = $("drawer-model-cards");
  const drawerSel = $("drawer-main-model");
  if (drawerCards && drawerSel && models.length) {
    drawerCards.replaceChildren(...models.map((m) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "st-model-card" + (m.id === drawerSel.value ? " is-selected" : "") + (m.id === activeId ? " is-active" : "");
      btn.innerHTML = `<div class="st-model-card__top"><span class="st-model-card__name">${esc(m.label || m.model_name || m.id)}</span>${m.id === activeId ? '<span class="st-badge st-badge--ok">稼働中</span>' : ""}</div>`;
      btn.onclick = () => {
        drawerSel.value = m.id;
        drawerSel.dispatchEvent(new Event("change"));
        syncSimpleModelCards();
      };
      return btn;
    }));
  }

  if ($("ms-trigger-name") && st?.current_model_name) {
    $("ms-trigger-name").textContent = st.current_model_name + (activeParallel > 1 ? ` ×${activeParallel}` : "");
  }
}

// ---- Header Model Trigger & Tablet Rail Settings Button ----
if ($("ms-trigger")) {
  $("ms-trigger").onclick = () => openDrawer($("drawer").dataset.open !== "true");
}
if ($("rail-settings-btn")) {
  $("rail-settings-btn").onclick = () => openDrawer(true);
}

// ---- Mobile "More" Bottom Sheet ----
function openMoreSheet(open) {
  const sheet = $("mobile-more-sheet");
  if (!sheet) return;
  sheet.hidden = !open;
  if (open) {
    const unloadSrc = $("unload-btn");
    if ($("more-action-unload-label") && unloadSrc) {
      $("more-action-unload-label").textContent = unloadSrc.textContent || "Unload / Load";
    }
    if ($("more-action-unload") && unloadSrc) $("more-action-unload").disabled = unloadSrc.disabled;
    if ($("more-action-kv") && $("kv-reset-btn")) $("more-action-kv").disabled = $("kv-reset-btn").disabled;
  }
  syncModalBodyLock();
}
if ($("dock-more-btn")) $("dock-more-btn").onclick = () => openMoreSheet(true);
if ($("mobile-more-close")) $("mobile-more-close").onclick = () => openMoreSheet(false);
if ($("mobile-more-sheet")) $("mobile-more-sheet").onclick = (e) => { if (e.target === $("mobile-more-sheet")) openMoreSheet(false); };
if ($("more-action-settings")) $("more-action-settings").onclick = () => { openMoreSheet(false); openDrawer(true); };
if ($("more-action-cmd")) $("more-action-cmd").onclick = () => { openMoreSheet(false); openCmdModal(true); };
if ($("more-action-kv")) $("more-action-kv").onclick = () => { openMoreSheet(false); if ($("kv-reset-btn")) $("kv-reset-btn").click(); };
if ($("more-action-unload")) $("more-action-unload").onclick = () => { openMoreSheet(false); if ($("unload-btn")) $("unload-btn").click(); };
if ($("more-action-theme")) $("more-action-theme").onclick = () => { openMoreSheet(false); flipTheme(); };
for (const b of document.querySelectorAll("#mobile-more-sheet [data-tab]")) {
  b.onclick = () => { openMoreSheet(false); showTab(b.dataset.tab); };
}

// ---- Quick Command & Model Switcher Palette (Cmd/Ctrl+K) ----
let _cmdItems = [];
let _cmdIndex = 0;

function _buildCommandList() {
  const items = [
    { group: "移動", title: "チャット (Chat)", sub: "Shortcut: 1", run: () => showTab("chat") },
    { group: "移動", title: "モニター (Monitor)", sub: "Shortcut: 2", run: () => showTab("monitor") },
    { group: "移動", title: "ベンチマーク (Eval)", sub: "Shortcut: 3", run: () => showTab("eval") },
    { group: "移動", title: "設定・概要 (About)", sub: "Shortcut: 4", run: () => showTab("about") },
  ];
  if ($("tab-btn-images") && !$("tab-btn-images").hidden) {
    items.push({ group: "移動", title: "画像生成 (Images)", sub: "タブ移動", run: () => showTab("images") });
  }
  if ($("tab-btn-experts") && !$("tab-btn-experts").hidden) {
    items.push({ group: "移動", title: "Experts マップ", sub: "タブ移動", run: () => showTab("experts") });
  }
  items.push(
    { group: "動作モード（1タップ）", title: "⚡ 高速モード", sub: "思考OFF・即答重視", run: () => applySimplePreset("fast", true) },
    { group: "動作モード（1タップ）", title: "✨ 標準モード", sub: "速度と精度のバランス", run: () => applySimplePreset("balanced", true) },
    { group: "動作モード（1タップ）", title: "🧠 じっくり思考モード", sub: "難問・設計向け", run: () => applySimplePreset("deep", true) },
    { group: "動作モード（1タップ）", title: "🎯 厳密・再現モード", sub: "Temperature 0", run: () => applySimplePreset("exact", true) },
  );
  const models = mainModelsState?.models || [];
  for (const m of models) {
    const active = m.id === mainModelsState?.active_model;
    items.push({
      group: "モデル切替",
      title: `${m.label || m.model_name || m.id}${active ? " (稼働中)" : ""}`,
      sub: m.description || m.model_name || "",
      run: () => { if (!active) switchMainModel(m.id, m.parallel); else toast("info", "すでに稼働中です", m.label || m.id, 2000); },
    });
  }
  items.push(
    { group: "クイック操作", title: "チャット＆モデル設定を開く", sub: "詳細設定・切替", run: () => openDrawer(true) },
    { group: "クイック操作", title: "新しいチャットを開始", sub: "New chat", run: () => { showTab("chat"); if ($("new-btn")) $("new-btn").click(); } },
    { group: "クイック操作", title: "ライト / ダークテーマ切替", sub: "Appearance", run: () => flipTheme() },
    { group: "クイック操作", title: "KVキャッシュをリセット", sub: "KV Reset", run: () => { if ($("kv-reset-btn") && !$("kv-reset-btn").disabled) $("kv-reset-btn").click(); } },
  );
  return items;
}

function _renderCmdList(query = "") {
  const list = $("cmd-list");
  if (!list) return;
  const q = query.trim().toLowerCase();
  const all = _buildCommandList();
  _cmdItems = q ? all.filter(it => (it.title + " " + it.sub + " " + it.group).toLowerCase().includes(q)) : all;
  _cmdIndex = Math.min(_cmdIndex, Math.max(0, _cmdItems.length - 1));
  const nodes = [];
  let lastGroup = null;
  _cmdItems.forEach((it, idx) => {
    if (it.group !== lastGroup) {
      lastGroup = it.group;
      const g = document.createElement("div");
      g.className = "cmd-group-label";
      g.textContent = it.group;
      nodes.push(g);
    }
    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "option";
    btn.className = "cmd-item" + (idx === _cmdIndex ? " is-focused" : "");
    btn.setAttribute("aria-selected", String(idx === _cmdIndex));
    btn.innerHTML = `<span>${esc(it.title)}</span><span class="cmd-item__sub">${esc(it.sub)}</span>`;
    btn.onclick = () => { openCmdModal(false); it.run(); };
    nodes.push(btn);
  });
  if (!nodes.length) {
    const empty = document.createElement("div");
    empty.className = "muted small";
    empty.style.padding = "16px";
    empty.textContent = "一致するコマンドがありません";
    nodes.push(empty);
  }
  list.replaceChildren(...nodes);
}

function openCmdModal(open) {
  const modal = $("cmd-modal");
  if (!modal) return;
  modal.hidden = !open;
  syncModalBodyLock();
  if (open) {
    _cmdIndex = 0;
    if ($("cmd-search")) $("cmd-search").value = "";
    _renderCmdList("");
    if ($("cmd-search")) $("cmd-search").focus();
  }
}
if ($("cmd-palette-btn")) $("cmd-palette-btn").onclick = () => openCmdModal(true);
if ($("cmd-close")) $("cmd-close").onclick = () => openCmdModal(false);
if ($("cmd-modal")) $("cmd-modal").onclick = (e) => { if (e.target === $("cmd-modal")) openCmdModal(false); };
if ($("cmd-search")) {
  $("cmd-search").oninput = () => { _cmdIndex = 0; _renderCmdList($("cmd-search").value); };
  $("cmd-search").onkeydown = (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); _cmdIndex = Math.min(_cmdItems.length - 1, _cmdIndex + 1); _renderCmdList($("cmd-search").value); }
    else if (e.key === "ArrowUp") { e.preventDefault(); _cmdIndex = Math.max(0, _cmdIndex - 1); _renderCmdList($("cmd-search").value); }
    else if (e.key === "Enter" && _cmdItems[_cmdIndex]) { e.preventDefault(); const it = _cmdItems[_cmdIndex]; openCmdModal(false); it.run(); }
  };
}

// ---- Global Keyboard Shortcuts (PC / Windows / macOS) ----
document.addEventListener("keydown", (e) => {
  if (e.isComposing) return;
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    openCmdModal($("cmd-modal").hidden);
    return;
  }
  if (e.key === "Escape") {
    if ($("confirm-modal") && !$("confirm-modal").hidden) { _closeConfirm(false); return; }
    if ($("cmd-modal") && !$("cmd-modal").hidden) { openCmdModal(false); return; }
    if ($("mobile-more-sheet") && !$("mobile-more-sheet").hidden) { openMoreSheet(false); return; }
    if ($("eval-modal") && !$("eval-modal").hidden) { closeEvalModal(); return; }
    if ($("drawer") && $("drawer").dataset.open === "true") { openDrawer(false); return; }
    return;
  }
  const tag = (document.activeElement && document.activeElement.tagName) || "";
  const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (document.activeElement && document.activeElement.isContentEditable);
  const modalOpen = document.body.classList.contains("st-modal-lock");
  if (!typing && !modalOpen && !e.metaKey && !e.ctrlKey && !e.altKey) {
    const keyTabs = { "1": "chat", "2": "monitor", "3": "eval", "4": "about" };
    if (keyTabs[e.key]) {
      e.preventDefault();
      showTab(keyTabs[e.key]);
    }
  }
});

// ---- Initial Preset Sync + W23-08 Auto-Mount Hook + Public StrataUI API ----
syncPresetButtons();

if (window.StrataModelSwitcher && typeof window.StrataModelSwitcher.mount === "function" && $("ms-trigger-host")) {
  try {
    $("ms-trigger-host").innerHTML = "";
    window.strataModelSwitcher = window.StrataModelSwitcher.mount({
      triggerHost: $("ms-trigger-host"),
      panelHost: $("ms-panel-host") || document.body,
      apiBase: "",
      headersFn: headers,
      onSettingsChange: (payload) => {
        const s = (payload && payload.settings) ? payload.settings : (payload || {});
        settings = Object.assign({}, settings, s);
        if (payload && payload.chatPayloadPatch) {
          window.__strataChatPayloadPatch = payload.chatPayloadPatch;
        }
        store.set("sampling", settings);
        loadDrawer(settings);
        syncPresetButtons();
      },
      onModelSwitched: () => { loadHealth(); loadMainModels(); if (typeof loadConfig === "function") loadConfig(); }
    });
  } catch (err) {
    console.warn("StrataModelSwitcher mount skipped:", err);
  }
}

window.StrataUI = {
  openDrawer,
  openCmdModal,
  openMoreSheet,
  confirm: strataConfirm,
  toast,
  showTab,
  applyPreset: applySimplePreset,
  getState: () => ({
    tab,
    preset: detectActivePreset(settings),
    theme: document.documentElement.dataset.theme,
    model: health?.model || mainModelsState?.current_model_name || "",
  }),
};
