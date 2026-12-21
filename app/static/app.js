const $ = (id) => document.getElementById(id);
const MAX_BYTES = 20 * 1024 * 1024;
const TESTS = ["guncel", "whatsapp", "reddit"];
const REVEAL_MS = 1000;
const calm = matchMedia("(prefers-reduced-motion: reduce)");

const items = [];
let current = null;
let swapTimer = 0;
let server = { state: "loading" };
let chain = Promise.resolve();

async function pollStatus() {
  try {
    server = await (await fetch("/api/status")).json();
  } catch {
    server = { state: "offline" };
  }
  renderStatus();
  if (server.state === "ready") renderAccuracy();
  else if (server.state !== "error") setTimeout(pollStatus, 1500);
}

function renderStatus() {
  $("status").dataset.state = server.state;
  $("status").textContent = { loading: t("loading"), offline: t("offline"), error: t("load_failed", server.error) }[server.state] ?? "";
}

function renderAccuracy() {
  const tests = server.metrics.tests;
  $("tests").replaceChildren(...TESTS.filter((k) => tests[k]).map((k) => {
    const m = tests[k], row = document.createElement("div");
    const caught = Math.round(m.caught * 100);
    const add = (tag, text, cls) => {
      const el = document.createElement(tag);
      el.textContent = text;
      if (cls) el.className = cls;
      row.append(el);
      return el;
    };
    add("h3", t(`t_${k}`));
    add("p", t("percent", caught), "big");
    add("p", t("caught"));
    add("div", "", "bar").style.setProperty("--w", `${caught}%`);
    add("p", t("false_alarm", Math.round(m.false_alarm * 100), m.n), "small");
    return row;
  }));
  $("accuracy").hidden = false;
}

function waitReady() {
  return new Promise((resolve, reject) => {
    const check = () => {
      if (server.state === "ready") resolve();
      else if (server.state === "error") reject(new Error("no_model"));
      else setTimeout(check, 300);
    };
    check();
  });
}

function addFiles(files) {
  let first = null;
  for (const file of files) {
    const item = { file, name: file.name || t("pasted"), url: URL.createObjectURL(file) };
    items.unshift(item);
    first ??= item;
    if (!file.type.startsWith("image/")) item.error = "not_image";
    else if (file.size > MAX_BYTES) item.error = "too_large";
    else chain = chain.then(() => analyze(item));
  }
  if (first) show(first);
}

async function analyze(item) {
  if (item.removed) return;
  try {
    await waitReady();
    const body = new FormData();
    body.append("file", item.file);
    const res = await fetch("/api/predict", { method: "POST", body });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(TEXTS.tr[data.detail] ? data.detail : "unexpected");
    item.result = data;
  } catch (e) {
    item.error = e instanceof TypeError ? "no_server" : e.message;
  }
  if (item === current) show(item); else renderHistory();
}

function goHome() {
  current = null;
  stopScan();
  document.body.dataset.mode = "home";
  $("empty").hidden = false;
  for (const id of ["figure", "pending", "result", "error"]) $(id).hidden = true;
  field.set("idle");
  renderHistory();
}

function show(item) {
  current = item;
  stopScan();
  document.body.dataset.mode = "work";
  $("empty").hidden = true;
  $("figure").hidden = Boolean(item.error) && !item.file.type.startsWith("image/");
  if ($("photo").src !== item.url) $("photo").src = item.url;
  $("photo").alt = item.name;
  $("pending").hidden = Boolean(item.result || item.error);
  $("result").hidden = !item.result;
  $("error").hidden = !item.error;
  $("heat").classList.remove("on");
  if (item.error) $("errorText").textContent = t(item.error);
  if (item.result) renderResult(item);
  else {
    field.set(item.error ? "idle" : "busy");
    if (!item.error) scanWaiting();
  }
  renderHistory();
}

// Tarama katmanı: beklerken gezinen bir şerit, sonuç gelince modelin gerçek bölge skorları.
let scanFrame = 0;

function stopScan() {
  cancelAnimationFrame(scanFrame);
  $("scan").getContext("2d").clearRect(0, 0, 640, 640);
}

function scanWaiting() {
  const ctx = $("scan").getContext("2d"), n = 16, c = 640 / n;
  const step = (t) => {
    ctx.clearRect(0, 0, 640, 640);
    const front = calm.matches ? n / 2 : ((t / 1100) % 1.3) * n;
    ctx.fillStyle = "#fff";
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const d = front - x - ((y * 7) % 5) * .35;
      if (d < 0 || d > 4) continue;
      ctx.globalAlpha = .5 * (1 - d / 4);
      ctx.fillRect(x * c + 2, y * c + 2, c - 4, c - 4);
    }
    ctx.globalAlpha = 1;
    if (!calm.matches) scanFrame = requestAnimationFrame(step);
  };
  scanFrame = requestAnimationFrame(step);
}

function reveal(item, score, withHeat) {
  const ctx = $("scan").getContext("2d");
  const grid = item.result.heatmap, h = grid.length, w = grid[0].length, cw = 640 / w, ch = 640 / h;
  const start = performance.now();
  $("result").classList.add("counting");
  field.set("busy");
  const step = (now) => {
    const t = Math.max(0, Math.min(1, (now - start) / REVEAL_MS));
    const eased = 1 - (1 - t) ** 3;
    ctx.clearRect(0, 0, 640, 640);
    if (withHeat) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const age = t * 1.6 - x / w - ((y * 7) % 5) * .03;
      if (age < 0) continue;
      const v = grid[y][x], fade = Math.max(0, 1 - age / .6), flash = Math.max(0, 1 - age / .12);
      ctx.globalAlpha = Math.max(Math.min(.8, Math.abs(v)) * fade, flash * .55);
      ctx.fillStyle = flash > .4 ? "#fff" : v > 0 ? "rgb(225,60,30)" : "rgb(20,150,120)";
      ctx.fillRect(x * cw + 2, y * ch + 2, cw - 4, ch - 4);
    }
    ctx.globalAlpha = 1;
    setScore(score * eased);
    if (t < 1) scanFrame = requestAnimationFrame(step);
    else settle(item, score, true);
  };
  scanFrame = requestAnimationFrame(step);
}

function setScore(value) {
  $("number").textContent = Math.round(value);
  $("marker").style.left = `${value}%`;
}

function settle(item, score, burst) {
  stopScan();
  item.seen = true;
  setScore(score);
  $("result").classList.remove("counting");
  field.set(item.result.verdict);
  if (burst) {
    const box = $("photo").getBoundingClientRect();
    field.burst(box.left + box.width / 2, box.top + box.height / 2);
  }
  syncHeat(item);
}

function syncHeat(item) {
  const on = Boolean(item?.result) && item.result.verdict !== "notphoto" && $("heatToggle").checked;
  $("heat").classList.toggle("on", on);
  $("legend").hidden = !on;
}

function renderResult(item) {
  const r = item.result;
  const score = Math.round(r.score * 100);
  $("result").dataset.v = r.verdict;
  $("filename").textContent = item.name;
  $("verdict").textContent = t(`v_${r.verdict}`);
  $("scale").style.setProperty("--lo", `${r.thresholds[0] * 100}%`);
  $("scale").style.setProperty("--hi", `${r.thresholds[1] * 100}%`);
  $("scale").setAttribute("aria-label", t("score_label", score));
  const usable = r.verdict !== "notphoto";
  $("score").hidden = $("scale").hidden = $("heatRow").hidden = !usable;
  $("explain").textContent = t(`e_${r.verdict}`);
  $("findings").replaceChildren(...r.findings.map((f) => {
    const li = document.createElement("li");
    li.textContent = t(`f_${f.code}`, f.value);
    if (f.strong) li.className = "strong";
    return li;
  }));
  $("details").replaceChildren(...Object.entries({
    [t("size")]: `${r.width} × ${r.height}`, [t("format")]: r.format, [t("time")]: `${r.elapsed_ms} ms`,
  }).flatMap(([k, v]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = k; dd.textContent = v;
    return [dt, dd];
  }));
  drawHeat(r.heatmap);
  $("legend").hidden = true;
  if (item.seen || calm.matches) settle(item, score, false);
  else reveal(item, score, usable);
}

function drawHeat(grid) {
  const h = grid.length, w = grid[0].length;
  const small = document.createElement("canvas");
  small.width = w; small.height = h;
  const ctx = small.getContext("2d");
  const img = ctx.createImageData(w, h);
  grid.flat().forEach((v, i) => {
    img.data.set([...(v > 0 ? [225, 60, 30] : [20, 150, 120]), Math.min(255, Math.abs(v) * 255)], i * 4);
  });
  ctx.putImageData(img, 0, 0);
  const c = $("heat");
  c.width = w * 40; c.height = h * 40;
  const out = c.getContext("2d");
  out.imageSmoothingQuality = "high";
  out.drawImage(small, 0, 0, c.width, c.height);
}

function renderHistory() {
  $("sheet").hidden = items.length === 0;
  $("history").replaceChildren(...items.map((item) => {
    const li = document.createElement("li"), b = document.createElement("button");
    const img = document.createElement("img"), span = document.createElement("span");
    b.type = "button";
    b.setAttribute("aria-current", item === current);
    b.title = item.name;
    img.src = item.url; img.alt = item.name;
    if (item.result) b.dataset.v = item.result.verdict;
    if (item.error) span.textContent = t("failed_short");
    else if (!item.result) span.textContent = t("pending");
    else span.textContent = item.result.verdict === "notphoto" ? t("notphoto") : `${t(item.result.verdict)} ${Math.round(item.result.score * 100)}`;
    b.append(img, span);
    b.onclick = () => show(item);
    li.append(b);
    return li;
  }));
}

$("file").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };
for (const id of ["pick", "again", "retry"]) $(id).onclick = () => $("file").click();
$("heatToggle").onchange = () => { if (current?.seen) syncHeat(current); };
$("home").onclick = goHome;
$("clear").onclick = () => {
  for (const i of items) { i.removed = true; URL.revokeObjectURL(i.url); }
  items.length = 0;
  goHome();
};

function remember(key, value) {
  try { localStorage[key] = value; } catch { /* depolama kapalıysa tercih yalnızca bu sayfada geçerli olur */ }
}

function syncTheme() {
  $("theme").setAttribute("aria-checked", document.documentElement.dataset.theme === "dark");
}
$("theme").onclick = () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  remember("theme", next);
  syncTheme();
  field.recolor();
};
for (const b of document.querySelectorAll("[data-lang]")) b.onclick = () => {
  if (b.dataset.lang === lang) return;
  lang = b.dataset.lang;
  remember("lang", lang);
  markLang();
  // Eski yazılar solar, metin değişir, yenileri belirir. Hızlı art arda tıklamada yalnızca sonuncusu işlenir.
  document.body.classList.add("swapping");
  clearTimeout(swapTimer);
  swapTimer = setTimeout(() => {
    translatePage();
    renderStatus();
    if (server.metrics) renderAccuracy();
    if (current) show(current); else renderHistory();
    document.body.classList.remove("swapping");
  }, calm.matches ? 0 : 160);
};
translatePage();
renderStatus();
syncTheme();

// Dosya sayfanın neresine bırakılırsa bırakılsın yakalanır.
addEventListener("dragover", (e) => { e.preventDefault(); $("stage").classList.add("over"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("stage").classList.remove("over"); });
addEventListener("drop", (e) => { e.preventDefault(); $("stage").classList.remove("over"); addFiles(e.dataTransfer.files); });
addEventListener("paste", (e) => { if (e.clipboardData.files.length) addFiles(e.clipboardData.files); });

pollStatus();
