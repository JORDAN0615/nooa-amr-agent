// NOOA AMR Agent UI：相機、YOLO／DINO 框、對話、agent 執行過程。後端是 frontend/server.py（WebSocket /ws）。
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

const S = {
  ws: null, cfg: null, cams: {},              // id → {root, live, src_w, src_h, frames:[]}
  active: new Map(),                          // 正在跑的 tool：step → tool 名稱
  yolo: null, yoloHoldUntil: 0,
  dino: null, dinoHoldUntil: 0,               // {t, tool, image, width, height, candidates, chosen, img(Image)}
  steps: new Map(), thinking: null, busy: false,
};

// ── 連線 ─────────────────────────────────────────────────────────
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  S.ws = ws;
  ws.onopen = () => setPill("#conn", "已連線", "ok");
  ws.onclose = () => { setPill("#conn", "斷線，重新連線中…", "bad"); setTimeout(connect, 1500); };
  ws.onmessage = (ev) => { try { handle(JSON.parse(ev.data)); } catch (e) { console.error(e); } };
}
function send(obj) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(obj)); }
function setPill(sel, text, cls) { const p = $(sel); p.textContent = text; p.className = "pill" + (cls ? " " + cls : "") + (p.classList.contains("mono") ? " mono" : ""); }

// ── 訊息 ─────────────────────────────────────────────────────────
function handle(m) {
  switch (m.type) {
    case "hello": return onHello(m);
    case "frame": return onFrame(m);
    case "yolo": S.yolo = m; return;
    case "dino": return onDino(m);
    case "agent": return onAgent(m);
    case "user": return addMsg("user", m.text);
    case "result": return onResult(m);
    case "busy": return addMsg("sys", m.text);
    case "log": return onLog(m);
    case "robot": return onRobot(m);
  }
}

function onHello(m) {
  S.cfg = m.config;
  $("#dry").classList.toggle("hidden", !S.cfg.dry_run);
  const cams = S.cfg.cameras;
  S.cams = {};
  const main = $("#cam-front");
  main.id = "cam-" + cams[0].id;
  $(".cam-name", main).textContent = cams[0].name;
  S.cams[cams[0].id] = mkCam(main, cams[0]);
  const row = $("#side-row"); row.innerHTML = "";
  for (const c of cams.slice(1)) {
    const box = el("div", "cam");
    box.innerHTML = `<div class="cam-head"><span class="cam-name"></span><span class="badges"></span></div>
      <div class="cam-body"><img class="live" alt=""><canvas class="overlay"></canvas><div class="nosignal"></div></div>`;
    $(".cam-name", box).textContent = c.name;
    $(".nosignal", box).textContent = c.enabled ? "等待影像…" : "未啟用（frontend/config.yaml 打開）";
    row.appendChild(box);
    S.cams[c.id] = mkCam(box, c);
  }
  $("#messages").innerHTML = ""; $("#timeline").innerHTML = ""; S.steps.clear(); S.active.clear();
  for (const h of m.history || []) handle(h);
}
function mkCam(root, c) {
  return { root, conf: c, live: $("img.live", root), frozen: $("img.frozen", root), canvas: $("canvas.overlay", root),
           pip: $(".pip", root), nosig: $(".nosignal", root), src_w: 1920, src_h: 1200, times: [] };
}

function onFrame(m) {
  const c = S.cams[m.cam]; if (!c) return;
  c.live.src = "data:image/jpeg;base64," + m.jpeg;
  c.src_w = m.src_w; c.src_h = m.src_h;
  c.nosig.classList.add("hidden");
  c.times.push(performance.now()); c.times = c.times.filter(t => performance.now() - t < 2000);
  const f = document.getElementById("fps-" + m.cam);
  if (f) f.textContent = `${(c.times.length / 2).toFixed(1)} fps・延遲 ${Math.max(0, (Date.now() / 1000 - m.t)).toFixed(1)} s`;
}

function onDino(m) {
  const tool = [...S.active.values()].find(t => S.cfg.dino_tools.includes(t)) || "look_for";
  const img = new Image();
  img.src = m.image;
  S.dino = { ...m, tool, img, shownAt: Date.now() / 1000 };
  S.dinoHoldUntil = Date.now() / 1000 + 600;    // 由 tool_end 改成真正的結束時間
  addDinoThumb(m);
}

function onAgent(m) {
  const tl = $("#timeline");
  if (m.kind === "turn_start") {
    tl.appendChild(el("div", "turn-head", `▶ ${m.request}`));
  } else if (m.kind === "thinking") {
    clearThinking();
    S.thinking = el("div", "step"); S.thinking.innerHTML = `<span class="spinner"></span> <span class="stepno">第 ${m.step} 步：模型思考中…</span>`;
    tl.appendChild(S.thinking);
  } else if (m.kind === "tool_start") {
    clearThinking();
    S.active.set(m.step, m.tool);
    const card = el("div", "step running");
    card.innerHTML = `<div class="step-top"><span class="stepno">第 ${m.step} 步</span><span class="tool"></span>
      <span class="args"></span><span class="secs"></span></div><div class="reason"></div>`;
    $(".tool", card).textContent = m.tool; if (m.moving) $(".tool", card).classList.add("moving");
    $(".args", card).textContent = fmtArgs(m.args);
    $(".secs", card).innerHTML = `想了 ${m.decide_s} s・執行中 <span class="spinner"></span>`;
    $(".reason", card).textContent = m.reason;
    tl.appendChild(card); S.steps.set(m.step, card);
  } else if (m.kind === "tool_end") {
    S.active.delete(m.step);
    const now = Date.now() / 1000, hold = S.cfg.overlay_hold_s;
    if (S.cfg.yolo_tools.includes(m.tool)) S.yoloHoldUntil = now + hold;
    if (S.cfg.dino_tools.includes(m.tool) && S.dino) S.dinoHoldUntil = now + hold;
    const card = S.steps.get(m.step); if (!card) return;
    card.classList.remove("running"); if (!m.ok) card.classList.add("err");
    $(".secs", card).textContent = `執行 ${m.seconds} s`;
    const r = el("div", "result " + (m.ok ? "ok" : "err"), m.result); card.appendChild(r);
    if (m.images && m.images.length) {
      const th = el("div", "thumbs");
      for (const u of m.images) { const i = el("img"); i.src = u; i.onclick = () => zoom(u); th.appendChild(i); }
      card.appendChild(th);
    }
    if (card.pendingDino) { card.appendChild(card.pendingDino); card.pendingDino = null; }
  } else if (m.kind === "rejected") {
    clearThinking();
    const card = el("div", "step rej");
    card.innerHTML = `<div class="step-top"><span class="stepno">第 ${m.step} 步・被擋下</span><span class="tool"></span><span class="args"></span></div>
      <div class="reason"></div><div class="result err"></div>`;
    $(".tool", card).textContent = m.tool; $(".args", card).textContent = fmtArgs(m.args);
    $(".reason", card).textContent = m.reason; $(".result", card).textContent = "程式擋下：" + m.why;
    tl.appendChild(card);
  } else if (m.kind === "error") {
    clearThinking(); tl.appendChild(el("div", "step err", m.message));
  } else if (m.kind === "turn_end") {
    clearThinking(); S.active.clear();
  }
  tl.scrollTop = tl.scrollHeight;
}
function clearThinking() { if (S.thinking) { S.thinking.remove(); S.thinking = null; } }
function fmtArgs(a) { const k = Object.keys(a || {}); return k.length ? k.map(x => `${x}=${JSON.stringify(a[x])}`).join("  ") : ""; }

function addDinoThumb(m) {
  const cv = el("canvas"); const img = new Image();
  img.onload = () => {
    const h = 168, w = Math.round(img.width * h / img.height);
    cv.width = w; cv.height = h; const g = cv.getContext("2d"); g.drawImage(img, 0, 0, w, h);
    drawDino(g, { x: 0, y: 0, w, h }, m, m.width || img.width, m.height || img.height, 1);
  };
  img.src = m.image; cv.onclick = () => zoom(m.image);
  const th = el("div", "thumbs"); th.appendChild(cv);
  const running = [...S.steps.values()].reverse().find(c => c.classList.contains("running"));
  if (running) running.pendingDino = th; else $("#timeline").appendChild(th);
}

function onResult(m) {
  clearThinking(); S.active.clear();
  const icon = { done: "✅", asked: "❓", stopped: "⛔" }[m.status] || "";
  const b = addMsg("agent " + m.status, `${icon} ${m.message}`);
  if (m.final) { const meta = el("span", "meta", `位置 (${m.final.x}, ${m.final.y}, ${m.final.yaw_deg}°) ${m.final.place || ""}・定位 ${m.final.localization}・${m.steps} 步・${m.seconds} s`); b.appendChild(meta); }
}
function addMsg(cls, text) {
  const box = $("#messages"); const b = el("div", "msg " + cls, text); box.appendChild(b); box.scrollTop = box.scrollHeight; return b;
}
function onLog(m) {
  if (!$("#show-log").checked) return;
  const tl = $("#timeline"); tl.appendChild(el("div", "logline", m.text)); tl.scrollTop = tl.scrollHeight;
}
function onRobot(m) {
  if (m.x != null) setPill("#pose", `(${m.x}, ${m.y}) ${m.yaw_deg}° ${m.place || ""}`, "");
  if (m.localization != null) setPill("#loc", "定位：" + m.localization, m.localization_ok ? "ok" : "bad");
  S.busy = m.busy; $("#stop").classList.toggle("active", !!m.busy);
}

// ── 畫框 ─────────────────────────────────────────────────────────
function fitRect(cw, ch, iw, ih) {           // object-fit: contain 的顯示範圍
  const s = Math.min(cw / iw, ch / ih), w = iw * s, h = ih * s;
  return { x: (cw - w) / 2, y: (ch - h) / 2, w, h };
}
function drawBox(g, r, sw, sh, b, color, label, lw) {
  const sx = r.w / sw, sy = r.h / sh;
  const x = r.x + b[0] * sx, y = r.y + b[1] * sy, w = (b[2] - b[0]) * sx, h = (b[3] - b[1]) * sy;
  g.strokeStyle = color; g.lineWidth = lw; g.strokeRect(x, y, w, h);
  if (label) {
    g.font = `${Math.max(11, 12 * lw / 2)}px -apple-system, sans-serif`;
    const tw = g.measureText(label).width + 8, th = Math.max(16, 16 * lw / 2);
    const ty = y - th < r.y ? y : y - th;
    g.fillStyle = color; g.fillRect(x, ty, tw, th); g.fillStyle = "#061024"; g.fillText(label, x + 4, ty + th - 4);
  }
}
function drawDino(g, r, m, sw, sh, lw) {
  for (const c of m.candidates || []) {
    const chosen = m.chosen && c.box && Math.abs(c.box[0] - m.chosen[0]) < 3 && Math.abs(c.box[1] - m.chosen[1]) < 3;
    if (!chosen) drawBox(g, r, sw, sh, c.box, "rgba(255,181,71,.75)", `${c.label} ${(+c.score).toFixed(2)}`, lw);
  }
  if (m.chosen) drawBox(g, r, sw, sh, m.chosen, "#3ecf8e", `✓ ${m.target}${m.depth_m ? " " + m.depth_m + " m" : ""}`, lw * 1.5);
}
function drawYolo(g, r, sw, sh, d, lw) {
  for (const b of d.boxes || []) {
    const person = b.label === "person";
    const label = person ? `${b.id ? b.id + " 號 " : ""}person ${b.score}${b.dist_m ? " ・" + b.dist_m + " m" : ""}` : `${b.label} ${b.score}`;
    drawBox(g, r, d.width || sw, d.height || sh, [b.x1, b.y1, b.x2, b.y2], person ? "#2ee6a6" : "rgba(160,180,220,.6)", label, person ? lw * 1.3 : lw * .8);
  }
}

function frame() {
  const now = Date.now() / 1000;
  const yoloOn = $("#yolo-always").checked || [...S.active.values()].some(t => S.cfg && S.cfg.yolo_tools.includes(t)) || now < S.yoloHoldUntil;
  const dinoOn = S.dino && now < S.dinoHoldUntil;
  for (const id in S.cams) {
    const c = S.cams[id], cv = c.canvas; if (!cv) continue;
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const badges = $(".badges", c.root); const want = [];
    const isMain = c === Object.values(S.cams)[0];
    let frozen = false, pip = false;
    if (isMain && dinoOn) {
      const longRun = S.dino.tool === "go_to_object" && now - S.dino.shownAt > 5;   // 開車中：主畫面回到即時，DINO 縮到角落
      frozen = !longRun; pip = longRun;
    }
    if (c.frozen) {
      c.frozen.classList.toggle("hidden", !frozen); c.live.classList.toggle("hidden", frozen);
      if (frozen && c.frozen.src !== new URL(S.dino.image, location.href).href) c.frozen.src = S.dino.image;
    }
    if (c.pip) {
      c.pip.classList.toggle("hidden", !pip);
      if (pip) {
        const pi = $("img", c.pip), pc = $("canvas", c.pip);
        if (pi.src !== new URL(S.dino.image, location.href).href) pi.src = S.dino.image;
        const pw = pc.clientWidth, ph = pc.clientHeight;
        if (pc.width !== pw * dpr) { pc.width = pw * dpr; pc.height = ph * dpr; }
        const pg = pc.getContext("2d"); pg.setTransform(dpr, 0, 0, dpr, 0, 0); pg.clearRect(0, 0, pw, ph);
        drawDino(pg, fitRect(pw, ph, S.dino.width || 1920, S.dino.height || 1200), S.dino, S.dino.width || 1920, S.dino.height || 1200, 1.2);
      }
    }
    if (frozen) {
      const sw = S.dino.width || 1920, sh = S.dino.height || 1200;
      drawDino(g, fitRect(W, H, sw, sh), S.dino, sw, sh, 2);
      want.push(["dino", "DINO 分析畫面：" + (S.dino.error ? "沒找到" : S.dino.target)]);
    } else {
      if (c.conf.enabled) want.push(["live", "LIVE"]);
      if (c.conf.yolo && yoloOn && S.yolo && now - S.yolo.t < 1.5) {
        drawYolo(g, fitRect(W, H, c.src_w, c.src_h), c.src_w, c.src_h, S.yolo, 2);
        want.push(["yolo", "YOLO"]);
      }
      if (pip) want.push(["dino", "DINO"]);
    }
    const key = want.map(w => w.join(":")).join("|");
    if (badges.dataset.key !== key) {
      badges.dataset.key = key; badges.innerHTML = "";
      for (const [k, t] of want) badges.appendChild(el("span", "badge " + k, t));
    }
  }
  requestAnimationFrame(frame);
}

function zoom(src) {
  const z = el("div", "zoom"); const i = el("img"); i.src = src; z.appendChild(i);
  z.onclick = () => z.remove(); document.body.appendChild(z);
}

// ── 輸入 ─────────────────────────────────────────────────────────
$("#composer").addEventListener("submit", (e) => {
  e.preventDefault(); const t = $("#prompt").value.trim(); if (!t) return;
  send({ type: "prompt", text: t }); $("#prompt").value = "";
});
$("#stop").addEventListener("click", () => send({ type: "stop" }));
for (const t of ["前面有什麼？不要動", "前面看到幾個人？各離你多遠？不要動", "紙箱離你多遠？不要動", "你現在在哪裡？定位正常嗎？", "走到紙箱前面", "跟著我 1 分鐘"]) {
  const c = el("span", "chip", t); c.onclick = () => { $("#prompt").value = t; $("#prompt").focus(); }; $("#chips").appendChild(c);
}

connect();
requestAnimationFrame(frame);
