// NOOA AMR Console：相機、YOLO／DINO 框、對話、agent 執行過程。後端是 frontend/server.py（WebSocket /ws）。
"use strict";

const $ = (s, root = document) => root.querySelector(s);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const icon = (id, cls) => { const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"); if (cls) s.setAttribute("class", cls);
  const u = document.createElementNS("http://www.w3.org/2000/svg", "use"); u.setAttribute("href", "#i-" + id); s.appendChild(u); return s; };
const colorToken = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
function markEnter(node, live) {
  if (live) node.classList.add("enter");
  return node;
}

const TOOL_GROUP = { go_to_place: "navigation", go_to_pose: "navigation", turn: "navigation",
  look_for: "objects", go_to_object: "objects", look: "vision", list_people: "people", find_person: "people", follow_person: "people",
  remember_here: "memory", recall: "memory", patrol: "patrol", schedule_task: "schedule", list_schedules: "schedule",
  pause_schedule: "schedule", resume_schedule: "schedule", delete_schedule: "schedule",
  where_am_i: "localization", relocalize: "localization" };
const GROUP_ICON = { navigation: "nav", objects: "box", vision: "eye", people: "users", localization: "loc", memory: "list", patrol: "shield", schedule: "list" };
const COLORS = {
  yolo: colorToken("--accent"),
  other: colorToken("--text-tertiary"),
  cand: colorToken("--warning"),
  chosen: colorToken("--success"),
  labelText: colorToken("--on-accent"),
};

function loadClientId() {
  try {
    let id = localStorage.getItem("nooa-client-id");
    if (!id) { id = Math.random().toString(16).slice(2, 10); localStorage.setItem("nooa-client-id", id); }
    return id;
  } catch (e) { return Math.random().toString(16).slice(2, 10); }
}
function loadUserName() {
  try { return localStorage.getItem("nooa-user-name") || ""; } catch (e) { return ""; }
}

const S = {
  ws: null, cfg: null, cams: {}, active: new Map(),
  yolo: null, yoloHoldUntil: 0, dino: null, dinoHoldUntil: 0,
  steps: new Map(), thinking: null, currentStep: "", busy: false, online: null,
  clientId: loadClientId(), userName: loadUserName(),
  queue: { current: null, items: [], paused: false, pause_reason: "", online_users: 1 },
};

// ── 連線 ─────────────────────────────────────────────────────────
function sendIdentify() {
  send({ type: "identify", client_id: S.clientId, name: S.userName });
}
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  S.ws = ws;
  ws.onopen = () => {
    S.online = null; setStat("#conn", "已連線", "ok");
    sendIdentify();
    if ($("#yolo-always") && $("#yolo-always").checked) send({type: "yolo_always", enabled: true});
  };      // hello／robot 會再說車子有沒有連上
  ws.onclose = () => { setStat("#conn", "重新連線中", "bad"); setTimeout(connect, 1500); };
  ws.onmessage = (ev) => { try { handle(JSON.parse(ev.data)); } catch (e) { console.error(e); } };
}
function send(obj) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(obj)); }
function setStat(sel, text, cls) { const p = $(sel); $(".v", p).textContent = text; p.classList.remove("ok", "bad"); if (cls) p.classList.add(cls); }

function handle(m, live = true) {
  switch (m.type) {
    case "hello": return onHello(m);
    case "identified": return onIdentified(m);
    case "queue": return onQueue(m);
    case "stop_confirm": return onStopConfirm(m);
    case "frame": return onFrame(m);
    case "yolo": S.yolo = m; return;
    case "dino": return onDino(m);
    case "agent": return onAgent(m, live);
    case "user": return addUser(m.text, m.source, m.sender, live);
    case "result": return onResult(m, live);
    case "busy": return addSys(m.text, live);
    case "sys": return addSys(m.text, live);
    case "log": return onLog(m);
    case "robot": return onRobot(m);
    case "estop": return onEstop(m, live);
  }
}

// ── 相機 ─────────────────────────────────────────────────────────
function onHello(m) {
  S.cfg = m.config;
  $("#dry").classList.toggle("hidden", !S.cfg.dry_run);
  if (S.cfg.online != null) setOnline(S.cfg.online);
  const cams = S.cfg.cameras; S.cams = {};
  const main = $("#cam-front");
  $(".cam-name", main).textContent = cams[0].name;
  S.cams[cams[0].id] = mkCam(main, cams[0]);
  const row = $("#side-row"); row.innerHTML = "";
  for (const c of cams.slice(1)) {
    if (!c.enabled) {
      const box = el("article", "cam side-disabled");
      box.append(el("span", "side-disabled-name", c.name), el("span", "side-disabled-state", "未啟用"));
      row.appendChild(box);
      continue;
    }
    const box = el("article", "cam");
    box.innerHTML = `<div class="video"><img class="live" alt=""><img class="frozen hidden" alt="DINO 分析的照片"><canvas class="overlay"></canvas>
      <div class="video-label cam-label top-left"><span class="cam-name"></span><span class="badges"></span></div><div class="nosignal"><span></span></div></div>`;
    $(".cam-name", box).textContent = c.name;
    $("img.live", box).alt = c.name + " 即時影像";
    const ns = $(".nosignal", box);
    ns.insertBefore(icon(c.enabled ? "cam" : "camoff"), ns.firstChild);
    $(".nosignal span", box).textContent = c.enabled ? "等待影像…" : "未啟用・frontend/config.yaml";
    row.appendChild(box);
    S.cams[c.id] = mkCam(box, c);
  }
  $("#messages").querySelectorAll(".msg").forEach(n => n.remove());
  $("#chat-empty").classList.remove("hidden");
  $("#timeline").innerHTML = `<div class="empty slim">agent 每一步選的工具、理由和結果會出現在這裡</div>`;
  S.steps.clear(); S.active.clear();
  for (const h of m.history || []) handle(h, false);
  // 重播的是過去的事：沒有還在跑的 tool 就不要再把舊的 DINO／YOLO 畫面蓋上來（2026-12-10 重新整理就又出現 10 分鐘）
  if (!S.active.size) { S.dinoHoldUntil = 0; S.yoloHoldUntil = 0; }
  if (m.client) onIdentified({ client: m.client });
  if (m.queue) onQueue(m.queue);
}
function onIdentified(m) {
  if (!m.client) return;
  if (m.client.client_id) S.clientId = m.client.client_id;
  const inp = $("#user-name");
  if (inp && document.activeElement !== inp) {
    inp.placeholder = m.client.name || "輸入暱稱";
    if (S.userName) inp.value = S.userName;
  }
  renderQueue();
}
function onQueue(m) {
  S.queue = {
    current: m.current || null,
    items: m.items || [],
    paused: !!m.paused,
    pause_reason: m.pause_reason || "",
    online_users: m.online_users || 1,
  };
  if ($("#users-count")) setStat("#users-count", `${S.queue.online_users} 人`);
  renderBusyLabel();
  renderQueue();
  updatePromptHint();
}
function onStopConfirm(m) {
  const owner = m.owner || "其他操作員";
  const what = m.text ? `「${m.text}」` : "目前任務";
  if (confirm(`目前正在執行 ${owner} 的 ${what}。\n\n確定要強制中斷嗎？（中斷後排隊將自動暫停）`)) {
    send({ type: "stop", force: true });
  }
}
function renderQueue() {
  const bar = $("#queue-bar");
  if (!bar) return;
  const { items, paused, pause_reason } = S.queue;
  if (!items.length && !paused) { bar.classList.add("hidden"); bar.innerHTML = ""; return; }
  bar.classList.remove("hidden");
  bar.innerHTML = "";
  if (paused) {
    const p = el("div", "queue-pause");
    const info = el("span", "qp-text");
    info.append(icon("alert"), document.createTextNode(pause_reason || "排隊已暫停"));
    const acts = el("div", "qp-actions");
    if (items.length) {
      const btnResume = el("button", "q-btn primary", "繼續下一筆");
      btnResume.type = "button";
      btnResume.onclick = () => send({ type: "queue_resume" });
      acts.appendChild(btnResume);
    }
    p.append(info, acts);
    bar.appendChild(p);
  }
  if (items.length) {
    const actions = el("div", "queue-actions");
    actions.appendChild(el("span", "q-label", `排隊中 (${items.length})`));
    const btnClear = el("button", "q-btn", "清空排隊");
    btnClear.type = "button";
    btnClear.onclick = () => { if (confirm(`確定要清空排隊中的 ${items.length} 筆任務？`)) send({ type: "queue_clear" }); };
    actions.appendChild(btnClear);
    bar.appendChild(actions);
    const list = el("div", "queue-items");
    items.forEach((it, idx) => {
      const mine = it.client_id && it.client_id === S.clientId;
      const chip = el("span", "queue-item" + (mine ? " mine" : ""));
      chip.appendChild(el("span", "q-pos", `#${idx + 1}`));
      chip.appendChild(el("span", "q-who", it.name || "操作員"));
      chip.appendChild(el("span", "q-txt", it.text));
      if (mine) {
        const x = el("button", "q-cancel");
        x.type = "button"; x.title = "取消這筆排隊"; x.setAttribute("aria-label", "取消排隊");
        x.appendChild(icon("x"));
        x.onclick = () => send({ type: "queue_cancel", id: it.id });
        chip.appendChild(x);
      }
      list.appendChild(chip);
    });
    bar.appendChild(list);
  }
}
function mkCam(root, c) {
  return { root, conf: c, live: $("img.live", root), frozen: $("img.frozen", root), canvas: $("canvas.overlay", root),
           pip: $(".pip", root), nosig: $(".nosignal", root), src_w: 1920, src_h: 1200, times: [] };
}
function onFrame(m) {
  const c = S.cams[m.cam]; if (!c) return;
  c.live.src = "data:image/jpeg;base64," + m.jpeg; c.src_w = m.src_w; c.src_h = m.src_h;
  c.nosig.classList.add("hidden");
  const now = performance.now(); c.times.push(now); c.times = c.times.filter(t => now - t < 2000);
  const f = document.getElementById("fps-" + m.cam);
  if (f) f.textContent = `${(c.times.length / 2).toFixed(1)} FPS · ${Math.max(0, Date.now() / 1000 - m.t).toFixed(1)} s · ${m.src_w}×${m.src_h}`;
}
function onDino(m) {
  const tool = [...S.active.values()].find(t => S.cfg.dino_tools.includes(t)) || "look_for";
  S.dino = { ...m, tool, shownAt: Date.now() / 1000 };
  S.dinoHoldUntil = Date.now() / 1000 + 600;             // tool_end 時改成真正的結束時間
  addDinoThumb(m);
}

// ── 對話 ─────────────────────────────────────────────────────────
function chatBox() { $("#chat-empty").classList.add("hidden"); return $("#messages"); }
function scroll(box) { box.scrollTop = box.scrollHeight; }
function addUser(text, source, sender, live) {
  // source：排程觸發的指令（排程名稱）；sender：操作員暱稱
  const box = chatBox(), m = el("div", "msg user" + (source ? " sched" : "")), av = el("span", "avatar");
  av.appendChild(icon(source ? "list" : "user"));
  const b = el("div", "bubble");
  if (source) b.appendChild(el("span", "tag", "排程：" + source));
  else if (sender) b.appendChild(el("span", "tag", sender));
  b.appendChild(document.createTextNode(text));
  m.append(av, b); box.appendChild(markEnter(m, live)); scroll(box);
}
function addSys(text, live) {
  const box = chatBox();
  box.appendChild(markEnter(el("div", "msg sys", text), live));
  scroll(box);
}
function onResult(m, live) {
  clearThinking(); S.active.clear(); S.currentStep = "";
  const box = chatBox(), msg = el("div", "msg agent " + m.status), av = el("span", "avatar"), b = el("div", "bubble");
  av.appendChild(icon("bot"));
  const head = el("div", "head"); head.appendChild(icon({ done: "check", asked: "help", stopped: "ban" }[m.status] || "check"));
  head.appendChild(document.createTextNode({ done: "完成", asked: "需要你回答", stopped: "已停止" }[m.status] || m.status));
  b.append(head, document.createTextNode(m.message));
  if (m.final) {
    const meta = el("div", "meta"), f = m.final;
    if (f.connected === false) meta.append(el("span", null, "車子沒連上（離線模式）"));
    else meta.append(el("span", null, f.x == null ? "位置不明" : `(${f.x}, ${f.y}) ${f.yaw_deg}°${f.place ? " " + f.place : ""}`),
                     el("span", null, `定位 ${f.localization}`));
    meta.append(el("span", null, `${m.steps} 步 · ${m.seconds} s`));
    b.appendChild(meta);
  }
  msg.append(av, b); box.appendChild(markEnter(msg, live)); scroll(box);
}

// ── 執行過程 ─────────────────────────────────────────────────────
function timeline() { const tl = $("#timeline"); const e = $(".empty", tl); if (e) e.remove(); return tl; }
function toolChip(name) {
  const g = TOOL_GROUP[name] || "navigation", t = el("span", "tool " + g);
  t.appendChild(icon(GROUP_ICON[g] || "nav")); t.appendChild(document.createTextNode(name)); return t;
}
function argsLine(a) {
  const d = el("div", "args"); const k = Object.keys(a || {}); if (!k.length) return null;
  k.forEach((x, i) => { if (i) d.appendChild(document.createTextNode("   ")); d.appendChild(el("b", null, x + " = ")); d.appendChild(document.createTextNode(JSON.stringify(a[x]))); });
  return d;
}
function stepDetails(label, content) {
  const d = el("details", "step-details"), s = el("summary", null, label);
  d.append(s, content); return d;
}
function stepShell(cls, nodeContent, live) {
  const s = el("div", "step " + cls), n = el("span", "node"), c = el("div", "card");
  if (typeof nodeContent === "string") n.textContent = nodeContent; else n.appendChild(nodeContent);
  s.append(n, c); return [markEnter(s, live), c];
}
function onAgent(m, live) {
  const tl = timeline();
  if (m.kind === "turn_start") {
    const h = el("div", "turn-head"); h.appendChild(icon("chat")); h.appendChild(document.createTextNode(m.request)); tl.appendChild(h);
    S.currentStep = "正在規劃…";
    setBusy(true);
  } else if (m.kind === "thinking") {
    clearThinking();
    const [s, c] = stepShell("think", String(m.step), live);
    c.append(el("span", "spin"), document.createTextNode(`第 ${m.step} 步・模型思考中…`));
    tl.appendChild(s); S.thinking = s;
    S.currentStep = `正在規劃第 ${m.step} 步…`;
    renderBusyLabel();
  } else if (m.kind === "tool_start") {
    clearThinking(); S.active.set(m.step, m.tool);
    const [s, c] = stepShell("running", String(m.step), live);
    const row = el("div", "row"); row.appendChild(toolChip(m.tool));
    if (m.moving) row.appendChild(el("span", "moving", "會動車"));
    const secs = el("span", "secs"); secs.append(document.createTextNode(`思考 ${m.decide_s} s`), el("span", "spin")); row.appendChild(secs);
    c.appendChild(row); const a = argsLine(m.args); if (a) c.appendChild(stepDetails("參數", a));
    if (m.reason) c.appendChild(el("div", "reason", m.reason));
    tl.appendChild(s); S.steps.set(m.step, s);
    S.currentStep = `正在執行 ${m.tool}・${m.decide_s} s`;
    renderBusyLabel();
  } else if (m.kind === "tool_end") {
    S.active.delete(m.step);
    const now = Date.now() / 1000, hold = S.cfg.overlay_hold_s;
    if (S.cfg.yolo_tools.includes(m.tool)) S.yoloHoldUntil = now + hold;
    if (S.cfg.dino_tools.includes(m.tool) && S.dino) S.dinoHoldUntil = now + hold;
    const s = S.steps.get(m.step); if (!s) return;
    s.classList.remove("running"); s.classList.add(m.ok ? "ok" : "err");
    $(".node", s).textContent = ""; $(".node", s).appendChild(icon(m.ok ? "check" : "alert"));
    const c = $(".card", s); $(".secs", c).textContent = `執行 ${m.seconds} s`;
    c.appendChild(stepDetails(m.ok ? "執行結果" : "錯誤結果", el("div", "result " + (m.ok ? "ok" : "err"), m.result)));
    if (m.images && m.images.length) {
      const th = el("div", "thumbs");
      for (const u of m.images) { const i = el("img"); i.src = u; i.alt = "look 拍的照片"; i.onclick = () => zoom(u); th.appendChild(i); }
      c.appendChild(th);
    }
    if (s.pendingDino) { c.appendChild(s.pendingDino); s.pendingDino = null; }
  } else if (m.kind === "rejected") {
    clearThinking();
    const [s, c] = stepShell("rej err", icon("ban"), live);
    const row = el("div", "row"); row.append(toolChip(m.tool), el("span", "moving", "程式擋下")); c.appendChild(row);
    const a = argsLine(m.args); if (a) c.appendChild(stepDetails("參數", a));
    if (m.reason) c.appendChild(el("div", "reason", m.reason));
    c.appendChild(el("div", "result err", m.why)); tl.appendChild(s);
  } else if (m.kind === "error") {
    clearThinking(); const [s, c] = stepShell("err", icon("alert"), live); c.textContent = m.message; tl.appendChild(s);
  } else if (m.kind === "turn_end") {
    clearThinking(); S.active.clear(); S.currentStep = ""; setBusy(false);
    // 這句話結束了：框最多再留 overlay_hold_s（tool_end 沒來時，例如舊版 agent 按停，不會卡著 10 分鐘）
    const end = Date.now() / 1000 + S.cfg.overlay_hold_s;
    S.dinoHoldUntil = Math.min(S.dinoHoldUntil, end); S.yoloHoldUntil = Math.min(S.yoloHoldUntil, end);
    for (const s of S.steps.values()) if (s.classList.contains("running")) { s.classList.remove("running"); s.classList.add("err"); $(".secs .spin", s)?.remove(); }
  }
  scroll(tl);
}
function clearThinking() { if (S.thinking) { S.thinking.remove(); S.thinking = null; } }
function renderBusyLabel() {
  const l = $("#busy-label"); if (!l) return;
  l.innerHTML = "";
  if (S.busy) {
    const who = S.queue.current && S.queue.current.name ? ` · ${S.queue.current.name}` : "";
    l.append(el("span", "spin"), document.createTextNode(`${S.currentStep || "執行中"}${who}`));
  } else if (S.queue.paused && S.queue.items.length) {
    l.appendChild(document.createTextNode(`排隊暫停 (${S.queue.items.length})`));
  }
}
function setBusy(b) {
  S.busy = b; $("#stop").classList.toggle("active", b);
  renderBusyLabel();
  updatePromptHint();
}
function addDinoThumb(m) {
  const cv = el("canvas"); const img = new Image();
  img.onload = () => {
    const h = 184, w = Math.round(img.width * h / img.height);
    cv.width = w; cv.height = h; const g = cv.getContext("2d"); g.drawImage(img, 0, 0, w, h);
    drawDino(g, { x: 0, y: 0, w, h }, m, m.width || img.width, m.height || img.height, 1.2);
  };
  img.src = m.image; cv.title = (m.source === "vlm_person" ? "VLM 選人" : "DINO 偵測") + "（點了放大原圖）"; cv.onclick = () => zoom(m.image);
  const th = el("div", "thumbs"); th.appendChild(cv);
  const running = [...S.steps.values()].reverse().find(s => s.classList.contains("running"));
  if (running) running.pendingDino = th; else timeline().appendChild(th);
}
// The "show-log" toggle controls raw log rendering with its "checked" state.
function onLog(m) { if (!$("#show-log").checked) return; const tl = timeline(); tl.appendChild(el("div", "logline", m.text)); scroll(tl); }
function onEstop(m, live) {
  $("#estop-banner").classList.toggle("hidden", !m.on);
  document.body.classList.toggle("estopped", !!m.on);
  $("#estop-detail").textContent = m.on ? (m.text || "") : "";
  addSys(m.text, live);
}
function onRobot(m) {
  if (m.estop != null && m.estop !== document.body.classList.contains("estopped")) {
    $("#estop-banner").classList.toggle("hidden", !m.estop); document.body.classList.toggle("estopped", m.estop);
  }
  if (m.online != null) setOnline(m.online);
  if (m.online === false) { setStat("#pose", "—"); setStat("#loc", "定位 —"); }   // 離線：不顯示舊的位置
  else {
    if (m.x != null) setStat("#pose", `${m.x}, ${m.y} · ${m.yaw_deg}°${m.place ? " · " + m.place : ""}`);
    if (m.localization != null) setStat("#loc", "定位 " + m.localization, m.localization_ok ? "ok" : "bad");
  }
  if (m.busy !== S.busy) setBusy(!!m.busy);
}
// 車子有沒有連上（UI server 跟車子的連線；不是瀏覽器跟 UI server 的連線）
const PROMPT_HINT = {
  on: "輸入指令，例如：走到紙箱前面",
  busy: "執行中・輸入指令會自動加入排隊",
  paused: "排隊暫停中・輸入指令會加入排隊，按「繼續下一筆」才執行",
  off: "車子沒連上：可以查記憶、管排程，例如：今天巡檢有什麼異常？",
};
function updatePromptHint() {
  const inp = $("#prompt"); if (!inp) return;
  if (S.online === false) inp.placeholder = PROMPT_HINT.off;
  else if (S.queue.paused && S.queue.items.length) inp.placeholder = PROMPT_HINT.paused;
  else if (S.busy) inp.placeholder = PROMPT_HINT.busy;
  else inp.placeholder = PROMPT_HINT.on;
}
function setOnline(on) {
  if (S.online === on) return;
  S.online = on;
  $("#offline-banner").classList.toggle("hidden", on);
  document.body.classList.toggle("offline", !on);
  if (S.ws && S.ws.readyState === 1) setStat("#conn", on ? "已連線" : "車子沒連上", on ? "ok" : "bad");
  updatePromptHint();
}

// ── 畫框 ─────────────────────────────────────────────────────────
function fitRect(cw, ch, iw, ih) { const s = Math.min(cw / iw, ch / ih), w = iw * s, h = ih * s; return { x: (cw - w) / 2, y: (ch - h) / 2, w, h }; }
function drawBox(g, r, sw, sh, b, color, label, lw) {
  const sx = r.w / sw, sy = r.h / sh;
  const x = r.x + b[0] * sx, y = r.y + b[1] * sy, w = (b[2] - b[0]) * sx, h = (b[3] - b[1]) * sy;
  g.lineWidth = lw; g.strokeStyle = color;
  roundRect(g, x, y, w, h, Math.min(6, Math.max(2, Math.min(w, h) * 0.08)));
  g.stroke();
  if (label) {
    const fs = Math.max(11, Math.min(14, 6 + lw * 3.2));
    g.font = `600 ${fs}px ${colorToken("--font-text")}`;
    const tw = g.measureText(label).width + 12, th = fs + 8, ty = y - th - 2 < r.y ? y + 2 : y - th - 2;
    g.fillStyle = color; roundRect(g, x, ty, tw, th, 6); g.fill();
    g.fillStyle = COLORS.labelText; g.fillText(label, x + 6, ty + th - 6);
  }
}
function roundRect(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }
function drawDino(g, r, m, sw, sh, lw) {
  for (const c of m.candidates || []) {
    const chosen = m.chosen && c.box && Math.abs(c.box[0] - m.chosen[0]) < 3 && Math.abs(c.box[1] - m.chosen[1]) < 3;
    if (!chosen) drawBox(g, r, sw, sh, c.box, COLORS.cand, `${c.label} ${(+c.score).toFixed(2)}`, lw);
  }
  if (m.chosen) drawBox(g, r, sw, sh, m.chosen, COLORS.chosen, `${m.target}${m.depth_m ? " · " + m.depth_m + " m" : ""}`, lw * 1.4);
}
function drawYolo(g, r, sw, sh, d, lw) {
  for (const b of d.boxes || []) {
    const person = b.label === "person";
    const label = person ? `#${b.id || "?"} person ${b.score}${b.dist_m ? " · " + b.dist_m + " m" : ""}` : `${b.label} ${b.score}`;
    drawBox(g, r, d.width || sw, d.height || sh, [b.x1, b.y1, b.x2, b.y2], person ? COLORS.yolo : COLORS.other, label, person ? lw * 1.2 : lw * .7);
  }
}
function frame() {
  const now = Date.now() / 1000;
  const yoloOn = $("#yolo-always").checked || [...S.active.values()].some(t => S.cfg && S.cfg.yolo_tools.includes(t)) || now < S.yoloHoldUntil;
  const dinoOn = S.dino && now < S.dinoHoldUntil;
  const first = Object.values(S.cams)[0];
  const dinoCam = (S.dino && S.cams[S.dino.camera]) || first;   // DINO 在哪一顆找的，就畫在那一格（2026-12-08 三顆相機）
  for (const id in S.cams) {
    const c = S.cams[id], cv = c.canvas; if (!cv) continue;
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const want = []; let frozen = false, pip = false;
    if (c === dinoCam && dinoOn) { const longRun = S.dino.tool === "go_to_object" && now - S.dino.shownAt > 5; frozen = !longRun; pip = longRun && !!c.pip; }
    if (c.frozen) {
      c.frozen.classList.toggle("hidden", !frozen); c.live.classList.toggle("hidden", frozen);
      if (frozen && c.frozen.getAttribute("src") !== S.dino.image) c.frozen.setAttribute("src", S.dino.image);
    }
    if (c.pip) {
      c.pip.classList.toggle("hidden", !pip);
      c.pip.hidden = !pip;
      if (pip) {
        const pi = $("img", c.pip), pc = $("canvas", c.pip);
        if (pi.getAttribute("src") !== S.dino.image) pi.setAttribute("src", S.dino.image);
        const pw = pc.clientWidth, ph = pc.clientHeight;
        if (pc.width !== Math.round(pw * dpr)) { pc.width = Math.round(pw * dpr); pc.height = Math.round(ph * dpr); }
        const pg = pc.getContext("2d"); pg.setTransform(dpr, 0, 0, dpr, 0, 0); pg.clearRect(0, 0, pw, ph);
        const sw = S.dino.width || 1920, sh = S.dino.height || 1200; drawDino(pg, fitRect(pw, ph, sw, sh), S.dino, sw, sh, 1.2);
      }
    }
    if (frozen) {
      const sw = S.dino.width || 1920, sh = S.dino.height || 1200;
      drawDino(g, fitRect(W, H, sw, sh), S.dino, sw, sh, 2.2);
      const nm = S.dino.source === "vlm_person" ? "VLM 選人" : "DINO";
      want.push(["dino", S.dino.error ? nm + "・沒找到" : nm + "・" + S.dino.target]);
    } else {
      if (c.conf.enabled && c.nosig.classList.contains("hidden")) want.push(["live", "即時"]);
      if (c.conf.yolo && yoloOn && S.yolo && now - S.yolo.t < 1.5) {
        drawYolo(g, fitRect(W, H, c.src_w, c.src_h), c.src_w, c.src_h, S.yolo, 2); want.push(["yolo", "YOLO"]);
      }
      if (pip) want.push(["dino", S.dino.source === "vlm_person" ? "VLM 選人" : "DINO"]);
    }
    const badges = $(".badges", c.root), key = want.map(w => w.join(":")).join("|");
    if (badges.dataset.key !== key) { badges.dataset.key = key; badges.innerHTML = ""; for (const [k, t] of want) badges.appendChild(el("span", "badge " + k, t)); }
  }
  requestAnimationFrame(frame);
}
function zoom(src) {
  const z = el("div", "zoom"); const i = el("img"); i.src = src; i.alt = "放大的照片"; z.appendChild(i);
  z.onclick = () => z.remove(); document.addEventListener("keydown", function esc(e) { if (e.key === "Escape") { z.remove(); document.removeEventListener("keydown", esc); } });
  document.body.appendChild(z);
}

// ── 輸入 ─────────────────────────────────────────────────────────
$("#composer").addEventListener("submit", (e) => {
  e.preventDefault(); const t = $("#prompt").value.trim(); if (!t) return;
  send({ type: "prompt", text: t }); $("#prompt").value = "";
});
$("#stop").addEventListener("click", () => send({ type: "stop" }));
const userNameInput = $("#user-name");
if (userNameInput) {
  if (S.userName) userNameInput.value = S.userName;
  const commitName = () => {
    const v = userNameInput.value.trim().slice(0, 20);
    S.userName = v;
    try { localStorage.setItem("nooa-user-name", v); } catch (e) { /* ignore */ }
    sendIdentify();
  };
  userNameInput.addEventListener("change", commitName);
  userNameInput.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); userNameInput.blur(); } });
}
// The wire field remains "enabled".
$("#yolo-always").addEventListener("change", () => send({ type: "yolo_always", enabled: $("#yolo-always").checked }));
// E-STOP：任何時候都能按（不管 agent 有沒有在跑）；Esc 也可以
$("#estop").addEventListener("click", () => send({ type: "estop" }));
$("#estop-release").addEventListener("click", () => { if (confirm("確定車子周圍安全、要解除緊急停止？")) send({ type: "estop_release" }); });
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !document.querySelector(".zoom")) { e.preventDefault(); send({ type: "estop" }); }   // 放大照片時 Esc 是關照片
});
for (const t of ["前面有什麼？不要動", "前面看到幾個人？不要動", "紙箱離你多遠？不要動", "你現在在哪裡？", "走到紙箱前面", "跟著我 1 分鐘"]) {
  const c = el("button", "chip", t); c.type = "button"; c.onclick = () => { $("#prompt").value = t; $("#prompt").focus(); }; $("#chips").appendChild(c);
}
connect();
requestAnimationFrame(frame);
