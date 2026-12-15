// NOOA AMR Console：相機、YOLO／DINO 框、對話、agent 執行過程。後端是 frontend/server.py（WebSocket /ws）。
"use strict";

const $ = (s, root = document) => root.querySelector(s);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const icon = (id, cls) => { const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"); if (cls) s.setAttribute("class", cls);
  const u = document.createElementNS("http://www.w3.org/2000/svg", "use"); u.setAttribute("href", "#i-" + id); s.appendChild(u); return s; };

const TOOL_GROUP = { go_to_place: "navigation", go_to_pose: "navigation", turn: "navigation",
  look_for: "objects", go_to_object: "objects", look: "vision", list_people: "people", find_person: "people", follow_person: "people",
  remember_here: "memory", recall: "memory", patrol: "patrol", schedule_task: "schedule", list_schedules: "schedule",
  pause_schedule: "schedule", resume_schedule: "schedule", delete_schedule: "schedule",
  where_am_i: "localization", relocalize: "localization" };
const GROUP_ICON = { navigation: "nav", objects: "box", vision: "eye", people: "users", localization: "loc", memory: "list", patrol: "shield", schedule: "list" };
const COLORS = { yolo: "#5ed3dc", other: "rgba(214,211,209,.5)", cand: "rgba(224,168,79,.85)", chosen: "#e9c96b" };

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
  steps: new Map(), thinking: null, busy: false, online: null,
  clientId: loadClientId(), userName: loadUserName(),
  queue: { current: null, items: [], paused: false, pause_reason: "", online_users: 1 },
};

// ── 連線 ─────────────────────────────────────────────────────────
function sendIdentify() {
  send({ type: "identify", client_id: S.clientId, name: S.userName });
}
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws?video=mjpeg`);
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

function handle(m) {
  switch (m.type) {
    case "hello": return onHello(m);
    case "identified": return onIdentified(m);
    case "queue": return onQueue(m);
    case "stop_confirm": return onStopConfirm(m);
    case "frame": return onFrame(m);
    case "yolo": S.yolo = m; scheduleDraw(); return;
    case "dino": return onDino(m);
    case "agent": return onAgent(m);
    case "user": return addUser(m.text, m.source, m.sender);
    case "result": return onResult(m);
    case "busy": return addSys(m.text);
    case "sys": return addSys(m.text);
    case "log": return onLog(m);
    case "robot": return onRobot(m);
    case "estop": return onEstop(m);
    case "minimap": return onMinimap(m);
  }
}

// ── 相機 ─────────────────────────────────────────────────────────
function onHello(m) {
  S.cfg = m.config;
  $("#dry").classList.toggle("hidden", !S.cfg.dry_run);
  if (S.cfg.online != null) setOnline(S.cfg.online);
  const cams = S.cfg.cameras;
  for (const old of Object.values(S.cams)) stopCamStream(old);
  S.cams = {};
  const main = $("#cam-front");
  $(".cam-name", main).textContent = cams[0].name;
  S.cams[cams[0].id] = mkCam(main, cams[0]);
  const row = $("#side-row"); row.innerHTML = "";
  for (const c of cams.slice(1)) {
    const box = el("article", "cam");
    box.innerHTML = `<div class="video"><img class="live" alt=""><img class="frozen hidden" alt="DINO 分析的照片"><canvas class="overlay"></canvas>
      <div class="hud top"><span class="cam-name"></span><span class="badges"></span></div><div class="nosignal"><span></span></div></div>`;
    $(".cam-name", box).textContent = c.name;
    $("img.live", box).alt = c.name + " 即時影像";
    const ns = $(".nosignal", box);
    ns.insertBefore(icon(c.enabled ? "cam" : "camoff"), ns.firstChild);
    $(".nosignal span", box).textContent = c.enabled ? "等待影像…" : "未啟用・frontend/config.yaml";
    row.appendChild(box);
    S.cams[c.id] = mkCam(box, c);
  }
  if (S.cfg.video_transport === "mjpeg") {
    for (const cam of Object.values(S.cams)) startCamStream(cam);
  }
  $("#messages").querySelectorAll(".msg").forEach(n => n.remove());
  $("#chat-empty").classList.remove("hidden");
  $("#timeline").innerHTML = `<div class="empty slim">agent 每一步選的工具、理由和結果會出現在這裡</div>`;
  S.steps.clear(); S.active.clear();
  for (const h of m.history || []) handle(h);
  // 重播的是過去的事：沒有還在跑的 tool 就不要再把舊的 DINO／YOLO 畫面蓋上來（2026-12-10 重新整理就又出現 10 分鐘）
  if (!S.active.size) { S.dinoHoldUntil = 0; S.yoloHoldUntil = 0; }
  if (m.client) onIdentified({ client: m.client });
  if (m.queue) onQueue(m.queue);
  scheduleDraw();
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
    const btnClear = el("button", "q-btn", "清空排隊");
    btnClear.type = "button";
    btnClear.onclick = () => { if (confirm(`確定要清空排隊中的 ${items.length} 筆任務？`)) send({ type: "queue_clear" }); };
    acts.appendChild(btnClear);
    p.append(info, acts);
    bar.appendChild(p);
  }
  if (items.length) {
    const list = el("div", "queue-items");
    list.appendChild(el("span", "q-label", `排隊中 (${items.length})`));
    items.forEach((it, idx) => {
      const mine = it.client_id && it.client_id === S.clientId;
      const chip = el("span", "queue-item" + (mine ? " mine" : ""));
      chip.appendChild(el("span", "q-pos", `#${idx + 1}`));
      chip.appendChild(el("span", "q-who", it.name || "操作員"));
      chip.appendChild(el("span", "q-txt", it.text));
      if (mine) {
        const x = el("button", "q-cancel", "✕");
        x.type = "button"; x.title = "取消這筆排隊"; x.setAttribute("aria-label", "取消排隊");
        x.onclick = () => send({ type: "queue_cancel", id: it.id });
        chip.appendChild(x);
      }
      list.appendChild(chip);
    });
    bar.appendChild(list);
  }
}
const _camRO = typeof ResizeObserver !== "undefined" ? new ResizeObserver(entries => {
  for (const ent of entries) {
    const c = ent.target._cam;
    if (!c) continue;
    c.w = Math.round(ent.contentRect.width);
    c.h = Math.round(ent.contentRect.height);
  }
  scheduleDraw();
}) : null;

function mkCam(root, c) {
  const cv = $("canvas.overlay", root);
  const cam = {
    root, conf: c, live: $("img.live", root), frozen: $("img.frozen", root), canvas: cv,
    badges: $(".badges", root), pip: $(".pip", root), nosig: $(".nosignal", root),
    src_w: 1920, src_h: 1200, times: [], w: cv ? cv.clientWidth : 0, h: cv ? cv.clientHeight : 0,
    dirty: true, lastFrozen: null, lastPip: null, hasVideo: false, retryTimer: null,
  };
  if (cv && _camRO) { cv._cam = cam; _camRO.observe(cv); }
  return cam;
}
function stopCamStream(cam) {
  if (!cam) return;
  if (cam.retryTimer) { clearTimeout(cam.retryTimer); cam.retryTimer = null; }
  if (cam.canvas && _camRO) _camRO.unobserve(cam.canvas);
  if (cam.live) { cam.live.onload = null; cam.live.onerror = null; cam.live.removeAttribute("src"); }
}
function startCamStream(cam) {
  if (!cam || !cam.conf.enabled || !cam.live) return;
  const open = () => {
    if (S.cams[cam.conf.id] !== cam) return;
    cam.live.src = `/stream/${encodeURIComponent(cam.conf.id)}?t=${Date.now()}`;
  };
  cam.live.onload = () => {
    if (!cam.hasVideo) {
      cam.hasVideo = true;
      cam.nosig.classList.add("hidden");
      scheduleDraw();
    }
  };
  cam.live.onerror = () => {
    if (S.cams[cam.conf.id] !== cam) return;
    if (cam.retryTimer) clearTimeout(cam.retryTimer);
    cam.retryTimer = setTimeout(open, 2000);
  };
  open();
}
function onFrame(m) {
  const c = S.cams[m.cam]; if (!c) return;
  c.live.src = "data:image/jpeg;base64," + m.jpeg; c.src_w = m.src_w; c.src_h = m.src_h;
  if (!c.hasVideo) { c.hasVideo = true; c.nosig.classList.add("hidden"); scheduleDraw(); }
  const now = performance.now(); c.times.push(now); c.times = c.times.filter(t => now - t < 2000);
  const f = document.getElementById("fps-" + m.cam);
  if (f) f.textContent = `${(c.times.length / 2).toFixed(1)} FPS · ${Math.max(0, Date.now() / 1000 - m.t).toFixed(1)} s · ${m.src_w}×${m.src_h}`;
}
function onDino(m) {
  const tool = [...S.active.values()].find(t => S.cfg.dino_tools.includes(t)) || "look_for";
  // 同一張照片先來「審核中」的候選框、之後才來選定結果：沿用第一次顯示的時間，不重新定格
  const same = S.dino && S.dino.pending && S.dino.image === m.image;
  S.dino = { ...m, tool, shownAt: same ? S.dino.shownAt : Date.now() / 1000 };
  S.dinoHoldUntil = Date.now() / 1000 + 600;             // tool_end 時改成真正的結束時間
  if (!m.pending) addDinoThumb(m);                       // 縮圖只放選定後的結果
  scheduleDraw();
}

// ── 對話 ─────────────────────────────────────────────────────────
function chatBox() { $("#chat-empty").classList.add("hidden"); return $("#messages"); }
function scroll(box) { box.scrollTop = box.scrollHeight; }
function addUser(text, source, sender) {
  // source：排程觸發的指令（排程名稱）；sender：操作員暱稱
  const box = chatBox(), m = el("div", "msg user" + (source ? " sched" : "")), av = el("span", "avatar");
  av.appendChild(icon(source ? "list" : "user"));
  const b = el("div", "bubble");
  if (source) b.appendChild(el("span", "tag", "排程：" + source));
  else if (sender) b.appendChild(el("span", "tag", sender));
  b.appendChild(document.createTextNode(text));
  m.append(av, b); box.appendChild(m); scroll(box);
}
function addSys(text) { const box = chatBox(); box.appendChild(el("div", "msg sys", text)); scroll(box); }
function onResult(m) {
  clearThinking(); S.active.clear();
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
  msg.append(av, b); box.appendChild(msg); scroll(box);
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
function stepShell(cls, nodeContent) {
  const s = el("div", "step " + cls), n = el("span", "node"), c = el("div", "card");
  if (typeof nodeContent === "string") n.textContent = nodeContent; else n.appendChild(nodeContent);
  s.append(n, c); return [s, c];
}
function onAgent(m) {
  const tl = timeline();
  if (m.kind === "turn_start") {
    const h = el("div", "turn-head"); h.appendChild(icon("chat")); h.appendChild(document.createTextNode(m.request)); tl.appendChild(h);
    setBusy(true);
  } else if (m.kind === "thinking") {
    clearThinking();
    const [s, c] = stepShell("think", String(m.step));
    c.append(el("span", "spin"), document.createTextNode(`第 ${m.step} 步・模型思考中…`));
    tl.appendChild(s); S.thinking = s;
  } else if (m.kind === "tool_start") {
    clearThinking(); S.active.set(m.step, m.tool);
    const [s, c] = stepShell("running", String(m.step));
    const row = el("div", "row"); row.appendChild(toolChip(m.tool));
    if (m.moving) row.appendChild(el("span", "moving", "會動車"));
    const secs = el("span", "secs"); secs.append(document.createTextNode(`思考 ${m.decide_s} s`), el("span", "spin")); row.appendChild(secs);
    c.appendChild(row); const a = argsLine(m.args); if (a) c.appendChild(a);
    if (m.reason) c.appendChild(el("div", "reason", m.reason));
    tl.appendChild(s); S.steps.set(m.step, s);
    scheduleDraw();
  } else if (m.kind === "tool_end") {
    S.active.delete(m.step);
    const now = Date.now() / 1000, hold = S.cfg.overlay_hold_s;
    if (S.cfg.yolo_tools.includes(m.tool)) S.yoloHoldUntil = now + hold;
    if (S.cfg.dino_tools.includes(m.tool) && S.dino) S.dinoHoldUntil = now + hold;
    const s = S.steps.get(m.step); if (!s) return;
    s.classList.remove("running"); s.classList.add(m.ok ? "ok" : "err");
    $(".node", s).textContent = ""; $(".node", s).appendChild(icon(m.ok ? "check" : "alert"));
    const c = $(".card", s); $(".secs", c).textContent = `執行 ${m.seconds} s`;
    c.appendChild(el("div", "result " + (m.ok ? "ok" : "err"), m.result));
    if (m.images && m.images.length) {
      const th = el("div", "thumbs");
      for (const u of m.images) { const i = el("img"); i.src = u; i.alt = "look 拍的照片"; i.onclick = () => zoom(u); th.appendChild(i); }
      c.appendChild(th);
    }
    if (s.pendingDino) { c.appendChild(s.pendingDino); s.pendingDino = null; }
    scheduleDraw();
  } else if (m.kind === "rejected") {
    clearThinking();
    const [s, c] = stepShell("rej err", icon("ban"));
    const row = el("div", "row"); row.append(toolChip(m.tool), el("span", "moving", "程式擋下")); c.appendChild(row);
    const a = argsLine(m.args); if (a) c.appendChild(a);
    if (m.reason) c.appendChild(el("div", "reason", m.reason));
    c.appendChild(el("div", "result err", m.why)); tl.appendChild(s);
  } else if (m.kind === "error") {
    clearThinking(); const [s, c] = stepShell("err", icon("alert")); c.textContent = m.message; tl.appendChild(s);
  } else if (m.kind === "turn_end") {
    clearThinking(); S.active.clear(); setBusy(false);
    // 這句話結束了：框最多再留 overlay_hold_s（tool_end 沒來時，例如舊版 agent 按停，不會卡著 10 分鐘）
    const end = Date.now() / 1000 + S.cfg.overlay_hold_s;
    S.dinoHoldUntil = Math.min(S.dinoHoldUntil, end); S.yoloHoldUntil = Math.min(S.yoloHoldUntil, end);
    for (const s of S.steps.values()) if (s.classList.contains("running")) { s.classList.remove("running"); s.classList.add("err"); $(".secs .spin", s)?.remove(); }
    scheduleDraw();
  }
  scroll(tl);
}
function clearThinking() { if (S.thinking) { S.thinking.remove(); S.thinking = null; } }
function renderBusyLabel() {
  const l = $("#busy-label"); if (!l) return;
  l.innerHTML = "";
  if (S.busy) {
    const who = S.queue.current && S.queue.current.name ? ` · ${S.queue.current.name}` : "";
    l.append(el("span", "spin"), document.createTextNode(`執行中${who}`));
  } else if (S.queue.paused && S.queue.items.length) {
    l.appendChild(document.createTextNode(`排隊暫停 (${S.queue.items.length})`));
  }
}
function setBusy(b) {
  S.busy = b; $("#stop").classList.toggle("active", b);
  if (typeof bmDraw === "function") bmDraw();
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
function onLog(m) { if (!$("#show-log").checked) return; const tl = timeline(); tl.appendChild(el("div", "logline", m.text)); scroll(tl); }
function onEstop(m) {
  $("#estop-banner").classList.toggle("hidden", !m.on);
  document.body.classList.toggle("estopped", !!m.on);
  $("#estop-detail").textContent = m.on ? (m.text || "") : "";
  addSys(m.text);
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
  if (m.cam_meta) {
    for (const [id, info] of Object.entries(m.cam_meta)) {
      const c = S.cams[id];
      if (!c) continue;
      if (info.src_w) c.src_w = info.src_w;
      if (info.src_h) c.src_h = info.src_h;
      const f = document.getElementById("fps-" + id);
      if (f && info.t) f.textContent = `${Number(info.fps || 0).toFixed(1)} FPS · ${Math.max(0, Date.now() / 1000 - info.t).toFixed(1)} s · ${c.src_w}×${c.src_h}`;
    }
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
  g.lineWidth = lw; g.strokeStyle = color; g.shadowColor = "rgba(0,0,0,.6)"; g.shadowBlur = 4;
  const k = Math.min(18, w / 3, h / 3);                     // 角框加粗
  g.strokeRect(x, y, w, h); g.lineWidth = lw * 1.8; g.beginPath();
  for (const [px, py, dx, dy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) {
    g.moveTo(px + dx * k, py); g.lineTo(px, py); g.lineTo(px, py + dy * k);
  }
  g.stroke(); g.shadowBlur = 0;
  if (label) {
    const fs = Math.max(11, Math.min(14, 6 + lw * 3.2));
    g.font = `600 ${fs}px "Fira Sans", -apple-system, "PingFang TC", sans-serif`;
    const tw = g.measureText(label).width + 12, th = fs + 8, ty = y - th - 2 < r.y ? y + 2 : y - th - 2;
    g.fillStyle = color; roundRect(g, x, ty, tw, th, 5); g.fill();
    g.fillStyle = "#020617"; g.fillText(label, x + 6, ty + th - 6);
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
let _drawRaf = 0, _drawTimer = 0;
function scheduleDraw() {
  if (_drawRaf) return;
  _drawRaf = requestAnimationFrame(() => { _drawRaf = 0; drawOverlays(); });
}
function drawOverlays() {
  if (_drawTimer) { clearTimeout(_drawTimer); _drawTimer = 0; }
  const now = Date.now() / 1000;
  const yoloOn = $("#yolo-always").checked || [...S.active.values()].some(t => S.cfg && S.cfg.yolo_tools.includes(t)) || now < S.yoloHoldUntil;
  const dinoOn = S.dino && now < S.dinoHoldUntil;
  const first = Object.values(S.cams)[0];
  const dinoCam = (S.dino && S.cams[S.dino.camera]) || first;   // DINO 在哪一顆找的，就畫在那一格（2026-12-08 三顆相機）
  let nextWake = Infinity;
  if (now < S.yoloHoldUntil) nextWake = Math.min(nextWake, S.yoloHoldUntil - now);
  if (dinoOn) nextWake = Math.min(nextWake, S.dinoHoldUntil - now);
  for (const id in S.cams) {
    const c = S.cams[id], cv = c.canvas; if (!cv) continue;
    const dpr = window.devicePixelRatio || 1;
    const W = c.w || cv.clientWidth, H = c.h || cv.clientHeight;
    if (W && H) { c.w = W; c.h = H; }
    const want = []; let frozen = false, pip = false;
    if (c === dinoCam && dinoOn) {
      const age = now - S.dino.shownAt;
      const longRun = S.dino.tool === "go_to_object" && age > 5;
      if (S.dino.tool === "go_to_object" && age <= 5) nextWake = Math.min(nextWake, 5.05 - age);
      frozen = !longRun; pip = longRun && !!c.pip;
    }
    if (c.frozen && c.lastFrozen !== frozen) {
      c.lastFrozen = frozen;
      c.frozen.classList.toggle("hidden", !frozen); c.live.classList.toggle("hidden", frozen);
    }
    if (c.frozen && frozen && c.frozen.getAttribute("src") !== S.dino.image) c.frozen.setAttribute("src", S.dino.image);
    if (c.pip && c.lastPip !== pip) {
      c.lastPip = pip;
      c.pip.classList.toggle("hidden", !pip);
    }
    if (c.pip && pip) {
      const pi = $("img", c.pip), pc = $("canvas", c.pip);
      if (pi.getAttribute("src") !== S.dino.image) pi.setAttribute("src", S.dino.image);
      const pw = pc.clientWidth, ph = pc.clientHeight;
      if (pc.width !== Math.round(pw * dpr) || pc.height !== Math.round(ph * dpr)) { pc.width = Math.round(pw * dpr); pc.height = Math.round(ph * dpr); }
      const pg = pc.getContext("2d"); pg.setTransform(dpr, 0, 0, dpr, 0, 0); pg.clearRect(0, 0, pw, ph);
      const sw = S.dino.width || 1920, sh = S.dino.height || 1200; drawDino(pg, fitRect(pw, ph, sw, sh), S.dino, sw, sh, 1.2);
    }
    const yoloFresh = !frozen && c.conf.yolo && yoloOn && S.yolo && now - S.yolo.t < 1.5;
    if (yoloFresh) nextWake = Math.min(nextWake, 1.55 - (now - S.yolo.t));
    const needDraw = frozen || yoloFresh;
    if (needDraw || c.dirty) {
      if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
      const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
      if (frozen) {
        const sw = S.dino.width || 1920, sh = S.dino.height || 1200;
        drawDino(g, fitRect(W, H, sw, sh), S.dino, sw, sh, 2.2);
      } else if (yoloFresh) {
        drawYolo(g, fitRect(W, H, c.src_w, c.src_h), c.src_w, c.src_h, S.yolo, 2);
      }
      c.dirty = needDraw;
    }
    if (frozen) {
      const nm = S.dino.source === "vlm_person" ? "VLM 選人" : "DINO";
      want.push(["dino", S.dino.error ? nm + "・沒找到" : nm + "・" + S.dino.target + (S.dino.pending ? "・審核中" : "")]);
    } else {
      if (c.conf.enabled && c.hasVideo) want.push(["live", "LIVE"]);
      if (yoloFresh) want.push(["yolo", "YOLO"]);
      if (pip) want.push(["dino", (S.dino.source === "vlm_person" ? "VLM 選人" : "DINO") + (S.dino.pending ? "・審核中" : "")]);
    }
    const badges = c.badges, key = want.map(w => w.join(":")).join("|");
    if (badges && badges.dataset.key !== key) { badges.dataset.key = key; badges.innerHTML = ""; for (const [k, t] of want) badges.appendChild(el("span", "badge " + k, t)); }
  }
  if (Number.isFinite(nextWake)) {
    _drawTimer = setTimeout(scheduleDraw, Math.max(80, Math.ceil(nextWake * 1000)));
  }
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
$("#yolo-always").addEventListener("change", () => { send({ type: "yolo_always", enabled: $("#yolo-always").checked }); scheduleDraw(); });
// E-STOP：任何時候都能按（不管 agent 有沒有在跑）；Esc 也可以
$("#estop").addEventListener("click", () => send({ type: "estop" }));
$("#estop-release").addEventListener("click", () => { if (confirm("確定車子周圍安全、要解除緊急停止？")) send({ type: "estop_release" }); });
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !document.querySelector(".zoom")) { e.preventDefault(); send({ type: "estop" }); }   // 放大照片時 Esc 是關照片
});
for (const t of ["前面有什麼？不要動", "前面看到幾個人？不要動", "紙箱離你多遠？不要動", "你現在在哪裡？", "走到紙箱前面", "跟著我 1 分鐘"]) {
  const c = el("button", "chip", t); c.type = "button"; c.onclick = () => { $("#prompt").value = t; $("#prompt").focus(); }; $("#chips").appendChild(c);
}
// 配色（記在這台瀏覽器；讀不到 localStorage 就用預設）
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  document.querySelectorAll(".theme-switch button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.theme === t)));
  try { localStorage.setItem("nooa-theme", t); } catch (e) { /* 私密模式等：不記 */ }
}
document.querySelectorAll(".theme-switch button").forEach(b => b.addEventListener("click", () => setTheme(b.dataset.theme)));
let saved = null; try { saved = localStorage.getItem("nooa-theme"); } catch (e) { /* ignore */ }
setTheme(["graphite", "ivory"].includes(saved) ? saved : "graphite");

// ── 小地圖（前方相機右上角）─────────────────────────────────────────
// server 每秒推 5 次 {map, pose, path, goal}（frontend/server.py minimap_loop）；這裡在中間補動畫。
// 畫布 = 地面（車子在畫布的 MM.pivot 點，車頭朝上），CSS rotateX 斜放成跟在車子後面的視角。
// 路線只有導航目標在跑時才有（到站就是 null）：每一站各自出現、到站消失。
const MM = { pxPerM: 15, tilt: 50, pivotY: .64, planeW: 2.2, planeH: 2.8, planePivot: .78, staleMs: 3000 };
const mm = {
  root: $("#minimap"), cv: $("#minimap canvas"), video: $("#cam-front .video"),
  img: null, map: null, mapV: -1, pose: null, shown: null, path: null, goal: null,
  lastMsg: 0, raf: 0, lastT: 0, d: 0, dpr: 1, staleTimer: null,
};
function mmSize() {
  const h = mm.video.clientHeight, w = mm.video.clientWidth;
  const d = Math.round(Math.max(130, Math.min(230, Math.min(h * .36, w * .24))));
  if (d === mm.d && mm.dpr === (window.devicePixelRatio || 1)) return;
  mm.d = d; mm.dpr = window.devicePixelRatio || 1;
  mm.root.style.setProperty("--mm", d + "px"); mm.video.style.setProperty("--mm", d + "px");
  const cw = Math.round(d * MM.planeW), ch = Math.round(d * MM.planeH), px = cw / 2, py = ch * MM.planePivot;
  mm.cv.width = Math.round(cw * mm.dpr); mm.cv.height = Math.round(ch * mm.dpr);
  Object.assign(mm.cv.style, { width: cw + "px", height: ch + "px", left: (d / 2 - px) + "px", top: (d * MM.pivotY - py) + "px",
    transformOrigin: `${px}px ${py}px`, transform: `rotateX(${MM.tilt}deg)` });
  mmKick();
}
if (typeof ResizeObserver !== "undefined") new ResizeObserver(mmSize).observe(mm.video);
function mmShow(on) {
  mm.root.classList.toggle("hidden", !on); mm.video.classList.toggle("has-minimap", on);
  if (on) mmSize();
}
function onMinimap(m) {
  mm.lastMsg = performance.now();
  if (m.map && m.map.v !== mm.mapV) {
    mm.mapV = m.map.v; mm.map = m.map;
    const img = new Image();
    img.onload = () => { if (mm.mapV === m.map.v) { mm.img = img; mmKick(); } };
    img.src = `/minimap/map.png?v=${m.map.v}`;
  }
  mm.pose = m.pose; mm.path = m.path; mm.goal = m.goal;
  if (mm.pose && !mm.shown) mm.shown = { ...mm.pose };
  mmShow(!!(mm.map && mm.pose));
  clearTimeout(mm.staleTimer);                        // 斷線、離線：沒有新資料就收起來
  mm.staleTimer = setTimeout(() => mmShow(false), MM.staleMs);
  mmKick();
}
function mmKick() { if (!mm.raf) mm.raf = requestAnimationFrame(mmFrame); }
function mmFrame(t) {
  mm.raf = 0;
  const dt = mm.lastT ? Math.min(.1, (t - mm.lastT) / 1000) : .016; mm.lastT = t;
  let moving = false;
  if (mm.pose && mm.shown) {                          // 往最新位置平滑靠過去（5 Hz → 60 fps）
    const k = Math.min(1, dt * 9);
    const dyaw = ((mm.pose.yaw - mm.shown.yaw + 540) % 360) - 180;
    mm.shown.x += (mm.pose.x - mm.shown.x) * k; mm.shown.y += (mm.pose.y - mm.shown.y) * k; mm.shown.yaw += dyaw * k;
    moving = Math.hypot(mm.pose.x - mm.shown.x, mm.pose.y - mm.shown.y) > .002 || Math.abs(dyaw) > .05;
  }
  mmDraw(); bmDraw();
  if (moving) mmKick(); else mm.lastT = 0;
}
function mmDraw() {
  const g = mm.cv.getContext("2d"), W = mm.cv.width, H = mm.cv.height, p = mm.shown;
  g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = "#14181e"; g.fillRect(0, 0, W, H);
  if (!p || !mm.map) return;
  const s = MM.pxPerM * (mm.d / 200) * mm.dpr;      // 每公尺幾個畫布像素（小地圖大一點就看得一樣遠）
  // 畫布座標 = 車子在 pivot、車頭朝上；之後全部用 map 座標（公尺）畫
  g.translate(W / 2, H * MM.planePivot); g.scale(s, -s); g.rotate(Math.PI / 2 - p.yaw * Math.PI / 180); g.translate(-p.x, -p.y);
  if (mm.img) {
    const { resolution: r, origin: [ox, oy], height } = mm.map, k = r * height / mm.img.height;
    g.save(); g.translate(ox, oy + r * height); g.scale(k, -k); g.imageSmoothingEnabled = true; g.drawImage(mm.img, 0, 0); g.restore();
  }
  if (mm.path && mm.path.length > 1) {                // 跟 Foxglove 一樣：一條藍線，沒有特效
    g.beginPath(); g.moveTo(p.x, p.y);
    let start = 0, best = Infinity;                   // 從路線上離車子最近的點畫起（走過的不畫）
    mm.path.forEach(([x, y], i) => { const d = (x - p.x) ** 2 + (y - p.y) ** 2; if (d < best) { best = d; start = i; } });
    for (let i = start; i < mm.path.length; i++) g.lineTo(mm.path[i][0], mm.path[i][1]);
    g.strokeStyle = "#248eff"; g.lineWidth = 3.2 * mm.dpr / s; g.lineJoin = g.lineCap = "round"; g.stroke();
  }
  if (mm.goal) {
    g.beginPath(); g.arc(mm.goal[0], mm.goal[1], 5.5 * mm.dpr / s, 0, Math.PI * 2);
    g.fillStyle = "#248eff"; g.fill(); g.lineWidth = 2 * mm.dpr / s; g.strokeStyle = "#fff"; g.stroke();
  }
}

// ── 展開的整張地圖（點小地圖打開）────────────────────────────────────
// 上 = map +y（跟 Foxglove 一樣，不跟車頭轉）。點一個點 → 橘色目標＋確認列 → 送出 = {type:"map_goal", x, y}；
// 車頭朝行進方向（車子現在的位置 → 目標）由 server 算（robot/minimap.py map_goal），這裡畫的箭頭用同一個算法。
// 滾輪縮放、拖曳移動；拖曳超過 5 px 不算點選。Esc：先取消目標，再按一次收起。
const BM = { minGoalM: .3, dragPx: 5 };
const bm = { root: $("#bigmap"), cv: $("#bigmap canvas"), bar: $("#bm-confirm"), open: false,
  view: null, pick: null, ptr: null, dpr: 1 };
function bmOpen(on) {
  bm.open = on; bm.root.classList.toggle("hidden", !on);
  bm.pick = null; bm.view = null;
  if (on) bmResize(); else mm.root.focus({ preventScroll: true });
}
mm.root.addEventListener("click", () => bmOpen(true));
mm.root.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); bmOpen(true); } });
$("#bm-close").addEventListener("click", () => bmOpen(false));
document.addEventListener("keydown", e => {
  if (e.key !== "Escape" || !bm.open) return;
  if (bm.pick) { bm.pick = null; bmDraw(); } else bmOpen(false);
});
function bmResize() {
  const r = bm.cv.getBoundingClientRect(); bm.dpr = window.devicePixelRatio || 1;
  bm.cv.width = Math.max(1, Math.round(r.width * bm.dpr)); bm.cv.height = Math.max(1, Math.round(r.height * bm.dpr));
  bmDraw();
}
if (typeof ResizeObserver !== "undefined") new ResizeObserver(() => { if (bm.open) bmResize(); }).observe(bm.root);
function bmSize() { return [bm.cv.width / bm.dpr, bm.cv.height / bm.dpr]; }
function bmFit() {                                    // 整張地圖放進畫面（換圖也重新放）
  const { resolution: r, origin: [ox, oy], width, height } = mm.map, [W, H] = bmSize(), mw = width * r, mh = height * r;
  bm.view = { s: Math.min(W / mw, H / mh) * .94, cx: ox + mw / 2, cy: oy + mh / 2, v: mm.mapV };
}
function bmToScreen(x, y) { const [W, H] = bmSize(), v = bm.view; return [W / 2 + (x - v.cx) * v.s, H / 2 - (y - v.cy) * v.s]; }
function bmToMap(px, py) { const [W, H] = bmSize(), v = bm.view; return [v.cx + (px - W / 2) / v.s, v.cy - (py - H / 2) / v.s]; }
function bmLocal(e) { const r = bm.cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
bm.cv.addEventListener("pointerdown", e => {
  if (!bm.view) return;
  bm.ptr = { id: e.pointerId, start: bmLocal(e), last: bmLocal(e), moved: false };
  bm.cv.setPointerCapture(e.pointerId);
});
bm.cv.addEventListener("pointermove", e => {
  const p = bm.ptr; if (!p || p.id !== e.pointerId) return;
  const [x, y] = bmLocal(e);
  if (!p.moved && Math.hypot(x - p.start[0], y - p.start[1]) > BM.dragPx) { p.moved = true; bm.cv.classList.add("panning"); }
  if (p.moved) { bm.view.cx -= (x - p.last[0]) / bm.view.s; bm.view.cy += (y - p.last[1]) / bm.view.s; bmDraw(); }
  p.last = [x, y];
});
function bmPointerEnd(e) {
  const p = bm.ptr; if (!p || p.id !== e.pointerId) return;
  bm.ptr = null; bm.cv.classList.remove("panning");
  if (!p.moved && e.type === "pointerup") { const [x, y] = bmToMap(...p.start); bm.pick = { x, y }; bmDraw(); }
}
bm.cv.addEventListener("pointerup", bmPointerEnd);
bm.cv.addEventListener("pointercancel", bmPointerEnd);
bm.cv.addEventListener("wheel", e => {               // 以游標為中心縮放
  if (!bm.view) return;
  e.preventDefault();
  const [px, py] = bmLocal(e), [mx, my] = bmToMap(px, py);
  bm.view.s = Math.max(2, Math.min(400, bm.view.s * Math.exp(-e.deltaY * .0015)));
  const [nx, ny] = bmToMap(px, py); bm.view.cx += mx - nx; bm.view.cy += my - ny;
  bmDraw();
}, { passive: false });
$("#bm-confirm .bm-cancel").addEventListener("click", () => { bm.pick = null; bmDraw(); });
$("#bm-confirm .bm-send").addEventListener("click", () => {
  if (!bm.pick || bmWhyNot()) return;
  send({ type: "map_goal", x: +bm.pick.x.toFixed(3), y: +bm.pick.y.toFixed(3) });
  bm.pick = null; bmDraw();                           // 之後畫面上看 Nav2 的路線（藍線）和終點
});
function bmPose() { return mm.shown || mm.pose; }
function bmHeading(p, g) { return Math.atan2(g.y - p.y, g.x - p.x) * 180 / Math.PI; }   // 跟 server 的 map_goal 一樣
function bmWhyNot() {                                 // 現在不能送的原因（server 也會再擋一次）
  const p = bmPose();
  if (document.body.classList.contains("estopped")) return "緊急停止中";
  if (S.online === false) return "車子沒連上";
  if (S.busy) return "車子執行中，先按停或等它做完";
  if (!p) return "還不知道車子位置";
  if (Math.hypot(bm.pick.x - p.x, bm.pick.y - p.y) < BM.minGoalM) return "離車子太近";
  return "";
}
function bmArrow(g, x, y, deg, size, fill) {          // 尖端朝 deg（map 角度，逆時針）；畫布 y 朝下所以取負
  g.save(); g.translate(x, y); g.rotate(-deg * Math.PI / 180); g.scale(size / 20, size / 20);
  g.beginPath(); g.moveTo(10, 0); g.lineTo(-10, 8); g.lineTo(-4.5, 0); g.lineTo(-10, -8); g.closePath();
  g.fillStyle = fill; g.shadowColor = "rgba(0,0,0,.6)"; g.shadowBlur = 3; g.fill();
  g.shadowBlur = 0; g.lineWidth = 1.6; g.strokeStyle = "#fff"; g.stroke(); g.restore();
}
function bmDraw() {
  if (!bm.open) return;
  const g = bm.cv.getContext("2d");
  g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = "#14181e"; g.fillRect(0, 0, bm.cv.width, bm.cv.height);
  bmBar();
  if (!mm.map) return;
  if (!bm.view || bm.view.v !== mm.mapV) bmFit();
  g.setTransform(bm.dpr, 0, 0, bm.dpr, 0, 0);
  const v = bm.view, p = bmPose();
  if (mm.img) {
    const { resolution: r, origin: [ox, oy], width, height } = mm.map, [l, t] = bmToScreen(ox, oy + height * r);
    g.imageSmoothingEnabled = v.s * r < 3;            // 放很大時一格一格看清楚
    g.drawImage(mm.img, l, t, width * r * v.s, height * r * v.s);
  }
  if (mm.path && mm.path.length > 1) {
    g.beginPath(); mm.path.forEach(([x, y], i) => { const [sx, sy] = bmToScreen(x, y); i ? g.lineTo(sx, sy) : g.moveTo(sx, sy); });
    g.strokeStyle = "#248eff"; g.lineWidth = 3; g.lineJoin = g.lineCap = "round"; g.stroke();
  }
  if (mm.goal) {
    const [sx, sy] = bmToScreen(...mm.goal);
    g.beginPath(); g.arc(sx, sy, 6, 0, Math.PI * 2); g.fillStyle = "#248eff"; g.fill(); g.lineWidth = 2; g.strokeStyle = "#fff"; g.stroke();
  }
  if (bm.pick) {
    const [gx, gy] = bmToScreen(bm.pick.x, bm.pick.y);
    if (p) {                                          // 虛線：車子 → 目標（大概的方向，實際路線由 Nav2 規劃）
      const [rx, ry] = bmToScreen(p.x, p.y);
      g.setLineDash([6, 6]); g.beginPath(); g.moveTo(rx, ry); g.lineTo(gx, gy);
      g.strokeStyle = "rgba(251,191,36,.85)"; g.lineWidth = 2; g.stroke(); g.setLineDash([]);
      bmArrow(g, gx, gy, bmHeading(p, bm.pick), 22, "#f59e0b");
    } else {
      g.beginPath(); g.arc(gx, gy, 7, 0, Math.PI * 2); g.fillStyle = "#f59e0b"; g.fill(); g.lineWidth = 2; g.strokeStyle = "#fff"; g.stroke();
    }
  }
  if (p) { const [rx, ry] = bmToScreen(p.x, p.y); bmArrow(g, rx, ry, p.yaw, 24, "#eb2828"); }
}
function bmBar() {                                    // 確認列：目標座標、到了之後車頭朝向、不能送的原因
  bm.bar.classList.toggle("hidden", !bm.pick);
  if (!bm.pick) return;
  const p = bmPose(), why = bmWhyNot(), t = bm.bar.querySelector(".bm-goal");
  t.textContent = `目標 (${bm.pick.x.toFixed(2)}, ${bm.pick.y.toFixed(2)})` + (p ? `・車頭朝 ${bmHeading(p, bm.pick).toFixed(0)}°` : "");
  if (why) t.appendChild(el("span", "why", why));
  bm.bar.querySelector(".bm-send").disabled = !!why;
}

connect();
scheduleDraw();
