/* Localise-then-plan sandbox: a toy 2D re-enactment of study/localise.py (BeliefGrid),
   study/waypoints.py (_plan) and study/evaluate.py (_planner_override). Plain JS, no deps.
   window.mountSandbox(containerElement) */
(function () {
  "use strict";
  var W = 30, H = 20, CELL_M = 0.5, MAX_STEPS = 200, RANGE_CELLS = 20; // 10 m depth range
  var KAPPA = 3, SIGMA = 0.5, LOGD_SD = 0.4, OUTLIER_P = 0.25;
  var COST_FREE = 1, COST_OBST = 8, COST_UNK = 1.5;
  var START = { x: 4, y: 4, h: 0 };
  // heading convention (screen): 0 = east, 90 = north (up), 180 = west, 270 = south
  var DIRS = { 0: [1, 0], 90: [0, -1], 180: [-1, 0], 270: [0, 1] };

  var CSS = [
    ".sbx-root{font-family:inherit;color:var(--ink,#1f1d1a);background:var(--card,#fffdf9);border:1px solid var(--line,#ddd7cc);border-radius:10px;padding:12px;max-width:880px;box-sizing:border-box;}",
    ".sbx-root *{box-sizing:border-box;}",
    ".sbx-controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px;}",
    ".sbx-btn{font:inherit;font-size:14px;padding:5px 12px;border:1px solid var(--line,#ddd7cc);background:var(--paper,#f8f6f1);color:var(--ink,#1f1d1a);border-radius:6px;cursor:pointer;}",
    ".sbx-btn:hover{border-color:var(--blue,#2f6fb5);}",
    ".sbx-btn:focus-visible,.sbx-range:focus-visible{outline:2px solid var(--blue,#2f6fb5);outline-offset:2px;}",
    ".sbx-sliders{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:6px 16px;margin-bottom:10px;font-size:13px;}",
    ".sbx-sliders label{display:flex;flex-direction:column;gap:2px;color:var(--muted,#6b665e);}",
    ".sbx-sliders label span b{color:var(--ink,#1f1d1a);font-weight:600;}",
    ".sbx-range{width:100%;accent-color:var(--blue,#2f6fb5);}",
    ".sbx-check{font-size:13px;color:var(--muted,#6b665e);display:flex;align-items:center;gap:4px;}",
    ".sbx-canvas{display:block;width:100%;border-radius:6px;}",
    ".sbx-row{display:flex;flex-wrap:wrap;gap:12px;margin-top:10px;}",
    ".sbx-mini{flex:1 1 180px;min-width:160px;}",
    ".sbx-mini h4,.sbx-log h4{margin:0 0 4px;font-size:13px;font-weight:600;}",
    ".sbx-mini p{margin:4px 0 0;font-size:12px;color:var(--muted,#6b665e);line-height:1.4;}",
    ".sbx-log{flex:2 1 300px;font-size:13px;line-height:1.5;}",
    ".sbx-log ol{margin:0;padding-left:20px;}",
    ".sbx-log li{margin:2px 0;}",
    ".sbx-tag{display:inline-block;padding:0 6px;border-radius:4px;font-weight:600;color:#fff;}",
    ".sbx-status{font-size:14px;font-weight:600;margin:6px 0;}",
    ".sbx-legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--muted,#6b665e);margin-top:8px;}",
    ".sbx-legend span{display:inline-flex;align-items:center;gap:5px;}",
    ".sbx-sw{display:inline-block;width:14px;height:14px;border-radius:3px;border:1px solid var(--line,#ddd7cc);}",
    ".sbx-note{font-size:12px;color:var(--muted,#6b665e);margin-top:8px;line-height:1.45;}"
  ].join("\n");

  function injectCss() {
    if (document.getElementById("sbx-style")) return;
    var s = document.createElement("style");
    s.id = "sbx-style";
    s.textContent = CSS;
    document.head.appendChild(s);
  }

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(rng) {
    var u = 1 - rng(), v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function wrapDeg(a) { a = ((a + 180) % 360 + 360) % 360 - 180; return a; }
  function idx(x, y) { return y * W + x; }
  function inside(x, y) { return x >= 0 && y >= 0 && x < W && y < H; }

  // ---------- world ----------
  function buildWalls() {
    var wall = new Uint8Array(W * H), x, y;
    for (x = 0; x < W; x++) { wall[idx(x, 0)] = 1; wall[idx(x, H - 1)] = 1; }
    for (y = 0; y < H; y++) { wall[idx(0, y)] = 1; wall[idx(W - 1, y)] = 1; }
    for (y = 1; y < H - 1; y++) if (y !== 15 && y !== 16) wall[idx(11, y)] = 1;   // room A | B, door rows 15-16
    for (y = 1; y <= 10; y++) if (y !== 6 && y !== 7) wall[idx(20, y)] = 1;       // room B | C, door rows 6-7
    for (x = 21; x < W - 1; x++) wall[idx(x, 10)] = 1;                             // room C floor
    wall[idx(5, 10)] = 1; wall[idx(6, 10)] = 1; wall[idx(15, 4)] = 1; wall[idx(16, 4)] = 1; // furniture
    return wall;
  }
  var WALL = buildWalls();

  function lineOfSight(x0, y0, x1, y1) { // cell centres; blocked by any wall cell strictly between
    var dx = x1 - x0, dy = y1 - y0, n = Math.ceil(Math.max(Math.abs(dx), Math.abs(dy)) * 4);
    for (var i = 1; i < n; i++) {
      var cx = Math.round(x0 + dx * i / n), cy = Math.round(y0 + dy * i / n);
      if ((cx === x1 && cy === y1) || (cx === x0 && cy === y0)) continue;
      if (WALL[idx(cx, cy)]) return false;
    }
    return true;
  }

  function pickSource(seed) {
    var rng = mulberry32(seed * 2654435761 + 17), cand = [];
    for (var y = 1; y < H - 1; y++) for (var x = 12; x < W - 1; x++) {
      if (WALL[idx(x, y)]) continue;
      if (!lineOfSight(START.x, START.y, x, y)) cand.push([x, y]);
    }
    var c = cand[Math.floor(rng() * cand.length)];
    return { x: c[0], y: c[1] };
  }

  // ---------- episode ----------
  function newEpisode(seed, params) {
    var ep = {
      seed: seed, src: pickSource(seed), rng: mulberry32(seed * 7919 + 13),
      x: START.x, y: START.y, h: START.h, t: 0, done: false, success: false,
      known: new Uint8Array(W * H),       // 0 unknown, 1 free, 2 obstacle (agent's own map)
      visited: new Uint8Array(W * H), blocked: {}, seenPose: {},
      logp: new Float64Array(W * H), stepLik: null, est: null,
      trail: [[START.x, START.y]], path: null, last: null, updates: 0, params: params
    };
    ep.visited[idx(ep.x, ep.y)] = 1;
    ep.lastReveal = reveal(ep);
    return ep;
  }

  function reveal(ep) { // "depth": 90 deg FOV, 10 m, line of sight
    var nFree = 0, nObs = 0;
    for (var y = 0; y < H; y++) for (var x = 0; x < W; x++) {
      var dx = x - ep.x, dy = y - ep.y, r = Math.hypot(dx, dy);
      if (r > RANGE_CELLS) continue;
      if (r > 0) {
        var ang = Math.atan2(-dy, dx) * 180 / Math.PI;
        if (Math.abs(wrapDeg(ang - ep.h)) > 45) continue;
        if (!lineOfSight(ep.x, ep.y, x, y)) continue;
      }
      var k = idx(x, y), v = WALL[k] ? 2 : 1;
      if (ep.known[k] !== v) { if (v === 1) nFree++; else nObs++; }
      ep.known[k] = v;
    }
    return { free: nFree, obs: nObs };
  }

  function goalHead(ep) { // simulated aux head: bearing relative to heading (+ = left), log1p distance
    var dx = (ep.src.x - ep.x) * CELL_M, dy = (ep.src.y - ep.y) * CELL_M, d = Math.hypot(dx, dy);
    var worldTrue = Math.atan2(-dy, dx) * 180 / Math.PI;
    var relTrue = wrapDeg(worldTrue - ep.h), rel, outlier = false;
    if (ep.rng() < OUTLIER_P) { rel = ep.rng() * 360 - 180; outlier = true; }
    else rel = wrapDeg(relTrue + ep.params.noise * gauss(ep.rng));
    var lHat = Math.log1p(d) + LOGD_SD * gauss(ep.rng);
    return { d: d, relTrue: relTrue, rel: rel, outlier: outlier, lHat: lHat, bearingWorld: ep.h + rel };
  }

  function beliefUpdate(ep, gh) { // BeliefGrid.update + _add (kappa 3, sigma 0.5)
    var key = ep.x + "," + ep.y + "," + ep.h;
    if (ep.seenPose[key]) return false;
    ep.seenPose[key] = 1; ep.updates++;
    var decay = ep.params.decay, b = gh.bearingWorld * Math.PI / 180, lik = new Float64Array(W * H);
    for (var y = 0; y < H; y++) for (var x = 0; x < W; x++) {
      var k = idx(x, y), dx = (x - ep.x) * CELL_M, dy = (y - ep.y) * CELL_M, dist = Math.hypot(dx, dy);
      var r = Math.log1p(dist) - gh.lHat;
      lik[k] = KAPPA * Math.cos(Math.atan2(-dy, dx) - b) - r * r / (2 * SIGMA * SIGMA);
      if (decay < 1) ep.logp[k] *= decay;
      ep.logp[k] += lik[k];
    }
    ep.stepLik = lik;
    return true;
  }

  function argmax(a) { var bi = 0; for (var i = 1; i < a.length; i++) if (a[i] > a[bi]) bi = i; return { x: bi % W, y: Math.floor(bi / W) }; }

  function edgeKey(a, b) { return a < b ? a + ":" + b : b + ":" + a; }

  function plan(ep, gx, gy) { // Dijkstra, 4-connected, on the agent's own map (waypoints._plan)
    var N = W * H, dist = new Float64Array(N).fill(Infinity), prev = new Int32Array(N).fill(-1), done = new Uint8Array(N);
    var s = idx(ep.x, ep.y), g = idx(gx, gy);
    dist[s] = 0;
    for (;;) {
      var u = -1, best = Infinity;
      for (var i = 0; i < N; i++) if (!done[i] && dist[i] < best) { best = dist[i]; u = i; }
      if (u < 0) return null;
      if (u === g) break;
      done[u] = 1;
      var ux = u % W, uy = Math.floor(u / W);
      for (var hd in DIRS) {
        var nx = ux + DIRS[hd][0], ny = uy + DIRS[hd][1];
        if (!inside(nx, ny)) continue;
        var v = idx(nx, ny);
        if (ep.blocked[edgeKey(u, v)]) continue;
        var c = (ep.visited[v] || ep.known[v] === 1) ? COST_FREE : (ep.known[v] === 2 ? COST_OBST : COST_UNK);
        if (dist[u] + c < dist[v]) { dist[v] = dist[u] + c; prev[v] = u; }
      }
    }
    var path = [], c2 = g;
    while (c2 >= 0) { path.push([c2 % W, Math.floor(c2 / W)]); c2 = prev[c2]; }
    path.reverse();
    return path;
  }

  function turnToward(ep, nx, ny) { // worker.planner_action: turn toward next cell or FORWARD
    var want = nx > ep.x ? 0 : nx < ep.x ? 180 : ny < ep.y ? 90 : 270;
    var turn = ((want - ep.h) % 360 + 360) % 360;
    return turn === 0 ? "FORWARD" : turn === 90 ? "LEFT" : turn === 270 ? "RIGHT" : "LEFT";
  }

  function step(ep) {
    if (ep.done) return;
    var rec = { t: ep.t, pose: [ep.x, ep.y, ep.h], reveal: ep.lastReveal };
    var gh = goalHead(ep);
    rec.gh = gh;
    rec.updated = beliefUpdate(ep, gh);
    if (!rec.updated) ep.stepLik = null;
    var est = argmax(ep.logp);
    ep.est = est;
    rec.est = est;
    rec.estErr = Math.hypot(est.x - ep.src.x, est.y - ep.src.y) * CELL_M;
    var dEst = Math.hypot(est.x - ep.x, est.y - ep.y) * CELL_M, action = null;
    rec.dEst = dEst;
    ep.path = null;
    if (dEst >= ep.params.handover - 1e-9) {
      var p = plan(ep, est.x, est.y);
      if (p && p.length > 1) {
        ep.path = p;
        action = turnToward(ep, p[1][0], p[1][1]);
        rec.who = "planner";
        rec.why = "估计点距 agent " + dEst.toFixed(1) + " m ≥ handover 半径 " + ep.params.handover.toFixed(1) + " m";
      } else {
        rec.why = "planner 找不到路径，交还 policy";
      }
    } else {
      rec.why = "估计点距 agent " + dEst.toFixed(1) + " m < handover 半径 " + ep.params.handover.toFixed(1) + " m";
    }
    if (!action) { // learned policy stand-in
      rec.who = "policy";
      var sx = ep.src.x - ep.x, sy = ep.src.y - ep.y;
      if (sx === 0 && sy === 0) { action = "STOP"; rec.policyNote = "已在声源格，policy 输出 STOP"; }
      else if (Math.abs(sx) + Math.abs(sy) === 1) { action = turnToward(ep, ep.src.x, ep.src.y); rec.policyNote = "声源就在相邻格，policy 走最后一步"; }
      else {
        var r = ep.rng();
        action = r < 0.6 ? "FORWARD" : r < 0.8 ? "LEFT" : "RIGHT";
        rec.policyNote = "声源不在旁边，模拟 policy 的随机探索一步";
      }
    }
    rec.action = action;
    // apply
    if (action === "STOP") { ep.done = true; ep.success = ep.x === ep.src.x && ep.y === ep.src.y; }
    else if (action === "LEFT") ep.h = (ep.h + 90) % 360;
    else if (action === "RIGHT") ep.h = (ep.h + 270) % 360;
    else {
      var nx = ep.x + DIRS[ep.h][0], ny = ep.y + DIRS[ep.h][1];
      if (!inside(nx, ny) || WALL[idx(nx, ny)]) {
        rec.bump = true;
        ep.blocked[edgeKey(idx(ep.x, ep.y), idx(nx, ny))] = 1;
        if (inside(nx, ny)) ep.known[idx(nx, ny)] = 2;
      } else { ep.x = nx; ep.y = ny; ep.visited[idx(nx, ny)] = 1; ep.trail.push([nx, ny]); }
    }
    ep.t++;
    if (!ep.done) {
      ep.lastReveal = reveal(ep);
      if (ep.t >= MAX_STEPS) { ep.done = true; ep.success = false; rec.timeout = true; }
    }
    ep.last = rec;
  }

  // ---------- drawing ----------
  function cssVar(el, name, fb) {
    var v = getComputedStyle(el).getPropertyValue(name);
    return v && v.trim() ? v.trim() : fb;
  }
  function hexToRgb(h) {
    h = h.replace("#", ""); if (h.length === 3) h = h.replace(/./g, "$&$&");
    var n = parseInt(h, 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function rgba(hex, a) { var c = hexToRgb(hex); return "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + a + ")"; }
  var HEAT = "#1f8a8a"; // teal: belief heat (not agent blue / source orange)

  function softmax(a) {
    var m = -Infinity, i, out = new Float64Array(a.length), s = 0;
    for (i = 0; i < a.length; i++) if (a[i] > m) m = a[i];
    for (i = 0; i < a.length; i++) { out[i] = Math.exp(a[i] - m); s += out[i]; }
    var mx = 0; for (i = 0; i < a.length; i++) { out[i] /= s; if (out[i] > mx) mx = out[i]; }
    return { p: out, max: mx };
  }

  function sizeCanvas(cv, cssW) {
    var dpr = window.devicePixelRatio || 1, cssH = cssW * H / W;
    cv.style.height = cssH + "px";
    cv.width = Math.round(cssW * dpr); cv.height = Math.round(cssH * dpr);
    var ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: cssW, h: cssH, s: cssW / W };
  }

  function drawArrow(ctx, cx, cy, h, r, col) {
    var a = -h * Math.PI / 180;
    ctx.save(); ctx.translate(cx, cy); ctx.rotate(a);
    ctx.beginPath(); ctx.moveTo(r, 0); ctx.lineTo(-r * 0.7, r * 0.65); ctx.lineTo(-r * 0.35, 0); ctx.lineTo(-r * 0.7, -r * 0.65); ctx.closePath();
    ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = "#fff"; ctx.stroke(); ctx.restore();
  }
  function drawStar(ctx, cx, cy, r, col) {
    ctx.beginPath();
    for (var i = 0; i < 10; i++) {
      var rr = i % 2 ? r * 0.45 : r, a = -Math.PI / 2 + i * Math.PI / 5;
      ctx.lineTo(cx + rr * Math.cos(a), cy + rr * Math.sin(a));
    }
    ctx.closePath(); ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = "#fff"; ctx.stroke();
  }

  function mount(root) {
    injectCss();
    var C = {
      paper: cssVar(root, "--paper", "#f8f6f1"), card: cssVar(root, "--card", "#fffdf9"), ink: cssVar(root, "--ink", "#1f1d1a"),
      muted: cssVar(root, "--muted", "#6b665e"), line: cssVar(root, "--line", "#ddd7cc"), blue: cssVar(root, "--blue", "#2f6fb5"),
      orange: cssVar(root, "--orange", "#d9822b"), green: cssVar(root, "--green", "#3d8b5f"), red: cssVar(root, "--red", "#c0392b"),
      grey: cssVar(root, "--grey", "#8d867a")
    };
    var uid = "sbx" + Math.floor(Math.random() * 1e6);
    var box = document.createElement("div");
    box.className = "sbx-root";
    box.innerHTML =
      '<div class="sbx-controls">' +
      '<button type="button" class="sbx-btn" id="' + uid + '-step">单步</button>' +
      '<button type="button" class="sbx-btn" id="' + uid + '-play">播放</button>' +
      '<button type="button" class="sbx-btn" id="' + uid + '-reset">重置</button>' +
      '<button type="button" class="sbx-btn" id="' + uid + '-src">换一个声源位置</button>' +
      '<label class="sbx-check"><input type="checkbox" id="' + uid + '-walls"> 显示真实墙体</label>' +
      '</div>' +
      '<div class="sbx-sliders">' +
      '<label for="' + uid + '-decay"><span>belief decay（每次更新旧证据 × 该值）：<b id="' + uid + '-decay-v"></b></span><input class="sbx-range" type="range" id="' + uid + '-decay" min="0.5" max="1" step="0.01" value="0.85"></label>' +
      '<label for="' + uid + '-noise"><span>goal head 方位噪声 sd：<b id="' + uid + '-noise-v"></b></span><input class="sbx-range" type="range" id="' + uid + '-noise" min="0" max="60" step="1" value="20"></label>' +
      '<label for="' + uid + '-ho"><span>handover 半径：<b id="' + uid + '-ho-v"></b></span><input class="sbx-range" type="range" id="' + uid + '-ho" min="0.5" max="3" step="0.5" value="0.5"></label>' +
      '</div>' +
      '<div class="sbx-status" id="' + uid + '-status" aria-live="polite"></div>' +
      '<canvas class="sbx-canvas" id="' + uid + '-map" role="img" aria-label="agent 自己的地图、belief 热力图、规划路径"></canvas>' +
      '<div class="sbx-legend" id="' + uid + '-legend"></div>' +
      '<div class="sbx-row">' +
      '<div class="sbx-mini"><h4>本步单独的 likelihood</h4><canvas class="sbx-canvas" id="' + uid + '-lik" role="img" aria-label="本步 likelihood"></canvas><p>一次预测 = 一个“锥形（方位）× 圆环（距离）”。</p></div>' +
      '<div class="sbx-mini"><h4>累积 posterior（softmax of logp）</h4><canvas class="sbx-canvas" id="' + uid + '-post" role="img" aria-label="累积 posterior"></canvas><p>不同位置的锥形相交 → 三角定位。</p></div>' +
      '<div class="sbx-log"><h4>本步发生了什么</h4><ol id="' + uid + '-log"></ol></div>' +
      '</div>' +
      '<div class="sbx-note">说明：goal head 在真实系统里是 policy 的 GRU 隐状态上的一个 linear layer，训练时用模拟器给的距离/方位做 MSE 辅助监督，测试时 agent 看不到任何目标信息；这里用“真值 + 噪声（含约 25% 完全随机的 outlier）”模拟它的输出。policy 的近距离行为也是简化规则（相邻格才走向声源，到格上才 STOP，否则随机探索一步）。belief 更新公式、planner 代价（已见空地/走过 1、已见障碍 8、未知 1.5、撞过的边不可走）和 handover 判定与代码一致；格子 0.5 m。</div>';
    root.appendChild(box);
    function $(s) { return document.getElementById(uid + "-" + s); }

    var legendItems = [
      ["sw", "#e4dfd5", "未知（agent 还没看见）"], ["sw", rgba(C.green, 0.18), "已见空地"], ["sw", rgba(C.green, 0.45), "走过的格子"],
      ["sw", C.red, "已见障碍 / 撞到的墙"], ["sw", rgba(HEAT, 0.7), "belief 概率（越深越可能）"],
      ["arrow", C.blue, "agent 及朝向"], ["star", C.orange, "真实声源（agent 看不到）"],
      ["x", C.ink, "belief 最可能位置（估计）"], ["ring", C.ink, "handover 半径"], ["dash", C.blue, "planner 规划路径"],
      ["trail", C.blue, "走过的轨迹"], ["sw", "rgba(0,0,0,0)", "（勾选后）真实墙体轮廓"]
    ];
    var lg = $("legend");
    legendItems.forEach(function (it) {
      var s = document.createElement("span"), m;
      if (it[0] === "sw") { m = '<i class="sbx-sw" style="background:' + it[1] + (it[2].indexOf("真实墙体") >= 0 ? ';border:1.5px solid ' + C.grey : '') + '"></i>'; }
      else {
        var svg = '<svg width="16" height="14" viewBox="0 0 16 14" aria-hidden="true">';
        if (it[0] === "arrow") svg += '<path d="M15 7 L3 1 L6 7 L3 13Z" fill="' + it[1] + '"/>';
        if (it[0] === "star") svg += '<path d="M8 0 L10 5 L15 5 L11 8.5 L12.5 14 L8 10.5 L3.5 14 L5 8.5 L1 5 L6 5Z" fill="' + it[1] + '"/>';
        if (it[0] === "x") svg += '<path d="M3 2 L13 12 M13 2 L3 12" stroke="' + it[1] + '" stroke-width="2.5"/>';
        if (it[0] === "ring") svg += '<circle cx="8" cy="7" r="5.5" fill="none" stroke="' + it[1] + '" stroke-width="1.3"/>';
        if (it[0] === "dash") svg += '<path d="M0 7 H16" stroke="' + it[1] + '" stroke-width="2" stroke-dasharray="3 2"/>';
        if (it[0] === "trail") svg += '<path d="M0 7 H16" stroke="' + it[1] + '" stroke-opacity="0.35" stroke-width="3"/>';
        m = svg + "</svg>";
      }
      s.innerHTML = m + it[2];
      lg.appendChild(s);
    });

    var params = { decay: 0.85, noise: 20, handover: 0.5 };
    var seed = 2, ep = newEpisode(seed, params), timer = null, showWalls = false;
    var reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    function syncLabels() {
      $("decay-v").textContent = params.decay.toFixed(2);
      $("noise-v").textContent = params.noise.toFixed(0) + "°";
      $("ho-v").textContent = params.handover.toFixed(1) + " m";
    }

    function drawMap() {
      var cv = $("map"), cw = Math.min(box.clientWidth - 24, 856);
      var S = sizeCanvas(cv, Math.max(cw, 200)), ctx = S.ctx, s = S.s, x, y, k;
      ctx.fillStyle = C.card; ctx.fillRect(0, 0, S.w, S.h);
      for (y = 0; y < H; y++) for (x = 0; x < W; x++) {
        k = idx(x, y);
        ctx.fillStyle = ep.known[k] === 2 ? C.red : ep.visited[k] ? rgba(C.green, 0.45) : ep.known[k] === 1 ? rgba(C.green, 0.18) : "#e4dfd5";
        ctx.fillRect(x * s, y * s, s, s);
      }
      // belief heat
      var sm = softmax(ep.logp);
      if (ep.updates > 0) for (k = 0; k < W * H; k++) {
        var a = sm.p[k] / sm.max;
        if (a < 0.02) continue;
        ctx.fillStyle = rgba(HEAT, 0.75 * Math.sqrt(a));
        ctx.fillRect((k % W) * s, Math.floor(k / W) * s, s, s);
      }
      // grid lines
      ctx.strokeStyle = rgba(C.line, 0.6); ctx.lineWidth = 0.5; ctx.beginPath();
      for (x = 0; x <= W; x++) { ctx.moveTo(x * s, 0); ctx.lineTo(x * s, S.h); }
      for (y = 0; y <= H; y++) { ctx.moveTo(0, y * s); ctx.lineTo(S.w, y * s); }
      ctx.stroke();
      if (showWalls) {
        ctx.strokeStyle = C.grey; ctx.lineWidth = 1.5;
        for (k = 0; k < W * H; k++) if (WALL[k]) ctx.strokeRect((k % W) * s + 1.5, Math.floor(k / W) * s + 1.5, s - 3, s - 3);
      }
      // trail
      ctx.strokeStyle = rgba(C.blue, 0.35); ctx.lineWidth = Math.max(2, s * 0.15); ctx.lineJoin = "round"; ctx.beginPath();
      ep.trail.forEach(function (p, i) { var px = (p[0] + 0.5) * s, py = (p[1] + 0.5) * s; if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
      ctx.stroke();
      // planned path
      if (ep.path && !ep.done) {
        ctx.setLineDash([5, 4]); ctx.strokeStyle = C.blue; ctx.lineWidth = 2; ctx.beginPath();
        ep.path.forEach(function (p, i) { var px = (p[0] + 0.5) * s, py = (p[1] + 0.5) * s; if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
        ctx.stroke(); ctx.setLineDash([]);
      }
      // source
      drawStar(ctx, (ep.src.x + 0.5) * s, (ep.src.y + 0.5) * s, s * 0.55, C.orange);
      // estimate + handover ring
      if (ep.est) {
        var ex = (ep.est.x + 0.5) * s, ey = (ep.est.y + 0.5) * s, r = s * 0.3;
        ctx.strokeStyle = C.ink; ctx.lineWidth = 2.5; ctx.beginPath();
        ctx.moveTo(ex - r, ey - r); ctx.lineTo(ex + r, ey + r); ctx.moveTo(ex + r, ey - r); ctx.lineTo(ex - r, ey + r); ctx.stroke();
        ctx.lineWidth = 1.3; ctx.beginPath(); ctx.arc(ex, ey, params.handover / CELL_M * s, 0, 2 * Math.PI); ctx.stroke();
      }
      drawArrow(ctx, (ep.x + 0.5) * s, (ep.y + 0.5) * s, ep.h, s * 0.48, C.blue);
    }

    function drawMini(id, field, isLog) {
      var cv = $(id), cw = cv.parentNode.clientWidth;
      var S = sizeCanvas(cv, Math.max(cw, 140)), ctx = S.ctx, s = S.s;
      ctx.fillStyle = C.card; ctx.fillRect(0, 0, S.w, S.h);
      for (var k = 0; k < W * H; k++) if (WALL[k] && ep.known[k] === 2) { ctx.fillStyle = rgba(C.red, 0.5); ctx.fillRect((k % W) * s, Math.floor(k / W) * s, s, s); }
      if (field) {
        var sm = softmax(field);
        for (k = 0; k < W * H; k++) {
          var a = sm.p[k] / sm.max;
          if (a < 0.01) continue;
          ctx.fillStyle = rgba(HEAT, 0.85 * Math.sqrt(a));
          ctx.fillRect((k % W) * s, Math.floor(k / W) * s, s, s);
        }
      } else {
        ctx.fillStyle = C.muted; ctx.font = "12px sans-serif"; ctx.textAlign = "center";
        ctx.fillText(isLog ? "此 (格, 朝向) 已用过，本步不更新" : "尚无更新", S.w / 2, S.h / 2);
      }
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(0.5, 0.5, S.w - 1, S.h - 1);
      drawStar(ctx, (ep.src.x + 0.5) * s, (ep.src.y + 0.5) * s, s * 0.6, C.orange);
      drawArrow(ctx, (ep.x + 0.5) * s, (ep.y + 0.5) * s, ep.h, s * 0.6, C.blue);
    }

    var ACT = { FORWARD: "FORWARD（前进一格）", LEFT: "TURN LEFT（左转 90°）", RIGHT: "TURN RIGHT（右转 90°）", STOP: "STOP（停下）" };
    var HNAME = { 0: "东", 90: "北", 180: "西", 270: "南" };
    function fmtRel(a) { return Math.abs(a) < 0.5 ? "正前方" : (a > 0 ? "左 " : "右 ") + Math.abs(a).toFixed(0) + "°"; }

    function renderText() {
      var st = $("status"), lo = $("log"), r = ep.last;
      if (ep.done) {
        st.textContent = ep.success ? "第 " + ep.t + " 步：在声源格 STOP，成功。" : (r && r.timeout ? "达到 " + MAX_STEPS + " 步上限，失败。" : "在非声源格 STOP，失败。");
        st.style.color = ep.success ? C.green : C.red;
      } else { st.textContent = "第 " + ep.t + " 步 / 上限 " + MAX_STEPS; st.style.color = C.ink; }
      if (!r) {
        lo.innerHTML = "<li>起点：agent 在 (" + ep.x + "," + ep.y + ")，朝" + HNAME[ep.h] + "。depth 已看到前方 90° 视野。按“单步”运行第一步。</li>";
        return;
      }
      var g = r.gh, who = r.who === "planner" ? C.blue : C.green;
      lo.innerHTML =
        "<li><b>输入</b>：位姿 (" + r.pose[0] + "," + r.pose[1] + ") 朝" + HNAME[r.pose[2]] + "；depth 新看到 " + r.reveal.free + " 格空地、" + r.reveal.obs + " 格障碍。</li>" +
        "<li><b>goal head 输出</b>：距离 d̂ = expm1(l̂) = " + Math.expm1(g.lHat).toFixed(1) + " m（真值 " + g.d.toFixed(1) + " m）；方位 " + fmtRel(g.rel) + "（真值 " + (g.d < 0.01 ? "—，已在声源上" : fmtRel(g.relTrue)) + "）" + (g.outlier ? "，<b>本步是 outlier</b>" : "") + "。</li>" +
        "<li><b>belief</b>：" + (r.updated ? "新位姿，旧 logp × " + params.decay.toFixed(2) + " 后加上本步 likelihood" : "该 (格, 朝向) 已用过，不更新") + "；最可能位置 (" + r.est.x + "," + r.est.y + ")，离真实声源 " + r.estErr.toFixed(1) + " m。</li>" +
        '<li><b>控制权</b>：<span class="sbx-tag" style="background:' + who + '">' + (r.who === "planner" ? "planner（Dijkstra）" : "learned policy: final approach + STOP") + "</span> " + r.why + (r.policyNote ? "；" + r.policyNote : "") + "。</li>" +
        "<li><b>动作</b>：" + ACT[r.action] + (r.bump ? "，<b style=\"color:" + C.red + "\">撞墙（bump）</b>：这条边以后不可走" : "") + "。</li>";
    }

    function render() {
      drawMap();
      drawMini("lik", ep.stepLik, !!ep.last);
      drawMini("post", ep.updates ? ep.logp : null, false);
      renderText();
      $("play").textContent = timer ? "暂停" : "播放";
    }

    function stop() { if (timer) { clearInterval(timer); timer = null; } }
    function doStep() { step(ep); if (ep.done) stop(); render(); }
    function reset() { stop(); ep = newEpisode(seed, params); render(); }

    $("step").addEventListener("click", function () { stop(); doStep(); });
    $("play").addEventListener("click", function () {
      if (timer) stop();
      else { if (ep.done) ep = newEpisode(seed, params); timer = setInterval(doStep, reduced ? 600 : 220); }
      render();
    });
    $("reset").addEventListener("click", reset);
    $("src").addEventListener("click", function () { seed += 1; reset(); });
    $("walls").addEventListener("change", function (e) { showWalls = e.target.checked; render(); });
    function bindRange(id, key) {
      $(id).addEventListener("input", function (e) { params[key] = parseFloat(e.target.value); syncLabels(); render(); });
    }
    bindRange("decay", "decay"); bindRange("noise", "noise"); bindRange("ho", "handover");

    syncLabels();
    render();
    if (window.ResizeObserver) {
      var last = 0;
      new ResizeObserver(function () { var w = box.clientWidth; if (w !== last) { last = w; render(); } }).observe(box);
    } else window.addEventListener("resize", render);
    return { step: doStep, reset: reset, nextSource: function () { seed += 1; reset(); }, episode: function () { return ep; } };
  }

  window.mountSandbox = mount;
})();
