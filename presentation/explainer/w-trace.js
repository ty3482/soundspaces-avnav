/* Episode trace player: window.mountTrace(containerElement, indexUrl). Plain JS, no libraries. */
(function () {
  "use strict";
  var ACT = ["STOP", "FORWARD", "LEFT", "RIGHT"];
  var ACT_ZH = ["STOP 停止", "FORWARD 前进 0.5 m", "LEFT 左转 90°", "RIGHT 右转 90°"];
  var CUE_ROWS = ["ILD/10", "ILD std/10", "coherence", "cos IPD", "sin IPD"];
  var CSS = [
    ".trc-root{--trc-paper:var(--paper,#f8f6f1);--trc-card:var(--card,#fffdf9);--trc-ink:var(--ink,#1f1d1a);--trc-muted:var(--muted,#6b665e);--trc-line:var(--line,#ddd7cc);--trc-blue:var(--blue,#2f6fb5);--trc-orange:var(--orange,#d9822b);--trc-green:var(--green,#3d8b5f);--trc-red:var(--red,#c0392b);--trc-grey:var(--grey,#8d867a);color:var(--trc-ink);font-size:14px;line-height:1.45;box-sizing:border-box}",
    ".trc-root *{box-sizing:border-box}",
    ".trc-bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;background:var(--trc-card);border:1px solid var(--trc-line);border-radius:8px;padding:8px 10px;margin-bottom:10px}",
    ".trc-bar select,.trc-bar button{font:inherit;color:var(--trc-ink);background:var(--trc-paper);border:1px solid var(--trc-line);border-radius:6px;padding:4px 8px;cursor:pointer}",
    ".trc-bar select{max-width:100%;min-width:0;flex:1 1 220px}",
    ".trc-bar input[type=range]{flex:1 1 160px;min-width:120px;accent-color:var(--trc-blue)}",
    ".trc-step{font-variant-numeric:tabular-nums;color:var(--trc-muted);min-width:7em}",
    ".trc-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:10px}",
    ".trc-card{background:var(--trc-card);border:1px solid var(--trc-line);border-radius:8px;padding:10px;min-width:0}",
    ".trc-wide{grid-column:1/-1}",
    ".trc-h{font-weight:600;margin:0 0 6px;font-size:14px;display:flex;flex-wrap:wrap;gap:6px;align-items:center}",
    ".trc-tag{font-size:11px;font-weight:600;padding:1px 6px;border-radius:4px;border:1px solid currentColor}",
    ".trc-tag-in{color:var(--trc-grey)}.trc-tag-out{color:var(--trc-blue)}.trc-tag-ctl{color:var(--trc-green)}",
    ".trc-note{color:var(--trc-muted);font-size:12px;margin:4px 0}",
    ".trc-cv{display:block;width:100%}",
    ".trc-cams{display:grid;grid-template-columns:1fr 1fr;gap:8px}",
    ".trc-cams figure{margin:0}.trc-cams figcaption{font-size:12px;color:var(--trc-muted)}",
    ".trc-leg{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12px;color:var(--trc-muted);margin-top:6px}",
    ".trc-leg span{display:inline-flex;align-items:center;gap:4px}",
    ".trc-sw{display:inline-block;width:12px;height:12px;border-radius:2px;flex:none}",
    ".trc-txt{font-size:13px;font-variant-numeric:tabular-nums}",
    ".trc-txt div{margin:2px 0}",
    ".trc-bars{display:grid;grid-template-columns:auto 1fr auto;gap:4px 8px;align-items:center;font-size:13px;font-variant-numeric:tabular-nums}",
    ".trc-track{height:14px;background:var(--trc-paper);border:1px solid var(--trc-line);border-radius:3px;position:relative;overflow:hidden}",
    ".trc-fill{position:absolute;left:0;top:0;bottom:0;background:var(--trc-blue)}",
    ".trc-gated .trc-fill{background:repeating-linear-gradient(45deg,var(--trc-grey) 0 4px,transparent 4px 8px)}",
    ".trc-chosen{font-weight:700}",
    ".trc-kv{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;font-size:13px;margin-top:8px;font-variant-numeric:tabular-nums}",
    ".trc-kv dt{color:var(--trc-muted)}.trc-kv dd{margin:0}",
    ".trc-msg{padding:12px;border:1px dashed var(--trc-red);color:var(--trc-red);border-radius:8px;background:var(--trc-card)}",
    ".trc-pill{display:inline-block;padding:0 6px;border-radius:4px;color:#fff;font-weight:600}"
  ].join("\n");

  function injectCss() {
    if (document.getElementById("trc-style")) return;
    var s = document.createElement("style"); s.id = "trc-style"; s.textContent = CSS;
    document.head.appendChild(s);
  }
  function el(tag, cls, html) {
    var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e;
  }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]; }); }
  function f(v, n) { return (v == null || isNaN(v)) ? "–" : Number(v).toFixed(n == null ? 2 : n); }
  function deg(rad) { return rad * 180 / Math.PI; }
  function b64(s) { var bin = atob(s), a = new Uint8Array(bin.length); for (var i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i); return a; }

  function mountTrace(root, indexUrl) {
    injectCss();
    root.classList.add("trc-root");
    root.innerHTML = "";
    var base = indexUrl.replace(/[^\/]*$/, "");
    var cs = getComputedStyle(root);
    function col(name) { return (cs.getPropertyValue("--trc-" + name) || "").trim() || {paper: "#f8f6f1", card: "#fffdf9", ink: "#1f1d1a", muted: "#6b665e", line: "#ddd7cc", blue: "#2f6fb5", orange: "#d9822b", green: "#3d8b5f", red: "#c0392b", grey: "#8d867a"}[name]; }
    var C = {}; ["paper", "card", "ink", "muted", "line", "blue", "orange", "green", "red", "grey"].forEach(function (k) { C[k] = col(k); });

    // ---------- controls ----------
    var bar = el("div", "trc-bar");
    var sel = el("select"); sel.setAttribute("aria-label", "选择 episode");
    var prev = el("button", null, "◀ 上一步"), next = el("button", null, "下一步 ▶"), play = el("button", null, "▶ 播放");
    var slider = el("input"); slider.type = "range"; slider.min = 0; slider.max = 0; slider.value = 0; slider.setAttribute("aria-label", "step");
    var stepLbl = el("span", "trc-step", "");
    [sel, prev, play, next, slider, stepLbl].forEach(function (x) { bar.appendChild(x); });
    root.appendChild(bar);
    var msg = el("div"); root.appendChild(msg);
    var grid = el("div", "trc-grid"); root.appendChild(grid);

    function card(title, kind, wide) {
      var tags = {"in": ["trc-tag-in", "输入"], "out": ["trc-tag-out", "网络输出"], "ctl": ["trc-tag-ctl", "控制器决策"], "map": ["trc-tag-in", "agent 记忆 + 参考"]}[kind];
      var c = el("div", "trc-card" + (wide ? " trc-wide" : ""));
      c.appendChild(el("div", "trc-h", '<span class="trc-tag ' + tags[0] + '">' + tags[1] + "</span>" + esc(title)));
      grid.appendChild(c); return c;
    }
    function canvas(parent, aspect) { var cv = el("canvas", "trc-cv"); cv._aspect = aspect; parent.appendChild(cv); return cv; }
    function legend(parent, items) {
      var d = el("div", "trc-leg");
      items.forEach(function (it) { d.appendChild(el("span", null, '<i class="trc-sw" style="' + it[0] + '"></i>' + esc(it[1]))); });
      parent.appendChild(d); return d;
    }

    // (a) camera
    var ca = card("相机：这一步 agent 看到的 RGB 与 depth", "in");
    var cams = el("div", "trc-cams"); ca.appendChild(cams);
    var f1 = el("figure"), f2 = el("figure"); cams.appendChild(f1); cams.appendChild(f2);
    var cvRgb = canvas(f1, 1), cvDep = canvas(f2, 1);
    f1.appendChild(el("figcaption", null, "RGB 128×128"));
    f2.appendChild(el("figcaption", null, "depth（暗 = 近，亮 = 远；按本 episode 最大值拉伸）"));
    // (b) sound
    var cb = card("双耳声音：1 s 波形包络与 120 个双耳 cue", "in");
    var cvWave = canvas(cb, 0.32);
    legend(cb, [["background:" + C.blue, "左耳 L"], ["background:" + C.grey, "右耳 R（画在下半）"]]);
    var rmsTxt = el("div", "trc-note"); cb.appendChild(rmsTxt);
    var cvCue = canvas(cb, 0.36);
    legend(cb, [["background:" + C.blue, "正值"], ["background:" + C.paper + ";border:1px solid " + C.line, "≈ 0"], ["background:" + C.orange, "负值"]]);
    cb.appendChild(el("div", "trc-note", "5 组 × 24 个频带（低频 → 高频，左 → 右）。ILD = 左右耳能量差，IPD = 左右耳相位差，coherence = 两耳相关性。每行颜色按该行在本 episode 中的最大绝对值归一化（右侧数字）。"));
    // (c) goal head
    var cc = card("goal head：网络预测的声源方向与距离", "out");
    var cvComp = canvas(cc, 1);
    legend(cc, [["background:" + C.blue, "head 1（实际驱动 agent）"], ["background:" + C.blue + ";opacity:.45", "head 2 / head 3（额外 head，参与 belief）"], ["background:" + C.orange, "真值（仅用于对照，agent 看不到）"]]);
    var compTxt = el("div", "trc-txt"); cc.appendChild(compTxt);
    cc.appendChild(el("div", "trc-note", "罗盘以 agent 为中心，上方 = agent 正前方。箭头方向 = 声源方位，箭头长度 ∝ log(1+距离)，环 = 1/3/10 m。d̂ = expm1(l)，l 是 head 输出的 log1p 距离。"));
    // (e) decision
    var ce = card("决策：policy 概率、STOP 门控、谁来执行", "ctl");
    var decBox = el("div"); ce.appendChild(decBox);
    // (d) map
    var cd = card("俯视地图（世界坐标，x 向右，z 向下，等比例）", "map", true);
    var cvMap = canvas(cd, 0.62);
    legend(cd, [
      ["background:" + C.grey + ";border-radius:50%;width:6px;height:6px", "真实可走区域节点（仅供读者参考，agent 看不到）"],
      ["background:" + C.green + ";opacity:.35", "agent 看到的空地 free"],
      ["background:" + C.red + ";opacity:.55", "agent 看到的障碍 obstacle"],
      ["border:2px solid " + C.blue + ";background:transparent", "已走过的格 visited"],
      ["background:" + C.red + ";height:3px", "depth 看到的墙边 / 撞墙边（粗）"],
      ["background:" + C.blue + ";opacity:.6", "声源位置 belief（越深越可能）"],
      ["background:" + C.blue + ";height:3px", "已走轨迹"],
      ["background:repeating-linear-gradient(90deg," + C.ink + " 0 4px,transparent 4px 7px);height:3px", "planner 当前规划路径"],
      ["background:" + C.blue + ";clip-path:polygon(0 0,100% 50%,0 100%)", "agent 位置与朝向"],
      ["background:transparent;width:0", "蓝色 × = belief 估计位置（概率最高的格）"],
      ["background:" + C.orange + ";border-radius:50%", "真实声源（仅对照）"],
      ["background:transparent;border:2px solid " + C.ink, "起点"]
    ]);
    cd.appendChild(el("div", "trc-note", "格子大小 0.5 m。agent 自己的地图只来自 depth 与碰撞；灰点和橙色声源是数据集真值，只为帮助读者理解。"));

    // ---------- state ----------
    var index = null, ep = null, cur = 0, timer = null, imgs = {rgb: null, depth: null}, loadToken = 0;

    function fit(cv) {
      var w = Math.max(50, cv.clientWidth || cv.parentNode.clientWidth || 300), h = Math.round(w * cv._aspect);
      var dpr = window.devicePixelRatio || 1;
      if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + "px"; }
      var ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
      ctx.font = "12px system-ui,-apple-system,'PingFang SC','Noto Sans CJK SC',sans-serif";
      return {ctx: ctx, W: w, H: h};
    }
    function showMsg(t) { msg.innerHTML = t ? '<div class="trc-msg">' + esc(t) + "</div>" : ""; }

    function loadImg(url) {
      return new Promise(function (res, rej) { var i = new Image(); i.onload = function () { res(i); }; i.onerror = function () { rej(new Error("图片加载失败：" + url)); }; i.src = url; });
    }
    function prepare(d) {
      // rebuild cumulative cell sets per step from deltas
      var keys = ["obstacle", "free", "visited", "bumps", "edges_seen"], sets = {}, w = {obstacle: 2, free: 2, visited: 2, bumps: 4, edges_seen: 4};
      keys.forEach(function (k) { sets[k] = new Map(); });
      var traj = [];
      d.cueMax = [0, 0, 0, 0, 0];
      d.steps.forEach(function (s) {
        traj.push(s.pos);
        if (!s.pose) { s.sets = null; return; }
        s.sets = {};
        keys.forEach(function (k) {
          var dl = s["d_" + k] || [[], []], n = w[k], i;
          for (i = 0; i < dl[1].length; i += n) sets[k].delete(dl[1].slice(i, i + n).join(","));
          for (i = 0; i < dl[0].length; i += n) sets[k].set(dl[0].slice(i, i + n).join(","), dl[0].slice(i, i + n));
          s.sets[k] = Array.from(sets[k].values());
        });
        s.beliefArr = b64(s.belief);
        if (s.cues) for (var r = 0; r < 5; r++) for (var b = 0; b < 24; b++) d.cueMax[r] = Math.max(d.cueMax[r], Math.abs(s.cues[r * 24 + b]));
      });
      d.traj = traj;
      // map bounds
      var xs = [], zs = [];
      for (var i = 0; i < d.graph.length; i += 2) { xs.push(d.graph[i]); zs.push(d.graph[i + 1]); }
      traj.forEach(function (p) { xs.push(p[0]); zs.push(p[1]); });
      xs.push(d.goal[0]); zs.push(d.goal[1]);
      d.bounds = [Math.min.apply(null, xs) - 1, Math.max.apply(null, xs) + 1, Math.min.apply(null, zs) - 1, Math.max.apply(null, zs) + 1];
    }
    function loadEpisode(k) {
      stop();
      var meta = index.episodes[k], tok = ++loadToken;
      showMsg(""); grid.style.opacity = 0.4;
      Promise.all([
        fetch(base + meta.file).then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status + "：" + meta.file); return r.json(); }),
        loadImg(base + meta.file.replace(/\.json$/, "-rgb.jpg")),
        loadImg(base + meta.file.replace(/\.json$/, "-depth.jpg"))
      ]).then(function (r) {
        if (tok !== loadToken) return;
        ep = r[0]; imgs.rgb = r[1]; imgs.depth = r[2]; prepare(ep);
        slider.max = ep.steps.length - 1; cur = 0; slider.value = 0; grid.style.opacity = 1; draw();
      }).catch(function (e) { if (tok !== loadToken) return; grid.style.opacity = 1; ep = null; showMsg("加载 episode 数据失败：" + e.message); });
    }
    function go(i) { if (!ep) return; cur = Math.max(0, Math.min(ep.steps.length - 1, i)); slider.value = cur; draw(); }
    function stop() { if (timer) { clearInterval(timer); timer = null; } play.textContent = "▶ 播放"; }
    play.onclick = function () {
      if (timer) { stop(); return; }
      if (!ep) return;
      if (cur >= ep.steps.length - 1) go(0);
      play.textContent = "❚❚ 暂停";
      timer = setInterval(function () { if (cur >= ep.steps.length - 1) stop(); else go(cur + 1); }, 333);
    };
    prev.onclick = function () { stop(); go(cur - 1); };
    next.onclick = function () { stop(); go(cur + 1); };
    slider.oninput = function () { stop(); go(+slider.value); };
    sel.onchange = function () { loadEpisode(+sel.value); };

    // ---------- drawing ----------
    function sprite(cv, img, meta, k) {
      var g = fit(cv), ctx = g.ctx;
      ctx.imageSmoothingEnabled = true;
      if (!img || k >= meta.n) return;
      ctx.drawImage(img, (k % meta.cols) * meta.w, Math.floor(k / meta.cols) * meta.h, meta.w, meta.h, 0, 0, g.W, g.H);
    }
    function emptyNote(cv, text) { var g = fit(cv); g.ctx.fillStyle = C.muted; g.ctx.textAlign = "center"; g.ctx.fillText(text, g.W / 2, g.H / 2); }

    function drawWave(s) {
      if (!s.wave) { emptyNote(cvWave, "最后一帧：episode 已结束，无网络计算"); rmsTxt.textContent = ""; return; }
      var g = fit(cvWave), ctx = g.ctx, W = g.W, H = g.H, mid = H / 2, n = s.wave[0].length;
      var m = 1e-6; s.wave.forEach(function (ch) { ch.forEach(function (v) { m = Math.max(m, v); }); });
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(W, mid); ctx.stroke();
      [[0, C.blue, -1], [1, C.grey, 1]].forEach(function (c) {
        ctx.fillStyle = c[1]; ctx.beginPath(); ctx.moveTo(0, mid);
        for (var i = 0; i < n; i++) ctx.lineTo(i / (n - 1) * W, mid + c[2] * s.wave[c[0]][i] / m * (mid - 14));
        ctx.lineTo(W, mid); ctx.closePath(); ctx.fill();
      });
      ctx.fillStyle = C.muted; ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText("L", 2, 1);
      ctx.textBaseline = "bottom"; ctx.fillText("R", 2, H - 1);
      ctx.textAlign = "right"; ctx.textBaseline = "top"; ctx.fillText("1 s，纵轴按本步最大值缩放", W - 2, 1);
      var ratio = s.rms[0] > 0 && s.rms[1] > 0 ? 20 * Math.log10(s.rms[0] / s.rms[1]) : NaN;
      rmsTxt.textContent = "RMS 音量：左 " + f(s.rms[0], 4) + " · 右 " + f(s.rms[1], 4) + " · 左/右 = " + f(ratio, 1) + " dB" + (s.level != null ? " · 相对声级 " + f(s.level, 1) + " dB" : "");
    }
    function divColor(v) {
      v = Math.max(-1, Math.min(1, v));
      var a = Math.abs(v), t = v >= 0 ? C.blue : C.orange;
      return mix(C.paper, t, a);
    }
    function hex(c) { c = c.replace("#", ""); if (c.length === 3) c = c.replace(/./g, "$&$&"); return [parseInt(c.slice(0, 2), 16), parseInt(c.slice(2, 4), 16), parseInt(c.slice(4, 6), 16)]; }
    function mix(a, b, t) { var x = hex(a), y = hex(b); return "rgb(" + [0, 1, 2].map(function (i) { return Math.round(x[i] + (y[i] - x[i]) * t); }).join(",") + ")"; }
    function drawCues(s) {
      if (!s.cues) { emptyNote(cvCue, "无 cue（最后一帧）"); return; }
      var g = fit(cvCue), ctx = g.ctx, W = g.W, H = g.H, lw = 78, rw = 40, top = 2, bot = 14;
      var cw = (W - lw - rw) / 24, rh = (H - top - bot) / 5;
      ctx.textBaseline = "middle";
      for (var r = 0; r < 5; r++) {
        var sc = ep.cueMax[r] || 1;
        for (var b = 0; b < 24; b++) { ctx.fillStyle = divColor(s.cues[r * 24 + b] / sc); ctx.fillRect(lw + b * cw, top + r * rh, cw + 0.5, rh - 1); }
        ctx.fillStyle = C.ink; ctx.textAlign = "right"; ctx.fillText(CUE_ROWS[r], lw - 4, top + (r + 0.5) * rh);
        ctx.fillStyle = C.muted; ctx.textAlign = "left"; ctx.fillText("±" + f(sc, 2), W - rw + 3, top + (r + 0.5) * rh);
      }
      ctx.textBaseline = "bottom"; ctx.fillStyle = C.muted; ctx.textAlign = "left"; ctx.fillText("低频", lw, H); ctx.textAlign = "right"; ctx.fillText("高频", W - rw, H);
    }
    function arrow(ctx, cx, cy, vx, vy, len, color, width, dash, alpha) {
      var ex = cx + vx * len, ey = cy + vy * len, a = Math.atan2(vy, vx);
      ctx.save(); ctx.globalAlpha = alpha; ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []);
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(ex - 9 * Math.cos(a - 0.4), ey - 9 * Math.sin(a - 0.4)); ctx.lineTo(ex - 9 * Math.cos(a + 0.4), ey - 9 * Math.sin(a + 0.4)); ctx.closePath(); ctx.fill();
      ctx.restore();
    }
    function side(phi) { var d = deg(phi); return Math.abs(d) < 3 ? "正前方" : Math.abs(d) > 177 ? "正后方" : (d > 0 ? "左 " : "右 ") + Math.abs(d).toFixed(0) + "°"; }
    function drawCompass(s) {
      if (!s.aux) { emptyNote(cvComp, "最后一帧：无网络输出"); compTxt.innerHTML = ""; return; }
      var g = fit(cvComp), ctx = g.ctx, W = g.W, H = g.H, cx = W / 2, cy = H / 2, R = Math.min(W, H) / 2 - 22, LM = Math.log1p(12);
      ctx.strokeStyle = C.line; ctx.fillStyle = C.muted; ctx.lineWidth = 1; ctx.textAlign = "left"; ctx.textBaseline = "bottom";
      [1, 3, 10].forEach(function (m) { var rr = R * Math.log1p(m) / LM; ctx.beginPath(); ctx.arc(cx, cy, rr, 0, 2 * Math.PI); ctx.stroke(); ctx.fillText(m + " m", cx + rr * 0.72 + 2, cy + rr * 0.72); });
      ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillStyle = C.ink; ctx.fillText("前", cx, cy - R - 6);
      ctx.textBaseline = "top"; ctx.fillText("后", cx, cy + R + 6);
      ctx.textBaseline = "middle"; ctx.fillText("左", cx - R - 11, cy); ctx.fillText("右", cx + R + 11, cy);
      function vec(phi) { return [-Math.sin(phi), -Math.cos(phi)]; }
      var rows = [];
      var tphi = s.pg[1], td = s.pg[0], tv = vec(tphi);
      arrow(ctx, cx, cy, tv[0], tv[1], R * Math.min(1, Math.log1p(td) / LM), C.orange, 3, [6, 4], 1);
      for (var h = s.aux.length - 1; h >= 0; h--) {
        var a = s.aux[h], phi = Math.atan2(a[2], a[1]), dh = Math.expm1(a[0]), v = vec(phi);
        arrow(ctx, cx, cy, v[0], v[1], R * Math.min(1, Math.log1p(Math.max(0, dh)) / LM), C.blue, h === 0 ? 3.5 : 2, null, h === 0 ? 1 : 0.45);
        rows.unshift('<div><b style="color:' + C.blue + (h ? ";opacity:.6" : "") + '">head ' + (h + 1) + (h === 0 ? "（驱动）" : "") + "</b>：方位 " + side(phi) + "，d̂ = " + f(dh) + " m</div>");
      }
      ctx.fillStyle = C.blue; ctx.beginPath(); ctx.moveTo(cx, cy - 8); ctx.lineTo(cx - 6, cy + 6); ctx.lineTo(cx + 6, cy + 6); ctx.closePath(); ctx.fill();
      rows.push('<div><b style="color:' + C.orange + '">真值，仅用于对照，agent 看不到</b>：方位 ' + side(tphi) + "，距离 " + f(td) + " m</div>");
      compTxt.innerHTML = rows.join("");
    }
    function drawMap(s) {
      var g = fit(cvMap), ctx = g.ctx, W = g.W, H = g.H, b = ep.bounds, pad = 6;
      var sc = Math.min((W - 2 * pad) / (b[1] - b[0]), (H - 2 * pad) / (b[3] - b[2]));
      var ox = pad + ((W - 2 * pad) - sc * (b[1] - b[0])) / 2, oz = pad + ((H - 2 * pad) - sc * (b[3] - b[2])) / 2;
      function X(x) { return ox + (x - b[0]) * sc; } function Z(z) { return oz + (z - b[2]) * sc; }
      var cell = ep.cell, o = ep.origin;
      function cellRect(ci, cj, color) { var x = o[0] + ci * cell, z = o[1] + cj * cell; ctx.fillStyle = color; ctx.fillRect(X(x - cell / 2), Z(z - cell / 2), cell * sc + 0.3, cell * sc + 0.3); }
      ctx.fillStyle = C.card; ctx.fillRect(0, 0, W, H);
      var ps = s.sets ? s : lastInternal();
      if (ps && ps.sets) {
        // belief heat
        var bb = ep.belief_box, arr = ps.beliefArr, bl = hex(C.blue);
        for (var a = 0; a < bb.ni; a++) for (var c = 0; c < bb.nj; c++) {
          var v = arr[a * bb.nj + c]; if (v < 8) continue;
          cellRect(bb.i0 + a, bb.j0 + c, "rgba(" + bl.join(",") + "," + (0.72 * v / 255).toFixed(3) + ")");
        }
        var gr = hex(C.green), rd = hex(C.red);
        ps.sets.free.forEach(function (q) { cellRect(q[0], q[1], "rgba(" + gr.join(",") + ",0.22)"); });
        ps.sets.obstacle.forEach(function (q) { cellRect(q[0], q[1], "rgba(" + rd.join(",") + ",0.45)"); });
        ctx.strokeStyle = C.blue; ctx.lineWidth = 1.5;
        ps.sets.visited.forEach(function (q) { var x = o[0] + q[0] * cell, z = o[1] + q[1] * cell; ctx.strokeRect(X(x - cell / 2) + 1, Z(z - cell / 2) + 1, cell * sc - 2, cell * sc - 2); });
        function edge(e, width) { // wall between two adjacent cells: segment on their shared boundary
          var x1 = o[0] + e[0] * cell, z1 = o[1] + e[1] * cell, x2 = o[0] + e[2] * cell, z2 = o[1] + e[3] * cell;
          var mx = (x1 + x2) / 2, mz = (z1 + z2) / 2, dx = (x2 - x1) / cell, dz = (z2 - z1) / cell, h = cell / 2;
          ctx.lineWidth = width; ctx.beginPath(); ctx.moveTo(X(mx - dz * h), Z(mz - dx * h)); ctx.lineTo(X(mx + dz * h), Z(mz + dx * h)); ctx.stroke();
        }
        ctx.strokeStyle = C.red; ps.sets.edges_seen.forEach(function (e) { edge(e, 1.5); });
        ps.sets.bumps.forEach(function (e) { edge(e, 4); });
      }
      // navigable nodes (reference)
      ctx.fillStyle = C.grey; ctx.globalAlpha = 0.45;
      for (var i = 0; i < ep.graph.length; i += 2) { ctx.beginPath(); ctx.arc(X(ep.graph[i]), Z(ep.graph[i + 1]), 1.6, 0, 2 * Math.PI); ctx.fill(); }
      ctx.globalAlpha = 1;
      // planned path
      if (s.path && s.path.length) {
        ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.beginPath();
        for (var p = 0; p < s.path.length; p += 2) { var px = X(o[0] + s.path[p] * cell), pz = Z(o[1] + s.path[p + 1] * cell); if (p) ctx.lineTo(px, pz); else ctx.moveTo(px, pz); }
        ctx.stroke(); ctx.setLineDash([]);
      }
      // trajectory
      ctx.strokeStyle = C.blue; ctx.lineWidth = 2.5; ctx.beginPath();
      for (var t = 0; t <= cur; t++) { var q = ep.traj[t]; if (t) ctx.lineTo(X(q[0]), Z(q[1])); else ctx.moveTo(X(q[0]), Z(q[1])); }
      ctx.stroke();
      // start
      ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.strokeRect(X(ep.start[0]) - 6, Z(ep.start[1]) - 6, 12, 12);
      // true source
      ctx.fillStyle = C.orange; ctx.strokeStyle = C.card; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(ep.goal[0]), Z(ep.goal[1]), 7, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      // estimate
      if (ps && ps.est) {
        var ex = X(ps.est[0]), ez = Z(ps.est[1]); ctx.strokeStyle = C.blue; ctx.lineWidth = 3;
        ctx.beginPath(); ctx.moveTo(ex - 7, ez - 7); ctx.lineTo(ex + 7, ez + 7); ctx.moveTo(ex + 7, ez - 7); ctx.lineTo(ex - 7, ez + 7); ctx.stroke();
      }
      // agent
      var pos = ep.traj[cur], hd = s.pose ? s.pose[2] : (ps ? headingAfter(ps) : 0), hr = hd * Math.PI / 180;
      var ax = X(pos[0]), az = Z(pos[1]), fx = Math.cos(hr), fz = Math.sin(hr);
      ctx.fillStyle = C.blue; ctx.strokeStyle = C.card; ctx.lineWidth = 1.5; ctx.beginPath();
      ctx.moveTo(ax + fx * 12, az + fz * 12); ctx.lineTo(ax - fx * 7 - fz * 7, az - fz * 7 + fx * 7); ctx.lineTo(ax - fx * 7 + fz * 7, az - fz * 7 - fx * 7); ctx.closePath(); ctx.fill(); ctx.stroke();
      // scale bar
      ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(W - 10 - sc, H - 10); ctx.lineTo(W - 10, H - 10); ctx.stroke();
      ctx.fillStyle = C.ink; ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText("1 m", W - 10 - sc / 2, H - 13);
    }
    function headingAfter(ps) { var a = ps.action, h = ps.pose[2]; return a === 2 ? h - 90 : a === 3 ? h + 90 : h; }
    function lastInternal() { for (var i = cur; i >= 0; i--) if (ep.steps[i].sets) return ep.steps[i]; return null; }

    function drawDecision(s) {
      var errS = s.est ? s : lastInternal(), html = "";
      var pos = ep.traj[cur], dSrc = Math.hypot(pos[0] - ep.goal[0], pos[1] - ep.goal[1]);
      var err = errS && errS.est ? Math.hypot(errS.est[0] - ep.goal[0], errS.est[1] - ep.goal[1]) : NaN;
      if (!s.logits) {
        html += '<div class="trc-note">最后一帧：episode 已结束（' + (ep.success ? '<b style="color:' + C.green + '">成功</b>' : '<b style="color:' + C.red + '">失败</b>') + "，SPL " + f(ep.spl) + "）。此帧没有网络计算。</div>";
      } else {
        var mx = Math.max.apply(null, s.logits), ex = s.logits.map(function (l) { return Math.exp(l - mx); }), sum = ex.reduce(function (a, b) { return a + b; }, 0);
        var dh = Math.expm1(s.aux[0][0]), tau = ep.stop_gate, gated = tau != null && dh > tau;
        html += '<div class="trc-note">① policy 网络输出（softmax(logits)）：</div><div class="trc-bars">';
        for (var k = 0; k < 4; k++) {
          var pr = ex[k] / sum, g = k === 0 && gated;
          html += '<span class="' + (k === s.pick ? "trc-chosen" : "") + '">' + ACT[k] + (k === s.pick ? " ◀ 采样" : "") + "</span>" +
            '<span class="trc-track' + (g ? " trc-gated" : "") + '"><span class="trc-fill" style="width:' + (100 * pr).toFixed(1) + '%"></span></span>' +
            "<span>" + (100 * pr).toFixed(1) + "%" + (g ? " 已屏蔽" : "") + "</span>";
        }
        html += "</div>";
        html += '<div class="trc-note">② STOP 门控（规则：head 1 的 d̂ &gt; ' + f(tau, 1) + " m 时去掉 STOP）：d̂ = " + f(dh) + " m → " +
          (gated ? '<b style="color:' + C.red + '">STOP 被屏蔽</b>' : '<b style="color:' + C.green + '">STOP 允许</b>') + "</div>";
        var ed = Math.hypot(s.est[0] - s.pose[0], s.est[1] - s.pose[1]);
        html += '<div class="trc-note">③ 谁来执行（规则：belief 估计点离 agent ≥ ' + f(ep.handover != null ? ep.handover : 0.5, 1) + " m 且有可行路径 → planner，否则 policy）：估计点距 agent " + f(ed) + " m → " +
          '<span class="trc-pill" style="background:' + (s.planner ? C.ink : C.blue) + '">' + (s.planner ? "planner 规划器" : "policy 网络") + "</span></div>";
        html += '<div class="trc-txt" style="margin-top:6px">最终动作：<b>' + ACT_ZH[s.action] + "</b>" + (s.planner && s.action !== s.pick ? '<span class="trc-note">（policy 原本想 ' + ACT[s.pick] + "）</span>" : "") + "</div>";
      }
      html += '<dl class="trc-kv"><dt>step</dt><dd>' + cur + " / " + (ep.steps.length - 1) + "</dd>" +
        "<dt>belief 估计误差</dt><dd>" + f(err) + " m</dd>" +
        "<dt>agent 到声源直线距离</dt><dd>" + f(dSrc) + " m</dd>" +
        "<dt>至今 planner 步数</dt><dd>" + ep.steps.slice(0, cur + 1).filter(function (x) { return x.planner; }).length + "</dd></dl>";
      decBox.innerHTML = html;
    }

    function draw() {
      if (!ep) return;
      var s = ep.steps[cur];
      stepLbl.textContent = "step " + cur + " / " + (ep.steps.length - 1);
      sprite(cvRgb, imgs.rgb, ep.rgb, cur);
      if (s.pose) sprite(cvDep, imgs.depth, ep.depth, cur); else emptyNote(cvDep, "最后一帧未记录 depth");
      drawWave(s); drawCues(s); drawCompass(s); drawMap(s); drawDecision(s);
    }
    var rt = null;
    if (window.ResizeObserver) new ResizeObserver(function () { clearTimeout(rt); rt = setTimeout(draw, 60); }).observe(root);
    else window.addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(draw, 60); });

    fetch(indexUrl).then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); }).then(function (idx) {
      index = idx;
      idx.episodes.forEach(function (m, i) { var o = el("option"); o.value = i; o.textContent = m.scene + " #" + m.episode + " · " + m.label; sel.appendChild(o); });
      if (idx.episodes.length) loadEpisode(0); else showMsg("index.json 中没有 episode。");
    }).catch(function (e) { showMsg("无法加载 episode 列表（" + indexUrl + "）：" + e.message); });
  }
  window.mountTrace = mountTrace;
})();
