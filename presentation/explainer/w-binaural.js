/* Binaural cues explainer widget. Defines window.mountBinaural(container). Plain JS, no deps. */
(function () {
  "use strict";
  var NB = 24, F_LO = 100, F_HI = 16000, HEAD_A = 0.0875, C_SOUND = 343, EAR_D = 0.175;
  var EDGES = [], FC = [];
  (function () {
    for (var i = 0; i <= NB; i++) EDGES.push(F_LO * Math.pow(F_HI / F_LO, i / NB));
    for (var k = 0; k < NB; k++) FC.push(Math.sqrt(EDGES[k] * EDGES[k + 1]));
  })();

  var CSS_ID = "bin-style-v1";
  var CSS = [
    ".bin-root{--b-paper:var(--paper,#f8f6f1);--b-card:var(--card,#fffdf9);--b-ink:var(--ink,#1f1d1a);--b-muted:var(--muted,#6b665e);--b-line:var(--line,#ddd7cc);--b-blue:var(--blue,#2f6fb5);--b-orange:var(--orange,#d9822b);--b-green:var(--green,#3d8b5f);--b-red:var(--red,#c0392b);--b-grey:var(--grey,#8d867a);",
    "background:var(--b-card);color:var(--b-ink);border:1px solid var(--b-line);border-radius:10px;padding:14px;max-width:880px;box-sizing:border-box;font:14px/1.5 system-ui,-apple-system,'PingFang SC','Noto Sans CJK SC','Microsoft YaHei',sans-serif}",
    ".bin-root *{box-sizing:border-box}",
    ".bin-controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px 16px;margin-bottom:10px}",
    ".bin-ctl label{display:block;font-size:13px;color:var(--b-muted);margin-bottom:2px}",
    ".bin-ctl label b{color:var(--b-ink);font-weight:600}",
    ".bin-ctl input[type=range]{width:100%;accent-color:var(--b-orange)}",
    ".bin-ctl select{width:100%;padding:3px 4px;border:1px solid var(--b-line);border-radius:5px;background:var(--b-paper);color:var(--b-ink);font:inherit}",
    ".bin-note{min-height:2.6em;padding:6px 10px;border-radius:6px;background:var(--b-paper);border:1px solid var(--b-line);margin-bottom:10px;font-size:13.5px}",
    ".bin-note b.bin-ch{color:var(--b-orange)} .bin-note b.bin-same{color:var(--b-green)}",
    ".bin-top{display:grid;grid-template-columns:170px 1fr;gap:10px}",
    "@media (max-width:560px){.bin-top{grid-template-columns:1fr}}",
    ".bin-panel{position:relative;border:1.5px solid var(--b-line);border-radius:8px;padding:6px 8px 6px;margin-bottom:10px;background:var(--b-card);transition:border-color .3s,box-shadow .3s}",
    ".bin-panel h4{margin:0 0 2px;font-size:13.5px;font-weight:600;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}",
    ".bin-tag{font-size:12px;font-weight:600;padding:0 6px;border-radius:9px;visibility:hidden}",
    ".bin-panel.bin-changed{border-color:var(--b-orange);box-shadow:0 0 0 2px rgba(217,130,43,.18)}",
    ".bin-panel.bin-changed .bin-tag{visibility:visible;color:var(--b-orange);border:1px solid var(--b-orange)}",
    ".bin-panel.bin-same{border-color:var(--b-green);box-shadow:0 0 0 2px rgba(61,139,95,.15)}",
    ".bin-panel.bin-same .bin-tag{visibility:visible;color:var(--b-green);border:1px solid var(--b-green)}",
    ".bin-panel canvas{display:block;width:100%;cursor:crosshair}",
    ".bin-legend{font-size:12px;color:var(--b-muted);display:flex;flex-wrap:wrap;gap:4px 14px;margin:2px 0}",
    ".bin-sw{display:inline-block;width:11px;height:11px;border-radius:2px;vertical-align:-1px;margin-right:4px}",
    ".bin-read{font-size:12px;color:var(--b-ink);font-variant-numeric:tabular-nums;min-height:1.5em}",
    ".bin-formula{font-size:12.5px;color:var(--b-muted);border-top:1px dashed var(--b-line);margin-top:4px;padding-top:3px;font-family:ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}",
    ".bin-sec{font-size:13px;font-weight:600;color:var(--b-muted);margin:6px 0 6px}",
    ".bin-close{font-weight:600;padding:8px 10px;border-left:4px solid var(--b-green);background:var(--b-paper);border-radius:4px;margin-top:4px}",
    ".bin-cap{font-size:12px;color:var(--b-muted);margin-top:8px}"
  ].join("\n");

  function injectCss() {
    if (document.getElementById(CSS_ID)) return;
    var s = document.createElement("style");
    s.id = CSS_ID; s.textContent = CSS;
    document.head.appendChild(s);
  }

  // ---------- simplified acoustics ----------
  var TYPES = {
    low:   { name: "低沉 (low-heavy, 如电机嗡嗡声)", spec: function (f) { return -14 * Math.max(0, Math.log2(f / 250)); } },
    high:  { name: "尖锐 (high-heavy, 如报警哨音)", spec: function (f) { return -14 * Math.max(0, Math.log2(3500 / f)); } },
    broad: { name: "宽带 (broadband, 如流水/风噪)", spec: function (f) { return -1.2 * Math.log2(f / 100) + 2.5 * Math.sin(Math.log2(f) * 2.1); } },
    voice: { name: "人声样 (formant 峰)", spec: function (f) {
      var p = function (fc, bw, g) { var x = Math.log2(f / fc) / bw; return g * Math.exp(-x * x); };
      return -30 + p(500, 0.6, 28) + p(1500, 0.5, 22) + p(2700, 0.4, 16) - 8 * Math.max(0, Math.log2(f / 4000)); } }
  };
  function ildAmp(f) { return 0.5 + 17.5 / (1 + Math.pow(2500 / f, 1.5)); } // ~1 dB @200 Hz, ~15 dB @8 kHz
  function itd(th) { return (HEAD_A / C_SOUND) * (th + Math.sin(th)); }
  function wrap(p) { p = p % (2 * Math.PI); if (p > Math.PI) p -= 2 * Math.PI; if (p <= -Math.PI) p += 2 * Math.PI; return p; }
  function sinc(x) { return Math.abs(x) < 1e-9 ? 1 : Math.sin(x) / x; }

  function compute(st) {
    var th = st.az * Math.PI / 180;        // + = right of listener
    var d = 1 - 0.85 * st.rev;              // direct-path share of power
    var src = TYPES[st.type].spec, T = itd(th);
    var out = { left: [], right: [], ild: [], ildStd: [], ipd: [], cos: [], sin: [], coh: [], itdUs: T * 1e6 };
    for (var k = 0; k < NB; k++) {
      var f = FC[k];
      var ild0 = -ildAmp(f) * Math.sin(th);                   // L/R in dB; source right -> right louder -> negative
      var gL = Math.pow(10, ild0 / 20), gR = Math.pow(10, -ild0 / 20);   // power gains
      var PL = d * gL + (1 - d), PR = d * gR + (1 - d);          // + diffuse reverb (equal at both ears)
      var ild = 10 * Math.log10(PL / PR);
      var diffC = sinc(2 * Math.PI * f * EAR_D / C_SOUND);       // diffuse-field coherence between ears
      var coh = Math.min(1, Math.abs(d * Math.sqrt(gL * gR) + (1 - d) * diffC) / Math.sqrt(PL * PR));
      var ipd = wrap(2 * Math.PI * f * (-T));                     // phase of L*conj(R): left ear lags when source is right
      var lvl = st.loud + src(f);
      out.left.push(lvl + 10 * Math.log10(PL));
      out.right.push(lvl + 10 * Math.log10(PR));
      out.ild.push(ild);
      out.ildStd.push(0.4 + 5 * st.rev * (0.5 + 0.5 * Math.min(1, f / 2000)));
      out.ipd.push(ipd); out.cos.push(Math.cos(ipd)); out.sin.push(Math.sin(ipd));
      out.coh.push(coh);
    }
    return out;
  }

  // ---------- canvas helpers ----------
  function cssVar(el, name, fb) { var v = getComputedStyle(el).getPropertyValue(name).trim(); return v || fb; }
  function prep(cv, h) {
    var w = cv.clientWidth || cv.parentNode.clientWidth || 300, dpr = window.devicePixelRatio || 1;
    cv.style.height = h + "px";
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
    var g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    return { g: g, w: w, h: h };
  }
  function fmtHz(f) { return f >= 1000 ? (f / 1000).toFixed(f >= 10000 ? 0 : 1).replace(/\.0$/, "") + "k" : Math.round(f) + ""; }

  // generic band chart frame: returns mapping helpers
  function frame(c, col, o) {
    var g = c.g, L = o.left || 44, R = 8, T = 8, B = 30, pw = c.w - L - R, ph = c.h - T - B;
    var x0 = function (k) { return L + pw * k / NB; }, bw = pw / NB;
    var y = function (v) { return T + ph * (1 - (v - o.ymin) / (o.ymax - o.ymin)); };
    // shaded region (e.g. IPD ambiguous)
    if (o.shadeFrom != null) {
      g.fillStyle = "rgba(141,134,122,0.10)"; g.fillRect(x0(o.shadeFrom), T, x0(NB) - x0(o.shadeFrom), ph);
    }
    if (o.hover != null) { g.fillStyle = "rgba(31,29,26,0.07)"; g.fillRect(x0(o.hover), T, bw, ph); }
    g.strokeStyle = col.line; g.lineWidth = 1; g.fillStyle = col.muted; g.font = "11px system-ui,sans-serif";
    g.textAlign = "right"; g.textBaseline = "middle";
    o.yticks.forEach(function (t) {
      var yy = Math.round(y(t)) + 0.5; g.beginPath(); g.moveTo(L, yy); g.lineTo(L + pw, yy); g.stroke();
      g.fillText(o.yfmt ? o.yfmt(t) : String(t), L - 4, yy);
    });
    if (o.zero != null) { g.strokeStyle = col.grey; var yz = Math.round(y(o.zero)) + 0.5; g.beginPath(); g.moveTo(L, yz); g.lineTo(L + pw, yz); g.stroke(); }
    // x axis: log frequency
    g.textAlign = "center"; g.textBaseline = "top"; g.fillStyle = col.muted;
    var lf = Math.log(F_HI / F_LO), xs = function (f) { return L + pw * Math.log(f / F_LO) / lf; };
    var ticks = c.w < 420 ? [100, 1000, 10000] : [100, 300, 1000, 3000, 10000];
    ticks.forEach(function (f) { var xx = xs(f); g.strokeStyle = col.line; g.beginPath(); g.moveTo(xx, T + ph); g.lineTo(xx, T + ph + 3); g.stroke(); g.fillText(fmtHz(f), xx, T + ph + 4); });
    g.textAlign = "right"; g.fillText("频率 (Hz, log)", L + pw, T + ph + 16);
    // y label (rotated)
    g.save(); g.translate(10, T + ph / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(o.ylabel, 0, 0); g.restore();
    return { g: g, x0: x0, bw: bw, y: y, L: L, pw: pw, T: T, ph: ph };
  }

  function mount(root) {
    if (!root) return;
    injectCss();
    root.innerHTML = "";
    var w = document.createElement("div"); w.className = "bin-root"; root.appendChild(w);
    var opts = Object.keys(TYPES).map(function (k) { return '<option value="' + k + '">' + TYPES[k].name + "</option>"; }).join("");
    w.innerHTML =
      '<div class="bin-controls">' +
      '<div class="bin-ctl"><label for="bin-az">声源方向 azimuth：<b id="bin-az-v"></b></label><input id="bin-az" type="range" min="-90" max="90" step="1" value="40"></div>' +
      '<div class="bin-ctl"><label for="bin-type">声音类型 sound type</label><select id="bin-type">' + opts + "</select></div>" +
      '<div class="bin-ctl"><label for="bin-loud">响度 loudness：<b id="bin-loud-v"></b></label><input id="bin-loud" type="range" min="40" max="90" step="1" value="70"></div>' +
      '<div class="bin-ctl"><label for="bin-rev">距离 / 混响 reverberation：<b id="bin-rev-v"></b></label><input id="bin-rev" type="range" min="0" max="100" step="1" value="20"></div>' +
      "</div>" +
      '<div class="bin-note" id="bin-note" aria-live="polite"></div>' +
      '<div class="bin-sec">① 原始信号：每只耳朵听到什么</div>' +
      '<div class="bin-top">' +
      '<div class="bin-panel" id="bin-p-head"><h4><span>俯视图 top-down</span><span class="bin-tag">变了</span></h4><canvas id="bin-c-head"></canvas>' +
      '<div class="bin-legend"><span><span class="bin-sw" style="background:var(--b-orange)"></span>声源</span><span><span class="bin-sw" style="background:var(--b-blue)"></span>左耳 L</span><span><span class="bin-sw" style="background:var(--b-orange);opacity:.55"></span>右耳 R</span></div></div>' +
      '<div class="bin-panel" id="bin-p-ear"><h4><span>两耳各 band 的声压级 (per-band level)</span><span class="bin-tag">变了</span></h4><canvas id="bin-c-ear"></canvas>' +
      '<div class="bin-legend"><span><span class="bin-sw" style="background:var(--b-blue)"></span>左耳 L</span><span><span class="bin-sw" style="background:var(--b-orange)"></span>右耳 R</span><span>灰底 = 鼠标所在 band</span></div>' +
      '<div class="bin-read" id="bin-r-ear"></div>' +
      '<div class="bin-formula">旧做法：spectrogram CNN 直接看这两条谱 → 学到“这是什么声音”，换成没听过的声音就失效</div></div>' +
      "</div>" +
      '<div class="bin-sec">② 网络实际拿到的 cues（两耳之间的“比值 / 差”，声源本身的谱和响度被约掉）</div>' +
      '<div class="bin-panel" id="bin-p-ild"><h4><span>ILD 两耳声级差 (interaural level difference)</span><span class="bin-tag">变了</span></h4><canvas id="bin-c-ild"></canvas>' +
      '<div class="bin-legend"><span><span class="bin-sw" style="background:var(--b-blue)"></span>ILD &gt; 0：左耳更响</span><span><span class="bin-sw" style="background:var(--b-orange)"></span>ILD &lt; 0：右耳更响</span><span><span class="bin-sw" style="background:var(--b-grey)"></span>细线 = ILD std（逐帧 ILD 的时间波动，混响越大越大）</span></div>' +
      '<div class="bin-read" id="bin-r-ild"></div>' +
      '<div class="bin-formula">ILD_b = 10·log10(P_L,b / P_R,b) dB；std_b = std_t(逐帧 ILD)。两者各 /10 后入网 → 2 × 24 个数</div></div>' +
      '<div class="bin-panel" id="bin-p-ipd"><h4><span>IPD 两耳相位差 (interaural phase difference)</span><span class="bin-tag">变了</span></h4><canvas id="bin-c-ipd"></canvas>' +
      '<div class="bin-legend"><span><span class="bin-sw" style="background:var(--b-green)"></span>cos(IPD)</span><span><span class="bin-sw" style="background:var(--b-blue)"></span>sin(IPD)</span><span><span class="bin-sw" style="background:rgba(141,134,122,.25)"></span>灰色区 &gt; 1.5 kHz：相位绕圈 (wrap)，单个 band 有歧义</span></div>' +
      '<div class="bin-read" id="bin-r-ipd"></div>' +
      '<div class="bin-formula">IPD_b = ∠⟨L·R*⟩_b ≈ 2π f·ITD (wrap 到 (−π, π])，ITD = (a/c)(θ + sin θ)，a = 8.75 cm；入网 cos, sin → 2 × 24 个数</div></div>' +
      '<div class="bin-panel" id="bin-p-coh"><h4><span>coherence 两耳相干度</span><span class="bin-tag">变了</span></h4><canvas id="bin-c-coh"></canvas>' +
      '<div class="bin-legend"><span><span class="bin-sw" style="background:var(--b-green)"></span>coherence（1 = 两耳信号只差一个延迟和增益；越远/越混响越低）</span></div>' +
      '<div class="bin-read" id="bin-r-coh"></div>' +
      '<div class="bin-formula">IC_b = |⟨L·R*⟩_b| / √(P_L,b · P_R,b) ∈ [0, 1] → 24 个数</div></div>' +
      '<div class="bin-close">网络输入 = 5 × 24 = 120 个数 → MLP(120→256→512)</div>' +
      '<div class="bin-cap">简化示意：这里用一个球形头模型（ILD = A(f)·sin θ，Woodworth ITD，混响 = 两耳等量的扩散声）直接算出 cues；真实训练中的 cues 是对模拟器录下的房间脉冲响应 (RIR) 卷积后的 1 秒双耳波形做 STFT (n_fft 1024, hop 512)、在 100 Hz–16 kHz 的 24 个 log band 上计算的。关键性质相同：单个静止声源时，声源自身的频谱和响度在 L/R 比值里被约掉，所以没听过的声音也给出同样的方向线索。</div>';

    var $ = function (id) { return w.querySelector("#" + id); };
    var st = { az: 40, type: "broad", loud: 70, rev: 0.2 }, hover = null, last = null, flashTimer = null;
    $("bin-type").value = "broad";
    var cv = { head: $("bin-c-head"), ear: $("bin-c-ear"), ild: $("bin-c-ild"), ipd: $("bin-c-ipd"), coh: $("bin-c-coh") };
    var panels = { head: $("bin-p-head"), ear: $("bin-p-ear"), ild: $("bin-p-ild"), ipd: $("bin-p-ipd"), coh: $("bin-p-coh") };
    var defaultBand = 0; for (var k = 0; k < NB; k++) if (Math.abs(Math.log(FC[k] / 1000)) < Math.abs(Math.log(FC[defaultBand] / 1000))) defaultBand = k;

    function colors() {
      return { ink: cssVar(w, "--b-ink", "#1f1d1a"), muted: cssVar(w, "--b-muted", "#6b665e"), line: cssVar(w, "--b-line", "#ddd7cc"),
        blue: cssVar(w, "--b-blue", "#2f6fb5"), orange: cssVar(w, "--b-orange", "#d9822b"), green: cssVar(w, "--b-green", "#3d8b5f"),
        grey: cssVar(w, "--b-grey", "#8d867a"), card: cssVar(w, "--b-card", "#fffdf9"), red: cssVar(w, "--b-red", "#c0392b") };
    }
    function bandLabel(k) { return "band " + (k + 1) + "（" + fmtHz(EDGES[k]) + "–" + fmtHz(EDGES[k + 1]) + " Hz）"; }

    function drawHead(col, r) {
      var c = prep(cv.head, 170), g = c.g, cx = c.w / 2, cy = 98, R = 26;
      // listener faces up (front). azimuth + = right.
      g.strokeStyle = col.line; g.setLineDash([3, 3]); g.beginPath(); g.arc(cx, cy, 64, Math.PI, 2 * Math.PI); g.stroke(); g.setLineDash([]);
      g.fillStyle = col.muted; g.font = "11px system-ui,sans-serif"; g.textAlign = "center"; g.textBaseline = "bottom";
      g.fillText("前方 0°", cx, cy - 66);
      g.textBaseline = "middle"; g.textAlign = "left"; g.fillText("+90°", cx + 66, cy + 12);
      g.textAlign = "right"; g.fillText("−90°", cx - 66, cy + 12);
      // head
      g.fillStyle = col.card; g.strokeStyle = col.ink; g.lineWidth = 1.5;
      g.beginPath(); g.arc(cx, cy, R, 0, 2 * Math.PI); g.fill(); g.stroke();
      g.beginPath(); g.moveTo(cx - 5, cy - R + 1); g.lineTo(cx, cy - R - 7); g.lineTo(cx + 5, cy - R + 1); g.stroke(); // nose
      g.fillStyle = col.blue; g.fillRect(cx - R - 6, cy - 7, 6, 14);
      g.fillStyle = col.orange; g.globalAlpha = 0.55; g.fillRect(cx + R, cy - 7, 6, 14); g.globalAlpha = 1;
      g.fillStyle = col.ink; g.textAlign = "center"; g.fillText("L", cx - R - 14, cy + 18); g.fillText("R", cx + R + 14, cy + 18);
      // source
      var th = st.az * Math.PI / 180, sx = cx + 64 * Math.sin(th), sy = cy - 64 * Math.cos(th);
      g.strokeStyle = col.orange; g.lineWidth = 1; g.globalAlpha = 0.5; g.beginPath(); g.moveTo(sx, sy); g.lineTo(cx, cy); g.stroke(); g.globalAlpha = 1;
      g.fillStyle = col.orange; g.beginPath(); g.arc(sx, sy, 7, 0, 2 * Math.PI); g.fill();
      g.fillStyle = col.ink; g.textAlign = "center"; g.textBaseline = "top";
      g.fillText("θ = " + (st.az > 0 ? "+" : "") + st.az + "°   ITD = " + r.itdUs.toFixed(0) + " µs", cx, cy + 40);
    }

    function drawEar(col, r) {
      var lo = 1e9, hi = -1e9;
      r.left.concat(r.right).forEach(function (v) { lo = Math.min(lo, v); hi = Math.max(hi, v); });
      var ymax = 100, ymin = 0; // fixed axis so loudness/type changes are visible
      var c = prep(cv.ear, 190);
      var F = frame(c, col, { ymin: ymin, ymax: ymax, yticks: [0, 20, 40, 60, 80, 100], ylabel: "声压级 (dB)", hover: hover });
      var g = F.g, bw = F.bw;
      for (var k = 0; k < NB; k++) {
        var x = F.x0(k), half = Math.max(1, bw * 0.4);
        var vl = Math.max(ymin, Math.min(ymax, r.left[k])), vr = Math.max(ymin, Math.min(ymax, r.right[k]));
        g.fillStyle = col.blue; g.fillRect(x + bw * 0.1, F.y(vl), half, F.y(ymin) - F.y(vl));
        g.fillStyle = col.orange; g.fillRect(x + bw * 0.1 + half, F.y(vr), half, F.y(ymin) - F.y(vr));
      }
      var b = hover == null ? defaultBand : hover;
      $("bin-r-ear").textContent = bandLabel(b) + "：L = " + r.left[b].toFixed(1) + " dB，R = " + r.right[b].toFixed(1) + " dB" + (hover == null ? "（悬停图上可看其它 band）" : "");
    }

    function drawIld(col, r) {
      var c = prep(cv.ild, 170);
      var F = frame(c, col, { ymin: -20, ymax: 20, yticks: [-20, -10, 0, 10, 20], ylabel: "ILD (dB)", zero: 0, hover: hover });
      var g = F.g, bw = F.bw;
      for (var k = 0; k < NB; k++) {
        var x = F.x0(k), v = r.ild[k], y0 = F.y(0), y1 = F.y(v);
        g.fillStyle = v >= 0 ? col.blue : col.orange;
        g.fillRect(x + bw * 0.15, Math.min(y0, y1), bw * 0.7, Math.max(1, Math.abs(y1 - y0)));
        var s = r.ildStd[k], xm = x + bw / 2;
        g.strokeStyle = col.grey; g.lineWidth = 1.2; g.beginPath();
        g.moveTo(xm, F.y(Math.max(-20, v - s))); g.lineTo(xm, F.y(Math.min(20, v + s))); g.stroke();
      }
      var b = hover == null ? defaultBand : hover;
      $("bin-r-ild").textContent = bandLabel(b) + "：ILD = " + r.ild[b].toFixed(2) + " dB，ILD std = " + r.ildStd[b].toFixed(2) + " dB → 入网 " + (r.ild[b] / 10).toFixed(3) + ", " + (r.ildStd[b] / 10).toFixed(3);
    }

    function drawIpd(col, r) {
      var c = prep(cv.ipd, 170), amb = 0;
      while (amb < NB && FC[amb] < 1500) amb++;
      var F = frame(c, col, { ymin: -1.1, ymax: 1.1, yticks: [-1, -0.5, 0, 0.5, 1], ylabel: "cos / sin", zero: 0, hover: hover, shadeFrom: amb });
      var g = F.g, bw = F.bw;
      [["cos", col.green], ["sin", col.blue]].forEach(function (p) {
        g.strokeStyle = p[1]; g.fillStyle = p[1]; g.lineWidth = 1.6; g.beginPath();
        for (var k = 0; k < NB; k++) { var xx = F.x0(k) + bw / 2, yy = F.y(r[p[0]][k]); if (k) g.lineTo(xx, yy); else g.moveTo(xx, yy); }
        g.stroke();
        for (var j = 0; j < NB; j++) { g.beginPath(); g.arc(F.x0(j) + bw / 2, F.y(r[p[0]][j]), 2.6, 0, 2 * Math.PI); g.fill(); }
      });
      var b = hover == null ? defaultBand : hover, deg = r.ipd[b] * 180 / Math.PI;
      $("bin-r-ipd").textContent = bandLabel(b) + "：IPD = " + deg.toFixed(0) + "°，cos = " + r.cos[b].toFixed(2) + "，sin = " + r.sin[b].toFixed(2) + (FC[b] >= 1500 ? "（高频：已绕圈，需结合多个 band / ILD 才能定方向）" : "");
    }

    function drawCoh(col, r) {
      var c = prep(cv.coh, 150);
      var F = frame(c, col, { ymin: 0, ymax: 1, yticks: [0, 0.25, 0.5, 0.75, 1], ylabel: "coherence", hover: hover });
      var g = F.g, bw = F.bw;
      g.fillStyle = col.green;
      for (var k = 0; k < NB; k++) { var y1 = F.y(r.coh[k]); g.fillRect(F.x0(k) + bw * 0.15, y1, bw * 0.7, F.y(0) - y1); }
      var b = hover == null ? defaultBand : hover;
      $("bin-r-coh").textContent = bandLabel(b) + "：coherence = " + r.coh[b].toFixed(3) + "（低频天然较高：长波长在两耳间本就相干）";
    }

    function render() {
      var col = colors(), r = compute(st);
      $("bin-az-v").textContent = (st.az > 0 ? "右 " : st.az < 0 ? "左 " : "正前 ") + Math.abs(st.az) + "°";
      $("bin-loud-v").textContent = st.loud + " dB";
      $("bin-rev-v").textContent = Math.round(st.rev * 100) + "%（" + (st.rev < 0.3 ? "近/干" : st.rev < 0.65 ? "中等" : "远/混响重") + "）";
      drawHead(col, r); drawEar(col, r); drawIld(col, r); drawIpd(col, r); drawCoh(col, r);
      return r;
    }

    function maxDiff(a, b) { var m = 0; for (var i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; }
    function mark(changed) {
      Object.keys(panels).forEach(function (k) {
        var p = panels[k]; p.classList.remove("bin-changed", "bin-same");
        if (changed[k] === true) p.classList.add("bin-changed"); else if (changed[k] === false) p.classList.add("bin-same");
        var tag = p.querySelector(".bin-tag"); if (tag) tag.textContent = changed[k] ? "变了" : "没变";
      });
      clearTimeout(flashTimer);
      flashTimer = setTimeout(function () { Object.keys(panels).forEach(function (k) { panels[k].classList.remove("bin-changed", "bin-same"); }); }, 2600);
    }

    function update(src) {
      var prev = last, r = render(); last = r;
      if (!prev) return;
      var dEar = Math.max(maxDiff(prev.left, r.left), maxDiff(prev.right, r.right));
      var dIld = maxDiff(prev.ild, r.ild), dIpd = Math.max(maxDiff(prev.cos, r.cos), maxDiff(prev.sin, r.sin)), dCoh = maxDiff(prev.coh, r.coh);
      var e = 1e-9, note = $("bin-note");
      var ch = { head: src === "az", ear: dEar > e, ild: dIld > e || maxDiff(prev.ildStd, r.ildStd) > e, ipd: dIpd > e, coh: dCoh > e };
      mark(ch);
      if (src === "type" || src === "loud") {
        note.innerHTML = "换了" + (src === "type" ? "声音类型" : "响度") + "：<b class='bin-ch'>两耳频谱变了</b>（最大 " + dEar.toFixed(1) + " dB），<b class='bin-same'>cues 没变</b>（ILD / IPD / coherence 变化 = 0）。左右耳被乘上同一个声源谱，取比值时它被约掉 → 没听过的声音也给出同样的方向信号。";
      } else if (src === "az") {
        note.innerHTML = "改了方向：<b class='bin-ch'>ILD、IPD 都动了</b>（ILD 最大变化 " + dIld.toFixed(1) + " dB）——这正是网络要读出的信息：声源在哪一侧、偏多少。";
      } else if (src === "rev") {
        note.innerHTML = "改了距离 / 混响：<b class='bin-ch'>coherence 变了</b>（最大 " + dCoh.toFixed(2) + "），ILD 被扩散声冲淡、ILD std 增大；<b class='bin-same'>IPD 不受影响</b>。coherence 告诉网络“直达声占多少”，即大致的远近。";
      }
    }

    function bindHover(c) {
      function at(ev) {
        var rect = c.getBoundingClientRect(), x = ev.clientX - rect.left, L = 44, pw = rect.width - L - 8;
        var k = Math.floor((x - L) / pw * NB);
        return k >= 0 && k < NB ? k : null;
      }
      c.addEventListener("mousemove", function (ev) { var k = at(ev); if (k !== hover) { hover = k; render(); } });
      c.addEventListener("mouseleave", function () { hover = null; render(); });
      c.addEventListener("touchstart", function (ev) { if (ev.touches[0]) { hover = at(ev.touches[0]); render(); } }, { passive: true });
    }
    [cv.ear, cv.ild, cv.ipd, cv.coh].forEach(bindHover);

    $("bin-az").addEventListener("input", function () { st.az = +this.value; update("az"); });
    $("bin-type").addEventListener("change", function () { st.type = this.value; update("type"); });
    $("bin-loud").addEventListener("input", function () { st.loud = +this.value; update("loud"); });
    $("bin-rev").addEventListener("input", function () { st.rev = this.value / 100; update("rev"); });

    $("bin-note").innerHTML = "默认：宽带声源在<b>右前方 40°</b>。试试切换“声音类型”或拖“响度”：上面两耳的谱会大变，下面网络拿到的 cues 纹丝不动；只有拖“方向”/“距离”时 cues 才变。";
    last = render();
    if (window.ResizeObserver) { var ro = new ResizeObserver(function () { render(); }); ro.observe(w); }
    else window.addEventListener("resize", render);
  }

  window.mountBinaural = mount;
})();
