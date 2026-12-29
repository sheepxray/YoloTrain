'use strict';
const $ = s => document.querySelector(s);
const COLORS = ['#ff4d4f','#1677ff','#52c41a','#fa8c16','#eb2f96','#13c2c2','#722ed1','#a0d911','#fadb14','#fa541c'];

const S = {
  classes: [], images: [], cur: null, boxes: [], sel: -1, filter: 'all',
  activeClass: 0, dirty: false, drag: null,
  page: 1, pageSize: 48, search: ''      // 图片列表分页（一次只渲染 48 个 → 几千张也不卡）
};
let IMG = new Image();
let imgReady = false;
let saveTimer = null;

const clamp = (v, a, b) => v < a ? a : (v > b ? b : v);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

/* ---------- toast ---------- */
let toastT = null;
function toast(msg, ms) {
  const el = $('#toast'); el.textContent = msg; el.classList.add('show');
  clearTimeout(toastT); toastT = setTimeout(() => el.classList.remove('show'), ms || 2500);
}

/* ---------- chips ---------- */
function renderChips(gpu) {
  const el = $('#gpuChip');
  if (gpu && gpu.available) { el.textContent = '🟢 ' + gpu.name + (gpu.mem ? ' · ' + gpu.mem : ''); el.classList.add('ok'); }
  else { el.textContent = '⚪ 未检测到 NVIDIA GPU（device 填 cpu）'; }
  updateStat();
}
function updateStat() {
  const n = S.images.length, l = S.images.filter(x => x.labeled).length;
  $('#statChip').textContent = '已标注 ' + l + ' / ' + n;
}

/* ---------- class bar / list ---------- */
function renderClassBar() {
  if (S.activeClass >= S.classes.length) S.activeClass = 0;
  const bar = $('#classBar'); bar.innerHTML = '<span class="muted small">画框类别：</span>';
  S.classes.forEach((c, i) => {
    const b = document.createElement('button');
    b.className = 'cls-btn' + (i === S.activeClass ? ' active' : '');
    b.innerHTML = '<i style="background:' + COLORS[i % COLORS.length] + '"></i>' + (i + 1) + '. ' + esc(c);
    b.onclick = () => { S.activeClass = i; renderClassBar(); };
    bar.appendChild(b);
  });
}
function renderClassList() {
  const el = $('#classList'); el.innerHTML = '';
  S.classes.forEach((c, i) => {
    const d = document.createElement('div'); d.className = 'class-item';
    d.innerHTML = '<span class="dot" style="background:' + COLORS[i % COLORS.length] + '"></span><span class="idx">' + i + '</span>' + esc(c);
    el.appendChild(d);
  });
}

/* ---------- image list ---------- */
function filteredImages() {
  const kw = (S.search || '').trim().toLowerCase();
  return S.images.filter(im => (S.filter === 'all' || (S.filter === 'labeled' ? im.labeled : !im.labeled)) &&
    (!kw || im.name.toLowerCase().includes(kw)));
}

function renderImageList() {
  const list = $('#imgList'); list.innerHTML = '';
  const arr = filteredImages();
  const ps = S.pageSize || 48;
  const pages = Math.max(1, Math.ceil(arr.length / ps));
  if (S.page > pages) S.page = pages;
  if (S.page < 1) S.page = 1;
  const start = (S.page - 1) * ps;
  const pageArr = arr.slice(start, start + ps);
  for (const im of pageArr) {
    const el = document.createElement('div');
    el.className = 'img-item' + (im.name === S.cur ? ' active' : '');
    el.innerHTML = '<img src="/image/' + encodeURIComponent(im.name) + '" loading="lazy">' +
      '<div class="meta"><div class="nm">' + esc(im.name) + '</div>' +
      '<div class="st ' + (im.labeled ? 'ok' : 'no') + '">' + (im.labeled ? ('已标注 · ' + im.boxes + ' 框') : '未标注') + '</div></div>';
    el.onclick = () => selectImage(im.name);
    list.appendChild(el);
  }
  if (!arr.length) list.innerHTML = '<div class="muted small" style="padding:8px">（空）</div>';
  const info = $('#pgInfo');
  if (info) info.textContent = arr.length ? ('第 ' + S.page + ' / ' + pages + ' 页 · 共 ' + arr.length + ' 张') : '共 0 张';
  const pb = $('#pgPrev'), nb = $('#pgNext');
  if (pb) pb.disabled = S.page <= 1;
  if (nb) nb.disabled = S.page >= pages;
  updateStat();
}

/* ---------- canvas ---------- */
const canvas = $('#canvas');
const ctx = canvas.getContext('2d');

function layoutCanvas() {
  const wrap = $('#canvasWrap');
  const maxW = Math.max(200, wrap.clientWidth - 8);
  const maxH = Math.max(300, window.innerHeight * 0.55);
  const nw = IMG.naturalWidth || 640, nh = IMG.naturalHeight || 480;
  const scale = Math.min(maxW / nw, maxH / nh);
  canvas.width = Math.max(50, Math.round(nw * scale));
  canvas.height = Math.max(50, Math.round(nh * scale));
}

function render() {
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  $('#emptyHint').style.display = (S.cur && imgReady) ? 'none' : 'flex';
  if (!S.cur || !imgReady) return;
  ctx.drawImage(IMG, 0, 0, W, H);

  for (let i = 0; i < S.boxes.length; i++) {
    const b = S.boxes[i];
    const x = (b.cx - b.w / 2) * W, y = (b.cy - b.h / 2) * H, w = b.w * W, h = b.h * H;
    const col = COLORS[b.cls % COLORS.length];
    ctx.lineWidth = (i === S.sel) ? 3 : 2;
    ctx.strokeStyle = col;
    ctx.strokeRect(x, y, w, h);
    const name = (S.classes[b.cls] !== undefined ? S.classes[b.cls] : ('class ' + b.cls));
    ctx.font = '13px sans-serif';
    const tw = ctx.measureText(name).width + 8;
    ctx.fillStyle = col;
    ctx.fillRect(x, Math.max(0, y - 18), tw, 18);
    ctx.fillStyle = '#fff';
    ctx.fillText(name, x + 4, Math.max(13, y - 5));
    if (i === S.sel) {
      ctx.fillStyle = '#fff'; ctx.strokeStyle = col; ctx.lineWidth = 2;
      ctx.fillRect(x + w - 7, y + h - 7, 14, 14);
      ctx.strokeRect(x + w - 7, y + h - 7, 14, 14);
    }
  }
  if (S.drag && S.drag.mode === 'new') {
    const d = S.drag;
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
    ctx.strokeRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0));
    ctx.setLineDash([]);
  }
}

function ptr(e) {
  const r = canvas.getBoundingClientRect();
  return { x: (e.clientX - r.left) * canvas.width / r.width, y: (e.clientY - r.top) * canvas.height / r.height };
}
function hitBox(x, y) {
  const W = canvas.width, H = canvas.height;
  for (let i = S.boxes.length - 1; i >= 0; i--) {
    const b = S.boxes[i];
    const x1 = (b.cx - b.w / 2) * W, y1 = (b.cy - b.h / 2) * H, x2 = (b.cx + b.w / 2) * W, y2 = (b.cy + b.h / 2) * H;
    if (x >= x1 && x <= x2 && y >= y1 && y <= y2) return i;
  }
  return -1;
}

canvas.addEventListener('pointerdown', e => {
  if (!S.cur || !imgReady) return;
  canvas.setPointerCapture(e.pointerId);
  const p = ptr(e), W = canvas.width, H = canvas.height;
  if (S.sel >= 0 && S.sel < S.boxes.length) {
    const b = S.boxes[S.sel];
    const hx = (b.cx + b.w / 2) * W, hy = (b.cy + b.h / 2) * H;
    if (Math.abs(p.x - hx) < 11 && Math.abs(p.y - hy) < 11) {
      S.drag = { mode: 'resize', i: S.sel, b: Object.assign({}, b) };
      return;
    }
  }
  const i = hitBox(p.x, p.y);
  if (i >= 0) {
    S.sel = i;
    S.drag = { mode: 'move', i: i, ox: p.x, oy: p.y, b: Object.assign({}, S.boxes[i]) };
    renderBoxList(); render(); return;
  }
  S.sel = -1;
  S.drag = { mode: 'new', x0: p.x, y0: p.y, x1: p.x, y1: p.y };
  renderBoxList(); render();
});

canvas.addEventListener('pointermove', e => {
  if (!S.drag) return;
  const p = ptr(e), W = canvas.width, H = canvas.height, d = S.drag;
  if (d.mode === 'new') { d.x1 = p.x; d.y1 = p.y; render(); return; }
  if (d.mode === 'move') {
    const dx = (p.x - d.ox) / W, dy = (p.y - d.oy) / H;
    let left = d.b.cx - d.b.w / 2 + dx, top = d.b.cy - d.b.h / 2 + dy;
    left = clamp(left, 0, 1 - d.b.w); top = clamp(top, 0, 1 - d.b.h);
    S.boxes[d.i] = { cls: d.b.cls, cx: left + d.b.w / 2, cy: top + d.b.h / 2, w: d.b.w, h: d.b.h };
    render(); return;
  }
  if (d.mode === 'resize') {
    const left = d.b.cx - d.b.w / 2, top = d.b.cy - d.b.h / 2;
    let right = clamp(p.x / W, left + 0.005, 1), bottom = clamp(p.y / H, top + 0.005, 1);
    S.boxes[d.i] = { cls: d.b.cls, cx: (left + right) / 2, cy: (top + bottom) / 2, w: right - left, h: bottom - top };
    render(); return;
  }
});

canvas.addEventListener('pointerup', e => {
  if (!S.drag) return;
  const d = S.drag; S.drag = null;
  if (d.mode === 'new') {
    const W = canvas.width, H = canvas.height;
    const x1 = Math.min(d.x0, d.x1), x2 = Math.max(d.x0, d.x1), y1 = Math.min(d.y0, d.y1), y2 = Math.max(d.y0, d.y1);
    if (x2 - x1 >= 6 && y2 - y1 >= 6) {
      S.boxes.push({ cls: S.activeClass, cx: (x1 + x2) / 2 / W, cy: (y1 + y2) / 2 / H, w: (x2 - x1) / W, h: (y2 - y1) / H });
      S.sel = S.boxes.length - 1;
      markDirty(); renderBoxList();
    }
  } else { markDirty(); }
  render();
});
canvas.addEventListener('pointercancel', () => { S.drag = null; render(); });

/* ---------- box list ---------- */
function renderBoxList() {
  const list = $('#boxList'); list.innerHTML = '';
  $('#boxCount').textContent = S.boxes.length ? '(' + S.boxes.length + ')' : '';
  if (!S.cur) return;
  S.boxes.forEach((b, i) => {
    const row = document.createElement('div');
    row.className = 'box-row' + (i === S.sel ? ' sel' : '');
    const opts = S.classes.map((c, ci) => '<option value="' + ci + '"' + (ci === b.cls ? ' selected' : '') + '>' + ci + ' · ' + esc(c) + '</option>').join('');
    row.innerHTML = '<span class="dot" style="background:' + COLORS[b.cls % COLORS.length] + '"></span>' +
      '<select>' + opts + '</select>' +
      '<span class="muted small">' + (b.w * 100).toFixed(1) + '×' + (b.h * 100).toFixed(1) + '%</span>' +
      '<button class="del" title="删除">✕</button>';
    row.querySelector('select').onchange = ev => {
      S.boxes[i].cls = parseInt(ev.target.value); markDirty(); render(); renderBoxList();
    };
    row.querySelector('.del').onclick = ev => {
      S.boxes.splice(i, 1); if (S.sel === i) S.sel = -1; else if (S.sel > i) S.sel--;
      markDirty(); render(); renderBoxList();
    };
    row.onclick = ev => {
      if (ev.target.tagName === 'SELECT' || ev.target.tagName === 'BUTTON') return;
      S.sel = i; render(); renderBoxList();
    };
    list.appendChild(row);
  });
  if (!S.boxes.length) list.innerHTML = '<div class="muted small">还没有框。在图上拖拽画一个。</div>';
}

/* ---------- dirty / save ---------- */
function setSaveState(t) { $('#saveState').textContent = t; }
function markDirty() {
  S.dirty = true; setSaveState('未保存…');
  clearTimeout(saveTimer); saveTimer = setTimeout(() => saveLabels(true), 600);
}
async function saveLabels(silent) {
  if (!S.cur) return;
  const name = S.cur;
  const boxes = S.boxes.map(b => ({ cls: b.cls, cx: b.cx, cy: b.cy, w: b.w, h: b.h }));
  try {
    const r = await fetch('/api/labels/' + encodeURIComponent(name), {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ boxes })
    });
    const j = await r.json();
    if (j.ok) {
      S.dirty = false;
      setSaveState('已保存 ' + new Date().toLocaleTimeString());
      const im = S.images.find(x => x.name === name);
      if (im) { im.labeled = true; im.boxes = boxes.length; }
      renderImageList();
    } else { setSaveState('保存失败'); if (!silent) toast('保存失败: ' + (j.error || '')); }
  } catch (err) { setSaveState('保存失败'); if (!silent) toast('保存失败（网络）'); }
}

/* ---------- select image ---------- */
async function selectImage(name) {
  if (S.cur === name) return;
  if (S.dirty && S.cur) await saveLabels(true);
  S.cur = name; S.sel = -1; S.dirty = false;
  { const fi = filteredImages().findIndex(im => im.name === name); if (fi >= 0) S.page = Math.floor(fi / (S.pageSize || 48)) + 1; }
  $('#curName').textContent = name;
  try {
    const j = await (await fetch('/api/labels/' + encodeURIComponent(name))).json();
    S.boxes = j.boxes || [];
    setSaveState(j.labeled ? '已保存' : '未标注');
  } catch (err) { S.boxes = []; setSaveState('加载失败'); }
  await loadCurrentImage();
  renderImageList(); renderBoxList(); render();
}
function loadCurrentImage() {
  return new Promise(resolve => {
    imgReady = false;
    const im = new Image();
    im.onload = () => { IMG = im; imgReady = true; layoutCanvas(); render(); resolve(); };
    im.onerror = () => { imgReady = false; resolve(); };
    im.src = '/image/' + encodeURIComponent(S.cur) + '?t=' + Date.now();
  });
}
function stepImage(dir) {
  if (!S.images.length) return;
  const arr = filteredImages();
  if (!arr.length) return;
  let i = arr.findIndex(im => im.name === S.cur);
  if (i < 0) i = 0; else i = (i + dir + arr.length) % arr.length;
  selectImage(arr[i].name);
}

/* ---------- upload ---------- */
async function uploadFiles(fileList) {
  const files = Array.from(fileList).filter(f => (f.type && f.type.startsWith('image/')) || /\.(jpe?g|png|bmp|webp)$/i.test(f.name));
  if (!files.length) { toast('没有可用的图片文件'); return; }
  toast('上传 ' + files.length + ' 张图片中…', 8000);
  const fd = new FormData();
  files.forEach(f => fd.append('files', f, f.name));
  try {
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const j = await r.json();
    if (j.images) { S.images = j.images; renderImageList(); }
    if (j.added && j.added.length) toast('已上传 ' + j.added.length + ' 张' + (j.skipped && j.skipped.length ? '（跳过 ' + j.skipped.length + ' 个）' : ''));
    const un = S.images.find(im => !im.labeled);
    if (un) selectImage(un.name);
  } catch (err) { toast('上传失败'); }
}

/* ---------- classes ---------- */
async function postClasses(next) {
  const r = await fetch('/api/classes', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ classes: next }) });
  const j = await r.json();
  if (j.ok) { S.classes = j.classes; renderClassBar(); renderClassList(); renderBoxList(); }
  else toast(j.error || '失败');
}

/* ---------- training ---------- */
function fmtMetrics(m) {
  if (!m) return '';
  const pick = [['precision', ['metrics/precision(B)', 'metrics/precision']], ['recall', ['metrics/recall(B)', 'metrics/recall']],
                ['mAP50', ['metrics/mAP50(B)', 'metrics/mAP50']], ['mAP50-95', ['metrics/mAP50-95(B)', 'metrics/mAP50-95']]];
  const out = [];
  for (const [name, keys] of pick) {
    for (const k of keys) { if (m[k] != null) { out.push(name + ' ' + (+m[k]).toFixed(3)); break; } }
  }
  return out.join('   |   ');
}
function applyTrainStatus(j) {
  const p = j.progress || {};
  const st = p.state || j.state || 'idle';
  const pct = (typeof p.percent === 'number') ? p.percent : 0;
  $('#barFill').style.width = Math.max(0, Math.min(100, pct)) + '%';
  let txt = '空闲';
  if (st === 'starting') txt = '启动中… ' + (p.message || '');
  else if (st === 'running') txt = 'epoch ' + (p.epoch || 0) + ' / ' + (p.epochs || '?') + '  ·  ' + pct.toFixed(1) + '%  ·  已用 ' + (p.elapsed || 0).toFixed(0) + 's';
  else if (st === 'done') txt = '✅ 训练完成 · 用时 ' + (p.elapsed || 0).toFixed(0) + 's';
  else if (st === 'error') txt = '❌ 出错: ' + (p.message || '');
  else if (st === 'stopped') txt = '⏹ 已停止';
  $('#barText').textContent = txt;
  $('#metricsLine').textContent = fmtMetrics(p.metrics) + (p.best ? '    best: ' + p.best : '');
  const pre = $('#trainLog'), log = j.log || '';
  if (pre.dataset.len !== String(log.length) || pre.dataset.job !== String(j.job_dir || '')) {
    pre.textContent = log; pre.dataset.len = String(log.length); pre.dataset.job = String(j.job_dir || '');
    pre.scrollTop = pre.scrollHeight;
  }
  const running = (st === 'running' || st === 'starting');
  $('#trainBtn').disabled = running;
  $('#stopBtn').disabled = !running;
  $('#exportBtn').disabled = (st !== 'done');
  $('#trainBtn').textContent = running ? '训练中…' : '开始训练';
}
async function pollTrain() {
  try { const j = await (await fetch('/api/train/status')).json(); applyTrainStatus(j); } catch (e) {}
}

/* ---------- 远程训练（YoloTrain 作为 GPU 训练节点接入 Collaboration · 出站长轮询 · 进度回传） ---------- */
const RM = { open: false, prefilled: false, status: null, busy: false };
const RM_STATUS_LABEL = { queued: '排队中', dispatched: '待领取', starting: '准备中', running: '训练中', done: '已完成', error: '出错', cancelled: '已取消' };
const RM_ACTIVE = ['queued', 'dispatched', 'starting', 'running'];
function rmEl(id) { return document.getElementById(id); }
function rmFmtTime(iso) {
  if (!iso) return '';
  const d = new Date(typeof iso === 'string' && iso.indexOf(' ') > 0 ? iso.replace(' ', 'T') : iso);
  if (isNaN(d.getTime())) return String(iso);
  const p = n => String(n).padStart(2, '0');
  return (d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' + p(d.getHours()) + ':' + p(d.getMinutes()) + ':' + p(d.getSeconds());
}
async function rmFetch(path, opts) {
  const r = await fetch(path, opts || {});
  let j = {};
  try { j = await r.json(); } catch (e) {}
  if (!r.ok || j.error) throw new Error(j.error || ('HTTP ' + r.status));
  return j;
}
function rmPrefill() {
  if (RM.prefilled) return;
  RM.prefilled = true;
  try {
    const saved = localStorage.getItem('yolo_remote_server');
    if (saved && !rmEl('rmServer').value) rmEl('rmServer').value = saved;
  } catch (e) {}
  // 训练流量默认走 SakuraFrp TCP 隧道（ChromeBook 127.0.0.1:7871 -> dx.frp-run.com:17871）；
  // 历史保存过 relaydsh / collab 旧入口的自动迁移到新入口。
  const savedServer = rmEl('rmServer').value;
  if (savedServer && (savedServer.indexOf('relaydsh.sadcgame.top') >= 0 || savedServer.indexOf('collab.sadcgame.top') >= 0)) {
    rmEl('rmServer').value = 'https://dx.frp-run.com:17871/collaboration';
    try { localStorage.setItem('yolo_remote_server', rmEl('rmServer').value); } catch (e) {}
  }
  if (!rmEl('rmServer').value) rmEl('rmServer').value = 'https://dx.frp-run.com:17871/collaboration';
}
function rmRenderStatus() {
  const st = RM.status || {};
  const box = rmEl('rmStatus'), txt = rmEl('rmStatusText');
  box.classList.remove('ok', 'warn', 'bad');
  const connected = !!st.connected;
  if (connected) {
    box.classList.add('ok');
    let line = '已连接 · ' + (st.name || 'GPU 训练节点') + ' @ ' + st.server + ' · 节点 ' + (st.worker_id || '');
    if (st.simulate) line += ' · 模拟训练模式';
    const rj = st.running_job;
    if (rj) line += ' · 正在训练 ' + rj.id + ' ' + Number(rj.percent || 0).toFixed(1) + '%';
    else if (st.current_job) line += ' · 正在准备任务 ' + st.current_job;
    else line += ' · 等待管理端下发任务';
    txt.textContent = line;
  } else {
    box.classList.add('bad');
    txt.textContent = '未连接远程训练服务' + (st.error ? '：' + st.error : '');
  }
  const server = rmEl('rmServer'), code = rmEl('rmCode'), name = rmEl('rmName');
  if (st.server && !connected) { if (!server.value) server.value = st.server; if (!name.value) name.value = st.name || ''; }
  server.disabled = connected; code.disabled = connected; name.disabled = connected;
  rmEl('rmConnectBtn').hidden = connected;
  rmEl('rmDisconnectBtn').hidden = !connected;
  rmEl('rmConnHint').textContent = connected
    ? '已连接。如需更换服务器或重新配对，请先断开连接；断开时服务端会立即吊销本机节点凭证。'
    : '配对码一次性使用；连接成功后本机作为 GPU 训练节点，凭证只保存在本地 data/remote_worker/worker_state.json。';
  rmEl('rmConnected').hidden = !connected;
  rmEl('rmConnForm').classList.toggle('rm-locked', connected);
}
function rmRenderNodeInfo() {
  const box = rmEl('rmNodeInfo');
  if (!box) return;
  const st = RM.status || {};
  if (!st.connected) { box.innerHTML = ''; return; }
  const rj = st.running_job;
  const mode = st.simulate ? '模拟训练（联调模式，不加载 YOLO）' : '真实 GPU 训练（remote_trainer.py）';
  const statusText = rj
    ? '训练中 · ' + rmElStatusLabel(rj.status) + ' · ' + Number(rj.percent || 0).toFixed(1) + '% · epoch ' + (rj.epoch || 0) + ' / ' + (rj.epochs || '?')
    : (st.current_job ? '正在准备任务 ' + esc(st.current_job) : '在线等待管理端下发任务');
  let html = '<div><b>节点名称</b>：' + esc(st.name || '') + '　<b>节点 ID</b>：<code>' + esc(st.worker_id || '') + '</code></div>'
    + '<div><b>服务器</b>：' + esc(st.server || '') + '</div>'
    + '<div><b>运行模式</b>：' + esc(mode) + '</div>'
    + '<div><b>当前状态</b>：' + (rj ? esc(statusText) : statusText) + '</div>';
  if (rj) {
    const pct = Math.max(0, Math.min(100, Number(rj.percent) || 0));
    html += '<div class="rm-job-bar" style="margin-top:8px"><i style="width:' + pct + '%"></i></div>'
      + (rj.message ? '<div class="rm-job-msg">' + esc(rj.message) + '</div>' : '');
    if (rj.metrics && typeof fmtMetrics === 'function') {
      const line = fmtMetrics(rj.metrics);
      if (line) html += '<div><b>最新指标</b>：' + esc(line) + '</div>';
    }
  }
  if (st.last_error) html += '<div style="color:#ffb3b3"><b>运行提示</b>：' + esc(st.last_error) + '</div>';
  if (st.connected && st.thread_alive === false) html += '<div style="color:#ffd28a">后台轮询线程尚未就绪或已退出，请刷新状态或重新连接。</div>';
  box.innerHTML = html;
}
function rmElStatusLabel(status) { return RM_STATUS_LABEL[status] || status || ''; }
function rmRenderJobs() {
  const list = rmEl('rmJobList');
  if (!list) return;
  const st = RM.status || {};
  const jobs = st.jobs || [];
  rmEl('rmJobCount').textContent = jobs.length ? '（最近 ' + jobs.length + ' 条）' : '';
  if (!jobs.length) { list.innerHTML = '<div class="rm-empty">还没有远程训练任务。请到 Collaboration 管理端「远程训练 → 下发训练任务」下发。</div>'; return; }
  list.innerHTML = jobs.map(j => {
    const pct = Math.max(0, Math.min(100, Number(j.percent != null ? j.percent : j.progress) || 0));
    const status = j.status || 'running';
    const label = rmElStatusLabel(status);
    const active = RM_ACTIVE.includes(status);
    const running = st.current_job && st.current_job === j.id;
    return '<div class="rm-job' + (running ? ' sel' : '') + '">'
      + '<div class="rm-job-top"><span class="rm-job-id">' + esc(j.id) + '</span>'
      + '<span class="rm-badge b-' + esc(status) + '">' + esc(label) + '</span>'
      + (running ? '<span class="rm-hint">正在本机执行</span>' : '') + '</div>'
      + '<div class="rm-job-bar"><i style="width:' + pct + '%"></i></div>'
      + '<div class="rm-job-meta"><span>' + pct.toFixed(1) + '%</span><span>epoch ' + (j.epoch || 0) + ' / ' + (j.epochs || '?') + '</span>'
      + (j.updated_at ? '<span>更新 ' + esc(rmFmtTime(j.updated_at)) + '</span>' : '') + '</div>'
      + (j.message ? '<div class="rm-job-msg">' + esc(j.message) + '</div>' : '')
      + (j.error ? '<div class="rm-job-msg" style="color:#ffb3b3">' + esc(j.error) + '</div>' : '')
      + (j.done && j.result ? '<div class="rm-job-msg">权重：' + esc((j.result.best_weights || j.result.weights || j.result.last_weights || j.result.save_dir || '')) + '</div>' : '')
      + '</div>';
  }).join('');
}
function rmRenderAll() { rmRenderStatus(); rmRenderNodeInfo(); rmRenderJobs(); }
async function rmRefreshStatus() {
  if (RM.busy) return;
  try {
    const r = await fetch('/api/remote/status');
    const st = await r.json();
    RM.status = st;
  } catch (err) {
    RM.status = { connected: false, error: err.message || String(err), jobs: [] };
  }
  rmRenderAll();
}
function rmOpenModal() {
  RM.open = true;
  rmEl('remoteModal').classList.remove('hidden');
  rmPrefill();
  rmRenderAll();
  rmRefreshStatus();
}
function rmCloseModal() {
  RM.open = false;
  rmEl('remoteModal').classList.add('hidden');
}
async function rmConnect() {
  const server = rmEl('rmServer').value.trim();
  const code = rmEl('rmCode').value.trim();
  const name = rmEl('rmName').value.trim();
  if (!server) { toast('请填写 Collaboration 服务器地址'); return; }
  if (!code) { toast('请填写在 Collaboration 管理端生成的「训练节点」配对码'); return; }
  const btn = rmEl('rmConnectBtn');
  btn.disabled = true; btn.textContent = '连接中…';
  RM.busy = true;
  try {
    const st = await rmFetch('/api/remote/connect', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ server: server, code: code, name: name })
    });
    RM.status = st;
    rmEl('rmCode').value = '';
    try { localStorage.setItem('yolo_remote_server', server); } catch (e) {}
    toast('已连接并注册为远程 GPU 训练节点：' + (st.name || '') + '（' + (st.worker_id || '') + '）', 5000);
    rmRenderAll();
  } catch (err) {
    toast('连接失败：' + (err.message || err), 6000);
  }
  RM.busy = false;
  btn.disabled = false; btn.textContent = '连接';
}
async function rmDisconnect() {
  if (!confirm('确定断开与远程训练服务的连接吗？断开后服务端会吊销本机节点凭证，需要新的配对码才能重新连接。')) return;
  rmDisconnect.busy = true;
  try {
    const j = await rmFetch('/api/remote/disconnect', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    RM.status = j.status || { connected: false, jobs: [] };
    toast(j.revoked ? '已断开连接并吊销本机节点凭证' : (j.was_connected ? '已断开并清除本地凭证' + (j.revoke_error ? '（服务端吊销未确认：' + j.revoke_error + '）' : '') : '当前未连接'));
  } catch (err) { toast('断开失败：' + (err.message || err), 5000); }
  rmRenderAll();
}
function pollRemote() { if (RM.open) rmRefreshStatus(); }

/* ---------- init & events ---------- */
window.addEventListener('resize', () => { if (imgReady) { layoutCanvas(); render(); } });
document.addEventListener('keydown', e => {
  const t = e.target;
  if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT')) return;
  if (e.key === 'Delete' || e.key === 'Backspace') {
    if (S.sel >= 0) { e.preventDefault(); S.boxes.splice(S.sel, 1); S.sel = -1; markDirty(); render(); renderBoxList(); }
    return;
  }
  if (e.key === 'Escape') { S.sel = -1; render(); renderBoxList(); return; }
  if ((e.ctrlKey || e.metaKey) && (e.key === 's' || e.key === 'S')) { e.preventDefault(); saveLabels(); return; }
  if (/^[1-9]$/.test(e.key)) { const i = parseInt(e.key) - 1; if (i < S.classes.length) { S.activeClass = i; renderClassBar(); } }
});

function bind() {
  /* ---- 标注包 导出/导入 ---- */
  $('#exportZipBtn').onclick = () => { window.location = '/api/export_zip'; };
  $('#exportCalibBtn').onclick = () => { window.location = '/api/export_calib_zip'; };
  $('#importZipBtn').onclick = () => $('#importZipInput').click();
  $('#importZipInput').onchange = async e => {
    const f = e.target.files[0]; if (!f) return;
    const fd = new FormData(); fd.append('file', f);
    try {
      const r = await fetch('/api/import_zip', { method: 'POST', body: fd });
      const j = await r.json();
      if (j.ok) {
        toast('导入完成：图片 ' + j.images + '，标注 ' + j.labels + (j.new_classes && j.new_classes.length ? '，新类别 ' + j.new_classes.join(',') : ''), 5000);
        await refreshAll();
      } else toast('导入失败: ' + (j.error || ''));
    } catch (err) { toast('导入失败'); }
    e.target.value = '';
  };
  $('#prevBtn').onclick = () => stepImage(-1);
  $('#nextBtn').onclick = () => stepImage(1);
  $('#saveBtn').onclick = () => saveLabels();
  $('#fileInput').onchange = async e => { await uploadFiles(e.target.files); e.target.value = ''; };
  const dz = $('#dropZone');
  ['dragenter', 'dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('over'); }));
  dz.addEventListener('drop', e => uploadFiles(e.dataTransfer.files));
  document.addEventListener('dragover', e => e.preventDefault());
  document.addEventListener('drop', e => e.preventDefault());

  document.querySelectorAll('.filters button').forEach(b => b.onclick = () => {
    S.filter = b.dataset.filter; S.page = 1;
    document.querySelectorAll('.filters button').forEach(x => x.classList.toggle('active', x === b));
    renderImageList();
  });
  $('#pgPrev').onclick = () => { if (S.page > 1) { S.page--; renderImageList(); const l = $('#imgList'); if (l) l.scrollTop = 0; } };
  $('#pgNext').onclick = () => { S.page++; renderImageList(); const l = $('#imgList'); if (l) l.scrollTop = 0; };
  $('#searchInput').oninput = e => { S.search = e.target.value || ''; S.page = 1; renderImageList(); };

  $('#addClassBtn').onclick = () => {
    const v = $('#newClassInput').value.trim();
    if (!v) return;
    if (S.classes.includes(v)) { toast('类别已存在'); return; }
    postClasses(S.classes.concat([v])); $('#newClassInput').value = '';
  };

  $('#clearBoxesBtn').onclick = () => { S.boxes = []; S.sel = -1; markDirty(); render(); renderBoxList(); };
  $('#emptyLabelBtn').onclick = async () => { S.boxes = []; S.sel = -1; render(); renderBoxList(); await saveLabels(); toast('已保存为「无目标」空标注'); };

  $('#trainBtn').onclick = async () => {
    const body = {
      epochs: parseInt($('#trEpochs').value), imgsz: parseInt($('#trImgsz').value), batch: parseInt($('#trBatch').value),
      device: ($('#trDevice').value || '0').trim(), val_ratio: parseFloat($('#trVal').value),
      model: ($('#trModel').value || 'yolo26n.pt').trim()
    };
    $('#trainBtn').disabled = true;
    try {
      const r = await fetch('/api/train', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      const j = await r.json();
      if (!j.ok) { alert(j.error || '启动失败'); $('#trainBtn').disabled = false; return; }
      toast('训练已启动：train ' + j.train + ' 张 / val ' + j.val + ' 张');
      pollTrain();
    } catch (e) { alert('启动失败'); $('#trainBtn').disabled = false; }
  };
  $('#stopBtn').onclick = async () => {
    if (!confirm('确定停止当前训练吗？')) return;
    await fetch('/api/train/stop', { method: 'POST' }); pollTrain();
  };
  $('#exportBtn').onclick = async () => {
    const b = $('#exportBtn'); b.disabled = true; b.textContent = '导出中…';
    try {
      const r = await fetch('/api/export', { method: 'POST' });
      const j = await r.json();
      if (j.ok) { alert('ONNX 已导出:\n' + j.onnx); toast('ONNX 已导出', 4000); }
      else alert((j.error || '导出失败') + (j.log ? '\n\n' + j.log : ''));
    } catch (e) { alert('导出失败'); }
    b.textContent = '导出 ONNX'; b.disabled = false;
  };

  /* ---- ☁ 远程训练 ---- */
  $('#remoteBtn').onclick = rmOpenModal;
  $('#rmCloseBtn').onclick = rmCloseModal;
  $('#remoteModal').addEventListener('click', e => { if (e.target === $('#remoteModal')) rmCloseModal(); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && RM.open) rmCloseModal(); });
  $('#rmConnectBtn').onclick = rmConnect;
  $('#rmDisconnectBtn').onclick = rmDisconnect;
  $('#rmRefreshBtn').onclick = () => rmRefreshStatus();
  $('#rmExportDatasetBtn').onclick = () => { window.location = '/api/remote/dataset.zip'; };

  /* ---- 🧹 清空全部照片和标注 ---- */
  $('#clearAllBtn').onclick = async () => {
    const n = S.images.length;
    if (!n) { toast('现在本来就是空的，没有可清空的内容'); return; }
    if (!confirm('⚠️ 将永久删除全部 ' + n + ' 张照片和它们的全部标注（不可恢复）！\n\n确定要清空吗？')) return;
    if (!confirm('请再确认一次：\n删除后所有照片、所有框、所有标注都会被删掉。\n\n真的要清空吗？')) return;
    clearTimeout(saveTimer); S.dirty = false;
    try {
      const r = await fetch('/api/clear', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ scope: 'all' }) });
      const res = await r.json();
      if (!res.ok) { toast('清空失败: ' + (res.error || ''), 5000); return; }
      resetEditorAfterClear(res.images || []);
      toast('已清空：删除 ' + res.deleted_images + ' 张照片、' + res.deleted_labels + ' 个标注', 4000);
    } catch (err) { toast('清空失败（网络）'); }
  };
}

function resetEditorAfterClear(images) {
  clearTimeout(saveTimer);
  S.images = images || [];
  S.page = 1; S.search = '';
  S.cur = null; S.boxes = []; S.sel = -1; S.dirty = false; S.activeClass = 0;
  imgReady = false; IMG = new Image();
  $('#curName').textContent = '（未选择图片）';
  setSaveState('已保存');
  renderBoxList(); renderImageList(); render();
}

async function refreshAll() {
  try {
    const j = await (await fetch('/api/state')).json();
    S.classes = j.classes || []; S.images = j.images || [];
    renderChips(j.gpu); renderClassBar(); renderClassList(); renderImageList();
    if (!S.cur && S.images.length) {
      const first = S.images.find(im => !im.labeled) || S.images[0];
      await selectImage(first.name);
    }
  } catch (e) {}
}

async function init() {
  bind();
  if (window.ANNOTATE_ONLY) {
    const tp = document.querySelector('.train-panel');
    if (tp) tp.style.display = 'none';
  }
  try {
    const j = await (await fetch('/api/state')).json();
    S.classes = j.classes || []; S.images = j.images || [];
    renderChips(j.gpu); renderClassBar(); renderClassList(); renderImageList();
    applyTrainStatus(j.train || {});
    if (S.images.length) {
      const first = S.images.find(im => !im.labeled) || S.images[0];
      await selectImage(first.name);
    }
  } catch (e) { toast('初始化失败: ' + e); }
  setInterval(pollTrain, 1200);
  setInterval(pollRemote, 3000);
  pollTrain();
}
init();
