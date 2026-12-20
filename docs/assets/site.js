'use strict';
const D = JSON.parse(document.getElementById('data').textContent);
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const NS = 'http://www.w3.org/2000/svg';
const fmt = (n) => Number(n).toLocaleString('en-US');
const L = () => document.documentElement.dataset.lang;
const T = (zh, en) => (L() === 'zh' ? zh : en);
const C = { student: '#2F6FDE', teacher: '#CC7A22', ink: '#14181B', ink2: '#3D454B', muted: '#5B6369', rule: '#D8DCD7' };

/* ---------------- language ---------------- */
const langHooks = [];
function setLang(l) {
  document.documentElement.dataset.lang = l;
  document.documentElement.lang = l === 'zh' ? 'zh-CN' : 'en';
  $$('[data-set-lang]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.setLang === l)));
  try { localStorage.setItem('vp-lang', l); } catch (e) { /* storage may be blocked on file:// */ }
  $('.toc').setAttribute('aria-label', T('章节导航', 'Sections'));
  $('.lang').setAttribute('aria-label', T('语言', 'Language'));
  $('#hero-video').setAttribute('aria-label', T('教师接管录像', 'Takeover episode recording'));
  $('#arch-seg').setAttribute('aria-label', T('系统阶段', 'Architecture stage'));
  langHooks.forEach((f) => f());
}
$$('[data-set-lang]').forEach((b) => b.addEventListener('click', () => setLang(b.dataset.setLang)));

/* Clips are local files, so direct opening works without a fetch server. */
function mediaURL(key, kind) {
  return `assets/clips/${key}.${kind === 'video' ? 'mp4' : 'jpg'}`;
}
const meta = (key) => D.media[key];
/* environment step at video time t: video plays recorded frames at 20 fps, each kept frame stands for `stride` source frames */
function stepAt(key, t) {
  const m = meta(key);
  const srcFrames = m.src_frames || m.frames;
  const stride = m.stride || 1;
  const f = Math.max(0, Math.min(m.frames - 1, Math.floor(t * 20 + 1e-6)));
  const src = Math.min(srcFrames - 1, f * stride);
  return Math.round(src * (m.steps / Math.max(1, srcFrames - 1)));
}
const lazy = new IntersectionObserver((ents) => {
  ents.forEach((e) => {
    if (!e.isIntersecting) return;
    const v = e.target; lazy.unobserve(v);
    if (!v.getAttribute('src')) v.src = mediaURL(v.dataset.media, 'video');
  });
}, { rootMargin: '700px 0px' });

/* ---------------- svg helpers ---------------- */
function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(n);
  return n;
}
function txt(parent, x, y, s, attrs = {}) { const t = el('text', { x, y, ...attrs }, parent); t.textContent = s; return t; }
function svgRoot(host, w, h, label) {
  host.innerHTML = '';
  host.tabIndex = 0;
  const s = el('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img', 'aria-label': label || '' }, host);
  s.style.minWidth = Math.round(w * 0.91) + 'px'; s.style.width = '100%'; s.style.height = 'auto';
  return s;
}

/* ---------------- top bar ---------------- */
const bar = $('#bar');
addEventListener('scroll', () => bar.classList.toggle('scrolled', scrollY > 8), { passive: true });
const secIO = new IntersectionObserver((ents) => {
  ents.forEach((e) => {
    if (e.isIntersecting) $$('.toc a').forEach((a) => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id));
  });
}, { rootMargin: '-45% 0px -50% 0px' });
$$('section.ch').forEach((s) => secIO.observe(s));

/* ================= HERO ================= */
(function hero() {
  const v = $('#hero-video');
  const head = $('#hero-ribbon .head');
  const who = $('#hero-who');
  const clock = $('#hero-clock');
  const retry = $('#hero-retry');
  v.addEventListener('error', () => { retry.hidden = false; });
  retry.addEventListener('click', () => {
    retry.hidden = true;
    v.load();
    v.play().catch(() => { if (v.error) retry.hidden = false; });
  });
  v.poster = mediaURL('case-05-02', 'poster');
  v.src = mediaURL('case-05-02', 'video');
  v.loop = false;
  const tick = () => {
    const s = stepAt('case-05-02', v.currentTime);
    head.style.left = (100 * s / 620) + '%';
    clock.textContent = fmt(s) + ' / 620';
    const teacher = s >= 320;
    who.className = 'who ' + (teacher ? 't' : 's');
    who.innerHTML = teacher
      ? '<span lang="zh">教师 RUA 接手执行</span><span lang="en">Teacher RUA acting</span>'
      : '<span lang="zh">学生 π0.5 执行</span><span lang="en">Student π0.5 acting</span>';
    if (v.ended) { who.innerHTML += ' <span class="badge ok"><span lang="zh">第 620 步成功</span><span lang="en">Success at 620</span></span>'; }
  };
  v.addEventListener('timeupdate', tick);
  const automatic = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (automatic) {
    v.addEventListener('loadeddata', () => v.play().catch(() => {}), { once: true });
    v.addEventListener('ended', () => {
      tick();
      setTimeout(() => {
        if (v.ended && !$('#film').open && !document.hidden) v.play().catch(() => {});
      }, 2600);
    });
  }
})();

(function showcase() {
  const film = $('#film'), movie = $('#showcase');
  $('#watch').addEventListener('click', () => {
    $('#hero-video').pause();
    film.showModal();
    movie.play().catch(() => { if (movie.error) $('#film-error').hidden = false; });
  });
  movie.addEventListener('error', () => { $('#film-error').hidden = false; });
  film.addEventListener('close', () => movie.pause());
  film.addEventListener('click', (ev) => { if (ev.target === film) film.close(); });
})();

/* ================= ARCHITECTURE ================= */
(function arch() {
  const W = 1280, H = 610;
  // kind: own = built in this project, up = existing model or framework, dark = existing simulator
  const N = [
    { id: 'res', x: 0, y: 30, w: 250, h: 84, k: 'own', st: ['collect', 'train', 'loop'], zh: '研究设计', en: 'Study design', zs: '设定任务、交接限额、经验筛选与更新规则', es: 'Sets tasks, handoff limits, selection and update rules' },
    { id: 'qwen', x: 300, y: 30, w: 190, h: 84, k: 'up', st: ['collect'], zh: 'Qwen3.6-27B', en: 'Qwen3.6-27B', zs: '看画面并规划', es: 'Reads the scene and plans' },
    { id: 'rpent', x: 510, y: 30, w: 190, h: 84, k: 'up', st: ['collect'], zh: 'RPent', en: 'RPent', zs: '工具调用框架', es: 'Tool-use framework' },
    { id: 'rua', x: 300, y: 136, w: 400, h: 100, k: 'own', st: ['collect', 'loop'], zh: '机器人操作智能体（教师）', en: 'Robot-use agent (teacher)', zs: '接入仿真，调用感知工具、动作脚本与 VLA，从头示范或中途接管', es: 'Calls tools, action scripts and the VLA to demonstrate tasks or take over in simulation' },
    { id: 'sim', x: 780, y: 30, w: 230, h: 206, k: 'dark', st: ['collect', 'eval', 'loop'], zh: 'LIBERO 仿真', en: 'LIBERO simulation', zs: '主视与腕视 256×256，20 Hz 末端位姿控制，由模拟器判定成败', es: 'Two 256×256 views, 20 Hz pose control and simulator scoring' },
    { id: 'log', x: 1080, y: 30, w: 200, h: 206, k: 'own', st: ['collect', 'train', 'loop'], zh: '逐步执行记录', en: 'Per-step provenance', zs: '记录执行者及交接时刻，交接时用当前画面重新定位', es: 'Tracks each actor and handoff. Locates objects again in the current view at handoff.' },
    { id: 'sel', x: 1080, y: 296, w: 200, h: 126, k: 'own', st: ['train'], zh: '经验筛选与切分', en: 'Selection and slicing', zs: '剔除失败抓取，接管只取交接后的教师动作', es: 'Drops failed grasps and keeps teacher actions after handoff' },
    { id: 'mix', x: 780, y: 296, w: 230, h: 126, k: 'own', st: ['train'], zh: '训练集与对照设计', en: 'Training sets and controls', zs: '按配方组合示范、接管、自采和复习数据', es: 'Mixes demonstration, takeover, self-collected and replay data by recipe' },
    { id: 'pi0', x: 300, y: 296, w: 190, h: 126, k: 'up', st: ['train'], zh: 'π0.5 基础模型', en: 'π0.5 base model', zs: '所有学生从同一基础权重开始训练', es: 'All students share the same starting weights' },
    { id: 'sft', x: 510, y: 296, w: 190, h: 126, k: 'own', st: ['train'], zh: '学生训练', en: 'Student training', zs: '监督微调，GRPO 用于对照组与再强化', es: 'Supervised fine-tuning with separate GRPO comparisons' },
    { id: 'stu', x: 300, y: 482, w: 400, h: 100, k: 'own', st: ['eval', 'loop'], zh: '学生 VLA', en: 'Student VLA', zs: '指令、两路图像与机器人状态，每次查询输出五个七维动作', es: 'Takes an instruction, two views and robot state. Returns five 7-D actions per query.' },
    { id: 'eval', x: 780, y: 482, w: 230, h: 100, k: 'own', st: ['eval'], zh: '独立评测', en: 'Solo evaluation', zs: '教师退出，冻结评测轨迹不回流', es: 'Teacher removed. Test trajectories stay out of training.' },
    { id: 'stat', x: 1080, y: 482, w: 200, h: 100, k: 'own', st: ['eval'], zh: '配对统计', en: 'Paired statistics', zs: '按初态配对，分层自助区间，Holm 校正', es: 'Start-paired, stratified bootstrap, Holm correction' },
  ];
  const F = [
    { d: 'M250 72 H296', k: 'ctrl', st: ['collect'] },
    { d: 'M395 114 V132', k: 'ctrl', st: ['collect'] },
    { d: 'M605 114 V132', k: 'ctrl', st: ['collect'] },
    { d: 'M700 186 H776', k: 'teach', st: ['collect', 'loop'], zh: '教师动作', en: 'teacher', lx: 738, ly: 176 },
    { d: 'M1010 133 H1076', k: 'data', st: ['collect', 'loop'], zh: '回合', en: 'episodes', lx: 1043, ly: 123 },
    { d: 'M1180 236 V292', k: 'data', st: ['train'], zh: '轨迹', en: 'trajectories', lx: 1190, ly: 270, anchor: 'start' },
    { d: 'M1080 359 H1014', k: 'data', st: ['train'] },
    { d: 'M780 359 H704', k: 'data', st: ['train'], zh: '训练集', en: 'data', lx: 742, ly: 349 },
    { d: 'M490 359 H506', k: 'ctrl', st: ['train'] },
    { d: 'M605 422 V478', k: 'data', st: ['train', 'eval'], zh: '新学生', en: 'new student', lx: 615, ly: 456, anchor: 'start' },
    { d: 'M700 532 H776', k: 'data', st: ['eval'], zh: '学生动作', en: 'student', lx: 738, ly: 522 },
    { d: 'M1010 532 H1076', k: 'data', st: ['eval'] },
    { d: 'M300 546 C 150 546, 150 186, 296 186', k: 'back', st: ['loop'], zh: '学生先执行', en: 'student acts first', lx: 204, ly: 494, anchor: 'end' },
    { d: 'M142 114 V359 H296', k: 'ctrl', st: ['train'], zh: '训练配方', en: 'recipes', lx: 200, ly: 349, anchor: 'start' },
  ];
  const STAGE = {
    all: {
      zh: '教师在仿真中采集经验，学生根据筛选出的片段学习，独立测试后再回到采集现场。实线框标明项目实现，虚线框和深色框表示已有的模型、框架与仿真环境。',
      en: 'The teacher collects experience in simulation. The student learns from selected segments, takes a solo test and returns to collection. Solid outlines mark this project’s work. Dashed and dark boxes show the underlying models, framework and simulator.',
      n: [],
    },
    collect: {
      zh: '教师用 Qwen3.6-27B 规划，通过 RPent 调用工具。项目在交接时刷新画面，避免教师依据学生行动前的物体位置继续操作。汇总数字来自首轮五项困难任务。',
      en: 'The teacher plans with Qwen3.6-27B and calls tools via RPent. At handoff the system refreshes the view so the teacher sees where the student left each object. Counts cover five difficult tasks in round one.',
      n: [['66/189', '从头示范成功', 'successful demonstrations'], ['35/148', '中途接管成功', 'successful takeovers']],
    },
    train: {
      zh: '筛选程序移除失败的抓取，切分片段时保留任务指令。训练接管策略时，程序只选取交接之后的教师动作。不同训练配方控制示范、自采和原任务复习的比例。',
      en: 'The selection code removes failed grasps and keeps the task instruction with each segment. Takeover training uses only teacher actions after handoff. Training recipes control the mix of demonstrations, self-collected successes and replay.',
      n: [],
    },
    eval: {
      zh: '学生独立控制机器人，模拟器判定成败。各策略使用同一批留出的场景，评测轨迹不用于训练和选模。',
      en: 'The student controls the robot alone and the simulator scores the result. Each policy faces the same held-out scenes. Test trajectories stay out of training and model selection.',
      n: [['501/800', '第一代学生', 'first student'], ['378/800', '仅自采学生', 'self-only student']],
    },
    loop: {
      zh: '第一代学生先尝试，教师在学生用完规定步数时接手。研究者把两轮经验合并，从同一基础模型重新训练第二代，并追踪独立成功率和旧技能回退。',
      en: 'The first student tries each task before the teacher intervenes. Researchers pool both rounds to train a second student from the same base model, tracking solo performance and skill regressions.',
      n: [['148→110', '教师接管次数', 'teacher takeovers'], ['501→546', '独立测试成功数', 'solo successes']],
    },
  };
  const host = $('#arch-svg');
  const figure = $('#arch');
  let stage = 'all';
  const on = (st) => stage === 'all' || st.includes(stage);
  function wrap(s, w) {
    const zh = L() === 'zh';
    const max = Math.floor((w - 28) / (zh ? 13 : 6.9));
    if (zh) {
      // keep Latin tokens such as "256×256" or "Holm" whole; drop leading punctuation on a new line
      const tokens = s.match(/[A-Za-z0-9.×+\-–/]+|[^A-Za-z0-9.×+\-–/]/g) || [];
      const width = (t) => [...t].reduce((a, ch) => a + (ch.charCodeAt(0) < 0x2000 ? 0.55 : 1), 0);
      const out = []; let cur = '';
      tokens.forEach((t) => { if (width(cur + t) > max && cur) { out.push(cur.trim()); cur = /^[，；、。\s]$/.test(t) ? '' : t; } else cur += t; });
      if (cur.trim()) out.push(cur.trim());
      return out;
    }
    const out = []; let cur = '';
    s.split(' ').forEach((word) => { if ((cur + ' ' + word).trim().length > max) { out.push(cur.trim()); cur = word; } else cur += ' ' + word; });
    if (cur.trim()) out.push(cur.trim());
    return out;
  }
  function render() {
    const s = svgRoot(host, W, H, T('系统架构图', 'System architecture'));
    const defs = el('defs', {}, s);
    [['ah-ink', C.ink2], ['ah-s', C.student], ['ah-t', C.teacher]].forEach(([id, col]) => {
      const m = el('marker', { id, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto' }, defs);
      el('path', { d: 'M0 0 L10 5 L0 10 z', fill: col }, m);
    });
    [[0, T('智能体与仿真', 'Agent and simulation')], [272, T('数据与训练', 'Data and training')], [458, T('评测与回流', 'Evaluation and return')]].forEach(([y, label]) => {
      if (y) el('line', { x1: 0, x2: W, y1: y, y2: y, stroke: C.rule, 'stroke-width': 1 }, s);
      txt(s, 0, y + 18, label, { class: 'lane-label' });
    });
    F.forEach((f) => {
      el('path', { d: f.d, class: 'flow ' + f.k + (on(f.st) ? ' in' : ''), 'marker-end': `url(#${f.k === 'teach' ? 'ah-t' : f.k === 'ctrl' ? 'ah-ink' : 'ah-s'})` }, s);
      if (f.zh) txt(s, f.lx, f.ly, T(f.zh, f.en), { class: 'tag', 'text-anchor': f.anchor || 'middle', fill: f.k === 'teach' ? C.teacher : f.k === 'ctrl' ? C.muted : C.student, opacity: on(f.st) ? 1 : 0.2 });
    });
    N.forEach((n) => {
      const g = el('g', { class: 'node' + (on(n.st) ? ' in' : '') }, s);
      el('rect', { x: n.x, y: n.y, width: n.w, height: n.h, rx: n.k === 'dark' ? 8 : 4, class: 'box ' + n.k }, g);
      const dark = n.k === 'dark';
      txt(g, n.x + 14, n.y + 28, T(n.zh, n.en), { class: 'bt' + (dark ? ' dark-t' : '') });
      wrap(T(n.zs, n.es), n.w).slice(0, 6).forEach((ln, i) => txt(g, n.x + 14, n.y + 50 + i * 18, ln, { class: 'bs' + (dark ? ' dark-s' : '') }));
      if (n.k === 'own') {
        // "this work" mark sits on the bottom edge, clear of the title and the text
        const lw = L() === 'zh' ? 42 : 58;
        el('rect', { x: n.x + n.w - lw - 10, y: n.y + n.h - 9, width: lw, height: 18, rx: 3, fill: C.ink }, g);
        txt(g, n.x + n.w - 10 - lw / 2, n.y + n.h + 4, T('本项目', 'this work'), { class: 'own-mark', 'text-anchor': 'middle', fill: '#fff' });
      }
    });
    if (stage === 'all') figure.removeAttribute('data-stage'); else figure.dataset.stage = stage;
    const S = STAGE[stage];
    $('#arch-text').innerHTML = `<p style="margin:0;max-width:44em">${T(S.zh, S.en)}</p>`;
    $('#arch-num').innerHTML = S.n.map(([v, zh, en]) => `<div class="kpi" style="margin-bottom:12px"><b class="num">${v}</b><span>${T(zh, en)}</span></div>`).join('');
  }
  $$('#arch-seg button').forEach((b) => b.addEventListener('click', () => {
    stage = b.dataset.stage;
    $$('#arch-seg button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    render();
  }));
  langHooks.push(render);
  render();
})();

/* ================= SYNCHRONIZED PLAYERS =================
   A case = several recordings started from the same registered start.
   All views share one clock in environment steps; each view stops at its own last step and holds the end frame. */
const CASES = {
  teacher: {
    bowl: {
      speed: 4,
      views: [
        { key: 'case-05-02', zh: '中途接管', en: 'Takeover', hand: 320, sub: ['先由学生尝试', 'Student acts first'] },
        { key: 'case-05-01', zh: '从头示范', en: 'Demonstration from reset', hand: 0, sub: ['教师从初态开始执行', 'Teacher runs from reset'] },
      ],
      zh: '学生没能把碗放到柜顶。教师接手后完成了这一步，从头执行的教师这次却没有完成。',
      en: 'The teacher places the bowl on the cabinet after taking over from the student. In the other attempt, the teacher starts from scratch and runs out of steps.',
      fact: ['进度条从蓝色变为橙色时，控制权从学生转到教师。两段录像中物体的起始位置略有差异。', 'The ribbon changes from blue to orange at handoff. The two attempts differ slightly in their initial object positions.'],
    },
    cheese: {
      speed: 4,
      views: [
        { key: 'case-06-02', zh: '中途接管', en: 'Takeover', hand: 160, sub: ['先由学生尝试', 'Student acts first'] },
        { key: 'case-06-01', zh: '从头示范', en: 'Demonstration from reset', hand: 0, sub: ['教师从初态开始执行', 'Teacher runs from reset'] },
      ],
      zh: '教师从头示范时把奶油奶酪放到了碗上。接管时，教师从学生留下的场景继续，这次没能完成。',
      en: 'The teacher places the cream cheese on the bowl when starting from scratch. After a handoff, the same teacher cannot finish the task.',
      fact: ['交接后，教师需要根据最新画面重新定位奶酪和碗。', 'At handoff the teacher must locate the cheese and the bowl again in the latest view.'],
    },
    plate: {
      speed: 16,
      speeds: [4, 16, 64],
      views: [
        { key: 'case-07-02', zh: '27B 智能体执行', en: '27B agent', hand: 0, sub: ['Qwen3.6-27B 规划', 'Qwen3.6-27B planning'] },
        { key: 'case-07-01', zh: 'π0.5 直接执行', en: 'π0.5 alone', hand: -1, sub: ['只用基础策略，没有智能体', 'Base policy only, no agent'] },
      ],
      zh: '两段录像都要求把盘子推到炉灶前。智能体完成了任务，单独执行的 π0.5 基础策略未能完成。',
      en: 'Both attempts aim to push the plate in front of the stove. The agent gets it there. The π0.5 base policy alone runs out of steps.',
      fact: ['这是早期长回合实验。重建的场景有细微差异，两段录像都按原始动作步数同步。', 'The reconstructed scenes in this early experiment differ slightly. Both time-lapsed clips follow the original action clock.'],
    },
  },
  student: {
    cab: {
      views: [
        { key: 'case-01-01', zh: '学过从头示范', en: 'Trained on demonstrations', hand: -1, sub: ['第一代学生', 'First student'] },
        { key: 'case-01-02', zh: '学过接管数据', en: 'Trained on takeovers', hand: -1, sub: ['接管＋自采', 'Takeover plus self'] },
        { key: 'case-01-03', zh: '纯强化学习', en: 'Pure RL (GRPO)', hand: -1, sub: ['从基础策略强化训练', 'RL from the base policy'] },
        { key: 'case-01-04', zh: '只用自身成功经验', en: 'Self-collected only', hand: -1, sub: ['仅自采学生', 'Self-only student'] },
      ],
      zh: '学过从头示范和学过接管动作的两位学生都把碗放到了柜顶。另两位学生没能完成。',
      en: 'The students trained with demonstrations or takeovers both place the bowl on the cabinet. Neither control completes the task.',
      fact: ['四位学生均独立执行。短片播完后会停留在最后一帧，便于和其余画面对照。', 'All four students act alone. Each clip holds its final frame so the other attempts can play out alongside it.'],
    },
    stove: {
      views: [
        { key: 'case-02-01', zh: '学过从头示范', en: 'Trained on demonstrations', hand: -1, sub: ['第一代学生', 'First student'] },
        { key: 'case-02-02', zh: '学过接管数据', en: 'Trained on takeovers', hand: -1, sub: ['接管＋自采', 'Takeover plus self'] },
        { key: 'case-02-03', zh: '纯强化学习', en: 'Pure RL (GRPO)', hand: -1, sub: ['从基础策略强化训练', 'RL from the base policy'] },
        { key: 'case-02-04', zh: '只用自身成功经验', en: 'Self-collected only', hand: -1, sub: ['仅自采学生', 'Self-only student'] },
      ],
      zh: '这次纯强化学习和只用自身成功经验的学生都把碗放到了炉灶上。两位学过教师动作的学生未能完成。',
      en: 'This time, the pure RL and self-only students place the bowl on the stove. Neither teacher-trained student finishes.',
      fact: ['这组反例说明，整体成功率提高后，学生在个别场景中仍可能退步。', 'An overall improvement can still leave the student less reliable in individual scenes.'],
    },
  },
  budget: {
    stove: {
      views: [
        { key: 'case-28-01', zh: '示范＋自采', en: 'Demonstrations + self', hand: -1, sub: ['无原任务复习', 'No replay'] },
        { key: 'case-28-02', zh: '示范＋自采＋复习', en: 'Demonstrations + self + replay', hand: -1, sub: ['加入原任务复习', 'With replay'] },
      ],
      zh: '从相同场景出发，复习过原任务的学生打开了炉灶。另一位学生用完规定步数仍未完成。',
      en: 'Starting from the same scene, the student with replay turns on the stove. The other student runs out of steps.',
      fact: ['两位学生都学过教师示范，区别在于训练中是否混入原任务的成功经验。', 'Both students trained on demonstrations. Only one also rehearsed successful attempts on the original tasks.'],
    },
    plate: {
      views: [
        { key: 'case-29-01', zh: '示范＋自采', en: 'Demonstrations + self', hand: -1, sub: ['无原任务复习', 'No replay'] },
        { key: 'case-29-02', zh: '示范＋自采＋复习', en: 'Demonstrations + self + replay', hand: -1, sub: ['加入原任务复习', 'With replay'] },
      ],
      zh: '物体换位后，没有复习的学生把碗放到了盘子上。复习过原任务的学生这次没能完成。',
      en: 'With the objects moved, the student without replay places the bowl on the plate. The student with replay cannot complete the task.',
      fact: ['和打开炉灶的案例对照，可以看到保留旧技能与适应新摆放之间的取舍。', 'Compare this with the stove example to see the trade-off between retaining old skills and adapting to new layouts.'],
    },
    newR: {
      views: [
        { key: 'case-31-01', zh: '基础模型', en: 'Base model', hand: -1, sub: ['π0.5 父模型', 'π0.5 parent'] },
        { key: 'case-31-02', zh: '示范＋自采＋复习', en: 'Demonstrations + self + replay', hand: -1, sub: ['固定训练量的学生', 'Fixed-budget student'] },
      ],
      zh: '重新组合已有的物体与区域关系后，学生把碗放到了柜顶，基础模型没能完成。',
      en: 'With familiar object and region relationships rearranged, the student places the bowl on the cabinet. The base model falls short.',
      fact: ['这里比较基础模型和经过训练的学生，无法单独判断复习带来的变化。', 'The comparison is between the base model and a trained student, so it cannot isolate the effect of replay.'],
    },
    newU: {
      views: [
        { key: 'case-32-01', zh: '基础模型', en: 'Base model', hand: -1, sub: ['π0.5 父模型', 'π0.5 parent'] },
        { key: 'case-32-02', zh: '示范＋自采＋复习', en: 'Demonstrations + self + replay', hand: -1, sub: ['固定训练量的学生', 'Fixed-budget student'] },
      ],
      zh: '加入新的物体与区域关系后，基础模型把盘子推到了指定位置，学生没能完成。',
      en: 'With a new relationship between an object and a region, the base model pushes the plate into place. The trained student cannot finish the task.',
      fact: ['这是一次技能回退。对照两段录像，可以看到同一项任务在新布局下的不同结果。', 'This example shows a regression when the same task appears in a new layout.'],
    },
  },
};

function makePlayer(rootId, group) {
  const root = $('#' + rootId);
  const views = $('[data-slot="views"]', root);
  const ctl = $('[data-slot="ctl"]', root);
  const metaBox = $('[data-slot="meta"]', root);
  let caseId = Object.keys(CASES[group])[0];
  let raf = 0, playing = false, step = 0, lastTs = 0;
  let speed = CASES[group][caseId].speed || 1;
  let items = [];

  function totalSteps() { return Math.max(...items.map((it) => meta(it.v.key).steps)); }
  function playableEnd() { return Math.max(...items.map((it) => it.failed ? 0 : it.m.steps)); }
  function build() {
    const c = CASES[group][caseId];
    $('.case-tabs', root).setAttribute('aria-label', T('选择对照案例', 'Choose a comparison'));
    items.forEach((it) => lazy.unobserve(it.video));
    views.innerHTML = '';
    items = c.views.map((v) => {
      const m = meta(v.key);
      const wide = m.size[0] > m.size[1];
      const box = document.createElement('div');
      box.className = 'vp' + (wide ? ' wide' : '');
      const lapse = (m.stride || 1) > 1;
      box.innerHTML = `
        <div class="vp-head"><span class="t">${T(v.zh, v.en)}</span><span class="m">${T(v.sub[0], v.sub[1])}</span></div>
        <div class="${wide ? 'wide' : ''}" style="position:relative">
          <video muted playsinline preload="none" data-media="${v.key}"></video>
        </div>
        <div class="ribbon"></div>
        <div class="vp-foot"><span class="who"></span><button type="button" data-act="retry" hidden>${T('重试', 'Retry')}</button><span class="clock">0</span>${lapse ? `<span class="lapse">${T('抽帧 1/' + m.stride, 'Time-lapse 1/' + m.stride)}</span>` : ''}</div>`;
      views.appendChild(box);
      const video = $('video', box);
      video.setAttribute('aria-label', T(v.zh, v.en));
      video.poster = mediaURL(v.key, 'poster');
      lazy.observe(video);
      const item = { v, m, box, video, failed: false, ribbon: $('.ribbon', box), who: $('.who', box), clock: $('.clock', box) };
      const retry = $('[data-act="retry"]', box);
      retry.addEventListener('click', () => {
        retry.hidden = true;
        item.failed = false;
        video.load();
        lastTs = 0;
        if (!playing) play();
        else seek(step);
      });
      video.addEventListener('error', () => unavailable(item));
      const refresh = () => { if (!playing && views.contains(box)) paint(); };
      video.addEventListener('loadeddata', refresh);
      video.addEventListener('seeked', refresh);
      return item;
    });
    const total = totalSteps();
    items.forEach((it) => {
      const r = it.ribbon; const end = it.m.steps; const hand = it.v.hand;
      const pctOf = (x) => (100 * x / total) + '%';
      if (hand > 0) {
        r.insertAdjacentHTML('beforeend', `<i class="s" style="left:0;width:${pctOf(hand)}"></i><i class="t" style="left:${pctOf(hand)};width:${pctOf(end - hand)}"></i>`);
      } else if (hand === 0) {
        r.insertAdjacentHTML('beforeend', `<i class="t" style="left:0;width:${pctOf(end)}"></i>`);
      } else {
        r.insertAdjacentHTML('beforeend', `<i class="s" style="left:0;width:${pctOf(end)}"></i>`);
      }
      r.insertAdjacentHTML('beforeend', '<span class="head" style="left:0"></span>');
      it.head = $('.head', r);
    });
    ctl.innerHTML = `
      <button type="button" data-act="play" aria-pressed="false">${T('播放', 'Play')}</button>
      <button type="button" data-act="restart">${T('从头', 'Restart')}</button>
      <input type="range" min="0" max="${total}" value="0" step="1" aria-label="${T('步数', 'Step')}">
      <span class="speed">${T('速度', 'Speed')}</span>
      ${(c.speeds || [1, 4, 16]).map((s) => `<button type="button" data-speed="${s}" aria-pressed="${s === speed}">×${s}</button>`).join('')}
      <span class="clock mono" data-slot="tot" style="color:var(--ink);min-width:9em;text-align:right"></span>`;
    metaBox.innerHTML = `<div>${T(c.zh, c.en)}</div><div class="note">${T(c.fact[0], c.fact[1])}</div>`;
    $$('button[data-act="play"]', ctl).forEach((b) => b.addEventListener('click', toggle));
    $('button[data-act="restart"]', ctl).addEventListener('click', () => { seek(0); if (!playing) toggle(); });
    $$('button[data-speed]', ctl).forEach((b) => b.addEventListener('click', () => {
      speed = +b.dataset.speed;
      $$('button[data-speed]', ctl).forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    }));
    const range = $('input[type=range]', ctl);
    range.addEventListener('input', () => { pause(); seek(+range.value); });
    seek(0);
  }
  function unavailable(it) {
    // A delayed error from a previous tab must not stop the current comparison.
    if (it.failed || !views.contains(it.box)) return;
    it.failed = true;
    it.video.pause();
    $('[data-act="retry"]', it.box).hidden = false;
    if (step >= playableEnd()) pause();
    paint();
  }
  function stepToTime(it, s) {
    const m = it.m; const srcFrames = m.src_frames || m.frames;
    const srcIndex = s * (Math.max(1, srcFrames - 1) / m.steps);
    return Math.min((m.frames - 1) / 20, srcIndex / (m.stride || 1) / 20);
  }
  function ready(it) {
    if (it.failed) return true; // Unavailable views drop out of the shared clock.
    const v = it.video;
    const active = playing && step < it.m.steps && !v.ended;
    const minState = active ? HTMLMediaElement.HAVE_FUTURE_DATA : HTMLMediaElement.HAVE_CURRENT_DATA;
    return !v.error && !v.seeking && v.readyState >= minState;
  }
  function paint() {
    const total = totalSteps();
    items.forEach((it) => {
      it.head.hidden = it.clock.hidden = it.failed;
      if (it.failed) {
        it.who.className = 'who unavailable';
        it.who.textContent = T('录像加载失败', 'Clip unavailable');
        it.box.style.opacity = 1;
        return;
      }
      const s = Math.min(step, it.m.steps);
      it.head.style.left = (100 * s / total) + '%';
      it.clock.textContent = fmt(Math.round(s)) + ' / ' + fmt(it.m.steps);
      const done = step >= it.m.steps;
      const hand = it.v.hand;
      const teacher = hand === 0 || (hand > 0 && s >= hand);
      if ((playing || step > 0) && !ready(it)) {
        it.who.className = 'who';
        it.who.textContent = T('录像加载中…', 'Loading clip…');
        it.box.style.opacity = 1;
      } else if (done) {
        it.who.className = 'who';
        it.who.innerHTML = it.m.success
          ? `<span class="badge ok">${T('成功 · 第 ' + fmt(it.m.steps) + ' 步', 'Success · step ' + fmt(it.m.steps))}</span>`
          : `<span class="badge no">${T('未完成 · ' + fmt(it.m.steps) + ' 步', 'Not completed · ' + fmt(it.m.steps) + ' steps')}</span>`;
        it.box.style.opacity = it.m.success ? 1 : 0.86;
      } else {
        it.who.className = 'who ' + (teacher ? 't' : 's');
        it.who.textContent = teacher ? T('教师执行', 'Teacher acting') : T('学生执行', 'Student acting');
        it.box.style.opacity = 1;
      }
    });
    const range = $('input[type=range]', ctl); if (range) range.value = Math.round(step);
    const tot = $('[data-slot="tot"]', ctl); if (tot) tot.textContent = T('第 ', 'Step ') + fmt(Math.round(step)) + T(' 步', '');
  }
  function syncVideos(force) {
    // Set targets first. A seek can put a previously ready view back into buffering.
    for (const it of items) {
      const v = it.video;
      if (it.failed) continue;
      if (force && (playing || step > 0)) {
        v.preload = 'auto';
        if (!v.getAttribute('src')) v.src = mediaURL(it.v.key, 'video');
      }
      const target = stepToTime(it, Math.min(step, it.m.steps));
      const tolerance = force || step >= it.m.steps ? 0.001 : 0.25;
      if ((force || !v.seeking) && Math.abs(v.currentTime - target) > tolerance) v.currentTime = target;
    }
    const advance = playing && items.every(ready);
    for (const it of items) {
      const v = it.video;
      if (!advance || it.failed || step >= it.m.steps) {
        if (!v.paused) v.pause();
        continue;
      }
      const rate = speed * ((it.m.src_frames || it.m.frames) - 1) / it.m.steps / (it.m.stride || 1);
      const want = Math.max(0.0625, Math.min(16, rate));
      if (Math.abs(v.playbackRate - want) > 0.001) v.playbackRate = want;
      if (v.paused && !v.ended) v.play().catch((err) => {
        if (err.name !== 'AbortError') unavailable(it);
      });
    }
    return advance;
  }
  function seek(s) {
    step = Math.max(0, Math.min(totalSteps(), s));
    syncVideos(true);
    paint();
  }
  function loop(ts) {
    if (!playing) return;
    // Freeze both the clock and every clip while any view is buffering.
    const elapsed = lastTs ? (ts - lastTs) / 1000 : 0;
    if (items.every(ready)) step = Math.min(playableEnd(), step + elapsed * 20 * speed);
    lastTs = syncVideos(false) ? ts : 0;
    paint();
    if (step >= playableEnd()) pause();
    else raf = requestAnimationFrame(loop);
  }
  function play() {
    if (step >= playableEnd()) step = 0;
    playing = true; lastTs = 0;
    setBtn(); syncVideos(true); paint();
    raf = requestAnimationFrame(loop);
  }
  function pause() { playing = false; cancelAnimationFrame(raf); setBtn(); items.forEach((it) => it.video.pause()); }
  function toggle() { playing ? pause() : play(); }
  function setBtn() {
    const unavailable = !playableEnd();
    const b = $('button[data-act="play"]', ctl);
    b.textContent = playing ? T('暂停', 'Pause') : T('播放', 'Play');
    b.setAttribute('aria-pressed', String(playing));
    b.disabled = unavailable;
    $('button[data-act="restart"]', ctl).disabled = unavailable;
    $('input[type=range]', ctl).disabled = unavailable;
  }
  $$('.case-tabs button', root).forEach((b) => b.addEventListener('click', () => {
    pause(); caseId = b.dataset.case;
    $$('.case-tabs button', root).forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    speed = CASES[group][caseId].speed || 1; build();
  }));
  // pause when the player scrolls out of view
  new IntersectionObserver((ents) => ents.forEach((e) => { if (!e.isIntersecting && playing) pause(); }), { threshold: 0 }).observe(root);
  langHooks.push(() => { const keep = step; const wasPlaying = playing; pause(); build(); seek(keep); if (wasPlaying) play(); });
  build();
}
makePlayer('p-teacher', 'teacher');
makePlayer('p-student', 'student');
makePlayer('p-budget', 'budget');

/* ---- initial language ---- */
(function initLang() {
  let l = 'zh';
  try { l = localStorage.getItem('vp-lang') || (navigator.language && navigator.language.startsWith('zh') ? 'zh' : 'en'); } catch (e) { /* ignore */ }
  const q = new URLSearchParams(location.search).get('lang'); if (q === 'en' || q === 'zh') l = q;
  setLang(l);
})();
