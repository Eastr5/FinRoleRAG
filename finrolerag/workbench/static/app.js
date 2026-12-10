'use strict';

const $ = (id) => document.getElementById(id);
const esc = (value = '') =>
  String(value ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  );
const names = { auto: '自动路由', filings: '上市公告', contracts: '合同条款', guarantees: '担保公告' };
const historyKey = 'finrolerag.workbench.v1';
let catalog, current, follow, controller, docController, sourceTrigger;
let sequence = 0;
let history = [];
function records(items) {
  return Array.isArray(items) && items.every((x) => x && typeof x === 'object' && !Array.isArray(x));
}

function usableRun(run) {
  const r = run?.result;
  return typeof run?.id === 'string' && typeof run.question === 'string' && records(run.steps)
    && records(r?.paragraphs) && r.paragraphs.every((p) => typeof p.text === 'string' && records(p.citations))
    && records(r.sources) && r.sources.every((s) => typeof s.chunk_id === 'string' && typeof s.ref === 'string')
    && records(r.options) && r.options.every((o) => typeof o.doc_id === 'string');
}

try {
  const saved = JSON.parse(localStorage.getItem(historyKey) || '[]');
  if (Array.isArray(saved))
    history = saved.filter(usableRun).slice(0, 12);
} catch {
  /* Private browsing can disable local storage. */
}

function navigation(open) {
  document.body.classList.toggle('nav-open', open);
  $('nav').inert = !open && matchMedia('(max-width:800px)').matches;
  $('scrim').hidden = !open;
  $('menu').setAttribute('aria-expanded', String(open));
  if (!open && document.activeElement?.closest('.rail') && matchMedia('(max-width:800px)').matches)
    $('menu').focus();
}
matchMedia('(max-width:800px)').addEventListener('change', () => navigation(false));
navigation(false);
$('menu').onclick = () => {
  navigation(true);
  $('new-query').focus();
};
$('scrim').onclick = () => navigation(false);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && document.body.classList.contains('nav-open')) navigation(false);
});

function railButton(label, kind, attr, value, selected) {
  return (
    '<button type="button" class="rail-link' +
    (selected ? ' active' : '') +
    '" ' +
    attr +
    '="' +
    esc(value) +
    '" title="' +
    esc(label) +
    '"><span class="' +
    kind +
    '-icon" aria-hidden="true"></span><span>' +
    esc(label) +
    '</span></button>'
  );
}

function renderNav() {
  if (!catalog) return;
  $('examples').innerHTML = catalog.examples
    .map((x, i) => railButton(x.title, 'sheet', 'data-example', i, current?.example === i))
    .join('');
  $('history').innerHTML = history.length
    ? history
        .map((x, i) => railButton(x.question, 'history', 'data-history', i, current?.id === x.id))
        .join('')
    : '<div class="rail-empty">暂无查询记录</div>';
}

function rememberRun(id) {
  window.history.replaceState({ ...window.history.state, finRoleRun: id }, '');
}

function save() {
  if (current.preview) return;
  rememberRun(current.id);
  history = [current, ...history.filter((x) => x.id !== current.id)].slice(0, 12);
  try {
    localStorage.setItem(historyKey, JSON.stringify(history));
  } catch {
    /* This run is still available in memory. */
  }
  renderNav();
}

function setFollow(context) {
  follow = context;
  $('follow-context').hidden = !context;
  $('follow-context').querySelector('span').textContent = context
    ? ['追问', context.question, context.documentTitle].filter(Boolean).join(' · ')
    : '';
}

function selectCorpus(value) {
  const input = Array.from(document.querySelectorAll('[name="corpus"]')).find((x) => x.value === value);
  if (input) input.checked = true;
}
function controls(busy) {
  $('submit').formNoValidate = busy;
  $('submit').innerHTML = busy
    ? '停止检索 <b aria-hidden="true">■</b>'
    : '开始检索 <b aria-hidden="true">↗</b>';
  $('composer').setAttribute('aria-busy', String(busy));
}

function clearRun() {
  ++sequence;
  rememberRun(null);
  controller?.abort();
  controller = null;
  current = null;
  setFollow(null);
  $('question').value = '';
  selectCorpus('auto');
  controls(false);
  renderNav();
  renderResult();
  renderTrace();
  navigation(false);
  $('question').focus();
}
$('new-query').onclick = clearRun;
$('follow-context').querySelector('button').onclick = () => setFollow(null);

function renderFlow() {
  const pane = $('channel-flow');
  const sources = current?.result?.sources;
  if (!sources?.length) {
    pane.replaceChildren();
    return;
  }
  const recall = current.steps.find((s) => s.id === 'recall')?.details;
  const lanes = ['A', 'B'].map((channel) => {
    const selected = sources.filter((s) => s.channel === channel).length;
    const count = Array.isArray(recall?.[channel]) ? recall[channel].length : 0;
    const title = channel === 'A' ? '主体通道' : '全局通道';
    return (
      '<button class="lane lane-' +
      channel +
      '" data-lane="' +
      channel +
      '" type="button">' +
      '<strong><span>' +
      channel +
      '</span>' +
      title +
      '</strong><small>' +
      count +
      ' 段候选 → 取 ' +
      selected +
      ' 段</small></button>'
    );
  });
  pane.innerHTML =
    '<h3>回答上下文</h3><div class="lanes">' +
    lanes.join('') +
    '</div><div class="junction" aria-hidden="true"></div><div class="rank-strip">' +
    sources
      .map(
        (s) =>
          '<button class="rank-' +
          esc(s.channel) +
          '" data-source="' +
          esc(s.chunk_id) +
          '" type="button" aria-label="打开 ' +
          esc(s.ref) +
          ' 通道 ' +
          esc(s.channel) +
          '">' +
          esc(s.ref) +
          '</button>',
      )
      .join('') +
    '</div>';
}

function renderTrace(changedStep) {
  const steps = current?.steps || [];
  const trace = $('trace');
  if (!changedStep) renderFlow();
  const opened = new Set(Array.from(trace.querySelectorAll('details[open]'), (s) => s.dataset.key));
  $('duration').textContent = current?.result ? formatTime(current.result.elapsed_ms) : '';
  if (!steps.length) {
    $('trace').innerHTML = '<div class="empty">提交问题后可逐步查看工具调用和候选段落。</div>';
    return;
  }
  function ranked(items) {
    return items
      .map(
        (r, i) =>
          '<button class="candidate" type="button" data-source="' +
          esc(r.chunk_id) +
          '" title="' +
          esc(r.chunk_id) +
          '">' +
          (i + 1) +
          ' · ' +
          esc(r.title) +
          ' · ' +
          esc(r.score) +
          '</button>',
      )
      .join('');
  }
  const html = (changedStep ? [changedStep] : steps)
    .map((s) => {
      const d = s.details || {},
        running = s.state === 'running';
      let view = '',
        small = '';
      if (s.id === 'route' && d.parsed) {
        const p = d.parsed;
        const chips = [
          ...[p.stock_codes, p.companies, p.entities].filter(Array.isArray).flat(),
          p.date,
          p.language === 'en' ? '英语' : p.language === 'zh' ? '中文' : null,
        ].filter(Boolean);
        view =
          '<p>' +
          esc(d.effective) +
          '</p><div class="scope-chips">' +
          chips.map((x) => '<span>' + esc(x) + '</span>').join('') +
          '</div>';
        if (p.subject_method) {
          view += '<p>被担保方 · ' + esc(p.borrowers?.join('、') || '未锁定') +
            '（' + esc(p.subject_method) + '）</p>';
        }
      } else if (s.id === 'scope' && Number.isFinite(d.total)) {
        view =
          '<p>主体候选来自 ' +
          esc(d.documents) +
          ' 份文档，全库可检索 ' +
          d.total.toLocaleString() +
          ' 段。</p>';
      } else if (s.id === 'recall' && records(d.A) && records(d.B)) {
        small =
          '<span class="branches"><span class="branch">A 主体 ' +
          d.A.length +
          '</span><span class="branch b">B 全局 ' +
          d.B.length +
          '</span></span>';
        view =
          '<p>检索词 · ' +
          esc(d.query) +
          '</p>' +
          ['A', 'B']
            .map((ch) => {
              const k = s.id + ch;
              return (
                '<details data-key="' +
                k +
                '"' +
                (opened.has(k) ? ' open' : '') +
                '><summary class="detail-label">通道 ' +
                ch +
                ' · ' +
                d[ch].length +
                ' 段候选</summary>' +
                (ranked(d[ch]) || '本次未命中主体候选') +
                '</details>'
              );
            })
            .join('');
      } else if (s.id === 'merge' && records(d.selected)) {
        view =
          '<p>' +
          esc(d.ranking) +
          ' · 按片段 ID 去重</p>' +
          d.selected
            .map(
              (r) =>
                '<button class="candidate" type="button" data-source="' +
                esc(r.chunk_id) +
                '">' +
                esc(r.ref) +
                ' · ' +
                esc(r.channel) +
                ' · ' +
                esc(r.chunk_id) +
                '</button>',
            )
            .join('');
      } else if (s.id === 'answer' && Array.isArray(d.citations)) {
        view = '<p>已核对的引用 ' + (d.citations.map(esc).join('、') || '0') + '</p>';
      }
      const trail = !running && view ? '<span class="arrow" aria-hidden="true">›</span>' : '';
      return (
        '<details class="trace-step ' +
        esc(s.state) +
        '" data-key="' +
        esc(s.id) +
        '"' +
        (opened.has(s.id) ? ' open' : '') +
        '><summary><span class="node" aria-hidden="true">' +
        (running ? '·' : s.state === 'stopped' ? '×' : '✓') +
        '</span><strong>' +
        esc(s.title) +
        '</strong>' +
        trail +
        '<small>' +
        esc(s.summary || '执行中…') +
        '</small>' +
        small +
        '</summary><div class="trace-detail">' +
        view +
        (!running ? '<span class="mono">' + formatTime(s.ms) + '</span>' : '') +
        '</div></details>'
      );
    })
    .join('');
  if (!changedStep) {
    trace.innerHTML = html;
    return;
  }
  const old = Array.from(trace.children).find((node) => node.dataset.key === changedStep.id);
  if (old) {
    const focused = old.contains(document.activeElement);
    old.insertAdjacentHTML('afterend', html);
    const updated = old.nextElementSibling;
    old.remove();
    if (focused) updated.querySelector('summary').focus({ preventScroll: true });
  } else {
    trace.querySelector('.empty')?.remove();
    trace.insertAdjacentHTML('beforeend', html);
  }
}

function formatTime(ms) {
  if (!Number.isFinite(ms)) return '';
  return ms >= 1000 ? (ms / 1000).toFixed(1) + ' s' : ms + ' ms';
}

function renderResult() {
  const r = current?.result;
  $('evidence').replaceChildren();
  $('result-state').textContent = current?.error
    ? '已中断'
    : r
      ? { completed: '已完成', clarify: '待补充', insufficient: '证据不足' }[r.status] || ''
      : current
        ? '检索中'
        : '';
  if (!r) {
    const message =
      current?.error || (current ? '正在检索语料…' : '输入问题或选择左侧示例，开始一次查询。');
    $('answer').innerHTML = '<div class="empty">' + esc(message) + '</div>';
    return;
  }
  const cited = new Set(r.paragraphs.flatMap((p) => p.citations.map((c) => c.ref)));
  const labels = new Set(
    r.sources
      .filter((s) => cited.has(s.ref))
      .map((s) => s.source_label)
      .filter(Boolean),
  );
  const paragraphs = r.paragraphs
    .map(
      (p) =>
        '<p class="answer-text">' +
        esc(p.text) +
        ' ' +
        p.citations
          .map(
            (c) =>
              '<button type="button" data-ref="' +
              esc(c.ref) +
              '" data-quote="' +
              esc(c.quote) +
              '" class="ref" aria-label="查看引用 ' +
              esc(c.ref) +
              '">' +
              esc(c.ref) +
              ' 原文</button>',
          )
          .join('') +
        '</p>',
    )
    .join('');
  const options = r.options.length
    ? '<div class="options">' +
      r.options
        .map(
          (o, i) =>
            '<button type="button" data-option="' +
            i +
            '">' +
            esc(o.date) +
            ' · ' +
            esc(o.label) +
            ' ↗</button>',
        )
        .join('') +
      '</div>'
    : '';
  $('answer').innerHTML =
    '<article class="result-sheet"><div class="kind"><span class="quote-mark" aria-hidden="true">❝</span>' +
    esc(
      r.paragraphs.length
        ? [r.method, ...labels].join(' · ')
        : r.status === 'clarify'
          ? '范围确认'
          : '证据核对',
    ) +
    '</div>' +
    paragraphs +
    (r.notice ? '<p class="notice">' + esc(r.notice) + '</p>' : '') +
    options +
    '<div class="answer-actions"><span>' +
    esc(names[r.corpus] || '查询') +
    ' · ' +
    (r.sources.length
      ? r.sources.length + ' 段检索依据'
      : r.status === 'clarify'
        ? '等待定位'
        : '无匹配片段') +
    '</span><button class="text-btn" type="button" id="follow">' +
    (r.status === 'clarify' ? '补充问题' : '继续追问') +
    ' ↗</button></div></article>';
  $('follow').onclick = () => {
    const doc = r.document ?? current.document ?? '';
    setFollow({
      question: current.question,
      effective: r.effective,
      corpus: r.corpus,
      document: doc,
      documentTitle: doc ? '当前公告 · ' + (r.sources.find((s) => s.doc_id === doc)?.title || doc) : '',
    });
    if (r.corpus !== 'auto') selectCorpus(r.corpus);
    $('question').value = '';
    $('question').focus();
  };
  if (!r.sources.length) return;
  $('evidence').innerHTML =
    '<div class="source-head"><h3>引用与证据</h3><span class="mono">' +
    r.sources.length +
    ' 段</span></div>' +
    r.sources
      .map((s) => {
        const meta = [
          s.date || s.source_label || s.kind,
          '通道 ' + s.channel,
          r.corpus === 'contracts' ? '入库条款' : '第 ' + s.section + '/' + s.total + ' 段',
        ];
        if (cited.has(s.ref)) meta.push('回答已引用');
        const quote = r.paragraphs.flatMap((p) => p.citations).find((c) => c.ref === s.ref)?.quote || '';
        return (
          '<a class="source-row" href="' +
          esc(SourceReader.url(r.corpus, s.chunk_id, quote)) +
          '"><span class="source-id">' +
          esc(s.ref) +
          '</span><span class="source-copy"><strong>' +
          esc(s.title) +
          '</strong><small>' +
          esc(meta.join(' · ')) +
          '</small></span><span class="go">查看原文 ↗</span></a>'
        );
      })
      .join('');
}

async function submitQuestion(question, settings = {}) {
  question = question.trim();
  if (!question) {
    $('question').focus();
    return;
  }
  const seq = ++sequence;
  controller?.abort();
  controller = new AbortController();
  const parent = settings.parent || follow;
  const corpus = settings.corpus || document.querySelector('[name="corpus"]:checked').value;
  const mode = settings.mode || $('mode').value;
  const doc = settings.document ?? parent?.document ?? '';
  const previous = parent?.effective || '';
  current = {
    id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now()),
    question,
    corpus,
    mode,
    document: doc,
    steps: [],
    preview: Boolean(settings.preview),
    example: settings.example,
  };
  setFollow(null);
  selectCorpus(corpus);
  $('question').value = question;
  navigation(false);
  controls(true);
  renderNav();
  renderTrace();
  renderResult();
  try {
    const res = await fetch('/api/query', {
      method: 'POST',
      signal: controller.signal,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, corpus, mode, previous, document: doc }),
    });
    if (!res.ok)
      throw Error(
        res.status === 409
          ? '模型服务尚未配置，请切换为本地检索。'
          : '无法提交查询，请检查问题长度和服务状态。',
      );
    const reader = res.body.getReader(),
      decoder = new TextDecoder();
    let pending = '',
      ended = false;
    function consume(line) {
      if (!line.trim() || seq !== sequence) return;
      const e = JSON.parse(line);
      if (e.type === 'step') {
        const index = current.steps.findIndex((s) => s.id === e.id);
        if (index < 0) current.steps.push(e);
        else current.steps[index] = e;
        renderTrace(e);
      } else if (e.type === 'result') {
        ended = true;
        current.result = e.result;
        renderResult();
        renderFlow();
        $('duration').textContent = formatTime(e.result.elapsed_ms);
        save();
      } else if (e.type === 'error') throw Error(e.message);
    }
    for (;;) {
      const { done, value } = await reader.read();
      if (seq !== sequence) return;
      pending += decoder.decode(value, { stream: !done });
      const lines = pending.split(/\n/);
      pending = lines.pop();
      lines.forEach(consume);
      if (done) break;
    }
    consume(pending);
    if (!ended) throw Error('连接已中断，未收到完整的检索结果。');
  } catch (e) {
    if (seq !== sequence) return;
    current.error = e.name === 'AbortError' ? '检索已停止。可以编辑问题后再次运行。' : e.message;
    for (const s of current.steps) {
      if (s.state === 'running') {
        s.state = 'stopped';
        s.summary = '已中断';
        renderTrace(s);
      }
    }
    renderResult();
  } finally {
    if (seq === sequence) {
      controller = null;
      controls(false);
    }
  }
}

$('composer').onsubmit = (e) => {
  e.preventDefault();
  if (controller) {
    controller.abort();
    return;
  }
  submitQuestion($('question').value);
};
$('question').onkeydown = (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    if (!controller) $('composer').requestSubmit();
  }
};

async function showSource(id, quote = '', documentId = '') {
  const corpus = current?.result?.corpus || namesFromTrace();
  if (!corpus) return;
  docController?.abort();
  docController = new AbortController();
  const req = docController;
  const dlg = $('inspector');
  $('source-permalink').href = SourceReader.url(corpus, id, quote, documentId);
  if (!dlg.open) {
    sourceTrigger = document.activeElement;
    dlg.showModal();
  }
  const content = $('doc-content');
  await SourceReader.load(content, corpus, id, quote, documentId, req.signal,
    (selected) => showSource(id, quote, selected));
  if (documentId && !req.signal.aborted)
    content.querySelector('.origin-choices [aria-current="page"]')?.focus({ preventScroll: true });
}
function namesFromTrace() {
  const title = current?.steps.find((s) => s.id === 'route')?.summary;
  return Object.keys(names).find((k) => names[k] === title);
}
$('close-source').onclick = () => $('inspector').close();
$('inspector').addEventListener('click', (e) => {
  if (e.target === $('inspector')) $('inspector').close();
});
$('inspector').addEventListener('close', () => {
  docController?.abort();
  docController = null;
  sourceTrigger?.focus();
});

document.addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  if (b.hasAttribute('data-example')) {
    const i = Number(b.dataset.example),
      example = catalog.examples[i];
    setFollow(null);
    submitQuestion(example.question, { corpus: 'auto', example: i });
  } else if (b.hasAttribute('data-history')) {
    ++sequence;
    controller?.abort();
    controller = null;
    current = history[Number(b.dataset.history)];
    rememberRun(current.id);
    setFollow(null);
    navigation(false);
    controls(false);
    $('question').value = current.question;
    selectCorpus(current.corpus);
    $('mode').value =
      current.mode === 'online' && catalog && Object.values(catalog.models).some(Boolean)
        ? 'online'
        : 'local';
    renderNav();
    renderResult();
    renderTrace();
  } else if (b.hasAttribute('data-option')) {
    const r = current.result,
      o = r.options[Number(b.dataset.option)];
    submitQuestion(r.effective, { corpus: r.corpus, document: o.doc_id });
  } else if (b.hasAttribute('data-ref')) {
    const ref = b.dataset.ref,
      r = current.result;
    const s = r.sources.find((a) => a.ref === ref);
    if (s) showSource(s.chunk_id, b.dataset.quote);
  } else if (b.hasAttribute('data-lane')) {
    const stage = $('trace').querySelector('details[data-key="recall"]');
    if (stage) {
      stage.open = true;
      const lane = stage.querySelector('details[data-key="recall' + b.dataset.lane + '"]');
      if (lane) {
        lane.open = true;
        lane.querySelector('summary').focus();
      }
    }
  } else if (b.hasAttribute('data-source')) {
    showSource(b.dataset.source);
  }
});

async function start(refreshOnly = false) {
  try {
    const response = await fetch('/api/workspace');
    if (!response.ok) throw Error('工作台服务暂时不可用。');
    catalog = await response.json();
    $('filing-count').textContent = catalog.corpora.filings.documents.toLocaleString() + ' 份';
    $('contract-count').textContent = catalog.corpora.contracts.chunks.toLocaleString() + ' 条';
    // The guarantee corpus is optional; show it only when the server loaded it.
    if (catalog.corpora.guarantees) {
      $('guarantee-count').textContent = catalog.corpora.guarantees.documents.toLocaleString() + ' 份';
      $('guarantee-inventory').hidden = false;
      $('guarantee-switch').hidden = false;
    }
    const models = Object.values(catalog.models).filter(Boolean);
    const online = $('mode').querySelector('[value="online"]');
    online.disabled = !models.length;
    online.textContent = !models.length ? '模型增强（未配置）' :
      catalog.models.subject && models.length === 1 ? '模型增强（担保主体）' : '模型增强';
    if (!models.length) $('mode').value = 'local';
    $('mode').title = models.length ? models.join(' / ') : '可在模型设置中配置按需主体提取';
    if (refreshOnly) return;
    renderNav();
    if (sequence) return;
    const draft = $('question').value;
    let index = history.findIndex((entry) => entry.id === window.history.state?.finRoleRun);
    if (index < 0) index = draft ? history.findIndex((entry) => entry.question === draft) : 0;
    if (history[index]) {
      $('history').querySelector('[data-history="' + index + '"]').click();
      if (draft) $('question').value = draft;
      return;
    }
    const sample = catalog.examples[0];
    if (draft && draft !== sample.question) return;
    await submitQuestion(sample.question, {
      corpus: 'auto',
      mode: 'local',
      example: 0,
      preview: true,
    });
  } catch (e) {
    $('answer').textContent = e.message || '语料加载失败，请刷新页面重试。';
  }
}
renderResult();
renderTrace();
window.addEventListener('pageshow', (event) => { if (event.persisted) start(true); });
start();
