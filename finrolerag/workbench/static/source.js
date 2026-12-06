'use strict';

const SourceReader = (() => {
  function url(corpus, chunkId, quote = '', documentId = '') {
    const path = '/sources/' + encodeURIComponent(corpus) + '/' + encodeURIComponent(chunkId);
    const query = documentId ? '?' + new URLSearchParams({ document: documentId }) : '';
    return path + query + (quote ? '#' + new URLSearchParams({ quote }) : '');
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function anchor(label, href, external = false) {
    const a = element('a', 'origin-link', label);
    a.href = href;
    if (external) {
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
    }
    return a;
  }

  function quoteSpan(text, quote) {
    if (!quote) return null;
    const exact = text.indexOf(quote);
    if (exact >= 0) return [exact, exact + quote.length];
    // PDF-derived text may insert line breaks inside a selected clause.
    const positions = [];
    for (let i = 0; i < text.length; i++) if (!/\s/u.test(text[i])) positions.push(i);
    const needle = quote.replace(/\s/gu, '');
    if (!needle) return null;
    const at = positions
      .map((i) => text[i])
      .join('')
      .indexOf(needle);
    return at < 0 ? null : [positions[at], positions[at + needle.length - 1] + 1];
  }

  function render(root, data, corpus, chunkId, requestedQuote, onSelect) {
    const src = data.origin;
    const selected = data.parts.find((p) => p.chunk_id === chunkId);
    const quote = selected?.text.includes(requestedQuote) ? requestedQuote : '';
    const page = root.id === 'source-page';
    const kinds = {
      document: '文档全文',
      context: '原始上下文',
      excerpt: '入库条款',
      ambiguous: '待确认来源',
    };
    const heading = element(page ? 'h1' : 'h2', 'doc-title', src.title);
    heading.id = 'doc-title';
    if (page) document.title = src.title + ' · FinRoleRAG';
    const origin = element('header', 'origin-head');
    origin.append(
      element('div', 'origin-kind', src.label + ' · ' + kinds[src.kind]),
      heading,
      element('div', 'doc-meta', src.record),
      element('p', 'origin-note', src.note),
    );
    root.replaceChildren(origin);

    if (src.roles.length) {
      const roles = element('dl', 'origin-roles');
      roles.setAttribute('aria-label', '原句中的三方角色');
      for (const r of src.roles) {
        const pair = element('div');
        pair.append(element('dt', '', r.role), element('dd', '', r.name));
        roles.append(pair);
      }
      root.append(roles);
    }
    if (src.choices.length) {
      const choices = element('div', 'origin-choices');
      choices.append(element('strong', '', '包含相同条款的合同'));
      for (const c of src.choices) {
        const a = anchor(c.title, url(corpus, chunkId, quote, c.id));
        if (onSelect) a.addEventListener('click', (event) => {
          if (event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
          event.preventDefault();
          onSelect(c.id);
        });
        if (c.id === src.selected_document) a.setAttribute('aria-current', 'page');
        choices.append(a);
      }
      root.append(choices);
    }
    const tools = element('div', 'origin-tools');
    for (const link of src.links) tools.append(anchor(link.label + ' ↗', link.url, true));
    const body = element('article', 'original-text');
    body.setAttribute('aria-label', kinds[src.kind]);
    body.tabIndex = 0;
    let hasQuote = false;
    for (const part of src.segments) {
      if (!part.hit) {
        body.append(document.createTextNode(part.text));
        continue;
      }
      const hit = element('span', 'origin-hit');
      const span = !hasQuote && quoteSpan(part.text, quote);
      if (span) {
        const [start, end] = span;
        hit.append(
          document.createTextNode(part.text.slice(0, start)),
          element('mark', '', part.text.slice(start, end)),
          document.createTextNode(part.text.slice(end)),
        );
        hasQuote = true;
      } else {
        hit.textContent = part.text;
      }
      body.append(hit);
    }
    function locate() {
      const found = body.querySelector('mark') || body.querySelector('.origin-hit');
      if (found)
        body.scrollTop += found.getBoundingClientRect().top - body.getBoundingClientRect().top - 35;
    }
    if (src.kind === 'document') {
      const jump = element('button', 'origin-jump', '定位命中片段');
      jump.type = 'button';
      jump.onclick = locate;
      tools.append(jump);
    }
    if (tools.childElementCount) root.append(tools);
    if (quote && !hasQuote) {
      const excerpt = element('details', 'cited-excerpt');
      excerpt.append(element('summary', '', '查看回答引用的摘录'), element('p', '', quote));
      root.append(excerpt);
    }
    root.append(body);
    requestAnimationFrame(locate);
  }

  async function load(root, corpus, chunkId, quote = '', documentId = '', signal, onSelect) {
    root.textContent = '正在载入原文…';
    root.setAttribute('aria-busy', 'true');
    try {
      const query = documentId ? '?' + new URLSearchParams({ document: documentId }) : '';
      const resp = await fetch(
        '/api/sources/' + encodeURIComponent(corpus) + '/' + encodeURIComponent(chunkId) + query,
        { signal },
      );
      if (!resp.ok) throw Error('未找到这个片段对应的来源记录。');
      const data = await resp.json();
      if (!signal?.aborted) render(root, data, corpus, chunkId, quote, onSelect);
    } catch (error) {
      if (!signal?.aborted) root.textContent = error.message || '原文暂时无法载入，请刷新重试。';
    } finally {
      if (!signal?.aborted) root.removeAttribute('aria-busy');
    }
  }
  return { url, load };
})();

const sourcePage = document.getElementById('source-page');
if (sourcePage) {
  if (document.referrer === location.origin + '/' && history.length > 1) {
    document.querySelector('.reading-bar a').addEventListener('click', (event) => {
      if (event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
        event.preventDefault();
        history.back();
      }
    });
  }
  try {
    const [, , corpus, chunkId] = location.pathname.split('/').map(decodeURIComponent);
    const quote = new URLSearchParams(location.hash.slice(1)).get('quote') || '';
    const selected = new URLSearchParams(location.search).get('document') || '';
    SourceReader.load(sourcePage, corpus, chunkId, quote, selected);
  } catch {
    sourcePage.textContent = '原文链接格式无效，请从检索结果重新打开。';
    sourcePage.removeAttribute('aria-busy');
  }
}
