/* 人大智搜前端：普通搜索（多色高亮）+ 右侧 RAG 问答边栏 */
(function () {
  'use strict';

  var COLOR_COUNT = 6;          // 高亮颜色轮换数（对应 css .hl-0 ~ .hl-5）

  // ---------- DOM ----------
  var hero = document.getElementById('hero');
  var topbar = document.getElementById('topbar');
  var resultsEl = document.getElementById('results');
  var footer = document.querySelector('.footer');
  var ragPanel = document.getElementById('rag-panel');
  var ragToggle = document.getElementById('rag-toggle');
  var ragClose = document.getElementById('rag-close');
  var ragForm = document.getElementById('rag-form');
  var ragInput = ragForm.querySelector('.rag-input');
  var ragResult = document.getElementById('rag-result');

  // ---------- 工具 ----------

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  // 词元按长度降序（长词优先匹配），并转义正则特殊字符
  function buildTermRegex(terms) {
    var list = terms.slice().sort(function (a, b) { return b.length - a.length; });
    var escaped = list.map(function (t) {
      return t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    });
    return { regex: new RegExp(escaped.join('|'), 'g'), terms: list };
  }

  // 关键词多色高亮：同一词元全篇一个颜色，不同词元颜色轮换
  function highlight(text, terms) {
    if (!terms || !terms.length || !text) return escapeHtml(text);
    var compiled = buildTermRegex(terms);
    var html = escapeHtml(text).replace(compiled.regex, function (m) {
      var idx = compiled.terms.indexOf(m);
      return '<mark class="hl-' + (idx % COLOR_COUNT) + '">' + m + '</mark>';
    });
    return html;
  }

  // ---------- 普通搜索 ----------

  function renderNormal(data, query) {
    var list = data.results || [];
    var terms = data.terms || [];
    if (!list.length) {
      resultsEl.innerHTML =
        '<div class="error-box">搜索「' + escapeHtml(query) + '」未找到相关网页，' +
        '请尝试更换关键词（如加入年份、人名等）。</div>';
      return;
    }
    // 统计行：显示搜索词 + 结果数与耗时（搜索框已清空，词在这里回显）
    var html = '<div class="stats">搜索「' + escapeHtml(query) + '」 共找到 <b>' + list.length +
      '</b> 条相关结果，用时 ' + data.elapsed_ms + ' ms</div>';
    list.forEach(function (r) {
      var title = r.title || r.url;
      html +=
        '<div class="result">' +
        '  <h3 class="result-title"><a href="' + escapeHtml(r.url) + '" target="_blank" rel="noopener">' +
        highlight(title, terms) + '</a></h3>' +
        (r.abstract ? '<p class="result-abstract">' + highlight(r.abstract, terms) + '</p>' : '') +
        '  <div class="result-url">' + escapeHtml(r.url) + '</div>' +
        '</div>';
    });
    resultsEl.innerHTML = html;
  }

  function renderError(msg) {
    resultsEl.innerHTML =
      '<div class="error-box">' + escapeHtml(msg || '搜索出错，请稍后重试') + '</div>';
  }

  function renderLoading() {
    resultsEl.innerHTML =
      '<div class="loading"><span class="spinner"></span><span>正在搜索…</span></div>';
  }

  function showResultState() {
    hero.classList.add('hidden');
    topbar.classList.remove('hidden');
    footer.classList.remove('hidden');
    resultsEl.classList.remove('hidden');
  }

  function clearSearchInputs() {
    document.querySelectorAll('.q-input').forEach(function (input) { input.value = ''; });
  }

  function doSearch(q) {
    showResultState();
    renderLoading();
    clearSearchInputs();          // 搜索后搜索框不留内容，词显示在统计行

    // 同步 URL（刷新后保持结果）
    var url = new URL(window.location.href);
    url.searchParams.set('q', q);
    url.searchParams.delete('mode');
    history.replaceState(null, '', url);

    fetch('/api/search?q=' + encodeURIComponent(q) + '&mode=normal')
      .then(function (resp) { return resp.json(); })
      .then(function (data) {
        if (!data.ok) { renderError(data.error || '搜索出错'); return; }
        renderNormal(data, q);
      })
      .catch(function () { renderError('网络错误：无法连接服务器，请确认服务已启动'); });
  }

  // ---------- RAG 问答边栏 ----------

  function openRagPanel() {
    document.body.classList.add('rag-open');
    ragPanel.setAttribute('aria-hidden', 'false');
  }

  function closeRagPanel() {
    document.body.classList.remove('rag-open');
    ragPanel.setAttribute('aria-hidden', 'true');
  }

  function renderRagSide(data, q) {
    var list = data.results || [];
    var terms = data.terms || [];
    var answer = (data.answer || '').trim() || '（模型未返回答案）';
    var html =
      '<div class="rag-badge">AI 回答</div>' +
      '<div class="rag-answer">' + escapeHtml(answer) + '</div>' +
      '<div class="rag-meta">用时 ' + data.elapsed_ms + ' ms · 检索到 ' + list.length + ' 篇相关网页</div>';
    if (list.length) {
      html += '<div class="rag-related-title">相关网页</div>';
      list.forEach(function (r) {
        var title = r.title || r.url;
        html +=
          '<div class="rag-result-item">' +
          '  <a class="rag-result-title" href="' + escapeHtml(r.url) + '" target="_blank" rel="noopener">' +
          highlight(title, terms) + '</a>' +
          (r.snippet ? '<div class="rag-result-snippet">' + highlight(r.snippet, terms) + '</div>' : '') +
          '</div>';
      });
    }
    ragResult.innerHTML = html;
  }

  function ragAsk(q) {
    ragResult.innerHTML =
      '<div class="loading"><span class="spinner"></span><span>AI 正在检索并分析网页内容，通常需要 10 ~ 40 秒…</span></div>';
    fetch('/api/search?q=' + encodeURIComponent(q) + '&mode=rag')
      .then(function (resp) { return resp.json(); })
      .then(function (data) {
        if (!data.ok) {
          ragResult.innerHTML = '<div class="error-box">' + escapeHtml(data.error || 'RAG 问答出错') + '</div>';
          return;
        }
        renderRagSide(data, q);
      })
      .catch(function () {
        ragResult.innerHTML = '<div class="error-box">网络错误：无法连接服务器，请确认服务已启动</div>';
      });
  }

  // ---------- 事件绑定 ----------

  document.querySelectorAll('.search-form').forEach(function (form) {
    form.addEventListener('submit', function (e) {
      e.preventDefault();
      var input = form.querySelector('.q-input');
      var q = input.value.trim();
      if (!q) { input.focus(); return; }
      doSearch(q);
    });
  });

  ragToggle.addEventListener('click', openRagPanel);
  ragClose.addEventListener('click', closeRagPanel);

  ragForm.addEventListener('submit', function (e) {
    e.preventDefault();
    var q = ragInput.value.trim();
    if (!q) { ragInput.focus(); return; }
    openRagPanel();
    ragAsk(q);
  });

  // ---------- 初始化 ----------

  // URL 带 q 参数时自动搜索（刷新后保持结果；搜索框自动清空）
  // ?panel=open 直接展开 RAG 边栏（分享链接可用）
  (function init() {
    var params = new URLSearchParams(window.location.search);
    var q = (params.get('q') || '').trim();
    if (q) doSearch(q);
    if (params.get('panel') === 'open') openRagPanel();
  })();

  // 页脚显示本机 / 局域网访问地址（提示如何访问这个端口）
  fetch('/api/status')
    .then(function (resp) { return resp.json(); })
    .then(function (s) {
      var infos = ['本机访问: http://localhost:' + s.port + '/'];
      (s.lan_ips || []).forEach(function (ip) {
        infos.push('局域网访问: http://' + ip + ':' + s.port + '/');
      });
      document.getElementById('access-info').textContent = infos.join('　');
    })
    .catch(function () {});
})();
