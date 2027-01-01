// Loaded only by the two static article pages. IDs are shared across translations.
(() => {
  const zh = document.documentElement.lang.startsWith('zh');
  const main = document.querySelector('main');
  const reader = element('div', 'with-outline');
  main.before(reader);
  reader.append(main);
  const bar = main.querySelector(':scope > nav');
  const article = main.querySelector('article');
  const compact = window.matchMedia('(width < 740px)');
  const label = zh ? '文章目录' : 'Contents';

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }
  function link(text, href) {
    const node = element('a', '', text);
    node.href = href;
    return node;
  }

  const comments = element('section', 'discussion');
  comments.id = 'comments';
  comments.setAttribute('aria-labelledby', 'discussion-title');
  const heading = element('h2', '', 'Comments');
  heading.lang = 'en';
  heading.id = 'discussion-title';
  comments.append(heading);
  article.after(comments);

  const outline = element('aside', 'outline');
  outline.id = 'outline';
  outline.setAttribute('aria-label', label);
  const title = element('div', 'outline-title');
  const language = bar.querySelector('a[hreflang]').cloneNode(true);
  language.className = 'outline-language';
  title.append(element('b', '', label), language, link('← Blog', '../'));
  const list = element('div', 'outline-list');
  list.lang = 'en';
  list.setAttribute('role', 'navigation');
  list.setAttribute('aria-label', label);
  outline.append(title, list);

  const toggle = element('button', 'outline-toggle', zh ? '目录' : 'Contents');
  toggle.type = 'button';
  toggle.setAttribute('aria-controls', outline.id);
  const entries = [];
  let chapter;
  function setExpanded(group, expanded) {
    if (!group.button) return;
    group.children.hidden = !expanded;
    group.button.setAttribute('aria-expanded', String(expanded));
  }
  function addEntry(target, text, nested = false) {
    const anchor = link(text, '#' + target.id);
    const entry = { target, anchor };
    if (nested) {
      if (!chapter.children) {
        const parent = chapter;
        const children = element('div', 'outline-children');
        children.id = 'sections-' + parent.target.id;
        const button = element('button', 'outline-expand');
        button.type = 'button';
        button.setAttribute(
          'aria-label',
          (zh ? '小节 · ' : 'Subsections · ') + parent.anchor.textContent,
        );
        button.setAttribute('aria-controls', children.id);
        button.addEventListener('click', () => setExpanded(parent, children.hidden));
        parent.row.append(button);
        list.append(children);
        Object.assign(parent, { button, children });
        setExpanded(parent, false);
      }
      chapter.children.append(anchor);
    } else {
      entry.row = element('div', 'outline-row');
      entry.row.append(anchor);
      list.append(entry.row);
      chapter = entry;
    }
    entry.group = chapter;
    entries.push(entry);
  }

  addEntry(main, 'Introduction');
  // Paragraph anchors preserve finer reading positions without crowding the outline.
  const positions = [{ target: main, entry: entries[0] }];
  for (const target of article.querySelectorAll('h2[id], h3[id], p[id]')) {
    if (target.tagName !== 'P') {
      addEntry(target, target.textContent.trim(), target.tagName === 'H3');
    }
    positions.push({ target, entry: entries.at(-1) });
  }
  addEntry(comments, heading.textContent);
  positions.push({ target: comments, entry: entries.at(-1) });

  function setMenu(open) {
    toggle.setAttribute('aria-expanded', String(open));
    outline.hidden = compact.matches && !open;
    if (open) revealCurrent();
  }
  function placeOutline() {
    if (compact.matches) {
      bar.prepend(toggle);
      bar.append(outline);
    } else {
      toggle.remove();
      main.before(outline);
    }
    setMenu(false);
  }

  // Scroll only the outline, never the document, when the reading position changes.
  function revealCurrent() {
    if (!current || outline.hidden) return;
    const visible = current.anchor.getClientRects().length ? current : current.group;
    const rect = visible.anchor.getBoundingClientRect();
    const box = list.getBoundingClientRect();
    if (rect.top < box.top || rect.bottom > box.bottom) {
      list.scrollTop += rect.top - box.top - box.height / 3;
    }
  }

  let current;
  let position;
  const switches = [...main.querySelectorAll('a[hreflang]'), language];
  function update() {
    language.hidden = compact.matches || bar.getBoundingClientRect().bottom > 0;
    const bottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
    // At the end several headings can share the last possible scroll position.
    const requested =
      bottom &&
      entries.find(
        ({ anchor, target }) =>
          anchor.hash === location.hash && target.getBoundingClientRect().top >= 0,
      );
    const point = bottom
      ? positions.at(-1)
      : positions.findLast(({ target }) => target.getBoundingClientRect().top <= 96) ||
        positions[0];
    const next = requested || point.entry;
    const target = requested ? requested.target : point.target;
    if (position !== target) {
      position = target;
      for (const a of switches) a.hash = target === main ? '' : target.id;
    }
    if (next === current) return;
    if (current?.group !== next.group) {
      if (current) setExpanded(current.group, false);
      setExpanded(next.group, true);
    }
    current?.anchor.removeAttribute('aria-current');
    next.anchor.setAttribute('aria-current', 'location');
    current = next;
    revealCurrent();
  }

  toggle.addEventListener('click', () => setMenu(outline.hidden));
  outline.addEventListener('click', (event) => {
    if (event.target.closest('a')) setMenu(false);
  });
  document.addEventListener('click', (event) => {
    if (!outline.contains(event.target) && !toggle.contains(event.target)) setMenu(false);
  });
  document.addEventListener('focusin', (event) => {
    if (!bar.contains(event.target)) setMenu(false);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && compact.matches && !outline.hidden) {
      setMenu(false);
      toggle.focus({ preventScroll: true });
    }
  });
  compact.addEventListener('change', placeOutline);
  placeOutline();
  window.addEventListener('scroll', update, { passive: true });
  window.addEventListener('hashchange', update);
  window.addEventListener('resize', update);
  window.addEventListener('pageshow', update);
  update();

  // Bind an article only once its public discussion exists. No credentials in the site.
  const threads = new Map([['can-coding-solve-image-generation', 1]]);
  const slug = new URL('.', location.href).pathname.split('/').at(-2);
  const issue = threads.get(slug);
  const repo = 'TtoastXin/TtoastXin.github.io';
  const status = element('p', 'discussion-status');
  status.setAttribute('role', 'status');
  comments.append(
    element(
      'p',
      '',
      zh
        ? '欢迎分享复现结果、提出问题或指出错误。'
        : 'Questions, corrections and reproduction results are welcome.',
    ),
    status,
  );
  if (!issue) {
    status.textContent = zh ? '评论尚未开放。' : 'Comments are not open yet.';
    return;
  }

  const thread = 'https://github.com/' + repo + '/issues/' + issue;
  const join = link(zh ? '在 GitHub 上留言 ↗' : 'Comment on GitHub ↗', thread);
  heading.after(join);
  const replies = element('ol', 'discussion-replies');
  comments.append(replies);
  async function loadComments() {
    status.textContent = zh ? '正在读取评论…' : 'Loading comments…';
    try {
      const url =
        'https://api.github.com/repos/' + repo + '/issues/' + issue + '/comments?per_page=100';
      const response = await fetch(url, {
        credentials: 'omit',
        headers: { Accept: 'application/vnd.github.text+json' },
        signal: AbortSignal.timeout(10000),
      });
      if (!response.ok) throw new Error('Comments unavailable');
      const items = await response.json();
      const nodes = items.map((item) => {
        const li = element('li');
        const author = link(
          '@' + (item.user?.login || 'ghost'),
          thread + '#issuecomment-' + item.id,
        );
        const date = element('time', '', item.created_at.slice(0, 10));
        date.dateTime = item.created_at;
        li.append(author, date, element('p', '', item.body_text || item.body));
        return li;
      });
      replies.replaceChildren(...nodes);
      status.textContent = items.length ? '' : zh ? '还没有评论。' : 'No comments yet.';
      if (response.headers.get('Link')?.includes('rel="next"')) {
        replies.after(link(zh ? '在 GitHub 查看全部评论' : 'All comments on GitHub', thread));
      }
    } catch {
      const retry = element('button', '', zh ? '重试' : 'Retry');
      retry.addEventListener('click', loadComments);
      status.replaceChildren(zh ? '未能加载评论。' : 'Could not load comments. ', retry);
    }
  }
  const observer = new IntersectionObserver(
    ([entry]) => {
      if (entry.isIntersecting) {
        observer.disconnect();
        loadComments();
      }
    },
    { rootMargin: '400px' },
  );
  observer.observe(comments);
})();
