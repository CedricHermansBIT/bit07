// Site-wide behaviour: navigation drawer, table of contents, embed mode,
// copy buttons, reading progress and chapter completion tracking.
(function () {
  const root = document.documentElement;
  const isEmbed = root.classList.contains('embed');
  const STORE_KEY = 'bit07-progress';

  // ---------- Storage (may be blocked inside third-party iframes) ----------
  function loadProgress() {
    try { return JSON.parse(localStorage.getItem(STORE_KEY)) || { done: [], last: null }; }
    catch (_) { return { done: [], last: null }; }
  }
  function saveProgress(p) {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(p)); } catch (_) { /* ignore */ }
  }

  // ---------- Clipboard with a fallback for iframes without clipboard permission ----------
  function copyText(text) {
    const fallback = () => {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      let ok = false;
      try { ok = document.execCommand('copy'); } catch (_) { ok = false; }
      ta.remove();
      return ok ? Promise.resolve() : Promise.reject(new Error('copy failed'));
    };
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text).catch(fallback);
    }
    return fallback();
  }
  window.copyText = copyText;

  function flash(btn, label) {
    const prev = btn.dataset.label || btn.textContent;
    btn.dataset.label = prev;
    btn.textContent = label;
    setTimeout(() => { btn.textContent = prev; }, 1500);
  }
  window.flashButton = flash;

  // ---------- Scrolling that never moves the parent (Canvas) page ----------
  function headerOffset() {
    const bar = isEmbed ? document.querySelector('main > .sticky') : document.getElementById('navbar');
    return (bar ? bar.offsetHeight : 0) + 16;
  }
  function scrollToEl(el, smooth = true) {
    const top = el.getBoundingClientRect().top + window.scrollY - headerOffset();
    window.scrollTo({ top, behavior: smooth ? 'smooth' : 'auto' });
  }

  // ---------- Mobile drawer ----------
  const sidebar = document.getElementById('sidebar');
  const backdrop = document.getElementById('nav-backdrop');
  const openBtn = document.getElementById('nav-open');
  function setDrawer(open) {
    if (!sidebar) return;
    sidebar.classList.toggle('-translate-x-full', !open);
    backdrop.classList.toggle('hidden', !open);
    if (openBtn) openBtn.setAttribute('aria-expanded', String(open));
    document.body.classList.toggle('overflow-hidden', open);
  }
  if (openBtn) openBtn.addEventListener('click', () => setDrawer(true));
  document.getElementById('nav-close')?.addEventListener('click', () => setDrawer(false));
  backdrop?.addEventListener('click', () => setDrawer(false));

  // ---------- Table of contents (sidebar + embed dropdown) ----------
  const body = document.getElementById('article-body');
  const tocLists = document.querySelectorAll('[data-toc]');
  const slugify = (s) => s.toLowerCase()
    .normalize('NFKD').replace(/[̀-ͯ]/g, '')
    .replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60);
  const cleanLabel = (s) => s.replace(/[\p{Extended_Pictographic}️]/gu, '').replace(/\s+/g, ' ').trim();

  const headings = body
    ? Array.from(body.querySelectorAll('h2, h3')).filter((h) => !h.closest('#next-steps') && cleanLabel(h.textContent))
    : [];
  // Only list top-level section headings: the shallowest level that occurs.
  const level = headings.some((h) => h.tagName === 'H2') ? 'H2' : 'H3';
  const sections = headings.filter((h) => h.tagName === level);
  const used = new Set();
  sections.forEach((h) => {
    if (!h.id) {
      let id = slugify(cleanLabel(h.textContent)) || 'section';
      let n = 2;
      while (used.has(id) || document.getElementById(id)) id = `${id.replace(/-\d+$/, '')}-${n++}`;
      h.id = id;
    }
    used.add(h.id);
  });

  const tocEmbedBtn = document.getElementById('embed-toc-btn');
  const tocEmbed = document.getElementById('embed-toc');
  function setEmbedToc(open) {
    if (!tocEmbed) return;
    tocEmbed.classList.toggle('hidden', !open);
    tocEmbedBtn.setAttribute('aria-expanded', String(open));
  }

  tocLists.forEach((list) => {
    if (!sections.length) { list.remove(); return; }
    sections.forEach((h) => {
      const li = document.createElement('li');
      const a = document.createElement('a');
      a.href = `#${h.id}`;
      a.textContent = cleanLabel(h.textContent);
      a.className = 'toc-link';
      a.dataset.target = h.id;
      li.appendChild(a);
      list.appendChild(li);
    });
  });
  if (!sections.length && tocEmbedBtn) tocEmbedBtn.parentElement.remove();

  tocEmbedBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    setEmbedToc(tocEmbed.classList.contains('hidden'));
  });
  document.addEventListener('click', (e) => {
    if (tocEmbed && !tocEmbed.contains(e.target)) setEmbedToc(false);
  });

  // Scrollspy
  if (sections.length && 'IntersectionObserver' in window) {
    const links = document.querySelectorAll('.toc-link');
    let current = null;
    const setActive = (id) => {
      if (id === current) return;
      current = id;
      links.forEach((l) => l.classList.toggle('is-active', l.dataset.target === id));
    };
    const onScroll = () => {
      const offset = headerOffset() + 40;
      let active = sections[0].id;
      for (const h of sections) {
        if (h.getBoundingClientRect().top - offset <= 0) active = h.id; else break;
      }
      setActive(active);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }

  // ---------- In-page anchors: offset for sticky bars, no parent scrolling ----------
  document.addEventListener('click', (e) => {
    const a = e.target.closest('a[href^="#"]');
    if (!a) return;
    const id = decodeURIComponent(a.getAttribute('href').slice(1));
    const target = id && document.getElementById(id);
    if (!target) return;
    e.preventDefault();
    setDrawer(false);
    setEmbedToc(false);
    scrollToEl(target);
    history.replaceState(null, '', `#${id}`);
  });
  if (location.hash) {
    const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (target) window.addEventListener('load', () => scrollToEl(target, false));
  }

  // ---------- Embed mode: keep params on internal links, open external links in a new tab ----------
  if (isEmbed) {
    const q = new URLSearchParams(location.search);
    const keep = {};
    ['embed', 'nav'].forEach((k) => { if (q.has(k)) keep[k] = q.get(k); });
    if (q.get('lp') === '1') keep.embed = '1';
    document.querySelectorAll('a[href]').forEach((a) => {
      const href = a.getAttribute('href');
      if (!href || href.startsWith('#') || href.startsWith('mailto:') || a.target === '_blank') return;
      let url;
      try { url = new URL(href, location.href); } catch (_) { return; }
      if (url.origin !== location.origin) {
        a.target = '_blank';
        a.rel = 'noopener';
        return;
      }
      Object.entries(keep).forEach(([k, v]) => url.searchParams.set(k, v));
      a.href = url.pathname + url.search + url.hash;
    });
  }

  // ---------- Copy buttons on static code blocks ----------
  if (body) {
    body.querySelectorAll('pre:not([data-no-copy]) > code').forEach((code) => {
      const pre = code.parentElement;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'copy-code-btn';
      btn.textContent = 'Copy';
      btn.addEventListener('click', () => copyText(code.innerText).then(() => flash(btn, 'Copied!'), () => flash(btn, 'Press Ctrl+C')));
      pre.classList.add('relative');
      pre.appendChild(btn);
    });
  }
  document.addEventListener('DOMContentLoaded', () => {
    if (window.hljs && body) body.querySelectorAll('pre:not([data-no-copy]) code').forEach((el) => { try { window.hljs.highlightElement(el); } catch (_) {} });
  });

  // ---------- Reading progress bar ----------
  const bar = document.getElementById('reading-progress');
  if (bar) {
    const update = () => {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      bar.style.width = max > 0 ? `${Math.min(100, (window.scrollY / max) * 100)}%` : '0';
    };
    window.addEventListener('scroll', update, { passive: true });
    window.addEventListener('resize', update);
    update();
  }

  // ---------- Chapter progress (completed when the end of the chapter is reached) ----------
  const progress = loadProgress();
  const activeLink = document.querySelector('.side-link[aria-current="page"]');
  const slug = activeLink?.dataset.chapter;
  if (slug) {
    progress.last = slug;
    saveProgress(progress);
    const end = document.getElementById('chapter-end');
    if (end && 'IntersectionObserver' in window) {
      const io = new IntersectionObserver((entries) => {
        if (entries.some((en) => en.isIntersecting)) {
          const p = loadProgress();
          if (!p.done.includes(slug)) p.done.push(slug);
          p.last = slug;
          saveProgress(p);
          markDone(p.done);
          io.disconnect();
        }
      });
      io.observe(end);
    }
  }
  function markDone(done) {
    document.querySelectorAll('[data-chapter]').forEach((el) => {
      el.classList.toggle('is-done', done.includes(el.dataset.chapter));
    });
  }
  markDone(progress.done);
  window.bit07Progress = progress;

  // ---------- Escape closes overlays ----------
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    setDrawer(false);
    setEmbedToc(false);
  });
})();
