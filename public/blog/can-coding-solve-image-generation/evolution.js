// Reuse the standalone bilingual player, including its captions and frame controls.
(() => {
  const figure = document.querySelector('figure.evolution');
  const link = figure.querySelector('a');
  const frame = document.createElement('iframe');
  frame.title = document.getElementById('evolution').textContent;
  frame.loading = 'lazy';
  // A numbered link opens paused, so the first frame is never skipped on page load.
  frame.src = link.href + '#1';
  frame.addEventListener('load', () => {
    const doc = frame.contentDocument;
    const film = doc?.querySelector('video');
    if (!film) {
      frame.remove();
      return;
    }

    // Leave the standalone page intact. Show only the film and controls inline.
    const style = doc.createElement('style');
    style.textContent = `
      main { display: flow-root; width: 100%; padding: 0; }
      header, footer, #note { display: none; }
      video { cursor: pointer; }
      @media (max-width: 670px) {
        #captions { border-bottom: 0; padding-bottom: 0; grid-auto-rows: minmax(2lh, auto); }
      }
    `;
    doc.head.append(style);
    const main = doc.querySelector('main');
    const fit = () => {
      frame.style.height = Math.ceil(main.getBoundingClientRect().height) + 'px';
    };
    fit();
    new ResizeObserver(fit).observe(main);
    frame.classList.add('ready');

    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    let resume = !reduced.matches;
    let visible = false;
    function update() {
      if (!visible || document.hidden) {
        if (!film.paused) {
          resume = true;
          film.pause();
        }
      } else if (resume) {
        resume = false;
        film.play().catch(() => {}); // The play button also works when autoplay is blocked.
      }
    }
    reduced.addEventListener('change', () => {
      if (reduced.matches) {
        resume = false;
        film.pause();
      }
    });
    document.addEventListener('visibilitychange', update);
    new IntersectionObserver(
      ([entry]) => {
        visible = entry.intersectionRatio >= 0.5;
        update();
      },
      { threshold: 0.5 },
    ).observe(frame);
  });
  figure.prepend(frame);
})();
