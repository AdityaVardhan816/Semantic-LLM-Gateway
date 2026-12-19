export function mountChrome(activePath) {
  const backdrop = document.createElement("div");
  backdrop.className = "light-backdrop";
  document.body.prepend(backdrop);

  const nav = document.createElement("header");
  nav.className = "topbar";
  nav.innerHTML = `
    <div class="topbar-inner">
      <a href="/" class="brand">
        <span class="brand-mark">SG</span>
        <span>Semantic Gateway</span>
      </a>
      <nav class="nav-links" id="navLinks" aria-label="Primary Navigation">
        <div class="nav-glider" id="navGlider"></div>
        <a href="/" class="${activePath === "/" ? "active" : ""}">Overview</a>
        <a href="/playground" class="${activePath === "/playground" ? "active" : ""}">Playground</a>
        <a href="/telemetry" class="${activePath === "/telemetry" ? "active" : ""}">Telemetry</a>
        <a href="/benchmarks" class="${activePath === "/benchmarks" ? "active" : ""}">Benchmarks</a>
      </nav>
      <div class="nav-right">
        <a href="/docs" class="nav-doc-link">API Docs</a>
        <a href="/playground" class="btn btn-primary magnetic" style="padding:7px 15px;font-size:12.5px">Open Playground</a>
      </div>
    </div>
    <div class="scroll-progress" id="scrollProgress"></div>
  `;
  document.body.prepend(nav);

  const toast = document.createElement("div");
  toast.id = "globalToast";
  toast.className = "toast";
  document.body.appendChild(toast);

  initNavGlider();
  initScrollProgress();
  initMagneticButtons();
  initSmoothNavigation();
  observeReveals();
}

function initScrollProgress() {
  const bar = document.getElementById("scrollProgress");
  if (!bar) return;
  function update() {
    const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
    const pct = maxScroll > 0 ? Math.min(1, Math.max(0, window.scrollY / maxScroll)) : 0;
    bar.style.transform = `scaleX(${pct})`;
  }
  window.addEventListener("scroll", update, { passive: true });
  update();
}

export function initMagneticButtons() {
  document.querySelectorAll(".magnetic").forEach((btn) => {
    if (btn.dataset.magBound) return;
    btn.dataset.magBound = "1";
    btn.addEventListener("mousemove", (e) => {
      const r = btn.getBoundingClientRect();
      const dx = (e.clientX - (r.left + r.width / 2)) * 0.18;
      const dy = (e.clientY - (r.top + r.height / 2)) * 0.22;
      btn.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
    });
    btn.addEventListener("mouseleave", () => {
      btn.style.transform = "";
    });
  });
}

function initNavGlider() {
  const container = document.getElementById("navLinks");
  const glider = document.getElementById("navGlider");
  if (!container || !glider) return;

  const links = Array.from(container.querySelectorAll("a"));
  const active = links.find((a) => a.classList.contains("active")) || links[0];

  function moveGlider(target) {
    if (!target) return;
    const cRect = container.getBoundingClientRect();
    const tRect = target.getBoundingClientRect();
    glider.style.width = `${tRect.width}px`;
    glider.style.transform = `translateX(${tRect.left - cRect.left}px)`;
  }

  requestAnimationFrame(() => moveGlider(active));
  window.addEventListener("resize", () => moveGlider(active));

  links.forEach((link) => {
    link.addEventListener("mouseenter", () => moveGlider(link));
  });
  container.addEventListener("mouseleave", () => moveGlider(active));
}

function initSmoothNavigation() {
  document.querySelectorAll("a[href^='/']").forEach((a) => {
    a.addEventListener("click", (e) => {
      const href = a.getAttribute("href");
      if (!href || href === window.location.pathname || href === "/docs" || e.metaKey || e.ctrlKey) return;
      e.preventDefault();
      document.body.classList.add("page-leaving");
      setTimeout(() => {
        window.location.href = href;
      }, 180);
    });
  });
}

export function animateCounter(el, target, suffix = "", decimals = 0, durationMs = 950) {
  if (!el) return;
  const start = performance.now();
  function frame(now) {
    const p = Math.min(1, (now - start) / durationMs);
    const eased = 1 - Math.pow(1 - p, 4);
    el.textContent = `${(target * eased).toFixed(decimals)}${suffix}`;
    if (p < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

export function showToast(msg) {
  const t = document.getElementById("globalToast");
  if (!t) return;
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 2200);
}

export function observeReveals() {
  const els = document.querySelectorAll(".reveal");
  if (!("IntersectionObserver" in window)) {
    els.forEach((el) => el.classList.add("visible"));
    return;
  }
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          e.target.classList.add("visible");
          io.unobserve(e.target);
        }
      }
    },
    { threshold: 0.08 }
  );
  els.forEach((el) => io.observe(el));
}

export function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}
