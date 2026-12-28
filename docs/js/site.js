"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
const icon = (name) => '<svg class="icon" aria-hidden="true"><use href="#i-' + name + '"></use></svg>';
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

function choose(buttons, active) {
  buttons.forEach(button => button.setAttribute("aria-pressed", String(button === active)));
}

function animate(node, frames, duration = 300) {
  if (!reducedMotion.matches && node.animate) {
    node.animate(frames, { duration, easing: "cubic-bezier(.2,.76,.23,1)" });
  }
}

(function initPage() {
  const menu = $(".menu");
  const nav = $("nav");
  function setMenu(open) {
    nav.classList.toggle("open", open);
    menu.setAttribute("aria-expanded", String(open));
    menu.innerHTML = icon(open ? "close" : "menu");
  }
  menu.addEventListener("click", () => setMenu(!nav.classList.contains("open")));
  document.addEventListener("click", event => {
    if (nav.classList.contains("open") && !menu.contains(event.target) && !event.composedPath().includes(menu)) setMenu(false);
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && nav.classList.contains("open")) {
      setMenu(false);
      menu.focus();
    }
  });

  const links = $$("nav a");
  const sections = links.map(link => $(link.hash));
  let pending = false;
  function updateNav() {
    pending = false;
    const current = sections.reduce((last, section, index) =>
      section.getBoundingClientRect().top <= innerHeight * 0.32 ? index : last, 0);
    links.forEach((link, i) => {
      if (i === current) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  addEventListener("scroll", () => {
    if (!pending) requestAnimationFrame(updateNav);
    pending = true;
  }, { passive: true });
  updateNav();

  const tabs = $$("[role=tab]");
  function setTab(selected) {
    $("#setup-note").hidden = selected.id !== "api-tab";
    $("#local-note").hidden = selected.id !== "local-tab";
    tabs.forEach(tab => {
      tab.setAttribute("aria-selected", String(tab === selected));
      tab.tabIndex = tab === selected ? 0 : -1;
      document.getElementById(tab.getAttribute("aria-controls")).hidden = tab !== selected;
    });
  }
  tabs.forEach(tab => {
    tab.addEventListener("click", () => setTab(tab));
    tab.addEventListener("keydown", event => {
      const keys = ["ArrowLeft", "ArrowRight", "Home", "End"];
      if (!keys.includes(event.key)) return;
      event.preventDefault();
      const next = event.key === "End" ? tabs[1] : event.key === "Home" ? tabs[0] : tabs[1 - tabs.indexOf(tab)];
      setTab(next);
      next.focus();
    });
  });

  const engines = $$(".engines button");
  engines.forEach(button => button.addEventListener("click", () => {
    choose(engines, button);
    engines.forEach(option => {
      document.getElementById(option.dataset.engine).hidden = option !== button;
    });
  }));

  // Keep shell flags with their values where possible without changing copied commands.
  $$(".terminal pre code").forEach(code => {
    for (const child of Array.from(code.childNodes)) {
      if (child.nodeType !== Node.TEXT_NODE) continue;
      const pieces = child.textContent.split(/(--[\w-]+ \S+(?: \\)?)/g);
      child.replaceWith(...pieces.map((piece, i) => {
        if (i % 2 === 0) return piece;
        const span = document.createElement("span");
        span.className = "option";
        const boundary = piece.indexOf(" ") + 1;
        const value = document.createElement("span");
        value.textContent = piece.slice(boundary);
        span.append(piece.slice(0, boundary), value);
        return span;
      }));
    }
  });

  async function copyText(node) {
    try {
      await navigator.clipboard.writeText(node.textContent);
      return true;
    } catch {
      const range = document.createRange();
      range.selectNodeContents(node);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      if (document.execCommand("copy")) {
        selection.removeAllRanges();
        return true;
      }
      return false;
    }
  }

  $$(".copy").forEach(button => {
    const label = button.innerHTML;
    let reset;
    button.addEventListener("click", async () => {
      const target = button.dataset.copy === "active" ? $("[role=tabpanel]:not([hidden])") : $("#bibtex");
      const success = await copyText($("pre:not([hidden]) > code", target));
      const notice = success ? "Copied" : "Select and copy";
      $("#copy-status").textContent = notice;
      button.innerHTML = icon(success ? "check" : "copy") + " " + notice;
      clearTimeout(reset);
      reset = setTimeout(() => { button.innerHTML = label; }, 2000);
    });
  });
})();
