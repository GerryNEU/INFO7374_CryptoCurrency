/* Masthead, chapter navigation, language toggle (中文 / English) and KaTeX rendering. */
(function () {
  "use strict";
  var KEY = "cfl-presentation-lang";
  var CHAPTERS = [
    { file: "index.html", en: "Overview", zh: "总览" },
    { file: "data.html", en: "1 · Data", zh: "1 · 数据" },
    { file: "models.html", en: "2 · Models", zh: "2 · 模型" },
    { file: "validation.html", en: "3 · Validation", zh: "3 · 验证" },
    { file: "trading.html", en: "4 · Trading", zh: "4 · 交易" },
    { file: "product.html", en: "5 · Product", zh: "5 · 产品" },
  ];
  var here = location.pathname.split("/").pop() || "index.html";
  var inStory = location.pathname.indexOf("/story/") >= 0;
  var inDesign = location.pathname.indexOf("/design/") >= 0;
  var root = inStory || inDesign ? "../" : "";

  function lang() { return localStorage.getItem(KEY) || document.documentElement.dataset.lang || "en"; }
  function setLang(l) {
    document.documentElement.dataset.lang = l;
    document.documentElement.lang = l === "zh" ? "zh-CN" : "en";
    localStorage.setItem(KEY, l);
    var b = document.getElementById("langToggle");
    if (b) b.textContent = l === "zh" ? "English" : "中文";
  }

  function el(tag, attrs, html) {
    var e = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (html != null) e.innerHTML = html;
    return e;
  }
  function t(en, zh) { return '<span class="en">' + en + '</span><span class="zh">' + zh + "</span>"; }

  function masthead() {
    var head = el("header", { class: "masthead" });
    var bar = el("div", { class: "bar" });
    bar.appendChild(el("span", {}, t("INFO7374 · Trading System Engineering · Cryptocurrency team", "INFO7374 · 交易系统工程 · 加密货币小组")));
    var btn = el("button", { class: "btn", id: "langToggle", type: "button" });
    btn.addEventListener("click", function () { setLang(lang() === "zh" ? "en" : "zh"); });
    bar.appendChild(btn);
    head.appendChild(bar);
    var title = el("div", { class: "title" });
    title.innerHTML = '<a href="' + root + 'index.html">Crypto Forecast Lab</a><p>' +
      t("The project, explained", "项目讲解") + "</p>";
    head.appendChild(title);
    var nav = el("nav", { "aria-label": "Chapters" });
    CHAPTERS.forEach(function (c) {
      var href = c.file === "index.html" ? root + "index.html" : root + "story/" + c.file;
      var cur = (c.file === "index.html" && !inStory && !inDesign && here === "index.html") || (inStory && here === c.file);
      nav.appendChild(el("a", cur ? { href: href, "aria-current": "page" } : { href: href }, t(c.en, c.zh)));
    });
    nav.appendChild(el("a", inDesign ? { href: root + "design/index.html", "aria-current": "page" } : { href: root + "design/index.html" },
      t("System design", "系统设计")));
    head.appendChild(nav);
    document.body.insertBefore(head, document.body.firstChild);
  }

  function pager() {
    if (!inStory) return;
    var i = CHAPTERS.findIndex(function (c) { return c.file === here; });
    if (i < 0) return;
    var p = el("nav", { class: "pager", "aria-label": "Previous and next chapter" });
    var prev = CHAPTERS[i - 1], next = CHAPTERS[i + 1];
    var link = function (c, dir) {
      if (!c) return el("div");
      var href = c.file === "index.html" ? "../index.html" : c.file;
      return el("a", { href: href }, "<span class=\"lbl\">" + t(dir === "prev" ? "Previous" : "Next", dir === "prev" ? "上一章" : "下一章") + "</span>" + t(c.en, c.zh));
    };
    p.appendChild(link(prev, "prev"));
    var n = link(next || { file: "../design/index.html", en: "System design", zh: "系统设计" }, "next");
    n.style.textAlign = "right";
    p.appendChild(n);
    var main = document.querySelector("main");
    if (main) main.appendChild(p);
  }

  function katex() {
    if (!window.renderMathInElement) return;
    window.renderMathInElement(document.body, {
      delimiters: [{ left: "$$", right: "$$", display: true }, { left: "\\(", right: "\\)", display: false }],
      throwOnError: false,
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    masthead();
    pager();
    setLang(lang());
    katex();
    var f = el("footer", { class: "site" }, t("Numbers on these pages are generated from <code>reports/tables</code> by <code>python -m src.analysis.presentation</code>.",
      "页面上的数字由 <code>python -m src.analysis.presentation</code> 从 <code>reports/tables</code> 自动生成。"));
    document.body.appendChild(f);
  });
})();
