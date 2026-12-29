"use strict";

(function initGallery() {
  const modelNames = new Map(models.map(model => [model.galleryId, model.name]));
  const comparison = $("#comparison");
  const viewer = $("#viewer");
  const picture = $(".picture");
  const zoom = $("#zoom");
  const names = example => example.targets.map(t => t.name).join(" + ");
  const source = (example, output) => "assets/examples/" + example.slug + "-" + output.model + ".webp";
  const reference = (example, index) => "assets/examples/" + example.slug + "-ref" + index + ".webp";
  // This display rule summarizes two separate scores. The explorer keeps the continuous values.
  const passes = output => output.knowledge >= 75 && (output.atomic === null || output.atomic === 100);
  function badge(output) {
    const pass = passes(output);
    const label = pass ? "Meets the gallery criteria" : "Misses identity or composition";
    const mark = document.createElement("span");
    mark.className = "verdict " + (pass ? "hit" : "miss");
    mark.setAttribute("role", "img");
    mark.setAttribute("aria-label", label);
    mark.title = label;
    mark.innerHTML = icon(pass ? "check" : "close");
    return mark;
  }
  const modulo = (value, period) => ((value % period) + period) % period;
  let cases = examples;
  let browsing;
  let caseIndex = 0;

  // The native dialogs keep focus inside the active layer and restore it on close.
  $$("dialog").forEach(dialog => {
    $("[data-close]", dialog).addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", event => {
      if (event.target !== dialog) return;
      const r = dialog.getBoundingClientRect();
      if (event.clientX < r.left || event.clientX > r.right || event.clientY < r.top || event.clientY > r.bottom) dialog.close();
    });
  });
  function setZoom(full) {
    zoom.setAttribute("aria-pressed", String(full));
    picture.classList.toggle("full", full);
    picture.scrollTo(0, 0);
  }
  function viewImage(src, title, alt, output) {
    const img = $("img", picture);
    img.onload = () => img.style.setProperty("--natural", img.naturalWidth + "px");
    img.src = src;
    img.alt = alt;
    $("#viewer-title").textContent = title;
    if (output) $("#viewer-title").prepend(badge(output));
    setZoom(false);
    viewer.showModal();
  }
  zoom.addEventListener("click", () => setZoom(!picture.classList.contains("full")));
  $("img", picture).addEventListener("click", () => zoom.click());
  $$(".plate button").forEach(button => {
    const img = $("img", button);
    button.addEventListener("click", () => {
      viewImage(img.src, img.alt, img.alt);
      $("#viewer-title").prepend($(".verdict", button).cloneNode(true));
    });
  });

  function renderCase(index) {
    caseIndex = modulo(index, browsing.length);
    const example = browsing[caseIndex];
    const task = example.task;
    $("#case-index").textContent = (caseIndex + 1) + " / " + browsing.length + "  ·  " + task + "  ·  " + example.domain;
    $("#comparison-title").textContent = names(example);
    $("#prompt").textContent = example.prompt;
    const anchors = $(".anchors");
    anchors.replaceChildren();
    example.targets.forEach((target, index) => {
      const item = document.createElement("div");
      item.className = "anchor-item";
      const button = document.createElement("button");
      button.className = "anchor-preview";
      const title = "Reference anchor · " + target.name;
      button.setAttribute("aria-label", "Enlarge reference for " + target.name);
      button.setAttribute("aria-haspopup", "dialog");
      const img = document.createElement("img");
      img.src = reference(example, index);
      img.alt = title;
      button.append(img);
      button.addEventListener("click", () => viewImage(img.src, title, img.alt));
      const info = document.createElement("div");
      const heading = document.createElement("b");
      heading.textContent = example.targets.length === 1 ? "Reference anchor" : "Reference " + (index + 1) + " · " + target.name;
      const text = document.createElement("p");
      text.textContent = target.anchor;
      info.append(heading, text);
      item.append(button, info);
      anchors.append(item);
    });

    const outputs = $("#outputs");
    outputs.replaceChildren();
    outputs.style.setProperty("--columns", example.outputs.length);
    for (const output of example.outputs) {
      const title = modelNames.get(output.model);
      const article = document.createElement("article");
      const button = document.createElement("button");
      button.className = "sample";
      button.setAttribute("aria-label", "Enlarge output from " + title);
      button.setAttribute("aria-haspopup", "dialog");
      button.innerHTML = '<img alt=""><span class="zoom">' + icon("zoom") + "</span>";
      button.append(badge(output));
      const img = $("img", button);
      img.src = source(example, output);
      img.alt = title + " generation for " + names(example);
      button.addEventListener("click", () => viewImage(img.src, title, img.alt, output));
      const model = document.createElement("h3");
      model.textContent = title;
      const scores = document.createElement("dl");
      for (const metric of ["Knowledge", "Parent", "Atomic"]) {
        const score = output[metric.toLowerCase()];
        const row = document.createElement("div");
        row.innerHTML = "<dt>" + metric + "</dt><dd>" + (score ?? "—") + "</dd>";
        scores.append(row);
      }
      if (output.pair) {
        const details = document.createElement("div");
        details.innerHTML = "<dt>Targets 1 / 2</dt><dd>" + output.pair.join(" / ") + "</dd>";
        scores.append(details);
      }
      article.append(button, model, scores);
      outputs.append(article);
    }
    const joint = task === "Joint Concept Composition" ? "Joint Concept Composition averages the two identity scores and takes the lower Parent score. " : "";
    $("#score-key").textContent = "A check requires Knowledge of at least 75 and full credit on applicable Atomic checks. A dash means no check applies. " + joint +
      "Only the Knowledge judge sees reference images. Previews may be cropped. Scores refer to the original generations.";
    comparison.scrollTo(0, 0);
    animate($(".case-body"), [{opacity: 0.3, transform: "translateY(5px)"}, {opacity: 1, transform: "none"}], 210);
  }
  function openCase(example, list = cases) {
    browsing = list;
    renderCase(list.indexOf(example));
    comparison.showModal();
  }
  $("#previous-case").addEventListener("click", () => renderCase(caseIndex - 1));
  $("#next-case").addEventListener("click", () => renderCase(caseIndex + 1));
  comparison.addEventListener("keydown", event => {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      renderCase(caseIndex + (event.key === "ArrowRight" ? 1 : -1));
    }
  });

  // Each lens samples the actual image at a point in its 400-unit view box.
  const features = [
    ["flycatcher", "Indian paradise flycatcher", "Blue eye-ring", 264, 70, 0],
    ["sainte-victoire", "Mont Sainte-Victoire", "Blocky brushwork", 212, 82, 0],
    ["green-bank", "Green Bank Observatory", "Closed dome", 167, 107, 5],
    ["yosemite", "Yosemite Valley", "Granite cliffs", 118, 92, 0]
  ];
  let slide = 0;
  const feature = $("#feature");
  const featured = () => examples.find(example => example.slug === features[slide][0]);
  function changeFeature(delta) {
    slide = modulo(slide + delta, features.length);
    const [slug, name, cue, x, y, model] = features[slide];
    const example = featured();
    const path = "assets/examples/" + slug + "-large.webp";
    const photo = $("img", feature);
    photo.src = path;
    const output = example.outputs.find(record => record.model === model);
    const author = modelNames.get(model);
    photo.alt = name + " generated by " + author + ". Magnified detail of " + cue.toLowerCase() + ".";
    $(".verdict", feature)?.remove();
    feature.append(badge(output));
    feature.setAttribute("aria-label", "Compare generations of " + names(example) + ". " + author + (passes(output) ? " passes." : " misses."));
    const detail = $(".detail image");
    detail.setAttribute("href", path);
    detail.setAttribute("x", 318 - x * 3);
    detail.setAttribute("y", 242 - y * 3);
    $("#point").setAttribute("cx", x);
    $("#point").setAttribute("cy", y);
    const dist = Math.hypot(318 - x, 242 - y);
    $("#connector").setAttribute("d", "M" + (x + 16 * (318 - x) / dist) + " " + (y + 16 * (242 - y) / dist) + "L318 242");
    $(".cue").textContent = cue;
    $("#feature-name").textContent = name;
    $("#feature-note").textContent = example.task + "  ·  " + author;
    if (delta) animate(feature, [{ opacity:.45, transform:"scale(.985)" }, { opacity:1, transform:"scale(1)" }]);
  }
  changeFeature(0);
  feature.addEventListener("click", () => openCase(featured(), examples));
  $("#previous-feature").addEventListener("click", () => changeFeature(-1));
  $("#next-feature").addEventListener("click", () => changeFeature(1));

  // Walkthrough captions describe the evidence visible in each selected generation.
  const observations = {
    "green-bank": [
      "The dish tilts toward us. Its open lattice and trusses still identify a radio telescope.",
      "A smooth dome makes this a plausible observatory. The exposed telescope and trusses are missing."
    ],
    flycatcher: [
      "The bird turns the other way. Its dark crest, blue eye-ring and two long white streamers remain visible.",
      "The perch and long tail look convincing, but a brown head and dark eye stripe replace the distinctive crest and eye-ring."
    ],
    athens: [
      "The cutaway changes the viewpoint while keeping the central pair and surrounding groups beneath the vault.",
      "The hall and steps look plausible. Scattered figures replace the central pair of philosophers."
    ],
    yosemite: [
      "A lantern takes the foreground, yet the valley’s granite walls still rise above a dense band of conifers.",
      "A lantern dominates the frame. The narrow glimpse of rock behind the trees gives little evidence of the valley’s shape."
    ]
  };
  const selectors = $$("[data-example]");
  let selected;
  function selectWalkthrough(button) {
    choose(selectors, button);
    selected = examples.find(item => item.slug === button.dataset.example);
    const target = selected.targets[0];
    $(".input-prompt .tag").textContent = selected.task;
    $(".input-prompt p").textContent = selected.prompt;
    const triptych = $("#triptych");
    triptych.replaceChildren();
    const images = [null, selected.outputs.find(passes), selected.outputs.find(o => !passes(o))];
    images.forEach((output, index) => {
      const entry = document.createElement("article");
      entry.innerHTML = '<button class="walk-image" aria-haspopup="dialog"><img alt="" loading="lazy"></button><div><h3></h3><p></p></div>';
      const trigger = $("button", entry);
      const img = $("img", entry);
      const title = output ? modelNames.get(output.model) : target.name;
      img.src = output ? source(selected, output) : reference(selected, 0);
      img.alt = output ? title + " generation of " + target.name : "Audited reference for " + target.name;
      if (output) {
        trigger.append(badge(output));
      } else {
        const label = document.createElement("span");
        label.className = "anchor-tag";
        label.textContent = "Reference anchor";
        trigger.append(label);
      }
      trigger.setAttribute("aria-label", "Enlarge " + img.alt);
      trigger.addEventListener("click", () => viewImage(img.src, output ? title : "Reference anchor · " + title, img.alt, output));
      $("h3", entry).textContent = title;
      if (output) {
        const reason = document.createElement("span");
        reason.className = "walk-label " + (passes(output) ? "faithful" : "confusable");
        reason.textContent = passes(output) ? "Faithful generation" : "Identity miss";
        $("h3", entry).before(reason);
      } else {
        const label = document.createElement("span");
        label.className = "walk-label";
        label.textContent = "Target concept";
        $("h3", entry).before(label);
      }
      $("p", entry).textContent = output ? observations[selected.slug][index - 1] : target.anchor;
      triptych.append(entry);
    });
    animate(triptych, [{opacity: .4, transform: "translateY(4px)"}, {opacity: 1, transform: "none"}]);
  }
  selectors.forEach(button => button.addEventListener("click", () => selectWalkthrough(button)));
  $("#all-outputs").addEventListener("click", () => openCase(selected, examples));
  selectWalkthrough(selectors[0]);

  // Only one set of cards is in the tab order. Adjacent copies keep the track continuous.
  const viewport = $(".viewport");
  const stream = $("#stream");
  const pause = $("#pause");
  const filters = $$(".prompt-filters button");
  let paused = reducedMotion.matches;
  let hovered = false;
  let visible = false;
  let focusInside = false;
  let dragging = null;
  let suppressClick = false;
  let position = 0;
  let step = 0;
  let frame = 0;
  let lastTime = 0;
  let holdUntil = 0;
  let transition;

  function cardFor(example) {
    const card = document.createElement("button");
    card.className = "case-card";
    card.dataset.slug = example.slug;
    card.setAttribute("aria-haspopup", "dialog");
    card.setAttribute("aria-label", "Compare generations for " + names(example) + ", " + example.task);
    const pair = example.outputs.slice(0, 2);
    card.innerHTML = '<span class="pair"></span><span class="case-caption"><span class="tag">' + example.task +
      '</span><strong></strong>' + icon("corner") + "</span>";
    $("strong", card).textContent = names(example);
    for (const output of pair) {
      const half = document.createElement("span");
      half.innerHTML = '<span class="thumb"><img alt="" loading="lazy" draggable="false"></span><span class="credits"><span></span><b></b></span>';
      $("img", half).src = source(example, output);
      $(".thumb", half).append(badge(output));
      $(".credits span", half).textContent = modelNames.get(output.model);
      $("b", half).textContent = output.knowledge;
      $(".pair", card).append(half);
    }
    return card;
  }
  function paint() {
    const period = cases.length * step;
    if (!period) return;
    const offset = period + modulo(position + step / 2, period) - step / 2;
    stream.style.transform = "translate3d(" + (-offset) + "px,0,0)";
  }
  function measure() {
    const first = stream.firstElementChild;
    const width = first.getBoundingClientRect().width + parseFloat(getComputedStyle(stream).gap);
    position = step ? position * width / step : 0;
    step = width;
    transition = null;
    paint();
  }
  function fill() {
    const singles = cases.map(cardFor);
    function clones() {
      return singles.map(card => {
        const clone = card.cloneNode(true);
        clone.setAttribute("aria-hidden", "true");
        clone.tabIndex = -1;
        return clone;
      });
    }
    stream.replaceChildren(...clones(), ...singles, ...clones());
    position = 0;
    measure();
    const count = cases.reduce((sum, example) => sum + example.outputs.length, 0);
    $("#case-count").textContent = cases.length + " prompts · " + count + " generations";
  }
  function playing() {
    return !paused && !hovered && !dragging && !focusInside && !comparison.open && !viewer.open;
  }
  function tick(now) {
    frame = 0;
    if (!visible || document.hidden) { lastTime = 0; return; }
    if (transition) {
      const t = Math.min(1, (now - transition.start) / 390);
      position = transition.from + transition.delta * (1 - Math.pow(1 - Math.max(0, t), 3));
      if (t >= 1) transition = null;
    } else if (playing() && now > holdUntil && lastTime) {
      position += Math.min(48, now - lastTime) * .028;
    }
    paint();
    lastTime = now;
    if (transition || playing()) schedule();
    else lastTime = 0;
  }
  function schedule() {
    if (!frame && visible && !document.hidden) frame = requestAnimationFrame(tick);
  }
  function move(direction) {
    const base = transition ? transition.from + transition.delta : position;
    const target = (Math.round(base / step) + direction) * step;
    if (reducedMotion.matches) { position = target; paint(); }
    else transition = { from: position, delta: target - position, start: performance.now() };
    holdUntil = performance.now() + 2200;
    schedule();
  }
  function setPause(value) {
    paused = value;
    pause.innerHTML = icon(paused ? "play" : "pause");
    pause.title = paused ? "Start scrolling" : "Pause scrolling";
    pause.setAttribute("aria-label", pause.title);
    schedule();
  }
  filters.forEach(button => button.addEventListener("click", () => {
    choose(filters, button);
    const task = button.dataset.task;
    cases = examples.filter(item => task === "all" || item.task === task);
    fill();
    holdUntil = performance.now() + 1300;
    schedule();
  }));
  pause.addEventListener("click", () => setPause(!paused));
  reducedMotion.addEventListener("change", () => setPause(reducedMotion.matches));
  $("#previous-card").addEventListener("click", () => move(-1));
  $("#next-card").addEventListener("click", () => move(1));
  viewport.addEventListener("pointerenter", event => {
    if (event.pointerType === "mouse") hovered = true;
  });
  viewport.addEventListener("pointerleave", () => { hovered = false; schedule(); });
  stream.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0) return;
    suppressClick = false;
    transition = null;
    dragging = { x: event.clientX, start: position, id: event.pointerId };
  });
  stream.addEventListener("pointermove", event => {
    if (!dragging || event.pointerId !== dragging.id) return;
    const dx = event.clientX - dragging.x;
    if (Math.abs(dx) > 5 && !suppressClick) {
      suppressClick = true;
      stream.setPointerCapture(event.pointerId);
      stream.classList.add("dragging");
    }
    if (suppressClick) { position = dragging.start - dx; paint(); }
  });
  function release(event) {
    if (!dragging || event.pointerId !== dragging.id) return;
    dragging = null;
    stream.classList.remove("dragging");
    holdUntil = performance.now() + 1400;
    schedule();
  }
  window.addEventListener("pointerup", release);
  window.addEventListener("pointercancel", release);
  stream.addEventListener("click", event => {
    const card = event.target.closest(".case-card");
    if (card && !(suppressClick && event.detail)) openCase(cases.find(item => item.slug === card.dataset.slug));
    suppressClick = false;
  });
  stream.addEventListener("focusin", event => {
    if (!event.target.matches(":focus-visible")) return;
    focusInside = true;
    transition = null;
    position = step * cases.findIndex(item => item.slug === event.target.dataset.slug);
    paint();
  });
  stream.addEventListener("focusout", () => { focusInside = false; schedule(); });
  [comparison, viewer].forEach(dialog => dialog.addEventListener("close", schedule));
  document.addEventListener("visibilitychange", schedule);
  fill();
  setPause(paused);
  new ResizeObserver(measure).observe(viewport);
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; schedule(); }).observe(viewport);
})();
