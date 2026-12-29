"use strict";

(function initResults() {
  const scenarios = {
    correct: [100, 100, 100, 100],
    different: [100, 0, 100, 100],
    unclear: [50, 75, 50, 100]
  };
  const gates = $$("[data-gate]");
  function showGates(button) {
    choose(gates, button);
    const [bird, species, both, order] = scenarios[button.dataset.gate];
    const scores = [bird, species, Math.min(bird, species), both, order, Math.min(both, order)];
    $$(".gate-flow b").forEach((node, i) => {
      node.textContent = String(scores[i]);
      node.classList.toggle("zero", scores[i] === 0);
    });
  }
  gates.forEach(button => button.addEventListener("click", () => showGates(button)));
  showGates(gates.find(button => button.getAttribute("aria-pressed") === "true"));

  const ranking = $("#ranking");
  const selector = $("#metric");
  const profiles = $("#profile");
  const filters = $$(".model-filters button");
  const tasks = Object.keys(models[0].tasks);
  const metrics = {
    overall: "Knowledge across all tasks, weighted equally by concept or pair.",
    "Concept Realization": "Knowledge on single-target prompts with minimal constraints.",
    "Contextual Integration": "Knowledge when the target appears alongside an auxiliary object.",
    "Structured Composition": "Knowledge under object, attribute or relation constraints.",
    "Joint Concept Composition": "Mean identity score of the two targets in each pair.",
    atomic: "Atomic score across Structured Composition and Joint Concept Composition.",
    style: "Compliance with the prompt’s global style condition.",
    hps: "Visual preference on the native HPSv3 scale. The axis runs from 0 to 14."
  };
  const value = (model, key) => tasks.includes(key) ? model.tasks[key][1] : model[key];
  const format = (score, key) => score.toFixed(key === "hps" ? 4 : 1);
  const term = (name, score, key) => "<div><dt>" + name + "</dt><dd>" + format(score, key) + "</dd></div>";
  let type = "all";

  const archiveBase = "https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/";

  function details(model) {
    const blocks = tasks.map(key => {
      const [parent, knowledge, atomic] = model.tasks[key];
      return '<div class="metric-block"><b>' + key + "</b><dl>" +
        term("Parent", parent) + term("Knowledge", knowledge) +
        (atomic === undefined ? "" : term("Atomic", atomic)) + "</dl></div>";
    });
    blocks.push('<div class="metric-block"><b>Composition</b><dl>' + term("Atomic", model.atomic) +
      ["Objects", "Attributes", "Relations"].map((label,i) => term(label, model.composition[i])).join("") + "</dl></div>");
    blocks.push('<div class="metric-block"><b>Overall</b><dl>' + term("Knowledge", model.overall) +
      term("Style", model.style) + term("HPSv3", model.hps, "hps") + "</dl></div>");
    return '<div class="metric-grid">' + blocks.join("") + '</div><div class="model-footer"><span>' +
      model.images.toLocaleString("en-US") + ' scored images</span>' +
      '<a href="' + archiveBase + model.archive + '" aria-label="View ' + model.name + ' generations on Hugging Face">' +
      'Generation archive (' + (model.bytes / 1e9).toFixed(2) + ' GB) ' + icon("corner") + '</a>' +
      '<a href="#breakdown">Explore identity and categories ' +
      icon("arrow") + "</a></div>";
  }

  const rows = models.map((model, i) => {
    const li = document.createElement("li");
    li.className = "rank " + model.type;
    const bars = tasks.map(key => '<i style="--level:' + value(model, key) + '%"></i>').join("");
    const tasksText = tasks.map(key => key + " " + format(value(model,key))).join(", ");
    const tooltip = tasks.map(key => "<span>" + key + "<b>" + format(value(model,key)) + "</b></span>").join("");
    li.innerHTML = '<button aria-expanded="false" aria-controls="details-' + i + '">' +
      '<span class="order"></span><span class="model">' + model.name + '</span>' +
      '<span class="type"><i></i>' + (model.type === "open" ? "Open-weight" : "Hosted") + '</span>' +
      '<span class="track" aria-hidden="true"><i></i></span><span class="result"></span>' +
      '<span class="spark" aria-label="' + tasksText + '">' + bars + '<span class="tip" aria-hidden="true">' + tooltip + '</span></span>' +
      icon("down") + '</button><div id="details-' + i + '" class="more" hidden>' + details(model) + "</div>";
    const button = $("button", li);
    const more = $(".more", li);
    button.addEventListener("click", () => {
      more.hidden = !more.hidden;
      button.setAttribute("aria-expanded", String(!more.hidden));
      if (!more.hidden) {
        showProfile(i);
        animate(more, [{opacity:0, transform:"translateY(-5px)"}, {opacity:1, transform:"none"}], 230);
      }
    });
    $('a[href="#breakdown"]', more).addEventListener("click", () => showProfile(i));
    return {model, li, index:i};
  });

  function sortRows() {
    const key = selector.value;
    const chosen = rows.filter(row => type === "all" || row.model.type === type);
    chosen.sort((a,b) => value(b.model,key) - value(a.model,key) || a.index - b.index);
    const old = new Map();
    for (const {li} of rows) {
      if (li.isConnected) old.set(li, li.getBoundingClientRect().top);
      li.getAnimations().forEach(animation => animation.cancel());
    }
    let lastScore;
    let rank = 0;
    for (const [i,{li,model}] of chosen.entries()) {
      const score = value(model, key);
      if (lastScore !== score) rank = i + 1;
      lastScore = score;
      $(".order", li).textContent = String(rank).padStart(2,"0");
      $(".result", li).textContent = format(score,key);
      li.classList.toggle("best", rank === 1);
    }
    ranking.replaceChildren(...chosen.map(row => row.li));
    const tops = chosen.map(({li}) => li.getBoundingClientRect().top);
    chosen.forEach(({li,model}, i) => {
      const dy = old.has(li) ? old.get(li) - tops[i] : 0;
      if (dy) animate(li, [{transform:"translateY(" + dy + "px)"}, {transform:"none"}], 485);
      else if (!old.has(li)) animate(li, [{opacity:0}, {opacity:1}]);
      const bar = $(".track i", li);
      const from = Number(bar.dataset.ratio || 0);
      const ratio = value(model,key) / (key === "hps" ? 14 : 100);
      bar.dataset.ratio = ratio;
      bar.style.transform = "scaleX(" + ratio + ")";
      animate(bar, [{transform:"scaleX(" + from + ")"}, {transform:bar.style.transform}], 460);
    });
    $("#metric-note").textContent = metrics[key];
    $("#rank-status").textContent = chosen.length + " models ranked by " + selector.selectedOptions[0].text +
      ". " + chosen[0].model.name + " leads with " + format(value(chosen[0].model,key),key) + ".";
    const current = profiles.value;
    profiles.replaceChildren(...chosen.map(({model, index}) => new Option(model.name, index)));
    if (chosen.some(row => String(row.index) === current)) profiles.value = current;
    else showProfile(chosen[0].index);
  }
  filters.forEach(button => button.addEventListener("click", () => {
    type = button.dataset.type;
    choose(filters, button);
    sortRows();
  }));
  selector.addEventListener("change", sortRows);

  const families = [
    "Biological kinds", "People & characters", "Vehicles & devices", "Built & natural entities",
    "Everyday & material entities", "Symbols & other entities", "Works & IP", "Activities & events",
    "Scenes & environments", "Visual styles"
  ];

  function gapChart(model) {
    const [parent, knowledge] = model.entities;
    const gap = (parent - knowledge).toFixed(1);
    const y = score => 212 - score * 1.78;
    const lines = [0,25,50,75,100].map(score =>
      '<path class="gridline" d="M46 ' + y(score) + 'H411"/><text x="31" y="' + (y(score) + 4) +
      '" text-anchor="end">' + score + "</text>").join("");
    function marker(x, score, name, color) {
      return '<g text-anchor="middle" fill="' + color + '"><circle cx="' + x + '" cy="' + y(score) +
        '" r="8" stroke="white" stroke-width="3"/><text class="point-label" x="' + x + '" y="' + (y(score) - 19) +
        '">' + format(score) + '</text><text class="axis-name" x="' + x + '" y="242">' + name + "</text></g>";
    }
    const label = model.name + " on Concept Realization entities, Parent " + format(parent) + ", Knowledge " + format(knowledge);
    $("#gap-chart").innerHTML = '<svg viewBox="0 0 420 257" role="img" aria-label="' + label + '">' + lines +
      '<path d="M112 ' + y(parent) + "L336 " + y(knowledge) + 'V212H112Z" fill="#e1ede5" opacity=".65"/>' +
      '<path d="M112 ' + y(parent) + "L336 " + y(knowledge) + '" stroke="#457b6b" stroke-width="3"/>' +
      marker(112, parent, "Parent", "var(--green)") + marker(336, knowledge, "Knowledge", "var(--rust)") +
      '</svg><div class="gap-result"><strong>−' + gap + "</strong> points on matched prompts</div>";
    $("#gap-caption").textContent = "On " + model.entityCount + " entity prompts with both scores, " + model.name +
      " scores " + format(parent) + " on broad category presence and " + format(knowledge) +
      " on identity. Across all roles in Concept Realization, its Knowledge score is " + format(model.tasks["Concept Realization"][1]) + ".";
  }

  function familyChart(model) {
    const high = Math.max(...model.families);
    const low = Math.min(...model.families);
    const categories = score => families.filter((_, i) => model.families[i] === score)
      .map(name => name[0].toLowerCase() + name.slice(1)).join(" and ");
    $("#family-caption").textContent = model.name + " scores highest on " +
      categories(high) + " (" + format(high) + ") and lowest on " + categories(low) +
      " (" + format(low) + "). The breakdown covers 2,086 individual targets across the first three tasks.";
    $("#family-chart").innerHTML = families.map((family, i) => {
      const score = model.families[i];
      return '<div class="family' + (score === high ? " peak" : "") + '"><span>' + family + '</span>' +
        '<svg width="100%" height="16" aria-hidden="true"><path d="M0 8H800" stroke="#e5e9e4" stroke-width="2"/>' +
        '<line x1="0" x2="' + score + '%" y1="8" y2="8" stroke="currentColor" stroke-width="3"/>' +
        '<circle cx="' + score + '%" cy="8" r="4.2" fill="currentColor"/></svg><b>' + format(score) + "</b></div>";
    }).join("");
  }

  function showProfile(index) {
    profiles.value = String(index);
    const model = models[index];
    gapChart(model);
    familyChart(model);
    $$("#family-chart svg, #gap-chart svg").forEach(svg => animate(svg,
      [{opacity:.25, transform:"translateY(4px)"}, {opacity:1, transform:"none"}], 320));
  }
  profiles.addEventListener("change", () => showProfile(profiles.value));
  sortRows();

  // Prompt and concept counts for the shared tasks.
  const inventory = {
    overall: [3698, 1000, "prompts"],
    concepts: [3286, 632, "concepts"],
    "Concept Realization": [973, 300, "Concept Realization prompts"],
    "Contextual Integration": [976, 350, "Contextual Integration prompts"],
    "Structured Composition": [1149, 350, "Structured Composition prompts"]
  };
  const controlButtons = $$("[data-control]");
  function compareControl(key) {
    const chart = $("#control-chart");
    const [gap, common, unit] = inventory[key];
    function bar(name, count) {
      return '<div><span>' + name + '</span><b>' + count.toLocaleString("en-US") + '</b></div><svg width="100%" height="10" aria-hidden="true">' +
        '<rect width="100%" height="10" rx="5" fill="#ffffff27"/><rect class="value" width="' + (count * 100 / gap) + '%" height="10" rx="5"/></svg>';
    }
    chart.innerHTML = bar("KnowGapBench", gap) + bar("CommonConceptBench", common) +
      "<p>Number of " + unit + " in each benchmark</p>";
    $$(".value",chart).forEach(rect => animate(rect, [{transform:"scaleX(0)"}, {transform:"scaleX(1)"}], 370));
  }
  controlButtons.forEach(button => button.addEventListener("click", () => {
    choose(controlButtons,button);
    compareControl(button.dataset.control);
  }));
  compareControl("overall");
})();
