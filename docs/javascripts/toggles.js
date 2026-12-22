// Model tick boxes shared by the score and zone charts: a checkbox and a
// line swatch per model, in each model's light or dark colour and dash, and
// a redraw when the site theme changes.
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";

  // An SVG element.
  function el(tag, attrs, parent) {
    var n = document.createElementNS(NS, tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (parent) parent.appendChild(n);
    return n;
  }

  // The JSON the page itself holds for src, or null: gzipped and in base64,
  // in a script element with data-src (bdbvhub.reporting.pages). A browser
  // fetches no file for a page opened from disk.
  function held(src) {
    var found = Array.prototype.filter.call(document.querySelectorAll("script[data-src]"),
      function (n) { return n.dataset.src === src; })[0];
    if (!found) return null;
    var bytes = Uint8Array.from(atob(found.textContent), function (c) { return c.charCodeAt(0); });
    var text = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new Response(text).json();
  }

  // The JSON at src, from the page if it holds it, failing on an HTTP error.
  function getJSON(src) {
    return held(src) || fetch(src).then(function (r) {
      if (!r.ok) throw new Error(src + ": " + r.status);
      return r.json();
    });
  }

  // Say in root that its data could not be loaded. A browser reads no file
  // for a page opened from disk, so there a page that does not hold its data
  // shows how to serve it (data-serve on its body, bdbvhub.reporting.pages).
  function unloaded(root, message) {
    var serve = location.protocol === "file:" ? document.body.dataset.serve : null;
    root.textContent = serve || message;
  }

  function h(tag, attrs, parent, text) {
    var n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (text !== undefined) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  function mode() {
    return document.body.getAttribute("data-md-color-scheme") === "slate" ? "dark" : "light";
  }

  // A short line in a model's dash, for the legend. Returns the line.
  function swatch(parent, dash) {
    var svg = document.createElementNS(NS, "svg");
    svg.setAttribute("class", "scorechart-swatch");
    svg.setAttribute("viewBox", "0 0 24 8");
    var line = document.createElementNS(NS, "line");
    [["x1", 0], ["y1", 4], ["x2", 24], ["y2", 4], ["stroke-width", 3],
      ["stroke-dasharray", dash || ""]].forEach(function (a) {
      line.setAttribute(a[0], a[1]);
    });
    svg.appendChild(line);
    parent.appendChild(svg);
    return line;
  }

  // models: [{name, light, dark, dash, on}]. Returns {on, colour(i),
  // dash(i), paint()}:
  // `on` holds each model's state and onChange runs after a tick.
  function legend(parent, models, onChange) {
    var root = h("div", { class: "scorechart-legend" }, parent);
    var on = models.map(function (m) { return m.on; });
    var keys = [];
    var swatches = models.map(function (m, i) {
      var l = h("label", { class: "scorechart-key" }, root);
      keys.push(l);
      var cb = h("input", { type: "checkbox" }, l);
      cb.checked = m.on;
      var sw = swatch(l, m.dash);
      h("span", {}, l, m.name);
      cb.addEventListener("change", function () { on[i] = cb.checked; onChange(); });
      return sw;
    });
    return {
      on: on,
      colour: function (i) { return models[i][mode()]; },
      dash: function (i) { return models[i].dash || ""; },
      paint: function () {
        swatches.forEach(function (sw, i) { sw.setAttribute("stroke", models[i][mode()]); });
      },
      // List only the models whose index has[i] is true.
      only: function (has) {
        keys.forEach(function (l, i) { l.hidden = !has[i]; });
      },
    };
  }

  // Bars cannot show a dash, so a dashed model's bars are hatched in its
  // colour. Adds the pattern to the chart's <defs> and returns the fill.
  var hatches = 0;
  function hatch(svg, colour) {
    var defs = svg.querySelector("defs");
    if (!defs) defs = svg.insertBefore(document.createElementNS(NS, "defs"), svg.firstChild);
    var id = "bdbv-hatch-" + (hatches += 1);
    var p = document.createElementNS(NS, "pattern");
    [["id", id], ["patternUnits", "userSpaceOnUse"], ["width", 6], ["height", 6],
      ["patternTransform", "rotate(45)"]].forEach(function (a) { p.setAttribute(a[0], a[1]); });
    var line = document.createElementNS(NS, "line");
    [["x1", 0], ["y1", 0], ["x2", 0], ["y2", 6], ["stroke", colour],
      ["stroke-width", 3]].forEach(function (a) { line.setAttribute(a[0], a[1]); });
    p.appendChild(line);
    defs.appendChild(p);
    return "url(#" + id + ")";
  }

  function onTheme(draw) {
    new MutationObserver(draw).observe(document.body,
      { attributes: true, attributeFilter: ["data-md-color-scheme"] });
  }

  // A Bands / Trajectories select, Bands first. Its value is "bands" or
  // "traj". Without trajectories it is not shown and stays on bands.
  function viewSelect(controls, has, onChange) {
    if (!has) return { value: "bands" };
    var sel = h("select", {}, h("label", {}, controls, "Show "));
    h("option", { value: "bands" }, sel, "Bands");
    h("option", { value: "traj" }, sel, "Trajectories");
    sel.addEventListener("change", onChange);
    return sel;
  }

  // A Full screen button that shows target alone, and back, where the
  // browser can show an element full screen.
  function fullscreen(controls, target) {
    if (!document.fullscreenEnabled) return;
    var b = h("button", { type: "button", class: "zoom-reset fullscreen" }, controls, "Full screen");
    b.addEventListener("click", function () {
      if (document.fullscreenElement) document.exitFullscreen();
      else target.requestFullscreen();
    });
    document.addEventListener("fullscreenchange", function () {
      b.textContent = document.fullscreenElement === target ? "Exit full screen" : "Full screen";
    });
  }

  // A "Scored on" select of a widget's targets (data-targets: target to
  // summary URL), showing value. onChange(target) runs on a change. With
  // one target there is nothing to pick and no select.
  var TARGETS = { latest: "Latest release", complete: "Complete weeks" };
  function targetSelect(controls, targets, value, onChange) {
    var keys = Object.keys(targets);
    if (keys.length < 2) return;
    var sel = h("select", {}, h("label", {}, controls, "Scored on "));
    keys.forEach(function (k) { h("option", { value: k }, sel, TARGETS[k]); });
    sel.value = value;
    sel.addEventListener("change", function () { onChange(sel.value); });
  }

  // A "Relative to" select of the model relative scores divide by.
  // fill(d, name) lists d.models, or d.baselines where given, and picks
  // the one called name, or else d.baseline (the first of d.baselines);
  // index() is the one picked and name() its name. onChange runs on a
  // change.
  function baselineSelect(controls, onChange) {
    var sel = h("select", {}, h("label", {}, controls, "Relative to "));
    var names = [];
    sel.addEventListener("change", onChange);
    return {
      fill: function (d, name) {
        sel.textContent = "";
        names = d.baselines || d.models.map(function (m) { return m.name; });
        names.forEach(function (n, i) { h("option", { value: i }, sel, n); });
        var i = names.indexOf(name);
        sel.value = String(i >= 0 ? i : d.baselines ? 0 : d.baseline);
      },
      index: function () { return +sel.value; },
      name: function () { return names[+sel.value]; },
    };
  }

  function lowerFirst(s) { return s.charAt(0).toLowerCase() + s.slice(1); }

  // A Rounds picker: a drop-down of tick boxes, All rounds and one per
  // round in labels. initial is null (all rounds) or a list of indices.
  // Ticking a round shows the rounds ticked; ticking All rounds, or
  // unticking the last round, shows all. selected() is null for all, else
  // the sorted indices; indices() is always the indices shown. onChange
  // runs on a change.
  // With single, one round or all: ticking a round unticks the others.
  // groups ([{label, rounds}]), if given, are listed after All rounds, each
  // showing its rounds; group() is the index of the one picked, or null.
  function roundPicker(controls, labels, initial, onChange, single, groups) {
    var box = h("details", { class: "roundpicker" }, controls);
    var summary = h("summary", {}, box);
    var list = h("div", { class: "roundpicker-list" }, box);
    var picked = initial === null ? null : initial.slice();
    var group = null;
    groups = groups || [];
    function tick(text) {
      var l = h("label", {}, list);
      var cb = h("input", { type: "checkbox" }, l);
      h("span", {}, l, " " + text);
      return cb;
    }
    var all = tick("All rounds");
    var sets = groups.map(function (g) { return tick(g.label); });
    var boxes = labels.map(function (r) { return tick(r); });
    function paint() {
      all.checked = picked === null;
      sets.forEach(function (cb, i) { cb.checked = group === i; });
      boxes.forEach(function (cb, i) {
        cb.checked = group === null && picked !== null && picked.indexOf(i) >= 0;
      });
      summary.textContent = "Rounds: " + (group !== null ? lowerFirst(groups[group].label) :
        picked === null ? "all" :
        picked.length === 1 ? labels[picked[0]] : picked.length + " of " + labels.length);
    }
    all.addEventListener("change", function () {
      picked = null;
      group = null;
      paint();
      onChange();
    });
    sets.forEach(function (cb, k) {
      cb.addEventListener("change", function () {
        group = cb.checked ? k : null;
        picked = cb.checked ? groups[k].rounds.slice() : null;
        paint();
        onChange();
      });
    });
    boxes.forEach(function (cb, k) {
      cb.addEventListener("change", function () {
        var on = [];
        if (single) { if (cb.checked) on.push(k); }
        else boxes.forEach(function (b, i) { if (b.checked) on.push(i); });
        picked = on.length ? on : null;
        group = null;
        paint();
        onChange();
      });
    });
    // A click outside the drop-down closes it.
    document.addEventListener("click", function (e) {
      if (box.open && !box.contains(e.target)) box.open = false;
    });
    paint();
    return {
      selected: function () { return picked === null ? null : picked.slice(); },
      group: function () { return group; },
      indices: function () {
        return picked !== null ? picked.slice() : labels.map(function (_, i) { return i; });
      },
    };
  }

  // A Map tick box, ticked when on. onChange(ticked) runs on a change.
  function mapToggle(controls, on, onChange) {
    var l = h("label", { class: "map-toggle" }, controls);
    var cb = h("input", { type: "checkbox" }, l);
    cb.checked = on;
    h("span", {}, l, " Map");
    cb.addEventListener("change", function () { onChange(cb.checked); });
    return cb;
  }

  window.bdbvToggles = { h: h, el: el, getJSON: getJSON, unloaded: unloaded, legend: legend, hatch: hatch, onTheme: onTheme,
    viewSelect: viewSelect, fullscreen: fullscreen, mapToggle: mapToggle,
    targetSelect: targetSelect, baselineSelect: baselineSelect, roundPicker: roundPicker };
})();
