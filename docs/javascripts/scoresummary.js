// Score summary: per-forecast scores (summary_rows) summarised in the
// browser for the selected scale, rounds and models, as a score chart
// (scorechart.js) and a table. data-view="overall" draws one group of bars
// for the scale; data-view="place" draws one group per place, and a place
// picker narrows the table; data-view="horizon" draws a line per model by
// horizon. With week_groups in the data, the overall view scores one group
// of horizons (such as the weeks ahead) at a time.
(function () {
  "use strict";
  var T = window.bdbvToggles;
  var h = T.h;
  var summarise = window.bdbvSummarise;
  var summariseEnergy = window.bdbvSummariseEnergy;

  function fmt(v, dp) { return v === null || v === undefined || isNaN(v) ? "–" : v.toFixed(dp); }
  // The full value a cell sorts by, empty when missing (sorted last).
  function sortKey(v) { return v === null || v === undefined || isNaN(v) ? "" : String(v); }
  // Lower-case the first letter of a label, but not of an acronym (CRPS).
  function lower(s) {
    return /^[A-Z]{2}/.test(s) ? s : s.charAt(0).toLowerCase() + s.slice(1);
  }

  // Tabulate summaries s of data d in container, for the models isOn(m):
  // n, the mean of each metric and, for relative metrics, the relative one.
  // extra columns ({label, dp, get(e)}) read extraFor(model), if given.
  // empty, if given, is the note shown when s is empty.
  function summaryTable(container, d, s, isOn, extra, extraFor, empty) {
    extra = extra || [];
    if (!s.length) {
      h("p", { class: "explorer-note" }, container, empty ||
        "No scores yet for this selection. Rounds are scored once later data are published.");
      return;
    }
    var cols = [];
    d.metrics.forEach(function (m) {
      cols.push({ label: m.label, get: function (x) { return x.mean[m.key]; } });
      if (m.relative) {
        cols.push({ label: "Relative " + lower(m.label),
          get: function (x) { return x.rel[m.key]; } });
      }
    });
    var tbl = h("table", {}, container);
    var head = h("tr", {}, h("thead", {}, tbl));
    ["Model", "Cells"].concat(cols.map(function (c) { return c.label; }))
      .concat(extra.map(function (c) { return c.label; }))
      .forEach(function (c) { h("th", {}, head, c); });
    var body = h("tbody", {}, tbl);
    // Full rows first, all with the baseline's n, then the models that
    // lack some of the baseline's forecasts, apart and marked.
    var full = s.filter(function (r) { return !r.partial; });
    var part = s.filter(function (r) { return r.partial; });
    full.concat(part).forEach(function (r) {
      if (!isOn(r.model)) return;
      var tr = h("tr", r.partial ? { class: "partial" } : {}, body);
      h("td", {}, tr, d.models[r.model].name +
        (r.partial ? " (partial: " + r.n + " of " + r.cells + ")" : ""));
      h("td", { "data-sort": String(r.n) }, tr, String(r.n));
      cols.forEach(function (c) {
        h("td", { "data-sort": sortKey(c.get(r)) }, tr, fmt(c.get(r), 3));
      });
      var e = extra.length ? extraFor(r.model) : null;
      extra.forEach(function (c) {
        h("td", { "data-sort": e ? sortKey(c.get(e)) : "" }, tr, e ? fmt(c.get(e), c.dp) : "–");
      });
    });
    // The container keeps the viewer's sort across redraws.
    container.bdbvSort = container.bdbvSort || { col: -1, dir: 1 };
    window.bdbvTableSort.sortable(tbl, container.bdbvSort);
    var shownPart = part.filter(function (r) { return isOn(r.model); });
    if (shownPart.length) {
      h("p", { class: "explorer-note" }, container,
        "Partial rows lack some of the baseline's forecasts, so their " +
        "scores are on fewer forecasts than the rows above and are not " +
        "read beside them.");
    }
  }
  window.bdbvSummaryTable = summaryTable;

  // The note when a selection has no scores: either none yet, or none of
  // the chosen baseline's, whose model index is baseline.
  function emptyNote(d, baseline, keep) {
    if (baseline === d.baseline || !summarise(d, keep).length) return undefined;
    return d.models[baseline].name + " has no forecasts for this selection, " +
      "so no scores here are relative to it.";
  }
  window.bdbvEmptyNote = emptyNote;

  // The note above the chart: what a cell and a relative score are and,
  // where models need a minimum of shared cells as they forecast different
  // ones, that minimum and which metrics do not compare models.
  function scoreNote(d, baseline) {
    var text = "Cells counts a model's own scores: one per place, " +
      "target week, round and release it forecast. Relative scores are pairwise " +
      "relative skill (each pair of models compared on the forecasts both made), " +
      "scaled so " + d.models[baseline].name + " is 1.";
    if (!d.min_cells) return text;
    var each = d.pools.filter(function (p) { return d.min_cells[p.id]; })
      .map(function (p) { return d.min_cells[p.id] + " (" + lower(p.label) + ")"; });
    return text + " A model has a relative score only where it shares at least " +
      each.join(", ") + " cells with " + d.models[d.baseline].name + ". " +
      "Means, coverage and bias are over each model's own cells, so they are " +
      "not comparable between models that forecast different cells.";
  }
  window.bdbvScoreNote = scoreNote;

  // Load the summary of one target (data-targets) and draw it, relative to
  // the model called base, if it has one.
  function load(root, target, base) {
    var targets = JSON.parse(root.dataset.targets);
    T.getJSON(targets[target])
      .then(function (d) {
        build(root, d, root.dataset.view || "overall", targets, target, base);
      })
      .catch(function () { root.textContent = "The score data could not be loaded."; });
  }
  function init(root) { load(root, Object.keys(JSON.parse(root.dataset.targets))[0]); }

  // With data-map, the place view adds a map of the metric shown for one
  // model.
  function build(root, d, view, targets, target, base) {
    root.textContent = "";
    var byPlace = view === "place";
    var byHorizon = view === "horizon";
    var controls = h("div", { class: "explorer-controls" }, root);
    T.targetSelect(controls, targets, target, function (k) { load(root, k, rel.name()); });
    var rel = T.baselineSelect(controls, function () { rebase(); });
    rel.fill(d, base);
    var baseline = rel.index();
    var selScale = h("select", {}, h("label", {}, controls, "Scale "));
    d.pools.forEach(function (p) {
      if (byPlace && p.id === "national") return;
      h("option", { value: p.id }, selScale, p.label);
    });
    // The groups are never pooled: the first is shown first.
    var selWeeks = null;
    if (view === "overall" && d.week_groups) {
      selWeeks = h("select", {}, h("label", {}, controls, "Weeks "));
      d.week_groups.forEach(function (g, i) { h("option", { value: i }, selWeeks, g.label); });
      selWeeks.addEventListener("change", function () { update(); });
    }
    // The index of the group of weeks shown, or null without groups.
    function weeks() { return selWeeks ? +selWeeks.value : null; }
    // One round, a round group of the data or all: the relative scores are
    // computed for these, not for other sets of rounds.
    var rounds = T.roundPicker(controls, d.origins, null, function () { update(); }, true,
      d.round_groups);
    var selPlace = null;
    if (byPlace) selPlace = h("select", {}, h("label", {}, controls, "Table for "));
    T.fullscreen(controls, root);
    var hasMap = !!root.dataset.map;
    var mapOn = hasMap ? T.mapToggle(controls, false, function () { drawMap(); }) : null;
    var note = h("p", { class: "explorer-note" }, root);
    function sayBaseline() { note.textContent = scoreNote(d, baseline); }
    sayBaseline();
    var panes = h("div", { class: "chart-map" }, root);
    var chartDiv = h("div", {}, panes);
    var side = h("div", { class: "chart-map-side" }, panes);
    side.hidden = true;
    var mapModel = null, map = null;
    if (hasMap) {
      mapModel = h("select", {}, h("label", {}, h("div", { class: "explorer-controls" }, side), "Map "));
      fillMapModels();
      mapModel.addEventListener("change", function () { drawMap(); });
      var mapHolder = h("div", {}, side);
      // The map loads on its own, so the chart works without it.
      T.getJSON(root.dataset.map).then(function (geo) {
        map = window.bdbvPlaceMap.create(mapHolder, geo, function (zone) {
          var id = selScale.value === "zones" ? zone : window.bdbvPlaceMap.province(zone);
          var x = places().filter(function (y) { return y.p.id === id; })[0];
          if (!x) return;
          selPlace.value = x.i;
          update();
        });
        drawMap();
      }).catch(function () { mapOn.parentNode.hidden = true; });
    }
    var table = h("div", { class: "explorer-table" }, root);

    // The map lists every model but the baseline, keeping the model picked
    // where it is still listed, else the first model ticked at first.
    function fillMapModels() {
      var was = mapModel.value === "" ? null : +mapModel.value;
      mapModel.textContent = "";
      d.models.forEach(function (m, i) {
        if (i !== baseline) h("option", { value: i }, mapModel, m.name);
      });
      var first = d.models.map(function (m, i) { return i; })
        .filter(function (i) { return i !== baseline && d.models[i].on; })[0];
      var pick = was !== null && was !== baseline ? was : first;
      if (pick !== undefined) mapModel.value = pick;
    }

    // Chart metrics: a relative metric shows the model over the baseline,
    // on a log axis so that places with near-zero scores do not set it.
    var metrics = d.metrics.map(function (m) {
      return m.relative ?
        { key: "rel_" + m.key, label: "Relative " + lower(m.label), ref: 1, log: true } :
        { key: m.key, label: m.label, ref: m.ref };
    });
    function value(s, m) { return m.relative ? s.rel[m.key] : s.mean[m.key]; }
    // The energy score is defined only for a whole scale, so it is left
    // out by place and by horizon.
    var energy = view === "overall" && d.energy ? d.energy.metrics : [];
    energy.forEach(function (m) {
      metrics.push({ key: "rel_" + m.key, label: "Relative " + lower(m.label), ref: 1, log: true });
    });
    function joint() {
      var pool = d.pools.map(function (p) { return p.id; }).indexOf(selScale.value);
      var inRounds = summarise.inRounds(rounds.selected());
      return summariseEnergy(d, function (r) {
        return r[3] === pool && inRounds(r);
      }, baseline);
    }

    // The skill key of a selection: the round chosen (or all), a pool or a
    // place, and a horizon (or all).
    function poolKey() {
      return "p" + d.pools.map(function (p) { return p.id; }).indexOf(selScale.value);
    }
    function group(select, horizon) {
      var rs = rounds.selected(), g = rounds.group();
      if (horizon === undefined && weeks() !== null) horizon = "w" + weeks();
      return summarise.key(g !== null ? "g" + g : rs === null ? null : rs[0], select, horizon);
    }
    function places() {
      return d.places.map(function (p, i) { return { i: i, p: p }; })
        .filter(function (x) { return x.p.pool === selScale.value; });
    }
    function keep(placeSet, horizon) {
      var inRounds = summarise.inRounds(rounds.selected());
      var only = weeks() === null ? null : d.week_groups[weeks()].horizons;
      return function (r, i) {
        return placeSet[r[3]] && inRounds(r) &&
          (only === null || only.indexOf(d.horizons[i]) >= 0) &&
          (horizon === undefined || d.horizons[i] === horizon);
      };
    }
    var horizons = d.horizons.filter(function (v, i, a) { return a.indexOf(v) === i; })
      .sort(function (a, b) { return a - b; });
    function set(list) {
      var s = {};
      list.forEach(function (x) { s[x.i] = true; });
      return s;
    }
    function fillPlaces() {
      if (!byPlace) return;
      selPlace.textContent = "";
      h("option", { value: "all" }, selPlace, "All places");
      places().forEach(function (x) { h("option", { value: x.i }, selPlace, x.p.name); });
    }

    // Rows for the chart: [model, x index, n, ...one value per metric].
    function chartRows() {
      if (byHorizon) {
        var all = set(places());
        var hrows = [];
        horizons.forEach(function (hz, xi) {
          summarise(d, keep(all, hz), baseline, group(poolKey(), hz)).forEach(function (s) {
            hrows.push([s.model, xi, s.n].concat(d.metrics.map(function (m) {
              return value(s, m);
            })));
          });
        });
        return { rows: hrows, x: horizons };
      }
      var groups = byPlace ? places().map(function (x) { return [x]; }) : [places()];
      var x = byPlace ? groups.map(function (g) { return g[0].p.name; }) :
        [selScale.options[selScale.selectedIndex].text];
      var rows = [];
      var j = energy.length ? joint() : {};
      groups.forEach(function (g, xi) {
        var g0 = byPlace ? group("x" + g[0].i) : group(poolKey());
        summarise(d, keep(set(g)), baseline, g0).forEach(function (s) {
          rows.push([s.model, xi, s.n].concat(d.metrics.map(function (m) {
            return value(s, m);
          }), energy.map(function (m) {
            return j[s.model] ? j[s.model].rel[m.key] : null;
          })));
        });
      });
      return { rows: rows, x: x };
    }

    var jointCols = [{ label: "Energy forecasts", dp: 0, get: function (e) { return e.n; } }];
    energy.forEach(function (m) {
      jointCols.push({ label: m.label, dp: 3, get: function (e) { return e.mean[m.key]; } });
      jointCols.push({ label: "Relative " + lower(m.label), dp: 3, get: function (e) { return e.rel[m.key]; } });
    });
    // The map of the metric shown, for the model chosen, at the scale chosen.
    var shown = 0;
    function drawMap() {
      side.hidden = !map || !mapOn.checked;
      if (side.hidden) return;
      var metric = metrics[shown];
      var m = +mapModel.value;
      // Full colour at 4 times or a quarter of the reference for a relative
      // score, 1 from 0 for bias, and for coverage at full coverage above
      // and 0.4 below the target, so no one place sets the scale.
      var span = metric.log ? [Math.log(4), Math.log(4)] : metric.ref === 0 ? [1, 1] :
        [0.4, 1 - metric.ref];
      var values = {};
      places().forEach(function (x) {
        var s = summarise(d, keep(set([x])), baseline, group("x" + x.i))
          .filter(function (r) { return r.model === m; })[0];
        var v = s ? value(s, d.metrics[shown]) : null;
        if (v === null || v === undefined || isNaN(v) || (metric.log && v <= 0)) return;
        values[x.p.id] = v;
      });
      var picked = selPlace.value === "all" ? null : d.places[+selPlace.value].id;
      map.draw({ level: selScale.value === "zones" ? "zones" : "provinces", values: values,
        centre: metric.ref, span: span, log: metric.log, picked: picked,
        key: metric.label + ", " + d.models[m].name + ", red above " + metric.ref,
        label: function (id, v) {
          var p = d.places.filter(function (y) { return y.id === id; })[0];
          return (p ? p.name : id) + (v === undefined ? ": no score" : ": " + (+v.toFixed(3)));
        } });
    }

    function drawTable(k, on) {
      shown = k;
      drawMap();
      var chosen = byPlace && selPlace.value !== "all" ?
        [{ i: +selPlace.value }] : places();
      var j = energy.length ? joint() : null;
      var k2 = keep(set(chosen));
      table.textContent = "";
      var g2 = chosen.length === 1 && byPlace ? group("x" + chosen[0].i) : group(poolKey());
      summaryTable(table, d, summarise(d, k2, baseline, g2),
        function (m) { return on[m]; },
        j ? jointCols : [], function (m) { return j && j[m]; },
        emptyNote(d, baseline, k2));
    }

    // With a minimum of cells, open on the first scale where a model other
    // than the baseline has a relative score, as a scale may have too few.
    if (d.min_cells && !byPlace) {
      var open = d.pools.filter(function (p, i) {
        return (byHorizon ? horizons : [undefined]).some(function (hz) {
          var s = d.skill[group("p" + i, hz)];
          return s && Object.keys(s).some(function (k) {
            return s[k].filter(function (v) { return v !== null; }).length > 1;
          });
        });
      })[0];
      if (open) selScale.value = open.id;
    }
    fillPlaces();
    var first = chartRows();
    var chart = window.bdbvScoreChart.build(chartDiv, {
      kind: byHorizon ? "line" : "bar",
      x_label: byHorizon ? "Horizon" : byPlace ? "Place" : "Scale",
      x: first.x,
      models: d.models,
      metrics: metrics,
      rows: first.rows,
    }, drawTable);
    function update() {
      var c = chartRows();
      chart.update(c.rows, c.x);
    }
    // A new baseline redraws the chart, and with it the table and map.
    function rebase() {
      baseline = rel.index();
      sayBaseline();
      if (mapModel) fillMapModels();
      update();
    }
    selScale.addEventListener("change", function () { fillPlaces(); update(); });
    if (byPlace) selPlace.addEventListener("change", update);
  }

  function start() {
    document.querySelectorAll(".scoresummary[data-targets]").forEach(init);
  }
  if (typeof document$ !== "undefined") document$.subscribe(start);
  else document.addEventListener("DOMContentLoaded", start);
})();
