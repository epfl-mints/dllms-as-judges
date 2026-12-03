/*
  Animated paper figures.

  Each figure is the SVG file of the camera-ready, placed inline so that its
  parts can appear one after the other. Nothing is redrawn and no number is
  typed here.

  The script does not work out what a shape is. Every part it moves carries
  a data-mark attribute, written by scripts/release_assets/mark_site_figures.py
  from the names set where the figure is drawn, for example

    role.marker__judge.Mercury-2__paradigm.diffusion__pair.1__bias.position__panel.1

  (fields joined by "__", each "key.value"). The functions below only say in
  which order the marked parts appear.

  A figure opts in with data-anim on its <figure>: "bandwagon", "scatter" or
  "coef". If a file lacks the marks the script expects, or cannot be fetched,
  the still <img> stays as it is. Figure 3 is not animated: an order of
  appearance had nothing to show there, so it stays a still image.

  The sketch of the two paradigms (figure[data-sketch]) is not a figure of
  the paper. It is plain HTML written in the page, and this script only says
  in which pass each of its tokens appears.
*/
(function () {
  "use strict";

  var NS = "http://www.w3.org/2000/svg";
  var HOLD = 6000; // the finished figure stays this long before the loop
  var PASS = 560; // one pass of the sketch of the two paradigms
  var SKETCH_HOLD = 3600;
  var PARADIGMS = ["diffusion", "autoregressive"];
  var PAIRS = ["1", "2", "3"]; // capability-matched pairs, as in the paper
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
  var count = 0;

  /* ---------- reading the file ---------- */

  function need(ok, what) {
    if (!ok) {
      throw new Error("figure marks not as expected: " + what);
    }
  }

  // The file as an inline <svg>. Ids get a prefix, since the four files
  // reuse the same ones (glyph-0-1, clip-2).
  function load(url, prefix) {
    return fetch(url).then(function (reply) {
      need(reply.ok, url);
      return reply.text();
    }).then(function (text) {
      text = text.slice(text.indexOf("<svg"))
        .replace(/\bid="([^"]+)"/g, 'id="' + prefix + '$1"')
        .replace(/href="#([^"]+)"/g, 'href="#' + prefix + '$1"')
        .replace(/url\(#([^)]+)\)/g, "url(#" + prefix + "$1)");
      var svg = new DOMParser().parseFromString(text, "image/svg+xml").documentElement;
      need(svg.nodeName === "svg", url);
      svg.removeAttribute("width");
      svg.removeAttribute("height");
      return document.importNode(svg, true);
    });
  }

  // The marked elements of a file, each with its fields.
  function marked(svg) {
    return Array.prototype.map.call(svg.querySelectorAll("[data-mark]"), function (el) {
      var item = { el: el };
      el.getAttribute("data-mark").split("__").forEach(function (field) {
        var dot = field.indexOf(".");
        item[field.slice(0, dot)] = field.slice(dot + 1);
      });
      return item;
    });
  }

  // The elements whose fields equal those asked for.
  function pick(items, want) {
    return items.filter(function (item) {
      return Object.keys(want).every(function (key) {
        return item[key] === want[key];
      });
    });
  }

  function distinct(items) {
    var seen = {};
    items.forEach(function (item) {
      seen[item.el.getAttribute("data-mark")] = true;
    });
    return Object.keys(seen).length;
  }

  /* ---------- parts and steps ---------- */

  // Every part gets a <g> of its own, in the same place of the file, so the
  // order of painting does not change. kind is "fade" or "pop".
  function part(item, kind) {
    var el = item.el;
    var g = document.createElementNS(NS, "g");
    g.setAttribute("class", "fa-part fa-" + kind);
    el.parentNode.replaceChild(g, el);
    g.appendChild(el);
    return g;
  }

  function parts(items, kind) {
    return items.map(function (item) {
      return part(item, kind);
    });
  }

  function step(list, wait) {
    return { parts: list, wait: wait };
  }

  /* ---------- Figure 2: Precision against Accuracy ---------- */

  // One marker and one name per judge, three with a leader line. Result to
  // show: in each capability-matched pair the diffusion judge is the more
  // precise one. So each pair appears on its own, the autoregressive judge
  // first and then its diffusion partner.
  function scatter(svg) {
    var items = marked(svg);
    need(distinct(pick(items, { role: "marker" })) === 6 && distinct(pick(items, { role: "label" })) === 6, "six judges");
    var steps = [];
    PAIRS.forEach(function (pair) {
      ["autoregressive", "diffusion"].forEach(function (paradigm, second) {
        var judge = pick(items, { pair: pair, paradigm: paradigm });
        var marker = pick(judge, { role: "marker" });
        var name = pick(judge, { role: "leader" }).concat(pick(judge, { role: "label" }));
        need(marker.length && name.length, "judge of pair " + pair);
        steps.push(step(parts(marker, "pop"), 220));
        steps.push(step(parts(name, "fade"), second ? 1300 : 520));
      });
    });
    return steps;
  }

  /* ---------- Figure 4: self-bias and paradigm bias ---------- */

  // Two markers per judge: self-bias and paradigm bias. Result to show:
  // self-bias is above zero for five judges, and paradigm bias is clearly
  // below zero for two. So each coefficient appears as a column, from its
  // highest judge to its lowest (the rank is set where the figure is drawn):
  // the second column ends on the two judges below zero.
  function coef(svg) {
    var items = pick(marked(svg), { role: "marker" });
    need(distinct(items) === 12, "twelve markers");
    var steps = [];
    ["gamma", "lambda_P"].forEach(function (name) {
      for (var rank = 1; rank <= 6; rank += 1) {
        var marker = pick(items, { coef: name, rank: String(rank) });
        need(marker.length, name + " rank " + rank);
        steps.push(step(parts(marker, "pop"), rank === 6 ? 1300 : 380));
      }
    });
    return steps;
  }

  /* ---------- Figure 1: the bandwagon test ---------- */

  // Six boxes: the judge prompt, the two answers, the two lists of verdicts
  // and the cue between them. Result to show: after the cue one judge changes
  // its verdict. So each list comes in one step, and in the second list the
  // verdict that changed comes last and grows once more.
  function bandwagon(svg) {
    var items = marked(svg);

    function all(want, kind, what) {
      var found = pick(items, want);
      need(found.length, what);
      return parts(found, kind);
    }

    var changed = pick(items, { role: "verdict", box: "second", changed: "1" });
    var kept = pick(items, { role: "verdict", box: "second", changed: "0" });
    need(changed.length && distinct(kept) + distinct(changed) === 6, "six second verdicts, one or more changed");

    var first = all({ role: "box", box: "first" }, "fade", "first list")
      .concat(all({ role: "judge", box: "first" }, "fade", "first names"))
      .concat(all({ role: "verdict", box: "first" }, "pop", "first verdicts"));
    var second = all({ role: "box", box: "second" }, "fade", "second list")
      .concat(all({ role: "judge", box: "second" }, "fade", "second names"))
      .concat(parts(kept, "pop"));
    var last = parts(changed, "pop");
    last.forEach(function (g) {
      g.classList.add("fa-changed");
    });

    return [
      step(all({ role: "box", box: "prompt" }, "fade", "prompt"), 1100),
      step(all({ role: "box", box: "answer1" }, "fade", "answer 1"), 450),
      step(all({ role: "box", box: "answer2" }, "fade", "answer 2"), 1300),
      step(first, 1500),
      step(all({ role: "arrow", arrow: "in" }, "fade", "arrow"), 350),
      step(all({ role: "box", box: "cue" }, "pop", "cue"), 1500),
      step(all({ role: "arrow", arrow: "out" }, "fade", "arrow"), 350),
      step(second, 1200),
      step(last, 400)
    ];
  }

  var KINDS = { scatter: scatter, coef: coef, bandwagon: bandwagon };

  /* ---------- playing ---------- */

  function icon(name) {
    var d = name === "pause" ? "M2 1h3v10H2zM7 1h3v10H7z" : name === "play" ? "M2.5 1l8 5-8 5z"
      : "M6 1.5a4.5 4.5 0 1 0 4.4 5.4l-1.5-.3A3 3 0 1 1 6 3v2l3.2-2.6L6 0z";
    return '<svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true" focusable="false"><path d="' + d + '"/></svg>';
  }

  // target is the part of the figure that must be in view for it to play.
  function player(figure, target, steps, hold) {
    var all = [];
    steps.forEach(function (s) {
      all = all.concat(s.parts);
    });
    var next = 0;
    var timer = null;
    var wanted = !reduce.matches; // the reader has not paused it
    var visible = false;

    var bar = document.createElement("div");
    bar.className = "fa-controls";
    var toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "fa-button";
    var again = document.createElement("button");
    again.type = "button";
    again.className = "fa-button";
    again.innerHTML = icon("again") + "<span>Replay</span>";
    bar.appendChild(toggle);
    bar.appendChild(again);

    function label() {
      toggle.innerHTML = wanted ? icon("pause") + "<span>Pause</span>" : icon("play") + "<span>Play</span>";
    }

    function clear() {
      all.forEach(function (g) {
        g.classList.remove("is-on");
      });
      next = 0;
    }

    function stop() {
      clearTimeout(timer);
      timer = null;
    }

    function tick() {
      if (next >= steps.length) {
        timer = setTimeout(function () {
          clear();
          timer = setTimeout(tick, 900);
        }, hold || HOLD);
        return;
      }
      var s = steps[next];
      next += 1;
      s.parts.forEach(function (g) {
        g.classList.add("is-on");
      });
      timer = setTimeout(tick, s.wait);
    }

    function run() {
      stop();
      if (wanted && visible) {
        figure.classList.remove("fa-still");
        timer = setTimeout(tick, next === 0 ? 400 : 0);
      }
    }

    toggle.addEventListener("click", function () {
      wanted = !wanted;
      if (wanted && figure.classList.contains("fa-still")) {
        clear();
      }
      label();
      run();
    });
    again.addEventListener("click", function () {
      wanted = true;
      figure.classList.remove("fa-still");
      clear();
      label();
      run();
    });

    // With reduced motion the figure stays whole until the reader plays it.
    if (reduce.matches) {
      figure.classList.add("fa-still");
    }
    label();

    var watch = new IntersectionObserver(function (entries) {
      visible = entries[entries.length - 1].isIntersecting;
      run();
    }, { threshold: 0.35 });
    watch.observe(target);

    return { bar: bar };
  }

  /* ---------- setting up one figure ---------- */

  function source(figure) {
    return figure.querySelector("img").getAttribute("src");
  }

  function setup(figure) {
    var kind = KINDS[figure.getAttribute("data-anim")];
    var img = figure.querySelector("img");
    var holder = figure.querySelector(".surface");
    if (!kind || !img || !holder) {
      return;
    }
    var still = holder.querySelector("picture") || img;
    count += 1;
    load(source(figure), "fa" + count + "-").then(function (svg) {
      svg.setAttribute("class", "fa-svg");
      svg.setAttribute("role", "img");
      svg.setAttribute("aria-label", img.getAttribute("alt") || "");
      // If the marks are not as expected this throws and the still image
      // stays (see the catch below).
      var steps = kind(svg);
      holder.appendChild(svg);
      still.hidden = true;
      figure.classList.add("fa-ready");
      var p = player(figure, svg, steps);
      figure.insertBefore(p.bar, figure.querySelector("figcaption"));
    }).catch(function (error) {
      if (window.console) {
        console.warn(error.message);
      }
    });
  }

  /* ---------- the two paradigms, a sketch ---------- */

  function list(nodes) {
    return Array.prototype.slice.call(nodes);
  }

  // Both rows write the same sentence, and every step is one pass. In a pass
  // the autoregressive row writes its next token, and the diffusion row opens
  // the masks that carry the number of that pass (data-pass in the page).
  // Each row has one small square for each of its passes.
  function sketch(figure) {
    var ar = figure.querySelector(".pg-ar");
    var diff = figure.querySelector(".pg-diff");
    var target = figure.querySelector(".pg");
    if (!ar || !diff || !target) {
      return;
    }
    var written = list(ar.querySelectorAll(".pg-token"));
    var arTicks = list(ar.querySelectorAll(".pg-tick"));
    var masks = list(diff.querySelectorAll(".pg-token"));
    var diffTicks = list(diff.querySelectorAll(".pg-tick"));
    var steps = [];
    var opened = 0;
    for (var pass = 1; pass <= written.length; pass += 1) {
      var now = [written[pass - 1], arTicks[pass - 1]];
      if (pass <= diffTicks.length) {
        var open = masks.filter(function (token) {
          return token.getAttribute("data-pass") === String(pass);
        });
        opened += open.length;
        now = now.concat(open, [diffTicks[pass - 1]]);
      }
      steps.push(step(now, PASS));
    }
    // If the page and this script disagree the sketch stays as written.
    if (!written.length || arTicks.length !== written.length || opened !== masks.length) {
      return;
    }
    figure.classList.add("pg-ready");
    var p = player(figure, target, steps, SKETCH_HOLD);
    figure.insertBefore(p.bar, figure.querySelector("figcaption"));
  }

  function start() {
    if (!window.IntersectionObserver) {
      return;
    }
    list(document.querySelectorAll("figure[data-sketch]")).forEach(sketch);
    if (!window.fetch || !window.DOMParser) {
      return;
    }
    list(document.querySelectorAll("figure[data-anim]")).forEach(setup);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
