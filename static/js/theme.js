/*
  Theme of the page: light, dark, or the system setting.

  The dark theme is a <style> block in the head (id "dark-sheet") that
  carries the media query of the system setting, so the page follows the
  system even without this script. The script is loaded in the head, without
  defer, right after that block: it runs before the page is painted and
  rewrites the media query of the block when the reader has chosen a theme.
  The choice is kept in localStorage. Choosing the theme that the system
  already asks for clears it, so the page goes back to following the system.
*/
(function () {
  var KEY = "dllms-as-judges:theme";
  var SYSTEM_DARK = "(prefers-color-scheme: dark)";
  // --page of neutral.css and of dark.css, for the browser bar on phones.
  var LIGHT_PAGE = "#ffffff";
  var DARK_PAGE = "#141414";
  var sheet = document.getElementById("dark-sheet");
  if (!sheet || !window.matchMedia) {
    return;
  }
  var system = window.matchMedia(SYSTEM_DARK);

  function chosen() {
    try {
      var value = window.localStorage.getItem(KEY);
      return value === "light" || value === "dark" ? value : null;
    } catch (error) {
      return null;
    }
  }

  function remember(value) {
    try {
      if (value) {
        window.localStorage.setItem(KEY, value);
      } else {
        window.localStorage.removeItem(KEY);
      }
    } catch (error) {
      // Private windows may refuse: the choice then lasts for this visit.
    }
  }

  var visit = chosen();

  function shown() {
    return visit || (system.matches ? "dark" : "light");
  }

  // The dark sheet never applies to print.
  function apply() {
    if (visit === "dark") {
      sheet.media = "screen";
    } else if (visit === "light") {
      sheet.media = "not all";
    } else {
      sheet.media = "screen and " + SYSTEM_DARK;
    }
    var dark = shown() === "dark";
    document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
    var metas = document.querySelectorAll('meta[name="theme-color"]');
    // Each meta holds the colour of one system setting (data-system). With
    // a chosen theme both carry the colour of that theme.
    for (var i = 0; i < metas.length; i += 1) {
      metas[i].setAttribute("content", visit ? (dark ? DARK_PAGE : LIGHT_PAGE) : metas[i].getAttribute("data-system"));
    }
    var button = document.getElementById("theme-toggle");
    if (button) {
      var label = dark ? "Switch to the light theme" : "Switch to the dark theme";
      button.setAttribute("aria-label", label);
      button.setAttribute("title", label);
    }
  }

  apply();

  function ready() {
    var button = document.getElementById("theme-toggle");
    if (!button) {
      return;
    }
    button.hidden = false;
    apply();
    button.addEventListener("click", function () {
      var next = shown() === "dark" ? "light" : "dark";
      var asSystem = (system.matches ? "dark" : "light") === next;
      visit = asSystem ? null : next;
      remember(visit);
      apply();
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", ready);
  } else {
    ready();
  }

  // The system setting may change while the page is open.
  var onSystem = function () {
    apply();
  };
  if (system.addEventListener) {
    system.addEventListener("change", onSystem);
  } else if (system.addListener) {
    system.addListener(onSystem);
  }
})();
