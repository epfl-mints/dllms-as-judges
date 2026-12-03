(function () {
  var menu = document.querySelector("details.more");
  if (!menu) {
    return;
  }
  document.addEventListener("click", function (event) {
    if (menu.open && !menu.contains(event.target)) {
      menu.open = false;
    }
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && menu.open) {
      menu.open = false;
      menu.querySelector("summary").focus();
    }
  });
  menu.addEventListener("focusout", function (event) {
    if (menu.open && event.relatedTarget && !menu.contains(event.relatedTarget)) {
      menu.open = false;
    }
  });

  // With a mouse the menu opens on hover, as on Nerfies, and closes a moment
  // after the pointer leaves. A click on the summary then keeps it open.
  // Touch and keyboard still open and close it with a tap or Enter.
  var hovered = false;
  var timer = null;
  menu.addEventListener("pointerenter", function (event) {
    if (event.pointerType !== "mouse") {
      return;
    }
    clearTimeout(timer);
    hovered = true;
    menu.open = true;
  });
  menu.addEventListener("pointerleave", function (event) {
    if (event.pointerType !== "mouse") {
      return;
    }
    timer = setTimeout(function () {
      hovered = false;
      menu.open = false;
    }, 150);
  });
  menu.querySelector("summary").addEventListener("click", function (event) {
    if (hovered) {
      event.preventDefault();
    }
  });

  // The open list is painted with the board texture of the page. Its tiles
  // start where the page's tiles start, so the list shows only its titles.
  var sheet = menu.querySelector(".more-menu");
  function alignBoard() {
    if (!menu.open || !sheet) {
      return;
    }
    var box = sheet.getBoundingClientRect();
    var x = -(box.left + window.scrollX);
    var y = -(box.top + window.scrollY);
    sheet.style.backgroundPosition = x + "px " + y + "px";
  }
  menu.addEventListener("toggle", alignBoard);
  window.addEventListener("resize", alignBoard);
})();

(function () {
  var button = document.getElementById("copy-bibtex");
  var source = document.getElementById("bibtex-text");
  var status = document.getElementById("copy-status");
  if (!button || !source || !status) {
    return;
  }
  if (!navigator.clipboard || !navigator.clipboard.writeText) {
    return;
  }

  var timer = null;
  button.hidden = false;

  function show(message) {
    button.textContent = message;
    status.textContent = message === "Copy" ? "" : message;
    window.clearTimeout(timer);
    timer = window.setTimeout(function () {
      button.textContent = "Copy";
      status.textContent = "";
    }, 2000);
  }

  button.addEventListener("click", function () {
    navigator.clipboard.writeText(source.textContent).then(
      function () {
        show("Copied");
      },
      function () {
        show("Copy failed");
      }
    );
  });
})();
