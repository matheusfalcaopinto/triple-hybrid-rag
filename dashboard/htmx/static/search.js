(function () {
  function isSearchResultsErrorSwap(event) {
    var detail = event.detail || {};
    var xhr = detail.xhr;
    var target = detail.target;

    if (!xhr || !target || target.id !== "results") {
      return false;
    }
    if (xhr.status < 400 || xhr.status >= 600) {
      return false;
    }

    var rawPath = detail.requestConfig && detail.requestConfig.path;
    var responseUrl = xhr.responseURL || rawPath || "";
    var url;
    try {
      url = new URL(responseUrl, window.location.href);
    } catch (_error) {
      return false;
    }

    return url.origin === window.location.origin && url.pathname === "/htmx/search";
  }

  document.addEventListener("htmx:beforeSwap", function (event) {
    if (!isSearchResultsErrorSwap(event)) {
      return;
    }
    event.detail.shouldSwap = true;
  });
})();
