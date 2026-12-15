(() => {
  const key = "lumi.theme";
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  const favicon = document.querySelector('link[rel="icon"]');
  const themeColor = document.querySelector('meta[name="theme-color"]');
  let preference;
  try { preference = localStorage.getItem(key); } catch {}

  function apply() {
    const theme = ["light", "dark"].includes(preference)
      ? preference : (system.matches ? "dark" : "light");
    document.documentElement.dataset.theme = theme;
    favicon.setAttribute("href", favicon.dataset[theme]);
    themeColor.content = theme === "dark" ? "#161719" : "#ffffff";
    document.getElementById("theme-toggle")?.setAttribute("aria-pressed", String(theme === "dark"));
  }

  apply();
  system.addEventListener("change", apply);
  window.addEventListener("storage", event => {
    if (event.key === key || event.key === null) {
      preference = event.newValue;
      apply();
    }
  });
  document.addEventListener("DOMContentLoaded", () => {
    apply();
    document.getElementById("theme-toggle").addEventListener("click", () => {
      preference = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      try { localStorage.setItem(key, preference); } catch {}
      apply();
    });
  });
})();
