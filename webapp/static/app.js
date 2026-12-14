// Click a column header to sort; numbers sort by their raw value (data-sort).
document.querySelectorAll("table.sortable").forEach((table) => {
  table.querySelectorAll("th").forEach((th, i) => {
    th.addEventListener("click", () => {
      const asc = !th.classList.contains("asc");
      table.querySelectorAll("th").forEach((h) => h.classList.remove("asc", "desc"));
      th.classList.add(asc ? "asc" : "desc");
      const body = table.tBodies[0];
      const key = (row) => {
        const td = row.children[i];
        const n = td.dataset.sort;
        return n !== undefined ? parseFloat(n) : td.textContent.trim().toLowerCase();
      };
      [...body.rows]
        .sort((a, b) => {
          const x = key(a), y = key(b);
          return (x > y ? 1 : x < y ? -1 : 0) * (asc ? 1 : -1);
        })
        .forEach((r) => body.appendChild(r));
    });
  });
});

// "Refresh data" starts a background fetch of the calendar and news.
const btn = document.getElementById("refresh");
if (btn) {
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    btn.textContent = "Refreshing…";
    await fetch("/api/refresh", { method: "POST" });
    const poll = setInterval(async () => {
      const s = await (await fetch("/api/status")).json();
      if (!s.refresh.running) { clearInterval(poll); location.reload(); }
    }, 3000);
  });
}
