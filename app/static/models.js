const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const percent = (share) => `${Math.round(share * 100)}%`;
const SHOWN = 25, WIDEST = 72; // the longest bar, as a percentage of its column

let data, latest = 0;

async function get(url) {
  const response = await fetch(url);
  if (!response.ok) throw Object.assign(new Error(url), { status: response.status });
  return response.json();
}

function draw() {
  const words = $("find").value.toLowerCase().split(",").map((w) => w.trim()).filter(Boolean);
  const found = words.length
    ? data.models.filter((m) => words.some((w) => m.name.toLowerCase().includes(w)))
    : [...data.models].sort((a, b) => b.tests - a.tests).slice(0, SHOWN).sort((a, b) => b.rate - a.rate);
  $("lead").textContent = !found.length
    ? "No model by that name has enough tests at this age and mileage."
    : `${words.length ? `Models that match: ${found.length}.` : `The ${found.length} most tested models.`} On average, ${percent(data.average)} of cars this age and mileage fail. That’s the dashed line.`;
  $("results").hidden = !found.length;
  if (!found.length) return;
  const scale = WIDEST / Math.max(data.average, ...found.map((m) => m.rate));
  const most = Math.max(...found.flatMap((m) => m.faults));
  $("head").replaceChildren(...["Car", "Share that failed", ...data.areas.map((a) => a[0].toUpperCase() + a.slice(1))].map((text, i) => el("th", { scope: "col", textContent: text, className: i === 1 ? "rate" : "" })));
  $("rows").replaceChildren(...found.map((m) => {
    const bar = el("i", { className: m.rate > data.average ? "" : "under" });
    bar.style.width = `${m.rate * scale}%`;
    const line = el("s");
    line.style.left = `${data.average * scale}%`;
    line.ariaHidden = "true";
    return el("tr", {}, el("th", { scope: "row", textContent: m.name }),
      el("td", { className: "rate", title: `${m.tests.toLocaleString("en-GB")} tests` }, el("div", { className: "bar" }, bar, line, el("b", { textContent: percent(m.rate) }))),
      ...m.faults.map((share) => {
        const cell = el("td", { textContent: percent(share) });
        cell.style.background = `rgb(240 68 31 / ${(0.55 * share / most).toFixed(2)})`;
        return cell;
      }));
  }));
}

async function load() {
  const mine = ++latest;
  $("error").hidden = true;
  try {
    const got = await get(`/api/models?age=${$("age").value}&miles=${$("miles").value}`);
    if (mine !== latest) return;
    data = got;
    draw();
  } catch (error) {
    if (mine !== latest) return;
    $("results").hidden = true;
    $("lead").textContent = "";
    $("error").textContent = error.status === 404 ? "No model has enough tests at this age and mileage." : "That didn’t work. Reload the page and try again.";
    $("error").hidden = false;
  }
}

const pick = (select, names) => {
  select.replaceChildren(...names.map((text, value) => el("option", { value, textContent: text })));
  select.value = 2;
  select.addEventListener("change", load);
};
get("/api/options").then(({ ages, miles }) => {
  pick($("age"), ages.map(([low, high]) => `${low} to ${high} years`));
  pick($("miles"), miles.map(([low, high]) => `${low},000 to ${high},000`.replace(/^0,000/, "0")));
  $("find").addEventListener("input", () => data && draw());
  $("form").addEventListener("submit", (event) => event.preventDefault());
  return load();
}).catch(() => {
  $("error").textContent = "The page couldn’t load its data. Try reloading.";
  $("error").hidden = false;
});
