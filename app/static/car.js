const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const svg = (tag, attributes) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  return node;
};
const percent = (chance) => (chance < 0.005 ? "under 1%" : `${Math.round(chance * 100)}%`);
const number = (n) => n.toLocaleString("en-GB");
const title = (word) => word[0].toUpperCase() + word.slice(1);

// Where each area sits on the drawing: its shape, its numbered mark, the line between them,
// and the centre and size of the ring drawn round the likeliest one.
const disc = (x, y, r) => `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`;
const PARTS = {
  brakes: { shape: disc(150, 222, 17) + disc(492, 222, 17), mark: [150, 296], line: "M150 232V278", ring: [150, 222, 26], check: "Listen for grinding, and check the pedal feels firm and the handbrake holds." },
  tyres: { shape: disc(492, 222, 40) + disc(492, 222, 27) + disc(150, 222, 40) + disc(150, 222, 27), mark: [492, 296], line: "M492 256V278", ring: [492, 222, 46], check: "Measure the tread. 1.6 mm is the legal minimum. Look for cuts and bulges." },
  suspension: { shape: "M140 138H160L140 146L160 154L140 162L160 170H140", mark: [122, 84], line: "M129 101L146 136", ring: [150, 154, 26], check: "Listen for knocks over bumps, and look for a corner that sits low." },
  steering: { shape: "M248 98C256 94 266 106 268 120C269 128 262 130 256 122C249 113 244 102 248 98Z", mark: [300, 28], line: "M291 44L262 100", ring: [258, 111, 26], check: "Check it doesn’t pull to one side, knock, or feel loose." },
  lights: { shape: "M50 166C64 152 86 146 108 142L100 163C82 171 64 174 47 174ZM570 139L588 149L592 178L575 172Z", mark: [40, 112], line: "M50 128L68 152", ring: [76, 158, 40], check: "Turn on every light and walk round the car. Don’t forget the number plate." },
  body: { shape: "M214 200H436V214H214Z", mark: [322, 296], line: "M322 214V278", ring: [326, 207, 60], check: "Look underneath for rust, and check every door opens and shuts." },
  emissions: { shape: "M528 230H574V244H528ZM574 234H602V240H574Z", mark: [606, 296], line: "M601 279L590 242", ring: [570, 237, 40], check: "Look for smoke, and get an engine warning light looked at first." },
  visibility: { shape: "M180 127L251 77L263 84L208 128Z", mark: [204, 46], line: "M209 64L222 98", ring: [222, 104, 40], check: "Clean the windscreen, look for chips, and test the wipers and washers." },
};
const LISTED = 4;

const ODDS = [[4, "1 in 25"], [5, "1 in 20"], [7, "1 in 15"], [10, "1 in 10"], [12.5, "1 in 8"], [16.7, "1 in 6"], [20, "1 in 5"], [25, "1 in 4"], [33.3, "1 in 3"], [40, "2 in 5"], [50, "half"], [60, "3 in 5"], [66.7, "2 in 3"], [75, "3 in 4"], [80, "4 in 5"], [90, "9 in 10"]];
function verdict(risk) {
  if (risk < 0.03) return "Very few like this fail";
  if (risk > 0.95) return "Nearly all like this fail";
  const near = ODDS.reduce((a, b) => (Math.abs(b[0] - risk * 100) < Math.abs(a[0] - risk * 100) ? b : a));
  return `About ${near[1]} like this fail`;
}

let cars, ticked = new Set(), thenTyped = false, asking = null, timer;

const options = (select, pairs, chosen) => {
  select.replaceChildren(...pairs.map(([value, text]) => el("option", { value, textContent: text })));
  if (chosen && pairs.some(([value]) => value === chosen)) select.value = chosen;
};
const showModels = (chosen) => options($("model"), cars.find((c) => c.make === $("make").value).models, chosen);
const chosen = (box) => [...$(box).querySelectorAll(":checked")].map((input) => input.value);
const miles = () => Math.min(400000, Number($("miles").value.replace(/\D/g, "")) || 0);
const setMiles = (n) => { $("miles").value = String(Math.max(0, Math.min(400000, n))).padStart(6, "0"); };

function question() {
  const result = $("result").value;
  const value = (id) => Number($(id).value);
  return {
    make: $("make").value, model: $("model").value, age_years: value("age"), miles: miles(),
    fuel: $("fuel").value, engine_cc: value("cc") || null, postcode_area: $("postcode").value, test_date: $("date").value,
    last: result ? { result, months_ago: value("ago"), miles: $("then").value === "" ? null : value("then"), faults: result === "P" ? [] : chosen("faults"), warnings: chosen("warnings") } : null,
    earlier: result && $("earlier").checked ? { tests: value("tests"), fails: value("fails"), failed_latest: $("latest").checked, faults: value("old-faults"), warnings: value("old-warnings") } : null,
  };
}

function tidy() {
  const result = $("result").value;
  $("faults-box").hidden = result !== "F" && result !== "PRS";
  $("warnings-box").hidden = !result;
  for (const node of document.querySelectorAll(".last")) node.hidden = !result;
  $("earlier-box").hidden = !$("earlier").checked;
  const tests = Number($("tests").value), fails = Number($("fails").value);
  $("fails").max = tests;
  $("latest-box").hidden = !(fails > 0 && fails < tests);
  if (!thenTyped) $("then").value = Math.max(0, miles() - 1000 * (Number($("ago").value) || 0));
  const day = $("date").value && new Date(`${$("date").value}T12:00`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
  const engine = Number($("cc").value) ? `Engine ${number(Number($("cc").value))} cc.` : "Engine size not given.";
  const ago = Number($("ago").value), then = $("then").value;
  const last = result ? ` Last MOT ${ago} ${ago === 1 ? "month" : "months"} ago${then === "" ? "" : ` at ${number(Number(then))} miles`}.` : "";
  $("summary").textContent = `${engine} Tested in postcode area ${$("postcode").value} on ${day || "a date you pick"}.${last}`;
}

function problem(text) {
  $("error").textContent = text;
  $("error").hidden = !text;
  $("answer").hidden = Boolean(text);
}

async function ask() {
  asking?.abort();
  const broken = [...$("form").elements].find((field) => field.willValidate && !field.closest("[hidden]") && !field.checkValidity());
  if (broken) {
    return problem(`${broken.labels?.[0]?.textContent ?? "One answer"}: ${broken.validationMessage}`);
  }
  const mine = (asking = new AbortController());
  $("answer").setAttribute("aria-busy", "true");
  try {
    const response = await fetch("/api/check", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(question()), signal: mine.signal });
    if (!response.ok) throw new Error(String(response.status));
    show(await response.json());
    problem("");
  } catch (error) {
    if (error.name === "AbortError") return;
    problem("That didn’t work. Reload the page and try again.");
  }
  if (asking === mine) $("answer").removeAttribute("aria-busy");
}

function show({ risk, average, faults, reasons }) {
  $("verdict").textContent = verdict(risk);
  $("risk").textContent = `${percent(risk)} chance of failing`;
  $("average").textContent = average === null ? "" : ` For all cars of about its age and mileage, it’s ${percent(average)}.`;
  $("tick").style.display = $("key").style.display = average === null ? "none" : "";
  $("tick").setAttribute("transform", `translate(${10 + 380 * (average ?? 0)})`);
  $("cross").setAttribute("transform", `translate(${10 + 380 * risk})`);
  $("scale").setAttribute("aria-label", `This car ${percent(risk)}${average === null ? "" : `, average ${percent(average)}`}`);

  $("car").setAttribute("aria-label", `A hatchback seen from the side, numbered from the likeliest fault: ${faults.map((f) => f.area).join(", ")}`);
  $("parts").replaceChildren(); $("marks").replaceChildren();
  faults.forEach(({ area, chance }, i) => {
    const part = PARTS[area], top = i < LISTED, line = area === "suspension", [x, y] = part.mark;
    const colour = top ? "#b3210a" : "#1c1b17";
    $("parts").append(svg("path", {
      d: part.shape, "fill-rule": "evenodd", fill: line ? "none" : "#d22a0c", "fill-opacity": Math.min(1, chance / 0.2).toFixed(2),
      stroke: area === "tyres" ? "none" : line ? colour : "#1c1b17", "stroke-width": line ? 4 : 1.6, "stroke-linejoin": "round", "stroke-linecap": "round",
    }));
    const text = svg("text", { x, y: y + 8, "text-anchor": "middle", "font-size": 24, "font-weight": 700, fill: top ? "#fff" : "#1c1b17" });
    text.textContent = i + 1;
    $("marks").append(svg("path", { d: part.line, stroke: colour, "stroke-width": 1.8, fill: "none" }), svg("circle", { cx: x, cy: y, r: 18, fill: top ? "#b3210a" : "#fbe88c", stroke: colour, "stroke-width": 2 }), text);
  });
  const [x, y, r] = PARTS[faults[0].area].ring, h = r * 0.72;
  $("marks").append(svg("path", { d: `M${x - r} ${y + 4}C${x - r} ${y - h * 1.3} ${x + r * 1.05} ${y - h * 1.25} ${x + r} ${y}C${x + r * 0.95} ${y + h * 1.35} ${x - r * 1.1} ${y + h * 1.3} ${x - r * 0.96} ${y - 8}`, fill: "none", stroke: "#b3210a", "stroke-width": 3.5, "stroke-linecap": "round" }));

  $("jobs").replaceChildren(...faults.slice(0, LISTED).map(({ area, chance }, i) => {
    const box = el("input", { type: "checkbox", checked: ticked.has(area), onchange: () => (box.checked ? ticked.add(area) : ticked.delete(area)) });
    return el("label", { className: "job" }, box, el("span", {}, el("b", { textContent: `${i + 1}. ${title(area)}` }), PARTS[area].check), el("b", { textContent: percent(chance) }));
  }));
  $("rest").textContent = faults.slice(LISTED).map((f) => `${f.area} ${percent(f.chance)}`).join(", ");
  $("why").replaceChildren(...reasons.filter((r) => Math.abs(r.change) >= 0.005).map(({ name, change }) => {
    const points = Math.round(Math.abs(change) * 100);
    return el("div", { className: "why" }, el("span", { textContent: name.replace("'", "’") }), el("b", { textContent: `${change > 0 ? "+" : "−"}${points}` }));
  }));
}

function changed(event) {
  const id = event?.target.id;
  if (id === "make") showModels();
  if (id === "make" || id === "model") {
    // The engine size belonged to the last car, so it's cleared rather than guessed.
    $("cc").value = "";
    if ($("make").value === "TESLA" || $("make").value === "POLESTAR") $("fuel").value = "Electric";
    else if ($("fuel").value === "Electric") $("fuel").value = "Petrol";
  }
  if (id === "then") thenTyped = $("then").value !== "";
  tidy();
  clearTimeout(timer);
  timer = setTimeout(ask, 200);
}

async function start() {
  const response = await fetch("/api/options");
  if (!response.ok) throw new Error(String(response.status));
  const all = await response.json();
  cars = all.cars;
  options($("make"), cars.map((c) => [c.make, c.name]), "VAUXHALL");
  showModels("CORSA");
  options($("fuel"), all.fuels.map((f) => [f, f]), "Petrol");
  options($("postcode"), all.postcodes.map((p) => [p, p]), "B");
  const now = new Date();
  $("date").value = [now.getFullYear(), now.getMonth() + 1, now.getDate()].map((n) => String(n).padStart(2, "0")).join("-");
  for (const [box, first] of [["faults", "brakes"], ["warnings", "tyres"]]) {
    $(box).replaceChildren(...all.areas.map((a) => el("label", {}, el("input", { type: "checkbox", value: a, checked: a === first }), title(a))));
  }
  $("form").addEventListener("input", changed);
  $("form").addEventListener("submit", (event) => event.preventDefault());
  $("less").addEventListener("click", () => { setMiles(miles() - 1000); changed(); });
  $("more").addEventListener("click", () => { setMiles(miles() + 1000); changed(); });
  $("miles").addEventListener("focus", () => $("miles").select());
  $("miles").addEventListener("blur", () => setMiles(miles()));
  tidy();
  await ask();
}
start().catch(() => problem("The page couldn’t load its data. Try reloading."));
