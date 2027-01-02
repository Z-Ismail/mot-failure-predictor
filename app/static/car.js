// A car's dial. The needle is the chance of failing, the mileage counter is the control,
// and a warning light is a part that is likely to fail.
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
const percent = (chance) => (chance < 0.005 ? "under 1%" : `${Math.round(chance * 100)}%`);
const title = (word) => word[0].toUpperCase() + word.slice(1);
const still = matchMedia("(prefers-reduced-motion: reduce)");
const LIT = 0.095; // shown as 10%

const DOT = (x, y) => `<circle class="dot" cx="${x}" cy="${y}" r="1.900"/>`;
const PARTS = {
  brakes: { icon: `<circle cx="24" cy="24" r="13"/><path d="M8.500 11a20 20 0 0 0 0 26M39.500 11a20 20 0 0 1 0 26M24 16.500v9"/>${DOT(24, 31)}`, check: "listen for grinding, and check the pedal feels firm and the handbrake holds." },
  tyres: { icon: `<path d="M16 39C7 31 7 17 14.500 8M32 39c9-8 9-22 1.500-31M14 39h20M17 39v4M21.700 39v4M26.300 39v4M31 39v4M24 14v12"/>${DOT(24, 32)}`, check: "measure the tread. 1.6 mm is the legal minimum. Look for cuts and bulges." },
  suspension: { icon: `<path d="M24 3v6M15 9h18M15 14l18 4.500M15 21l18 4.500M15 28l18 4.500M33 18.500L15 21M33 25.500L15 28M15 9v5M33 32.500V37M15 37h18M24 37v3"/><circle cx="24" cy="43" r="2.800"/>`, check: "listen for knocks over bumps, and look for a corner that sits low." },
  steering: { icon: `<circle cx="20" cy="24" r="15"/><circle cx="20" cy="24" r="4"/><path d="M5.500 21h10.800M23.700 21h10.800M20 28v11M43 13v14"/>${DOT(43, 33.5)}`, check: "check it doesn’t pull to one side, knock, or feel loose." },
  lights: { icon: `<path d="M26 9c11 0 17 7 17 15s-6 15-17 15c-4-9-4-21 0-30zM17 12L5 15M16 20L4 23M16 28L4 31M17 36L5 39"/>`, check: "turn on every light and walk round the car. Don’t forget the number plate." },
  body: { icon: `<path d="M17 6c4-2 10-2 14 0 2 5 2.500 9 2.500 13v17c0 3-2 6-4 6h-11c-2 0-4-3-4-6V19c0-4 .5-8 2.500-13zM17.500 18c4-2 9-2 13 0M18 35c4 1.500 8 1.500 12 0M14.500 20L4 28M33.500 20L44 28"/>`, check: "look underneath for rust, and check every door opens and shuts." },
  emissions: { icon: `<path d="M12 17h6l3-3h10l4 5h4v5h3v-4h3v16h-3v-4h-3v4l-4 3H20l-5-5h-3zM12 20H7M5 15v14M22 14V9M17 9h11"/>`, check: "look for smoke, and get an engine warning light looked at first." },
  visibility: { icon: `<path d="M4 17C15 8 33 8 44 17l-5 21c-10-4-20-4-30 0zM24 35L14 19M12 24c3-3 7-4.500 11-4.500"/>`, check: "clean the windscreen, look for chips, and test the wipers and washers." },
};

/* The dial, from 0 at the lower left round to 100 at the lower right. */
const angle = (value) => -130 + value * 2.6;
const at = (value, radius) => {
  const turn = (angle(value) * Math.PI) / 180;
  return [400 + Math.sin(turn) * radius, 400 - Math.cos(turn) * radius].map((n) => n.toFixed(1));
};
function drawFace() {
  let marks = "";
  for (let value = 0; value <= 100; value += 2) {
    const big = value % 10 === 0;
    marks += `<path d="M${at(value, 376)}L${at(value, big ? 332 : 354)}" stroke="#f2f0ea" stroke-width="${big ? 8 : 3}"/>`;
    if (big) marks += `<text class="numeral" x="${at(value, 282)[0]}" y="${at(value, 282)[1]}">${value}</text>`;
  }
  const hand = `<path class="hand" d="M393 470L395.500 60L400 50L404.500 60L407 470Z"`;
  $("face").innerHTML = `<circle cx="400" cy="400" r="397" fill="#131314" stroke="#3a3a3c" stroke-width="3"/>${marks}
    <text class="print" x="400" y="506">% chance of failing</text><text class="print" x="400" y="662">miles, drag to change</text>
    <g transform="translate(5 9)" opacity=".5">${hand} fill="#000"/></g>${hand} fill="#f0441f"/>
    <circle cx="400" cy="400" r="44" fill="#1f1f21" stroke="#050505" stroke-width="2"/>`;
}
drawFace();
const hands = document.querySelectorAll(".hand");
const point = (value) => hands.forEach((hand) => hand.setAttribute("transform", `rotate(${angle(value).toFixed(2)} 400 400)`));

/* The mileage counter. A wheel turns only while the one to its right goes from 9 to 0. */
const reels = Array.from({ length: 6 }, () => {
  const strip = el("div", {}, ...[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0].map((n) => el("span", { textContent: n })));
  $("counter").insertBefore(el("div", { className: "reel", ariaHidden: "true" }, strip), $("roll"));
  return strip;
});
function count(miles) {
  reels.forEach((strip, i) => {
    const place = 10 ** (5 - i), turns = miles / place, whole = Math.floor(turns), part = turns - whole;
    const shown = (whole % 10) + (place === 1 ? part : Math.max(0, (part - 1 + 1 / place) * place));
    strip.style.transform = `translateY(${(-shown * 100) / 11}%)`;
  });
}

const lamps = Object.fromEntries(Object.entries(PARTS).map(([area, { icon }]) => {
  const words = el("span"), lamp = el("button", { type: "button", title: title(area), onclick: () => { picked = area; tell(); } });
  lamp.innerHTML = `<svg viewBox="0 0 48 48" aria-hidden="true">${icon}</svg>`;
  lamp.append(words);
  $("lamps").append(el("li", {}, lamp));
  return [area, { lamp, words }];
}));

let cars, answer, picked = null, thenTyped = false;
let needle = 0, goal = 0, shownMiles = 84000, started = null, before = performance.now();

/* Like turning the key: every light comes on, the needle goes right round and back, then it settles. */
const smooth = (t) => t * t * (3 - 2 * t);
function start() { started = performance.now() + 200; }
function settle() {
  started = -1;
  document.body.classList.remove("starting");
}
function draw(now) {
  const gap = Math.min(0.05, (now - before) / 1000);
  before = now;
  if (started > 0) {
    const t = (now - started) / 1000;
    if (still.matches || t > 2.3) settle();
    else needle = t < 0.35 ? 0 : t < 1.15 ? 100 * smooth((t - 0.35) / 0.8) : t < 1.35 ? 100 : t < 2.05 ? 100 * (1 - smooth((t - 1.35) / 0.7)) : 0;
  }
  if (started === -1) needle = still.matches || Math.abs(goal - needle) < 0.05 ? goal : needle + (goal - needle) * (1 - Math.exp(-gap * 4.5));
  const miles = Number($("miles").value) || 0;
  shownMiles = still.matches || Math.abs(miles - shownMiles) < 2 ? miles : shownMiles + (miles - shownMiles) * (1 - Math.exp(-gap * 7));
  point(needle);
  count(shownMiles);
  requestAnimationFrame(draw);
}

const options = (select, pairs, chosen) => {
  select.replaceChildren(...pairs.map(([value, text]) => el("option", { value, textContent: text })));
  if (chosen && pairs.some(([value]) => String(value) === String(chosen))) select.value = chosen;
};
const showModels = (chosen) => options($("model"), cars.find((c) => c.make === $("make").value).models, chosen);
const ticked = (box) => [...$(box).querySelectorAll(":checked")].map((input) => input.value);
const listed = (words) => (words.length > 2 ? `${words.length} parts` : words.join(" and "));

function question() {
  const result = $("result").value;
  const value = (id) => Number($(id).value);
  return {
    make: $("make").value, model: $("model").value, age_years: value("age"), miles: value("miles"),
    fuel: $("fuel").value, engine_cc: value("cc") || null, postcode_area: $("postcode").value, test_date: $("date").value,
    last: result ? { result, months_ago: value("ago"), miles: $("then").value === "" ? null : value("then"), faults: result === "P" ? [] : ticked("faults"), warnings: ticked("warnings") } : null,
    earlier: result && $("earlier").checked ? { tests: value("tests"), fails: value("fails"), failed_latest: $("latest").checked, faults: value("old-faults"), warnings: value("old-warnings") } : null,
  };
}

/* Shows only the questions that apply, and says what the last MOT was. */
function tidy() {
  const result = $("result").value, failed = result === "F" || result === "PRS";
  $("faults-box").hidden = !failed;
  $("warnings-box").hidden = !result;
  for (const node of document.querySelectorAll(".last")) node.hidden = !result;
  $("earlier-box").hidden = !$("earlier").checked;
  const tests = Number($("tests").value), fails = Number($("fails").value);
  $("fails").max = tests;
  $("latest-box").hidden = !(fails > 0 && fails < tests);
  if (!thenTyped) $("then").value = Math.max(0, Number($("miles").value) - 1000 * (Number($("ago").value) || 0));
  const faults = ticked("faults"), warnings = ticked("warnings");
  const how = failed ? `failed${faults.length ? ` on ${listed(faults)}` : ""}` : result ? `passed${warnings.length ? `, warned on ${listed(warnings)}` : ""}` : "not known";
  $("last-button").textContent = `Last MOT: ${how}`;
}

/* While the counter is being dragged, one question is asked at a time and the newest one wins. */
let asking = false, again = false;
async function ask() {
  if (asking) return void (again = true);
  const broken = [...$("form").elements].find((field) => field.willValidate && !field.closest("[hidden]") && !field.checkValidity());
  if (broken) return problem(`${broken.labels?.[0]?.firstChild.textContent.trim() ?? "One answer"}: ${broken.validationMessage}`);
  asking = true;
  try {
    const response = await fetch("/api/check", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(question()) });
    if (!response.ok) throw new Error(String(response.status));
    show(await response.json());
    problem("");
  } catch {
    problem("That didn’t work. Reload the page and try again.");
  }
  asking = false;
  if (again) {
    again = false;
    ask();
  }
}

function problem(text) {
  $("error").textContent = text;
  $("error").hidden = !text;
  for (const id of ["risk", "words", "why-button", "lamps", "tip"]) $(id).hidden = Boolean(text);
  if (text) goal = 0;
}

function show(got) {
  answer = got;
  const { risk, average, faults, reasons } = got;
  goal = risk * 100;
  $("risk").textContent = percent(risk);
  $("words").textContent = `chance of failing.${average === null ? "" : ` The average for its age and mileage is ${percent(average)}.`}`;
  for (const { area, chance } of faults) {
    const { lamp, words } = lamps[area];
    lamp.className = chance >= LIT ? "on" : "";
    lamp.disabled = chance < LIT;
    lamp.ariaLabel = `${title(area)}, ${percent(chance)}`;
    words.replaceChildren(el("i", { textContent: title(area) }), percent(chance));
  }
  $("reasons").replaceChildren(...reasons.filter((r) => Math.abs(r.change) >= 0.005).map(({ name, change }) =>
    el("div", { className: "reason" }, el("span", { textContent: name.replace("'", "’") }), el("b", { textContent: `${change > 0 ? "+" : "−"}${Math.round(Math.abs(change) * 100)}` }))));
  tell();
}
function tell() {
  const lit = answer.faults.filter((f) => f.chance >= LIT).map((f) => f.area);
  const area = lit.includes(picked) ? picked : lit[0];
  $("tip").textContent = area ? `${title(area)}: ${PARTS[area].check}` : "No warning lights.";
}

let timer;
function changed(event) {
  const id = event.target.id;
  if (id === "make") showModels();
  if (id === "make" || id === "model") {
    // The engine size belonged to the last car, so it's cleared rather than guessed.
    $("cc").value = "";
    if ($("make").value === "TESLA" || $("make").value === "POLESTAR") $("fuel").value = "Electric";
    else if ($("fuel").value === "Electric") $("fuel").value = "Petrol";
  }
  if (id === "roll") $("miles").value = $("roll").value;
  if (id === "miles") $("roll").value = $("miles").value;
  if (id === "then") thenTyped = $("then").value !== "";
  tidy();
  if (id === "roll") return ask();
  clearTimeout(timer);
  timer = setTimeout(ask, 150);
}

function open(from) {
  const box = $("details");
  box.showModal();
  box.scrollTop = from ? $(from).offsetTop - 16 : 0;
}

async function begin() {
  const response = await fetch("/api/options");
  if (!response.ok) throw new Error(String(response.status));
  const all = await response.json();
  cars = all.cars;
  options($("make"), cars.map((c) => [c.make, c.name]), "VAUXHALL");
  showModels("CORSA");
  options($("age"), Array.from({ length: 23 }, (_, i) => [i + 3, `${i + 3} years old`]), 11);
  options($("fuel"), all.fuels.map((f) => [f, f]), "Petrol");
  options($("postcode"), all.postcodes.map((p) => [p, p]), "B");
  const now = new Date();
  $("date").value = [now.getFullYear(), now.getMonth() + 1, now.getDate()].map((n) => String(n).padStart(2, "0")).join("-");
  for (const [box, first] of [["faults", "brakes"], ["warnings", "tyres"]]) {
    $(box).replaceChildren(...all.areas.map((a) => el("label", { className: "check" }, el("input", { type: "checkbox", value: a, checked: a === first }), title(a))));
  }
  for (const id of ["make", "model", "age", "roll", "form"]) $(id).addEventListener("input", changed);
  $("last-button").onclick = () => open();
  $("more-button").onclick = () => open("more");
  $("why-button").onclick = () => $("why").showModal();
  for (const box of [$("details"), $("why")]) box.addEventListener("click", (event) => event.target === box && box.close());
  tidy();
  await ask();
  start();
}
requestAnimationFrame(draw);
begin().catch(() => {
  problem("The page couldn’t load its data. Try reloading.");
  settle();
});
