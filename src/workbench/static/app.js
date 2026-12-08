"use strict";

const el = id => document.getElementById(id);
const example = {kind: "example", name: "NACA 0012", code: "0012"};
let queue = [example];
let starterExample = true;
let revision = 0;
let report = null;
let mode = "files";
let reading = 0;
let running = false;

function buttonState() {
  el("predict").disabled = running || reading > 0;
  el("plot-sweep").disabled = el("predict").disabled;
}

function invalidate() {
  revision++;
  report = null;
  el("rows").replaceChildren();
  el("export").disabled = true;
  el("profile-select").replaceChildren(new Option("Choose an airfoil", ""));
  el("profile-select").disabled = true;
  el("result-count").textContent = "Run a prediction to populate this table.";
  el("feedback").textContent = "";
  drawProfile();
  drawPolars();
}

function renderQueue() {
  el("queue-count").textContent = `(${queue.length})`;
  el("queue").replaceChildren(...queue.map((section, i) => {
    const row = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = section.name;
    const remove = document.createElement("button");
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Remove ${section.name}`);
    remove.onclick = () => {
      queue.splice(i, 1);
      starterExample = false;
      renderQueue();
      invalidate();
    };
    row.append(name, remove);
    return row;
  }));
}

function enqueue(sections) {
  const previous = starterExample ? [] : queue;
  if (previous.length + sections.length > 64) throw Error("Choose at most 64 airfoils per batch.");
  queue = [...previous, ...sections];
  starterExample = false;
  renderQueue();
  invalidate();
}

document.querySelectorAll("[data-mode]").forEach(button => {
  button.onclick = () => {
    mode = button.dataset.mode;
    document.querySelectorAll("[data-mode]").forEach(tab => {
      const active = tab === button;
      tab.setAttribute("aria-pressed", active);
      el(`${tab.dataset.mode}-pane`).hidden = !active;
    });
    if (mode === "draw") drawEditor();
  };
});

function readImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(Error(`Could not read ${file.name}.`));
    reader.readAsDataURL(file);
  });
}

async function upload(files) {
  if (!files.length) return;
  reading++;
  buttonState();
  invalidate();
  try {
    if (files.length + (starterExample ? 0 : queue.length) > 64) throw Error("Choose at most 64 airfoils per batch.");
    const queuedSize = starterExample ? 0 : queue.reduce((sum, section) => sum + (section.data || section.text || "").length, 0);
    const uploadSize = files.reduce((sum, file) => {
      if (file.size > 28 * 1024 * 1024) return sum;
      return sum + (/\.(png|jpe?g)$/i.test(file.name) ? 4 * Math.ceil(file.size / 3) : file.size);
    }, 0);
    if (queuedSize + uploadSize > 40 * 1024 * 1024) throw Error("Split these files into batches smaller than 40 MiB.");
    const sections = [];
    for (const file of files) {
      let section = {name: file.name, kind: "unsupported"};
      if (file.size > 28 * 1024 * 1024) {
        section = {name: file.name, kind: "file_error", message: "Use a file smaller than 28 MiB."};
      } else {
        try {
          if (/\.(png|jpe?g)$/i.test(file.name)) {
            section = {name: file.name, kind: "image", data: await readImage(file)};
          } else if (/\.(dat|txt|csv)$/i.test(file.name)) {
            section = {name: file.name, kind: "coordinates", text: await file.text()};
          }
        } catch {
          section = {name: file.name, kind: "file_error", message: "The file could not be read."};
        }
      }
      sections.push(section);
    }
    enqueue(sections);
  } catch (error) {
    el("feedback").textContent = error.message;
  } finally {
    reading--;
    buttonState();
  }
}

el("files").onchange = event => {
  const files = Array.from(event.target.files);
  event.target.value = "";
  upload(files);
};
el("dropzone").ondragover = event => {
  event.preventDefault();
  el("dropzone").classList.add("over");
};
el("dropzone").ondragleave = () => el("dropzone").classList.remove("over");
el("dropzone").ondrop = event => {
  event.preventDefault();
  el("dropzone").classList.remove("over");
  upload(Array.from(event.dataTransfer.files));
};

function addPaste() {
  const text = el("coords").value.trim();
  if (!text) throw Error("Paste coordinate rows first.");
  enqueue([{kind: "coordinates", name: el("paste-name").value.trim() || "Custom section", text}]);
  el("coords").value = el("paste-name").value = "";
}

function guarded(action) {
  return () => {
    try { action(); }
    catch (error) { el("feedback").textContent = error.message; }
  };
}
el("example").onclick = guarded(() => enqueue([example]));
el("add-paste").onclick = guarded(addPaste);

function addNaca() {
  const codes = el("naca-codes").value.split(/[,\n]+/).map(s => s.trim().replace(/^NACA\s*/i, "")).filter(Boolean);
  if (!codes.length) throw Error("Enter a NACA designation first, for example 2412.");
  enqueue(codes.map(code => ({kind: "naca", name: `NACA ${code}`, code})));
  el("naca-codes").value = "";
}
el("add-naca").onclick = guarded(addNaca);

function canvasContext(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return {ctx, width, height};
}

function line(ctx, points, color, width = 1) {
  ctx.beginPath();
  points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

const sketch = el("sketch");
const sides = {upper: new Map(), lower: new Map()};
const history = [];
let side = "upper";
let pointer = null;

function surface(which) {
  return [[0, 0], ...Array.from(sides[which]).sort((a, b) => a[0] - b[0]), [1, 0]];
}

function drawEditor() {
  if (el("draw-pane").hidden) return;
  const {ctx, width, height} = canvasContext(sketch);
  const chord = width - 24;
  const xy = ([x, y]) => [12 + x * chord, height / 2 - y * chord];
  for (let i = 0; i <= 10; i++) line(ctx, [[12 + i * chord / 10, 0], [12 + i * chord / 10, height]], "#d4e1d6");
  line(ctx, [xy([0, 0]), xy([1, 0])], "#7d9887");
  for (const [which, color] of [["upper", "#175e4a"], ["lower", "#97542c"]]) {
    if (sides[which].size) line(ctx, surface(which).map(xy), color, 2);
  }
  ctx.fillStyle = "#26483a";
  for (const x of [12, width - 12]) {
    ctx.beginPath(); ctx.arc(x, height / 2, 3, 0, 2 * Math.PI); ctx.fill();
  }
  el("undo").disabled = !history.length;
}

function addPoint(event) {
  const rect = sketch.getBoundingClientRect();
  const chord = rect.width - 24;
  const x = Math.round(500 * (event.clientX - rect.left - 12) / chord) / 500;
  if (x > 0 && x < 1) {
    const localY = Math.max(0, Math.min(rect.height, event.clientY - rect.top));
    sides[side].set(x, (rect.height / 2 - localY) / chord);
  }
  drawEditor();
}

sketch.onpointerdown = event => {
  if (pointer !== null || event.button !== 0) return;
  pointer = event.pointerId;
  sketch.setPointerCapture(pointer);
  history.push({side, previous: new Map(sides[side])});
  invalidate();
  addPoint(event);
};
sketch.onpointermove = event => { if (event.pointerId === pointer) addPoint(event); };
sketch.onpointerup = sketch.onpointercancel = event => {
  if (event.pointerId === pointer) pointer = null;
};
document.querySelectorAll("[data-side]").forEach(button => {
  button.onclick = () => {
    side = button.dataset.side;
    document.querySelectorAll("[data-side]").forEach(tab => tab.setAttribute("aria-pressed", tab === button));
  };
});
el("undo").onclick = () => {
  const stroke = history.pop();
  if (stroke) sides[stroke.side] = stroke.previous;
  invalidate();
  drawEditor();
};

function addDrawing() {
  if (!sides.upper.size || !sides.lower.size) throw Error("Draw at least one point on each surface.");
  enqueue([{kind: "drawn", name: el("draw-name").value.trim() || "Drawn section", upper: surface("upper"), lower: surface("lower")}]);
  sides.upper.clear(); sides.lower.clear(); history.length = 0;
  el("draw-name").value = "";
  drawEditor();
}
el("add-draw").onclick = guarded(addDrawing);

function drawProfile() {
  const {ctx, width, height} = canvasContext(el("profile"));
  const section = report?.sections.find(item => item.id === el("profile-select").value);
  const profile = section?.profile;
  el("plot-message").hidden = Boolean(profile);
  el("plot-message").textContent = section?.error || "Run a prediction to inspect the sampled section.";
  el("profile-format").textContent = section?.format || "Model geometry";
  el("profile-detail").textContent = "";
  if (!profile || width < 60) return;
  const maxY = Math.max(.14, ...profile.flatMap(([, u, l]) => [Math.abs(u), Math.abs(l)]));
  const scale = Math.min((width - 80), (height - 55) / (2 * maxY));
  const left = (width - scale) / 2 + 8;
  const xy = (x, y) => [left + x * scale, (height - 8) / 2 - y * scale];
  ctx.font = "11px Menlo, monospace";
  ctx.fillStyle = "#456456";
  ctx.textAlign = "center";
  for (let i = 0; i <= 10; i++) {
    const [x] = xy(i / 10, 0);
    line(ctx, [[x, 14], [x, height - 30]], "#ccdcd0");
    if (i % 2 === 0) ctx.fillText((i / 10).toFixed(1), x, height - 17);
  }
  ctx.fillText("x/c", left + scale / 2, height - 3);
  ctx.textAlign = "left";
  ctx.fillText("y/c", 8, 15);
  const gridStep = Math.max(.05, Math.pow(10, Math.floor(Math.log10(maxY))));
  for (const y of [-gridStep, 0, gridStep]) {
    const [, at] = xy(0, y);
    line(ctx, [[left - 3, at], [left + scale + 3, at]], y === 0 ? "#91ad9d" : "#ccdcd0");
    if (at > 18 && at < height - 29) ctx.fillText(String(+y.toPrecision(2)), 6, at + 3);
  }
  const top = profile.map(([x, u]) => xy(x, u));
  const bottom = profile.map(([x, , l]) => xy(x, l));
  ctx.beginPath();
  [...top, ...bottom.slice().reverse()].forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.closePath(); ctx.fillStyle = "#a9ccba"; ctx.fill();
  line(ctx, top, "#165d47", 2.5); line(ctx, bottom, "#346859", 2);
  const thickness = Math.max(...profile.map(([, u, l]) => u - l));
  el("profile-detail").textContent = `${profile.length} chord stations · ${(100 * thickness).toFixed(2)}% max thickness`;
}

function polarChart(field, rows) {
  const key = field.toLowerCase();
  const {ctx, width, height} = canvasContext(el(`${key}-plot`));
  const valid = rows.filter(row => Number.isFinite(row[field]));
  const low = valid.reduce((min, row) => row[field] < min[field] ? row : min);
  const high = valid.reduce((max, row) => row[field] > max[field] ? row : max);
  const first = rows[0].Alpha, last = rows.at(-1).Alpha;
  const left = 53, right = width - 13, top = 14, bottom = height - 34;
  const padding = (high[field] - low[field]) * .13 || Math.max(Math.abs(low[field]) * .05, .0001);
  const yMin = field === "Cd" ? Math.max(0, low[field] - padding) : low[field] - padding;
  const yMax = high[field] + padding;
  // Normalize angles before subtracting so even a numerically referred extreme
  // cannot overflow the display range or create a line through a missing row.
  const aScale = Math.max(1, Math.abs(first), Math.abs(last));
  const x = alpha => left + (alpha/aScale - first/aScale) / (last/aScale - first/aScale) * (right - left);
  const y = value => bottom - (value - yMin) / (yMax - yMin) * (bottom - top);
  ctx.font = "10px Menlo, monospace";
  ctx.fillStyle = "#456456";
  ctx.textAlign = "right";
  for (let i = 0; i <= 3; i++) {
    const v = yMin + (yMax - yMin) * i / 3;
    const at = y(v);
    line(ctx, [[left, at], [right, at]], "#d3ded4");
    ctx.fillText(v.toFixed(field === "Cd" ? 4 : 2), left - 5, at + 3);
  }
  ctx.textAlign = "center";
  const ticks = [rows[0], rows[Math.floor((rows.length - 1) / 2)], rows.at(-1)];
  let previousX = -Infinity;
  for (const row of new Set(ticks)) {
    const at = x(row.Alpha);
    if (at - previousX < 28 && row !== rows.at(-1)) continue;
    line(ctx, [[at, top], [at, bottom]], "#d3ded4");
    ctx.fillText(String(+row.Alpha.toPrecision(4)), at, bottom + 13);
    previousX = at;
  }
  ctx.fillText("α (°)", (left + right) / 2, height - 4);
  const color = field === "Cl" ? "#155f4a" : "#874520";
  let previous = null;
  for (const row of rows) {
    if (!Number.isFinite(row[field])) { previous = null; continue; }
    const point = [x(row.Alpha), y(row[field])];
    if (previous) line(ctx, [previous, point], color, 1.7);
    ctx.beginPath();
    ctx.arc(...point, row === low || row === high ? 4 : 2.5, 0, 2*Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    previous = point;
  }
  const digits = field === "Cd" ? 5 : 4;
  el(`${key}-extrema`).textContent = `Min ${low[field].toFixed(digits)} at ${low.Alpha}° · Max ${high[field].toFixed(digits)} at ${high.Alpha}°`;
}

function drawPolars() {
  const id = el("profile-select").value;
  const rows = (report?.rows || []).filter(row => row.section_id === id).sort((a, b) => a.Alpha - b.Alpha);
  const count = rows.filter(row => row.status === "surrogate_estimate").length;
  const show = rows.length >= 2 && count > 0;
  el("polar-plots").hidden = !show;
  const outside = rows.filter(row => row.note?.startsWith("Outside training range")).length;
  const scope = outside ? ` ${outside} outside the training range.` : "";
  el("polar-info").textContent = show ? `${rows[0].airfoil} · ${count} evaluated points. Extrema are over the sampled angles.${scope}` :
    (rows.length >= 2 ? "This section has no plottable estimates at the requested angles." : "Run an angle sweep to see the curves and their sampled extrema.");
  if (show) { polarChart("Cl", rows); polarChart("Cd", rows); }
}

el("profile-select").onchange = () => { drawProfile(); drawPolars(); };
new ResizeObserver(drawProfile).observe(el("profile").parentElement);
new ResizeObserver(drawEditor).observe(el("draw-pane"));
new ResizeObserver(drawPolars).observe(el("polar-plots"));

function display(result) {
  report = result;
  const options = result.sections.map(section => new Option(`${section.id}. ${section.name}`, section.id));
  const select = el("profile-select");
  select.replaceChildren(...options);
  select.disabled = false;
  select.value = (result.sections.find(section => section.profile) || result.sections[0]).id;
  drawProfile();
  drawPolars();
  el("rows").replaceChildren(...result.rows.map(row => {
    const tr = document.createElement("tr");
    const values = [`${row.section_id}. ${row.airfoil}`, row.Alpha, row.Cl?.toFixed(4), row.Cd?.toFixed(5), row.Cm?.toFixed(4), row.signed_LD?.toFixed(2)];
    values.forEach(value => { tr.insertCell().textContent = value ?? "—"; });
    const status = tr.insertCell();
    const estimated = row.status === "surrogate_estimate";
    status.textContent = estimated ? (row.note ? `Estimate · ${row.note}` : "Estimate") : `Review · ${row.note}`;
    status.className = estimated && !row.note ? "ok" : "review";
    return tr;
  }));
  const estimates = result.rows.filter(row => row.status === "surrogate_estimate").length;
  const points = result.rows.length === 1 ? "operating point" : "operating points";
  el("result-count").textContent = `${estimates} of ${result.rows.length} ${points} estimated · Re ${result.rows[0].Re.toLocaleString()} · Ncrit ${result.rows[0].Ncrit}`;
  el("export").disabled = false;
}

function anglesFromInput() {
  if (el("angle-mode").value === "sweep") {
    const start = el("angle-start").valueAsNumber, end = el("angle-end").valueAsNumber;
    const count = el("angle-count").valueAsNumber;
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start || !Number.isInteger(count) || count < 2 || count > 101) {
      throw Error("Enter an increasing angle range and 2–101 sweep points.");
    }
    return Array.from({length: count}, (_, i) => {
      if (i === 0) return start;
      if (i === count - 1) return end;
      const fraction = i / (count - 1);
      return Number((start * (1 - fraction) + end * fraction).toPrecision(14));
    });
  }
  const tokens = el("angles").value.replaceAll("−", "-").split(",");
  const angles = tokens.map(Number);
  if (tokens.some(token => !token.trim()) || angles.some(a => !Number.isFinite(a))) throw Error("Use comma-separated angles in degrees, e.g. -5, 0, 5.");
  return angles;
}

async function predict() {
  if (running || reading) return;
  let version = revision;
  try {
    if (mode === "paste" && el("coords").value.trim()) addPaste();
    if (mode === "draw" && (sides.upper.size || sides.lower.size)) addDrawing();
    if (mode === "naca" && el("naca-codes").value.trim()) addNaca();
    if (!queue.length) throw Error("Add an airfoil first.");
    version = revision;
    const flow = el("flow-basis").value === "re" ? {reynolds: el("re").valueAsNumber} :
      {chord_m: el("chord").valueAsNumber, speed_m_s: el("speed").valueAsNumber, kinematic_viscosity_m2_s: el("nu").valueAsNumber};
    const body = JSON.stringify({sections: queue, angles: anglesFromInput(), ...flow, ncrit: el("ncrit").valueAsNumber});
    if (new Blob([body]).size > 40 * 1024 * 1024) throw Error("Split these files into batches smaller than 40 MiB.");
    running = true;
    buttonState();
    el("feedback").textContent = "Computing coefficients…";
    const response = await fetch("/api/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body});
    const result = await response.json();
    if (version !== revision) return;
    if (!response.ok) throw Error(result.error || "Prediction failed.");
    display(result);
    el("feedback").textContent = "";
  } catch (error) {
    if (version === revision) el("feedback").textContent = error.message;
  } finally {
    running = false;
    buttonState();
  }
}

function csvCell(value) {
  let text = String(value ?? "");
  if (typeof value === "string" && /^[\s]*[=+@-]/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}
el("export").onclick = () => {
  if (!report) return;
  const fields = Object.keys(report.rows[0]);
  const lines = [fields, ...report.rows.map(row => fields.map(field => row[field]))];
  const blob = new Blob([lines.map(row => row.map(csvCell).join(",")).join("\r\n") + "\r\n"], {type: "text/csv;charset=utf-8"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "airfoil-estimates.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};

function updateAngleMode() {
  el("angle-list").hidden = el("angle-mode").value === "sweep";
  el("angle-range").hidden = !el("angle-list").hidden;
  invalidate();
}
function updateFlow() {
  const derived = el("flow-basis").value === "chord";
  el("direct-flow").hidden = derived;
  el("dimensional-flow").hidden = !derived;
  const re = el("chord").valueAsNumber * el("speed").valueAsNumber / el("nu").valueAsNumber;
  el("derived-re").textContent = Number.isFinite(re) && re > 0 ? `Re = Vc/ν ≈ ${re.toLocaleString(undefined, {maximumSignificantDigits: 6})}` : "Enter positive flow inputs.";
  invalidate();
}
for (const id of ["angles", "angle-start", "angle-end", "angle-count", "re", "ncrit", "naca-codes", "coords", "paste-name", "draw-name"]) el(id).oninput = invalidate;
for (const id of ["chord", "speed", "nu"]) el(id).oninput = updateFlow;
el("flow-basis").onchange = updateFlow;
el("angle-mode").onchange = updateAngleMode;
el("plot-sweep").onclick = () => { el("angle-mode").value = "sweep"; updateAngleMode(); predict(); };
el("predict").onclick = predict;
renderQueue();
predict();
