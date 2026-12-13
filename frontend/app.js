// Churn Predictor dashboard: plain JavaScript, no framework.
"use strict";

const API = "/api";

const SECTIONS = [
  { title: "Account", fields: ["tenure", "Contract", "PaymentMethod", "PaperlessBilling", "MonthlyCharges", "TotalCharges"] },
  { title: "Services", fields: ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                               "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"] },
  { title: "Demographics", fields: ["gender", "SeniorCitizen", "Partner", "Dependents"] },
];

const LABELS = {
  tenure: "Tenure (months)", MonthlyCharges: "Monthly charges ($)", TotalCharges: "Total charges ($)",
  PaymentMethod: "Payment method", PaperlessBilling: "Paperless billing", PhoneService: "Phone service",
  MultipleLines: "Multiple lines", InternetService: "Internet service", OnlineSecurity: "Online security",
  OnlineBackup: "Online backup", DeviceProtection: "Device protection", TechSupport: "Tech support",
  StreamingTV: "Streaming TV", StreamingMovies: "Streaming movies", gender: "Gender",
  SeniorCitizen: "Senior citizen", Partner: "Partner", Dependents: "Dependents", Contract: "Contract",
};

const INTERNET_DEPENDENT = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];

const PRESETS = {
  risky: {
    gender: "Female", SeniorCitizen: "Yes", Partner: "No", Dependents: "No", tenure: 3,
    PhoneService: "Yes", MultipleLines: "No", InternetService: "Fiber optic", OnlineSecurity: "No",
    OnlineBackup: "No", DeviceProtection: "No", TechSupport: "No", StreamingTV: "Yes", StreamingMovies: "Yes",
    Contract: "Month-to-month", PaperlessBilling: "Yes", PaymentMethod: "Electronic check",
    MonthlyCharges: 99.65, TotalCharges: 298.95,
  },
  loyal: {
    gender: "Male", SeniorCitizen: "No", Partner: "Yes", Dependents: "Yes", tenure: 60,
    PhoneService: "Yes", MultipleLines: "Yes", InternetService: "DSL", OnlineSecurity: "Yes",
    OnlineBackup: "Yes", DeviceProtection: "Yes", TechSupport: "Yes", StreamingTV: "No", StreamingMovies: "No",
    Contract: "Two year", PaperlessBilling: "No", PaymentMethod: "Bank transfer (automatic)",
    MonthlyCharges: 72.1, TotalCharges: 4326.0,
  },
};

let modelInfo = null;
let totalEditedByUser = false;

// ---------- helpers ----------
const $ = (sel) => document.querySelector(sel);
const pct = (x) => `${(x * 100).toFixed(1)}%`;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c);
  return node;
}

async function getJSON(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map((d) => `${d.loc.slice(-1)[0]}: ${d.msg}`).join("; ")
      : body.detail || res.statusText;
    throw new Error(detail);
  }
  return body;
}

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((btn) =>
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${btn.dataset.tab}`));
    if (btn.dataset.tab === "history") loadHistory();
  })
);

// ---------- form ----------
function buildForm(options) {
  const container = $("#form-fields");
  container.replaceChildren();
  for (const section of SECTIONS) {
    const grid = el("div", { class: "field-grid" });
    for (const name of section.fields) {
      let input;
      if (options.categorical[name]) {
        input = el("select", { name, id: `f-${name}` });
        for (const opt of options.categorical[name]) input.append(el("option", { value: opt, text: opt }));
      } else {
        const range = options.numeric[name];
        input = el("input", {
          name, id: `f-${name}`, type: "number", required: "", min: "0",
          step: name === "tenure" ? "1" : "0.01", value: String(range.median),
        });
      }
      grid.append(el("label", { for: `f-${name}` }, LABELS[name] || name, input));
    }
    container.append(el("fieldset", {}, el("legend", { text: section.title }), grid));
  }
  wireDependencies();
  fillForm(PRESETS.risky);
}

function wireDependencies() {
  const form = $("#customer-form");
  // Services that need internet are forced to "No internet service" when there is no internet.
  form.InternetService.addEventListener("change", syncDependentFields);
  form.PhoneService.addEventListener("change", syncDependentFields);
  // Total charges defaults to tenure x monthly charges until the user edits it.
  form.TotalCharges.addEventListener("input", () => { totalEditedByUser = true; });
  for (const n of ["tenure", "MonthlyCharges"]) {
    form[n].addEventListener("input", () => {
      if (!totalEditedByUser) {
        form.TotalCharges.value = (Number(form.tenure.value) * Number(form.MonthlyCharges.value)).toFixed(2);
      }
    });
  }
}

function syncDependentFields() {
  const form = $("#customer-form");
  const noInternet = form.InternetService.value === "No";
  for (const n of INTERNET_DEPENDENT) {
    const s = form[n];
    if (noInternet) s.value = "No internet service";
    else if (s.value === "No internet service") s.value = "No";
    for (const o of s.options) o.disabled = noInternet ? o.value !== "No internet service" : o.value === "No internet service";
  }
  const noPhone = form.PhoneService.value === "No";
  const ml = form.MultipleLines;
  if (noPhone) ml.value = "No phone service";
  else if (ml.value === "No phone service") ml.value = "No";
  for (const o of ml.options) o.disabled = noPhone ? o.value !== "No phone service" : o.value === "No phone service";
}

function fillForm(values) {
  const form = $("#customer-form");
  for (const [k, v] of Object.entries(values)) if (form[k]) form[k].value = v;
  totalEditedByUser = false;
  syncDependentFields();
}

function readForm() {
  const form = $("#customer-form");
  const data = {};
  for (const name of SECTIONS.flatMap((s) => s.fields)) {
    const input = form[name];
    data[name] = input.type === "number" ? Number(input.value) : input.value;
  }
  return data;
}

document.querySelectorAll("[data-preset]").forEach((b) =>
  b.addEventListener("click", () => fillForm(PRESETS[b.dataset.preset]))
);

$("#customer-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.target;
  const errorBox = $("#form-error");
  errorBox.hidden = true;
  if (!form.checkValidity()) {
    errorBox.textContent = "Please fill in every field with a valid, non-negative number.";
    errorBox.hidden = false;
    return;
  }
  const btn = $("#submit-btn");
  btn.disabled = true;
  btn.textContent = "Predicting…";
  try {
    const result = await getJSON(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readForm()),
    });
    renderResult(result);
  } catch (err) {
    errorBox.textContent = `Prediction failed: ${err.message}`;
    errorBox.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict churn";
  }
});

function renderResult(r) {
  const box = $("#result");
  box.classList.remove("empty");
  const verdict = r.will_churn ? "Likely to churn" : "Likely to stay";
  const fill = el("div", { class: `bar-fill fill-${r.risk_level}` });
  fill.style.width = "0%";
  const marker = el("div", { class: "bar-threshold" }, el("span", { text: `threshold ${pct(r.threshold)}` }));
  marker.style.left = `${r.threshold * 100}%`;

  const children = [
    el("h2", { text: "Prediction" }),
    el("div", { class: "muted small", text: "Churn probability" }),
    el("div", { class: "prob", text: pct(r.churn_probability) }),
    el("div", { class: "bar" }, fill, marker),
    el("p", {}, el("span", { class: `risk ${r.risk_level}`, text: `${r.risk_level} risk` }), ` ${verdict}`),
  ];
  if (r.top_factors.length) {
    const list = el("ul", { class: "factors" });
    for (const f of r.top_factors) list.append(el("li", { text: f.description }));
    children.push(el("h3", { text: "Main reasons" }), list);
  }
  children.push(el("p", { class: "muted small",
    text: `${r.model}. The customer is flagged when the probability is at least ${pct(r.threshold)}.` }));
  box.replaceChildren(...children);
  requestAnimationFrame(() => { fill.style.width = `${r.churn_probability * 100}%`; });
}

// ---------- performance ----------
const METRIC_HINTS = {
  accuracy: "Share of all predictions that are correct",
  precision: "Of flagged customers, share who really churned",
  recall: "Of real churners, share we caught",
  f1: "Balance of precision and recall",
  roc_auc: "Ranking quality, threshold-free",
};

function renderPerformance(m) {
  const sel = m.selected_model;
  $("#selection-text").textContent =
    `${sel.label} was selected. ${m.selection_rule} Decision threshold ${sel.threshold.toFixed(2)} ` +
    `(chosen on the validation set to maximise F1). Test set: ${m.split_sizes.test} customers never seen during training.`;

  const grid = $("#test-metrics");
  grid.replaceChildren();
  for (const k of ["roc_auc", "recall", "precision", "f1", "accuracy"]) {
    grid.append(el("div", { class: "metric" },
      el("div", { class: "name", text: k === "roc_auc" ? "ROC-AUC" : k[0].toUpperCase() + k.slice(1) }),
      el("div", { class: "value", text: m.test_metrics[k].toFixed(3) }),
      el("div", { class: "hint", text: METRIC_HINTS[k] })));
  }

  const cm = m.test_metrics.confusion_matrix;
  const cell = (cls, n, label) => el("div", { class: `cell ${cls}` }, el("strong", { text: String(n) }), label);
  $("#confusion").replaceChildren(
    el("div", {}), el("div", { class: "head", text: "Predicted stay" }), el("div", { class: "head", text: "Predicted churn" }),
    el("div", { class: "head", text: "Actually stayed" }), cell("good", cm.tn, "true negatives"), cell("bad", cm.fp, "false alarms"),
    el("div", { class: "head", text: "Actually churned" }), cell("bad", cm.fn, "missed churners"), cell("good", cm.tp, "caught churners"),
  );

  const imp = $("#importance");
  imp.replaceChildren();
  const maxAbs = Math.max(...m.feature_importance.map((f) => Math.abs(f.value)));
  const isCoef = m.feature_importance[0]?.kind === "coefficient";
  if (isCoef) imp.append(el("p", { class: "muted small",
    text: "Logistic regression coefficients: orange pushes towards churn, blue towards staying." }));
  for (const f of m.feature_importance.slice(0, 12)) {
    const bar = el("div", { class: `imp-bar ${f.value >= 0 ? "pos" : "neg"}` });
    bar.style.width = `${(Math.abs(f.value) / maxAbs) * 50}%`;
    imp.append(el("div", { class: "imp-row" },
      el("span", { class: "imp-name", title: f.feature, text: f.feature }),
      el("div", { class: "imp-track" }, bar),
      el("span", { class: "imp-val", text: f.value.toFixed(2) })));
  }

  const table = $("#comparison");
  const cols = [["label", "Model"], ["cv_roc_auc_mean", "CV ROC-AUC"], ["roc_auc", "Val ROC-AUC"], ["recall", "Recall"],
                ["precision", "Precision"], ["f1", "F1"], ["accuracy", "Accuracy"], ["train_seconds", "Train time (s)"]];
  const head = el("tr");
  for (const [, title] of cols) head.append(el("th", { text: title }));
  table.replaceChildren(el("thead", {}, head));
  const body = el("tbody");
  for (const row of m.comparison) {
    const tr = el("tr", row.name === sel.name ? { class: "selected" } : {});
    for (const [key] of cols) {
      const v = row[key];
      if (key === "label") tr.append(el("td", { text: v }));
      else if (key === "cv_roc_auc_mean") tr.append(el("td", { class: "num", text: `${v.toFixed(3)} ± ${row.cv_roc_auc_std.toFixed(3)}` }));
      else tr.append(el("td", { class: "num", text: key === "train_seconds" ? v.toFixed(1) : v.toFixed(3) }));
    }
    body.append(tr);
  }
  table.append(body);
}

// ---------- history ----------
async function loadHistory() {
  const table = $("#history");
  try {
    const rows = await getJSON(`${API}/predictions?limit=25`);
    const head = el("tr");
    for (const t of ["When (UTC)", "Probability", "Risk", "Contract", "Tenure", "Monthly $", "Internet"]) head.append(el("th", { text: t }));
    table.replaceChildren(el("thead", {}, head));
    const body = el("tbody");
    if (!rows.length) body.append(el("tr", {}, el("td", { colspan: "7", class: "muted", text: "No predictions yet." })));
    for (const r of rows) {
      body.append(el("tr", {},
        el("td", { text: r.created_at.replace("T", " ").replace("+00:00", "") }),
        el("td", { class: "num", text: pct(r.churn_probability) }),
        el("td", {}, el("span", { class: `risk ${r.risk_level}`, text: r.risk_level })),
        el("td", { text: r.customer.Contract }),
        el("td", { class: "num", text: String(r.customer.tenure) }),
        el("td", { class: "num", text: Number(r.customer.MonthlyCharges).toFixed(2) }),
        el("td", { text: r.customer.InternetService })));
    }
    table.append(body);
  } catch (err) {
    table.replaceChildren(el("tbody", {}, el("tr", {}, el("td", { class: "error", text: `Could not load history: ${err.message}` }))));
  }
}
$("#refresh-history").addEventListener("click", loadHistory);

// ---------- start ----------
async function init() {
  try {
    modelInfo = await getJSON(`${API}/model`);
    $("#model-badge").textContent = `${modelInfo.label} · threshold ${modelInfo.threshold.toFixed(2)}`;
    buildForm(modelInfo.feature_options);
  } catch (err) {
    $("#model-badge").textContent = "Model unavailable";
    $("#form-fields").replaceChildren(el("p", { class: "error", text: `Could not load the model: ${err.message}` }));
  }
  try {
    renderPerformance(await getJSON(`${API}/metrics`));
  } catch (err) {
    $("#test-metrics").replaceChildren(el("p", { class: "error", text: `Could not load metrics: ${err.message}` }));
  }
}
init();
