const pageTitles = {
  overview: ["OVERVIEW", "لوحة التحكم"],
  analyzer: ["TEXT ANALYSIS", "تحليل النصوص"],
  batch: ["BATCH PROCESSING", "معالجة الملفات"],
  evaluation: ["MODEL PERFORMANCE", "أداء النموذج"],
  training: ["MODEL TRAINING", "تدريب النموذج"],
  methodology: ["METHODOLOGY", "المنهجية العلمية"]
};

let batchRecords = [];
let batchFile = null;
let trainingFile = null;

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

async function readJsonResponse(response) {
  try {
    return await response.json();
  } catch (_error) {
    throw new Error(
      `استجابة الخادم غير صالحة (HTTP ${response.status}). راجعي سجل التشغيل في PyCharm.`
    );
  }
}

function showPage(name) {
  $$(".page").forEach(p => p.classList.toggle("active", p.id === `page-${name}`));
  $$(".nav-item").forEach(b => b.classList.toggle("active", b.dataset.page === name));
  $("#breadcrumbPage").textContent = pageTitles[name][0];
  $("#topbarTitle").textContent = pageTitles[name][1];
  $("#sidebar").classList.remove("open");
  if (name === "evaluation") loadOverview();
}
$$(".nav-item").forEach(button => button.addEventListener("click", () => showPage(button.dataset.page)));
$$("[data-goto]").forEach(button => button.addEventListener("click", () => showPage(button.dataset.goto)));
$("#mobileMenu").addEventListener("click", () => $("#sidebar").classList.toggle("open"));

function fmtMetric(value) {
  return typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "—";
}
function labelArabic(label) {
  const map = {positive:"إيجابي", negative:"سلبي", neutral:"محايد"};
  return map[String(label).toLowerCase()] || label;
}
function labelClass(label) {
  const v = String(label).toLowerCase();
  return ["positive","negative","neutral"].includes(v) ? v : "neutral";
}
function safeText(value) {
  return String(value ?? "").replace(/[&<>"']/g, ch => ({
    "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#039;"
  }[ch]));
}
async function loadOverview() {
  try {
    const response = await fetch("/api/overview");
    const data = await readJsonResponse(response);
    const m = data.metrics || {};
    const d = data.dataset || {};
    $("#metricAccuracy").textContent = fmtMetric(m.accuracy);
    $("#metricF1").textContent = fmtMetric(m.macro_f1);
    $("#metricRows").textContent = Number(d.rows || 0).toLocaleString("en-US");
    $("#metricClasses").textContent = d.classes ?? "—";
    $("#evalAccuracy").textContent = fmtMetric(m.accuracy);
    $("#evalPrecision").textContent = fmtMetric(m.macro_precision);
    $("#evalRecall").textContent = fmtMetric(m.macro_recall);
    $("#evalF1").textContent = fmtMetric(m.macro_f1);
    $("#sidebarStatus").textContent = data.model_ready ? "النموذج جاهز للتشغيل" : "النموذج غير مدرّب";
    $("#sidebarStatusDot").style.background = data.model_ready ? "#55c69a" : "#d99b55";
    renderDistribution(d.distribution || {});
    renderClassReport(data);
  } catch (error) {
    $("#sidebarStatus").textContent = "تعذر الاتصال بالخادم";
  }
}
function renderDistribution(distribution) {
  const colors = {positive:"#6876d6", neutral:"#43a6a1", negative:"#d77b85"};
  const labels = {positive:"إيجابي", neutral:"محايد", negative:"سلبي"};
  const keys = ["positive","neutral","negative"];
  const total = keys.reduce((sum,k) => sum + Number(distribution[k] || 0), 0);
  $("#donutTotal").textContent = total || "—";
  let start = 0;
  const segments = keys.map(key => {
    const amount = Number(distribution[key] || 0);
    const pct = total ? amount / total * 100 : 0;
    const from = start; start += pct;
    return `${colors[key]} ${from}% ${start}%`;
  });
  $("#classDonut").style.background = total
    ? `conic-gradient(${segments.join(",")})`
    : "#e9edf4";
  $("#classLegend").innerHTML = keys.map(key =>
    `<div class="legend-row"><i class="legend-dot ${key}"></i><span>${labels[key]}</span><b>${Number(distribution[key] || 0)}</b></div>`
  ).join("");
}
function renderClassReport(data) {
  const report = data.classification_report || {};
  // Fetch the full saved report through the metrics endpoint when available.
  fetch("/api/metrics").then(r=>readJsonResponse(r)).then(payload=>{
    const rows = payload.classification_report || {};
    const labels = Object.keys(rows).filter(k => rows[k] && typeof rows[k] === "object" && "f1-score" in rows[k]);
    if (!labels.length) return;
    $("#classReport").innerHTML = labels.map(label => {
      const v = rows[label];
      return `<div class="report-row"><strong>${safeText(labelArabic(label))}</strong>
        <div class="report-cell"><small>Precision</small><span class="report-value">${(v.precision*100).toFixed(1)}%</span></div>
        <div class="report-cell"><small>Recall</small><span class="report-value">${(v.recall*100).toFixed(1)}%</span></div>
        <div class="report-cell"><small>F1-score</small><span class="report-value">${(v["f1-score"]*100).toFixed(1)}%</span></div></div>`;
    }).join("");
    const matrix = payload.confusion_matrix || {};
    const matrixLabels = matrix.labels || [];
    const values = matrix.values || [];
    if (matrixLabels.length && values.length) {
      $("#confusionMatrix").innerHTML = `<table class="matrix-table"><thead><tr><th>Actual / Pred.</th>${matrixLabels.map(x=>`<th>${safeText(labelArabic(x))}</th>`).join("")}</tr></thead><tbody>${values.map((row,i)=>`<tr><th>${safeText(labelArabic(matrixLabels[i]))}</th>${row.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    }
  }).catch(()=>{});
}
async function postJson(url, payload) {
  const response = await fetch(url, {
    method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify(payload)
  });
  const data = await readJsonResponse(response);
  if (!response.ok) throw new Error(data.error || "حدث خطأ غير متوقع.");
  return data;
}
$("#inputText").addEventListener("input", e => {
  $("#charCount").textContent = `${e.target.value.length} / 3000`;
});
$$(".sample-chip").forEach(chip => chip.addEventListener("click", () => {
  $("#inputText").value = chip.dataset.sample;
  $("#charCount").textContent = `${chip.dataset.sample.length} / 3000`;
}));
$("#clearText").addEventListener("click", () => {
  $("#inputText").value = "";
  $("#charCount").textContent = "0 / 3000";
  $("#analyzerError").textContent = "";
  $("#resultContent").classList.add("hidden");
  $("#emptyResult").classList.remove("hidden");
});
$("#analyzeButton").addEventListener("click", async () => {
  const text = $("#inputText").value.trim();
  $("#analyzerError").textContent = "";
  if (!text) { $("#analyzerError").textContent = "أدخلي نصاً قبل التحليل."; return; }
  const button = $("#analyzeButton");
  button.disabled = true; button.textContent = "جارٍ التحليل...";
  try {
    const result = await postJson("/api/predict", {text});
    renderPrediction(result);
  } catch (error) {
    $("#analyzerError").textContent = error.message;
  } finally {
    button.disabled = false; button.innerHTML = 'تحليل النص <span>↗</span>';
  }
});
function renderPrediction(result) {
  const label = result.prediction;
  const color = {positive:"#26946e",negative:"#d45d6a",neutral:"#66849b"}[label] || "#5967c8";
  $("#emptyResult").classList.add("hidden");
  $("#resultContent").classList.remove("hidden");
  $("#predictionLabel").textContent = labelArabic(label);
  $("#predictionLabel").style.color = color;
  $("#predictionPill").textContent = "MODEL PREDICTION";
  const scores = Object.entries(result.class_scores || {}).sort((a,b)=>b[1]-a[1]);
  $("#scoreBars").innerHTML = scores.map(([name,value]) => {
    const c = {positive:"#6876d6",neutral:"#43a6a1",negative:"#d77b85"}[name] || "#8792aa";
    return `<div><div class="score-row-head"><span>${labelArabic(name)}</span><b>${(value*100).toFixed(1)}%</b></div><div class="score-track"><div class="score-fill" style="width:${Math.max(0,Math.min(100,value*100))}%;background:${c}"></div></div></div>`;
  }).join("");
  $("#normalizedText").textContent = result.normalized_text || "";
}
const uploadZone = $("#uploadZone");
uploadZone.addEventListener("dragover", e => {e.preventDefault();uploadZone.classList.add("dragover");});
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("dragover"));
uploadZone.addEventListener("drop", e => {
  e.preventDefault(); uploadZone.classList.remove("dragover");
  if (e.dataTransfer.files.length) setBatchFile(e.dataTransfer.files[0]);
});
$("#batchFile").addEventListener("change", e => {
  if (e.target.files.length) setBatchFile(e.target.files[0]);
});
function setBatchFile(file) {
  if (!file.name.toLowerCase().endsWith(".csv")) { $("#batchError").textContent = "اختاري ملف CSV."; return; }
  batchFile = file;
  $("#selectedFile").classList.remove("hidden");
  $("#selectedFile").textContent = `✓ ${file.name} · ${(file.size/1024).toFixed(1)} KB`;
  $("#batchButton").disabled = false;
  $("#batchError").textContent = "";
}
$("#batchButton").addEventListener("click", async () => {
  if (!batchFile) return;
  const button = $("#batchButton"); button.disabled = true; button.textContent = "جارٍ تحليل الملف...";
  const form = new FormData(); form.append("file", batchFile);
  try {
    const response = await fetch("/api/batch", {method:"POST",body:form});
    const data = await readJsonResponse(response);
    if (!response.ok) throw new Error(data.error || "تعذر تحليل الملف.");
    batchRecords = data.records || [];
    $("#batchResults").classList.remove("hidden");
    $("#batchSummary").textContent = `تم تحليل ${data.rows_processed} نصاً بنجاح`;
    $("#batchDistribution").innerHTML = Object.entries(data.distribution).map(([k,v]) =>
      `<div class="batch-stat"><b>${v}</b>${labelArabic(k)}</div>`).join("");
    $("#batchTable").innerHTML = (data.preview || []).slice(0,20).map(row =>
      `<tr><td title="${safeText(row.text)}">${safeText(row.text)}</td><td><span class="label-pill ${labelClass(row.predicted_label)}">${labelArabic(row.predicted_label)}</span></td><td>${(Number(row.top_score_estimate)*100).toFixed(1)}%</td></tr>`
    ).join("");
  } catch(error) {
    $("#batchError").textContent = error.message;
  } finally {
    button.disabled = false; button.innerHTML = 'بدء تحليل الملف <span>↗</span>';
  }
});
$("#downloadCsv").addEventListener("click", () => {
  if (!batchRecords.length) return;
  const headers = [...new Set(batchRecords.flatMap(row=>Object.keys(row)))];
  const quote = value => `"${String(value ?? "").replace(/"/g,'""')}"`;
  const csv = "\uFEFF" + [headers.map(quote).join(","), ...batchRecords.map(row=>headers.map(h=>quote(row[h])).join(","))].join("\n");
  const blob = new Blob([csv],{type:"text/csv;charset=utf-8;"});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a"); a.href=url; a.download="arabic_intelligence_predictions.csv"; a.click();
  URL.revokeObjectURL(url);
});
$("#trainingFile").addEventListener("change", e => {
  trainingFile = e.target.files[0] || null;
  $("#trainingFileName").textContent = trainingFile ? trainingFile.name : "استخدمي بيانات العرض أو ارفعي ملف CSV";
});
$("#trainButton").addEventListener("click", async () => {
  const button = $("#trainButton"); button.disabled = true; button.textContent = "جارٍ تدريب النموذج...";
  $("#trainingStatus").textContent = "";
  const form = new FormData();
  if (trainingFile) form.append("file", trainingFile);
  form.append("test_size", $("#testSize").value);
  form.append("cross_validation", $("#crossValidation").value);
  try {
    const response = await fetch("/api/train",{method:"POST",body:form});
    const data = await readJsonResponse(response);
    if (!response.ok) throw new Error(data.error || "فشل التدريب.");
    $("#trainingStatus").innerHTML = `<span style="color:#27865f">✓ ${safeText(data.message)}</span><br>Accuracy: ${(data.metrics.accuracy*100).toFixed(1)}% · Macro F1: ${(data.metrics.macro_f1*100).toFixed(1)}% · ${data.rows} records`;
    await loadOverview();
  } catch(error) {
    $("#trainingStatus").textContent = error.message;
    $("#trainingStatus").style.color = "#c34e5d";
  } finally {
    button.disabled = false; button.innerHTML = 'تدريب النموذج الآن <span>↗</span>';
  }
});
$("#refreshMetrics").addEventListener("click", loadOverview);
loadOverview();
