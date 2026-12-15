// OcuExplain AI Frontend Application Logic
let currentSample = null;
let currentFile = null;
let currentPrediction = null;
const ratings = { gradcam: 3, gradcampp: 5, lime: 4, shap: 4 };

document.addEventListener("DOMContentLoaded", () => {
  loadSamples();
  setupUploadZone();
  loadSurveyStats();
  document.getElementById("print-date").innerText = new Date().toLocaleDateString("kk-KZ", {
    year: "numeric", month: "long", day: "numeric", hour: "2-digit", minute: "2-digit"
  });
});

// View switcher
function switchView(viewName) {
  const clinicalView = document.getElementById("view-clinical");
  const surveyView = document.getElementById("view-survey");
  const btnClinical = document.getElementById("tab-clinical");
  const btnSurvey = document.getElementById("tab-survey");

  if (viewName === "clinical") {
    clinicalView.style.display = "grid";
    surveyView.style.display = "none";
    btnClinical.classList.add("active");
    btnSurvey.classList.remove("active");
  } else {
    clinicalView.style.display = "none";
    surveyView.style.display = "block";
    btnClinical.classList.remove("active");
    btnSurvey.classList.add("active");
    loadSurveyStats();
  }
}

// Load Benchmark Samples
async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const samples = await res.json();
    const container = document.getElementById("samples-container");
    container.innerHTML = "";

    samples.forEach((s, idx) => {
      const chip = document.createElement("div");
      chip.className = `sample-chip ${idx === 0 ? "active" : ""}`;
      chip.onclick = () => selectSample(s, chip);
      
      const tagClass = s.label === 1 ? "tag-glaucoma" : "tag-normal";
      chip.innerHTML = `
        <img class="sample-thumb" src="/static/samples/${s.filename}" alt="${s.name}">
        <div class="sample-info">
          <span class="sample-src">${s.source}</span>
          <span class="sample-tag ${tagClass}">${s.label_name}</span>
        </div>
      `;
      container.appendChild(chip);

      if (idx === 0) {
        currentSample = s;
      }
    });
  } catch (e) {
    console.error("Error loading samples:", e);
  }
}

function selectSample(sample, chipElement) {
  document.querySelectorAll(".sample-chip").forEach(c => c.classList.remove("active"));
  chipElement.classList.add("active");
  currentSample = sample;
  currentFile = null;

  // Update preview image
  document.getElementById("img-original").src = `/static/samples/${sample.filename}`;
  document.getElementById("diag-title").innerText = `${sample.source} (${sample.name}) таңдалды`;
}

// Upload Dropzone
function setupUploadZone() {
  const zone = document.getElementById("upload-zone");
  const input = document.getElementById("file-input");

  zone.onclick = () => input.click();

  input.onchange = (e) => {
    if (e.target.files.length > 0) {
      handleFile(e.target.files[0]);
    }
  };

  zone.ondragover = (e) => {
    e.preventDefault();
    zone.classList.add("dragover");
  };

  zone.ondragleave = () => zone.classList.remove("dragover");

  zone.ondrop = (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
      handleFile(e.dataTransfer.files[0]);
    }
  };
}

function handleFile(file) {
  currentFile = file;
  currentSample = null;
  document.querySelectorAll(".sample-chip").forEach(c => c.classList.remove("active"));

  const reader = new FileReader();
  reader.onload = (e) => {
    document.getElementById("img-original").src = e.target.result;
    document.getElementById("diag-title").innerText = `Жүктелді: ${file.name}`;
  };
  reader.readAsDataURL(file);
}

// Run Analysis
async function runAnalysis() {
  const btn = document.getElementById("btn-predict");
  btn.disabled = true;
  btn.innerHTML = `<span>⏳</span><span>ЖИ есептеуі жүруде (MPS GPU)...</span>`;

  try {
    const formData = new FormData();
    const modelName = document.getElementById("model-select").value;
    formData.append("model_name", modelName);
    formData.append("methods", "gradcampp,gradcam,lime,shap");

    if (currentFile) {
      formData.append("file", currentFile);
    } else if (currentSample) {
      formData.append("sample_name", currentSample.filename);
    } else {
      alert("Сурет таңдалмады!");
      btn.disabled = false;
      return;
    }

    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData
    });

    const data = await res.json();
    if (!data.success) {
      throw new Error(data.detail || "Inference failed");
    }

    currentPrediction = data;
    displayResults(data);
  } catch (e) {
    alert(`Қате орын алды: ${e.message}`);
    console.error(e);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<span>⚡</span><span>Диагностика мен XAI карталарын жасау</span>`;
  }
}

function displayResults(data) {
  const p = data.prediction;

  // Title and Status Badge
  const diagTitle = document.getElementById("diag-title");
  const diagBadge = document.getElementById("diag-badge");

  diagTitle.innerText = p.diagnosis;
  diagTitle.style.color = p.risk_color;

  diagBadge.style.display = "block";
  diagBadge.innerText = p.is_glaucoma ? "ГЛАУКОМА ҚАУПІ" : "ҚАЛЫПТЫ НОРМА";
  diagBadge.className = `diag-status-badge ${p.is_glaucoma ? "status-danger" : "status-safe"}`;

  // Stat boxes
  document.getElementById("stat-prob").innerText = `${p.probability_percent}%`;
  document.getElementById("stat-prob").style.color = p.risk_color;
  document.getElementById("stat-thr").innerText = `${(p.threshold * 100).toFixed(1)}%`;
  document.getElementById("stat-risk").innerText = p.risk_level;
  document.getElementById("stat-conf").innerText = `${p.confidence}%`;

  // Risk Meter Fill
  const fill = document.getElementById("risk-fill");
  fill.style.width = `${Math.min(100, Math.max(5, p.probability_percent))}%`;
  fill.style.backgroundColor = p.risk_color;

  // Render Optic Disc ROI Box on Original Image + Zoom ROI + Heatmaps
  if (p.optic_disc_annotated_base64) {
    document.getElementById("img-original").src = `data:image/png;base64,${p.optic_disc_annotated_base64}`;
  }
  const roiBadge = document.getElementById("badge-roi-detector");
  const roiDesc = document.getElementById("desc-roi-detector");
  if (roiBadge) {
    roiBadge.innerText = p.vcdr !== null && p.vcdr !== undefined ? `${p.detector.toUpperCase()} vCDR=${p.vcdr}` : p.detector.toUpperCase();
  }
  if (roiDesc && p.roi_prob !== null && p.roi_prob !== undefined) {
    roiDesc.innerText = `Full: ${(p.full_fundus_prob * 100).toFixed(1)}% | ROI: ${(p.roi_prob * 100).toFixed(1)}% | vCDR: ${p.vcdr ?? "--"}`;
  }
  if (p.optic_disc_roi_base64) {
    const roiEl = document.getElementById("img-roi");
    const phRoi = document.getElementById("ph-roi");
    if (roiEl && phRoi) {
      roiEl.src = `data:image/png;base64,${p.optic_disc_roi_base64}`;
      roiEl.style.display = "block";
      phRoi.style.display = "none";
    }
  }
  const xai = data.xai_explanations;
  renderHeatmap("gradcampp", xai.gradcampp);
  renderHeatmap("gradcam", xai.gradcam);
  renderHeatmap("lime", xai.lime);
  renderHeatmap("shap", xai.shap);
}

function renderHeatmap(methodKey, xaiData) {
  const imgEl = document.getElementById(`img-${methodKey}`);
  const phEl = document.getElementById(`ph-${methodKey}`);

  if (xaiData && xaiData.overlay_base64) {
    imgEl.src = `data:image/png;base64,${xaiData.overlay_base64}`;
    imgEl.style.display = "block";
    phEl.style.display = "none";
  } else {
    phEl.innerText = "Қолжетімсіз";
  }
}

function updateOpacity(val) {
  document.getElementById("opacity-val").innerText = `${val}%`;
  const alpha = val / 100;
  // Can adjust filter brightness/opacity
  ["gradcampp", "lime", "shap"].forEach(m => {
    const el = document.getElementById(`img-${m}`);
    if (el) el.style.opacity = Math.max(0.2, alpha);
  });
}

function printReport() {
  window.print();
}

// Doctor Survey Functions
function rate(method, score) {
  ratings[method] = score;
  const container = document.querySelector(`.rating-stars[data-method="${method}"]`);
  if (!container) return;
  container.querySelectorAll(".star-btn").forEach((btn, idx) => {
    btn.classList.toggle("active", idx + 1 === score);
  });
}

async function submitDoctorSurvey(e) {
  e.preventDefault();
  const caseName = currentPrediction ? currentPrediction.filename : (currentSample ? currentSample.name : "Sample Case");
  
  const payload = {
    doctor_name: document.getElementById("doc-name").value || "Анонимді Офтальмолог",
    experience_years: parseInt(document.getElementById("doc-exp").value) || 5,
    case_name: caseName,
    gradcam_score: ratings.gradcam,
    gradcampp_score: ratings.gradcampp,
    lime_score: ratings.lime,
    shap_score: ratings.shap,
    preferred_method: document.getElementById("pref-method").value,
    comments: document.getElementById("doc-comments").value || ""
  };

  try {
    const res = await fetch("/api/survey/submit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const d = await res.json();
    alert("Дәрігерлік бағалау сәтті сақталды! Рахмет!");
    loadSurveyStats();
  } catch (err) {
    alert("Қате орын алды: " + err.message);
  }
}

async function loadSurveyStats() {
  try {
    const res = await fetch("/api/survey/stats");
    const d = await res.json();
    const box = document.getElementById("stats-content");
    if (!box) return;

    if (d.total_submissions === 0) {
      box.innerHTML = "Әзірге сауалнама нәтижелері тіркелмеген. Бірінші болып бағалаңыз!";
      return;
    }

    let avgHtml = Object.entries(d.averages).map(([k, v]) => `<b>${k}:</b> ${v} / 5.0`).join(" | ");
    let prefHtml = Object.entries(d.preferences || {}).map(([k, v]) => `${k}: ${v} дәрігер`).join(", ");

    box.innerHTML = `
      <div>Жалпы толтырылған сауалнама саны: <b>${d.total_submissions}</b></div>
      <div style="margin-top: 4px;">Орташа Likert бағамы: ${avgHtml}</div>
      <div style="margin-top: 4px; color: var(--accent-cyan);">Ең жиі таңдалған тиімді әдіс: ${prefHtml}</div>
    `;
  } catch (err) {
    console.error(err);
  }
}
