// ===========================================================================
// ANAMNESIS — frontend logic
// Talks to the Flask API at API_BASE. If the backend isn't running (e.g.
// you just opened index.html directly with no server), everything falls
// back to a small built-in demo dataset so the wizard and every animation
// still work end to end.
// ===========================================================================
const API_BASE = "https://ai-medical-assistant-4shp.onrender.com/api";

const DEMO_SYMPTOMS = [
  "fever", "cough", "headache", "fatigue", "nausea", "vomiting",
  "chest pain", "shortness of breath", "dizziness", "joint pain",
  "abdominal pain", "sore throat", "runny nose", "muscle weakness",
  "loss of appetite", "chills", "diarrhea", "back pain", "rash",
  "blurred vision", "swelling", "night sweats", "anxiety", "wheezing",
  "hoarseness", "ear pain", "eye redness", "heartburn", "bloody stool",
  "yellowing skin", "dark urine", "painful urination", "increased thirst",
  "unexplained weight loss", "weight gain", "hair loss", "cold intolerance",
  "heat intolerance", "tremor", "palpitations", "leg swelling", "numbness",
  "tingling sensation", "memory loss", "confusion", "seizures", "itching",
  "hives", "sensitivity to light", "stiff neck", "muscle cramps", "insomnia",
  "frequent urination", "sneezing", "nasal congestion", "facial pain",
  "difficulty swallowing", "hearing loss", "bloating", "constipation", "gas",
  "mouth ulcers", "joint swelling", "muscle stiffness", "low back pain",
  "tingling in feet", "skin dryness", "excessive sweating", "rapid heartbeat",
  "cold hands", "brittle nails",
];
const DEMO_REGION_KEYWORDS = {
  Head: ["headache", "dizziness", "blurred vision", "sore throat", "runny nose",
    "ear pain", "eye redness", "facial pain", "hearing loss", "sneezing",
    "nasal congestion", "memory loss", "confusion", "seizures", "stiff neck",
    "sensitivity to light", "hoarseness", "difficulty swallowing"],
  Chest: ["cough", "chest pain", "shortness of breath", "wheezing",
    "palpitations", "rapid heartbeat"],
  Stomach: ["nausea", "vomiting", "abdominal pain", "diarrhea", "loss of appetite",
    "heartburn", "bloody stool", "bloating", "constipation", "gas",
    "mouth ulcers", "yellowing skin", "dark urine"],
  Arms: ["joint pain", "muscle weakness", "rash", "numbness", "tingling sensation",
    "tremor", "joint swelling", "muscle stiffness", "itching", "hives"],
  Legs: ["joint pain", "swelling", "muscle weakness", "leg swelling",
    "tingling in feet", "muscle cramps", "low back pain"],
};
const DEMO_DISEASES = [
  "Common Cold", "Influenza", "COVID-19", "Pneumonia", "Bronchitis", "Asthma",
  "COPD", "Tuberculosis", "Sinusitis", "Pharyngitis", "Strep Throat",
  "Allergic Rhinitis", "Laryngitis", "Tonsillitis", "Otitis Media",
  "Conjunctivitis", "GERD", "Gastritis", "Peptic Ulcer Disease",
  "Gastroenteritis", "Irritable Bowel Syndrome", "Crohn's Disease",
  "Ulcerative Colitis", "Celiac Disease", "Lactose Intolerance", "Appendicitis",
  "Diverticulitis", "Hepatitis", "Cirrhosis", "Gallstones", "Pancreatitis",
  "Hemorrhoids", "Food Poisoning", "Hypertension", "Hypotension",
  "Coronary Artery Disease", "Arrhythmia", "Heart Failure",
  "Deep Vein Thrombosis", "Varicose Veins", "Anemia", "Migraine",
  "Tension Headache", "Cluster Headache", "Epilepsy", "Stroke", "Vertigo",
  "Meniere's Disease", "Bell's Palsy", "Multiple Sclerosis",
  "Parkinson's Disease", "Chronic Fatigue Syndrome", "Arthritis",
  "Rheumatoid Arthritis", "Osteoarthritis", "Gout", "Fibromyalgia", "Lupus",
  "Osteoporosis", "Sciatica", "Herniated Disc", "Carpal Tunnel Syndrome",
  "Plantar Fasciitis", "Tendinitis", "Bursitis", "Psoriasis", "Eczema", "Acne",
  "Cellulitis", "Chicken Pox", "Measles", "Mumps", "Rubella", "Shingles",
  "Urinary Tract Infection", "Kidney Stones", "Cystitis", "Prostatitis",
  "Diabetes Mellitus", "Hypothyroidism", "Hyperthyroidism", "Anxiety Disorder",
  "Depression", "Panic Disorder", "Insomnia", "Dengue Fever", "Malaria",
  "Typhoid Fever", "Pleurisy", "Pneumothorax",
];

let backendAvailable = false;

const state = {
  step: 1,
  duration: null,
  severity: null,
  allSymptoms: DEMO_SYMPTOMS.slice().sort(),
  displayedChoices: [],
  selected: new Set(),
  prediction: null,
};

// ---------------------------------------------------------------------
// Boot: probe backend, load symptom list, render step 2 empty
// ---------------------------------------------------------------------
(async function init() {
  try {
    const health = await fetchJSON(`${API_BASE}/health`, {}, 1200);
    backendAvailable = true;
    document.getElementById("demoFlag").hidden = !health.demo_mode;
    const symptomsResp = await fetchJSON(`${API_BASE}/symptoms`);
    if (symptomsResp.symptoms?.length) state.allSymptoms = symptomsResp.symptoms;
  } catch (e) {
    backendAvailable = false;
    document.getElementById("demoFlag").hidden = false;
    document.getElementById("demoFlag").textContent =
      "DEMO DATA — backend not reachable, showing sample predictions only";
  }
  state.displayedChoices = state.allSymptoms.slice();
  renderChips();
  renderStepDots();
})();

function fetchJSON(url, opts = {}, timeoutMs = 4000) {
  const controller = new AbortController();
  const t = setTimeout(() => controller.abort(), timeoutMs);
  return fetch(url, { ...opts, signal: controller.signal })
    .then((r) => { clearTimeout(t); if (!r.ok) throw new Error(r.statusText); return r.json(); })
    .catch((e) => { clearTimeout(t); throw e; });
}

// ---------------------------------------------------------------------
// Step navigation + ECG progress
// ---------------------------------------------------------------------
const ECG_OFFSETS = { 1: 1000, 2: 720, 3: 380, 4: 0 };

function goToStep(n) {
  document.querySelectorAll(".panel").forEach((p) => (p.dataset.active = "false"));
  document.getElementById(`step${n}`).dataset.active = "true";
  state.step = n;
  document.getElementById("ecgFillPath").style.strokeDashoffset = ECG_OFFSETS[n];
  renderStepDots();
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (n === 3) renderReview();
}

function renderStepDots() {
  document.querySelectorAll(".step-dot").forEach((dot) => {
    const n = Number(dot.dataset.step);
    dot.dataset.state = n < state.step ? "done" : n === state.step ? "active" : "pending";
  });
}
document.querySelectorAll(".step-dot").forEach((dot) => {
  dot.addEventListener("click", () => {
    const n = Number(dot.dataset.step);
    if (n < state.step || (n === state.step)) goToStep(n);
  });
});

// ---------------------------------------------------------------------
// Step 1 — intake pills
// ---------------------------------------------------------------------
function wirePillRow(rowId, key) {
  const row = document.getElementById(rowId);
  row.querySelectorAll(".pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      row.querySelectorAll(".pill").forEach((p) => (p.dataset.selected = "false"));
      pill.dataset.selected = "true";
      state[key] = pill.dataset.value;
    });
  });
}
wirePillRow("durationRow", "duration");
wirePillRow("severityRow", "severity");

document.getElementById("toStep2").addEventListener("click", () => goToStep(2));
document.getElementById("backTo1").addEventListener("click", () => goToStep(1));

// ---------------------------------------------------------------------
// Step 2 — symptom picker (search + body figure + chips + tray)
// ---------------------------------------------------------------------
function renderChips() {
  const field = document.getElementById("chipField");
  field.innerHTML = "";
  state.displayedChoices.forEach((s) => {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.type = "button";
    chip.textContent = s;
    chip.dataset.selected = state.selected.has(s) ? "true" : "false";
    chip.addEventListener("click", () => toggleSymptom(s));
    field.appendChild(chip);
  });
  renderTray();
}

function renderTray() {
  const tray = document.getElementById("trayChips");
  tray.innerHTML = "";
  if (state.selected.size === 0) {
    tray.innerHTML = `<span class="tray-empty">Nothing yet</span>`;
    document.getElementById("toStep3").disabled = false; // still allow, review screen will warn
    return;
  }
  [...state.selected].sort().forEach((s) => {
    const chip = document.createElement("span");
    chip.className = "tray-chip";
    chip.innerHTML = `${s} <button type="button" aria-label="remove ${s}">×</button>`;
    chip.querySelector("button").addEventListener("click", () => toggleSymptom(s));
    tray.appendChild(chip);
  });
}

function toggleSymptom(s) {
  if (state.selected.has(s)) state.selected.delete(s);
  else state.selected.add(s);
  if (!state.displayedChoices.includes(s)) state.displayedChoices = [...state.displayedChoices, s].sort();
  renderChips();
}

document.getElementById("searchInput").addEventListener("input", async (e) => {
  const q = e.target.value.toLowerCase().trim();
  let matches;
  if (backendAvailable) {
    try {
      const resp = await fetchJSON(`${API_BASE}/symptoms?q=${encodeURIComponent(q)}`);
      matches = resp.symptoms;
    } catch { matches = localSearch(q); }
  } else {
    matches = localSearch(q);
  }
  const combined = new Set([...matches, ...state.selected]);
  state.displayedChoices = [...combined].sort();
  renderChips();
});
function localSearch(q) {
  return q === "" ? state.allSymptoms : state.allSymptoms.filter((s) => s.includes(q));
}

document.querySelectorAll(".figure-part").forEach((part) => {
  part.addEventListener("click", async () => {
    document.querySelectorAll(".figure-part").forEach((p) => (p.dataset.selected = "false"));
    const region = part.dataset.region;
    document.querySelectorAll(`.figure-part[data-region="${region}"]`).forEach((p) => (p.dataset.selected = "true"));

    let matches;
    if (backendAvailable) {
      try {
        const resp = await fetchJSON(`${API_BASE}/region/${encodeURIComponent(region)}`);
        matches = resp.symptoms;
      } catch { matches = DEMO_REGION_KEYWORDS[region] || []; }
    } else {
      matches = DEMO_REGION_KEYWORDS[region] || [];
    }
    const combined = new Set([...matches, ...state.selected]);
    state.displayedChoices = [...combined].sort();
    renderChips();
    document.getElementById("figureHint").textContent = matches.length
      ? `${matches.length} symptom${matches.length === 1 ? "" : "s"} suggested for ${region.toLowerCase()}`
      : `No matches for ${region.toLowerCase()} — try search instead`;
  });
});

document.getElementById("toStep3").addEventListener("click", () => goToStep(3));
document.getElementById("backTo2").addEventListener("click", () => goToStep(2));

// ---------------------------------------------------------------------
// Step 3 — review
// ---------------------------------------------------------------------
function renderReview() {
  const card = document.getElementById("reviewCard");
  const symptomsHtml = state.selected.size
    ? `<div class="review-tags">${[...state.selected].sort().map((s) => `<span class="review-tag">${s}</span>`).join("")}</div>`
    : `<span class="review-empty">No symptoms selected yet — go back and pick at least one.</span>`;

  card.innerHTML = `
    <div class="review-row"><div class="review-key">Symptoms</div><div class="review-val">${symptomsHtml}</div></div>
    <div class="review-row"><div class="review-key">Duration</div><div class="review-val">${state.duration || "—"}</div></div>
    <div class="review-row"><div class="review-key">Severity</div><div class="review-val">${state.severity || "—"}</div></div>
  `;
  document.getElementById("runAnalysis").disabled = state.selected.size === 0;
}

document.getElementById("runAnalysis").addEventListener("click", async () => {
  goToStep(4);
  await runAnalysis();
});

// ---------------------------------------------------------------------
// Step 4 — analyzing → results
// ---------------------------------------------------------------------
async function runAnalysis() {
  document.getElementById("analyzingState").hidden = false;
  document.getElementById("resultsState").hidden = true;
  animateAnalyzingPulse();

  let data;
  try {
    if (backendAvailable) {
      data = await fetchJSON(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symptoms: [...state.selected], duration: state.duration, severity: state.severity }),
      }, 15000);
    } else {
      data = demoPredict();
    }
  } catch (e) {
    data = demoPredict();
  }

  // hold on the "reading" animation a beat so it feels like something
  // actually happened, then reveal
  await sleep(1400);
  state.prediction = data;
  renderResults(data);
  document.getElementById("analyzingState").hidden = true;
  document.getElementById("resultsState").hidden = false;
}

function animateAnalyzingPulse() {
  const path = document.getElementById("analyzingPath");
  const texts = ["Reading signal…", "Matching pattern…", "Cross-checking symptoms…", "Weighing likelihoods…"];
  let i = 0;
  const textEl = document.getElementById("analyzingText");
  const interval = setInterval(() => {
    if (document.getElementById("analyzingState").hidden) { clearInterval(interval); return; }
    i = (i + 1) % texts.length;
    textEl.textContent = texts[i];
    path.setAttribute("d", randomEcgPath());
  }, 480);
}
function randomEcgPath() {
  const spikeX = 150 + Math.random() * 100;
  const h = 20 + Math.random() * 28;
  return `M0,50 L${spikeX - 20},50 L${spikeX - 8},${50 - h} L${spikeX + 4},${50 + h * 0.7} L${spikeX + 16},50 L400,50`;
}

function demoPredict() {
  const selected = [...state.selected];
  const seed = selected.sort().join(",").length + selected.length;
  const rng = mulberry32(seed || 1);
  const disease = DEMO_DISEASES[Math.floor(rng() * DEMO_DISEASES.length)];
  const base = 58 + rng() * 37;
  const others = DEMO_DISEASES.filter((d) => d !== disease).sort(() => rng() - 0.5).slice(0, 2);
  const top3 = [[disease, base], ...others.map((o) => [o, rng() * (base - 10) + 4])].sort((a, b) => b[1] - a[1]);
  const level = base >= 90 ? "Very High" : base >= 75 ? "High" : base >= 25 ? "Moderate" : "Low";
  return {
    status: "ok", demo: true, found_symptoms: selected, disease, confidence: base, confidence_level: level,
    top3,
    medical_info: {
      description: `${disease} is placeholder text — connect your trained model to backend/model/ for real predictions.`,
      precautions: "Rest, stay hydrated, monitor symptoms, seek care if they worsen.",
      diet: "Balanced diet, plenty of fluids.",
      medication: "Only take medication recommended by a professional.",
      lifestyle: "Prioritize sleep and reduce stress.",
      doctor: "Consult a doctor if symptoms are severe or persistent.",
    },
    lime_explanation: selected.slice(0, 5).map((s) => [s, (rng() - 0.4) * 0.8]),
  };
}
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

function renderResults(data) {
  if (data.status === "no_symptoms" || data.status === "low_confidence") {
    document.getElementById("resultDisease").textContent =
      data.status === "no_symptoms" ? "No symptoms detected" : "Confidence too low to call";
    document.getElementById("gaugeNumber").textContent = Math.round(data.confidence || 0);
    document.getElementById("gaugeFill").style.strokeDashoffset = 327;
    document.getElementById("top3Bars").innerHTML = "";
    document.getElementById("limeBars").innerHTML = "";
    document.getElementById("adviceGrid").innerHTML =
      `<div class="advice-card"><p class="advice-body">Add a few more symptoms and run the analysis again for a confident reading.</p></div>`;
    return;
  }

  document.getElementById("resultDisease").textContent = data.disease;

  const confidence = data.confidence ?? 0;
  const circumference = 327;
  const offset = circumference - (circumference * Math.min(confidence, 100)) / 100;
  animateNumber(document.getElementById("gaugeNumber"), Math.round(confidence));
  document.getElementById("gaugeFill").style.strokeDashoffset = offset;
  document.getElementById("gaugeLevel").textContent = data.confidence_level || "";

  const top3Wrap = document.getElementById("top3Bars");
  top3Wrap.innerHTML = "";
  (data.top3 || []).forEach(([name, prob], i) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-top"><span class="bar-name">${name}</span><span class="bar-value">${prob.toFixed(1)}%</span></div>
      <div class="bar-track"><div class="bar-fill" style="transition-delay:${i * 120}ms"></div></div>`;
    top3Wrap.appendChild(row);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      row.querySelector(".bar-fill").style.width = `${Math.min(prob, 100)}%`;
    }));
  });

  const limeWrap = document.getElementById("limeBars");
  limeWrap.innerHTML = "";
  if (data.lime_explanation && data.lime_explanation.length) {
    data.lime_explanation.forEach(([feature, weight], i) => {
      const pct = Math.min(Math.abs(weight) * 100, 100);
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <div class="bar-top"><span class="bar-name">${feature}</span><span class="bar-value">${weight >= 0 ? "+" : ""}${weight.toFixed(2)}</span></div>
        <div class="bar-track"><div class="bar-fill" data-neg="${weight < 0}" style="transition-delay:${i * 120}ms"></div></div>`;
      limeWrap.appendChild(row);
      requestAnimationFrame(() => requestAnimationFrame(() => {
        row.querySelector(".bar-fill").style.width = `${pct}%`;
      }));
    });
  } else {
    limeWrap.innerHTML = `<p class="advice-body">${data.lime_error ? "Explanation unavailable for this reading." : "No explanation available."}</p>`;
  }

  const adviceGrid = document.getElementById("adviceGrid");
  const labels = { description: "Description", precautions: "Precautions", diet: "Diet", medication: "Medication", lifestyle: "Lifestyle", doctor: "See a doctor if" };
  adviceGrid.innerHTML = "";
  const med = data.medical_info || {};
  Object.entries(labels).forEach(([key, label]) => {
    if (!med[key]) return;
    const card = document.createElement("div");
    card.className = "advice-card";
    card.innerHTML = `<p class="advice-title">${label}</p><p class="advice-body">${med[key]}</p>`;
    adviceGrid.appendChild(card);
  });
}

function animateNumber(el, target) {
  const start = 0;
  const duration = 900;
  const t0 = performance.now();
  function frame(t) {
    const p = Math.min((t - t0) / duration, 1);
    const eased = 1 - Math.pow(1 - p, 3);
    el.textContent = Math.round(start + (target - start) * eased);
    if (p < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------------
// PDF download + restart
// ---------------------------------------------------------------------
document.getElementById("downloadPdf").addEventListener("click", async () => {
  if (!state.prediction) return;
  if (!backendAvailable) {
    alert("PDF export needs the backend running (python app.py) with your model loaded.");
    return;
  }
  try {
    const resp = await fetch(`${API_BASE}/report`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prediction: state.prediction, duration: state.duration, severity: state.severity }),
    });
    if (!resp.ok) throw new Error("report failed");
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "medical_report.pdf"; a.click();
    URL.revokeObjectURL(url);
  } catch (e) {
    alert("Couldn't generate the PDF — check that the backend is running.");
  }
});

document.getElementById("restart").addEventListener("click", () => {
  state.duration = null;
  state.severity = null;
  state.selected.clear();
  state.displayedChoices = state.allSymptoms.slice();
  state.prediction = null;
  document.querySelectorAll(".pill").forEach((p) => (p.dataset.selected = "false"));
  document.getElementById("figureHint").textContent = "Tap a region to see related symptoms";
  document.querySelectorAll(".figure-part").forEach((p) => (p.dataset.selected = "false"));
  document.getElementById("searchInput").value = "";
  renderChips();
  goToStep(1);
});
