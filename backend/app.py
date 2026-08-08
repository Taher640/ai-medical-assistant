import os
# -*- coding: utf-8 -*-
"""
AI Medical Assistant - Backend API
-----------------------------------
This is the same prediction pipeline from the original notebook
(match_symptoms_to_vector -> model.predict / predict_proba -> LIME ->
medical_info lookup -> PDF report), exposed as a small Flask API instead
of Gradio callbacks, so the animated frontend can call it over HTTP.

DROP-IN MODEL FILES
--------------------
Put these in backend/model/ and restart the server:
    medical_model.pkl                    (the trained classifier)
    encoder.pkl                          (LabelEncoder for disease names)
    feature_names.pkl                    (ordered list of symptom columns)
    disease_info.csv                     (disease, description, medication,
                                           precautions, diet, lifestyle, doctor)
    Diseases_and_Symptoms_dataset.csv    (optional - only used as LIME's
                                           background distribution; a few
                                           hundred sample rows is plenty)

If any of these are missing, the server starts in DEMO MODE: every
endpoint still responds with realistic, clearly-labeled placeholder data
so the frontend is always fully demoable. /api/health reports which mode
is active.
"""

import re
import tempfile
import random
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
)

app = Flask(__name__)
CORS(app)

MODEL_DIR = Path(__file__).parent / "model"

# ---------------------------------------------------------------------------
# 1. Load real artifacts if present, otherwise fall back to demo mode
# ---------------------------------------------------------------------------
model = encoder = feature_names = medical_info = X_train_bg = None
DEMO_MODE = True

try:
    model = joblib.load(MODEL_DIR / "medical_model.pkl")
    encoder = joblib.load(MODEL_DIR / "encoder.pkl")
    feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")

    info_path = MODEL_DIR / "disease_info.csv"
    if info_path.exists():
        medical_info = pd.read_csv(info_path)
        medical_info["disease"] = medical_info["disease"].str.lower().str.strip()
    else:
        medical_info = pd.DataFrame(columns=["disease"])

    bg_path = MODEL_DIR / "Diseases_and_Symptoms_dataset.csv"
    if bg_path.exists():
        bg_df = pd.read_csv(bg_path, nrows=500)
        drop_cols = [c for c in ["diseases", "Symptoms"] if c in bg_df.columns]
        X_train_bg = bg_df.drop(columns=drop_cols).reindex(columns=feature_names, fill_value=0)

    DEMO_MODE = False
    print(f"[startup] Loaded real model - {len(feature_names)} symptoms, "
          f"{len(encoder.classes_)} diseases.")
except Exception as e:
    print(f"[startup] Model artifacts not found or failed to load ({e}). "
          f"Starting in DEMO MODE.")

# Symptom lookup dict (readable label -> raw column), same shape as the notebook
if feature_names:
    readable_to_raw = {c.replace("_", " ").lower(): c for c in feature_names}
else:
    DEMO_SYMPTOMS = [
        "fever", "cough", "headache", "fatigue", "nausea", "vomiting",
        "chest pain", "shortness of breath", "dizziness", "joint pain",
        "abdominal pain", "sore throat", "runny nose", "muscle weakness",
        "loss of appetite", "chills", "diarrhea", "back pain", "rash",
        "blurred vision", "swelling", "night sweats", "anxiety", "wheezing",
        "hoarseness", "ear pain", "eye redness", "heartburn", "bloody stool",
        "yellowing skin", "dark urine", "painful urination", "increased thirst",
        "unexplained weight loss", "weight gain", "hair loss",
        "cold intolerance", "heat intolerance", "tremor", "palpitations",
        "leg swelling", "numbness", "tingling sensation", "memory loss",
        "confusion", "seizures", "itching", "hives", "sensitivity to light",
        "stiff neck", "muscle cramps", "insomnia", "frequent urination",
        "sneezing", "nasal congestion", "facial pain", "difficulty swallowing",
        "hearing loss", "bloating", "constipation", "gas", "mouth ulcers",
        "joint swelling", "muscle stiffness", "low back pain",
        "tingling in feet", "skin dryness", "excessive sweating",
        "rapid heartbeat", "cold hands", "brittle nails",
    ]
    readable_to_raw = {s: s.replace(" ", "_") for s in DEMO_SYMPTOMS}

ALL_SYMPTOMS_READABLE = sorted(readable_to_raw.keys())

DEMO_DISEASES = [
    "Common Cold", "Influenza", "COVID-19", "Pneumonia", "Bronchitis", "Asthma",
    "COPD", "Tuberculosis", "Sinusitis", "Pharyngitis", "Strep Throat",
    "Allergic Rhinitis", "Laryngitis", "Tonsillitis", "Otitis Media",
    "Conjunctivitis", "GERD", "Gastritis", "Peptic Ulcer Disease",
    "Gastroenteritis", "Irritable Bowel Syndrome", "Crohn's Disease",
    "Ulcerative Colitis", "Celiac Disease", "Lactose Intolerance",
    "Appendicitis", "Diverticulitis", "Hepatitis", "Cirrhosis", "Gallstones",
    "Pancreatitis", "Hemorrhoids", "Food Poisoning", "Hypertension",
    "Hypotension", "Coronary Artery Disease", "Arrhythmia", "Heart Failure",
    "Deep Vein Thrombosis", "Varicose Veins", "Anemia", "Migraine",
    "Tension Headache", "Cluster Headache", "Epilepsy", "Stroke", "Vertigo",
    "Meniere's Disease", "Bell's Palsy", "Multiple Sclerosis",
    "Parkinson's Disease", "Chronic Fatigue Syndrome", "Arthritis",
    "Rheumatoid Arthritis", "Osteoarthritis", "Gout", "Fibromyalgia", "Lupus",
    "Osteoporosis", "Sciatica", "Herniated Disc", "Carpal Tunnel Syndrome",
    "Plantar Fasciitis", "Tendinitis", "Bursitis", "Psoriasis", "Eczema",
    "Acne", "Cellulitis", "Chicken Pox", "Measles", "Mumps", "Rubella",
    "Shingles", "Urinary Tract Infection", "Kidney Stones", "Cystitis",
    "Prostatitis", "Diabetes Mellitus", "Hypothyroidism", "Hyperthyroidism",
    "Anxiety Disorder", "Depression", "Panic Disorder", "Insomnia",
    "Dengue Fever", "Malaria", "Typhoid Fever", "Pleurisy", "Pneumothorax",
]

BODY_REGION_KEYWORDS = {
    "Head": ["headache", "migraine", "dizz", "vision", "blurr", "ear", "nose",
             "throat", "neck", "face", "vertigo", "smell", "eye", "sneez",
             "congestion", "memory", "confusion", "seizure", "light",
             "hoarse", "swallow", "hearing"],
    "Chest": ["chest", "cough", "breath", "wheez", "palpitation", "lung",
              "heart", "heartbeat"],
    "Stomach": ["stomach", "abdomin", "nausea", "vomit", "diarrhea", "bloat",
                "constipation", "appetite", "belly", "digest", "heartburn",
                "stool", "gas", "mouth ulcer", "yellowing", "dark urine"],
    "Arms": ["arm", "shoulder", "wrist", "hand", "elbow", "finger", "numbness",
             "tingling sensation", "tremor", "joint swelling",
             "muscle stiffness", "itching", "hives", "rash"],
    "Legs": ["leg", "knee", "ankle", "calf", "foot", "feet", "thigh", "joint",
             "swelling", "cramps", "back pain"],
}

_EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\u2190-\u21FF\u2700-\u27BF]+", flags=re.UNICODE,
)


def _clean(text):
    return _EMOJI_PATTERN.sub("", str(text or "")).strip()


# ---------------------------------------------------------------------------
# 2. Prediction pipeline (mirrors compute_prediction from the notebook)
# ---------------------------------------------------------------------------

def get_medical_info_dict(disease):
    if medical_info is None or "disease" not in medical_info.columns:
        return {}
    try:
        row = medical_info[medical_info["disease"] == disease.lower().strip()]
        if len(row) == 0:
            return {}
        row = row.iloc[0]
        fields = ["description", "medication", "precautions", "diet", "lifestyle", "doctor"]
        return {f: row[f] for f in fields if f in medical_info.columns and pd.notna(row[f])}
    except Exception:
        return {}


def compute_prediction_demo(selected_readable):
    """Deterministic-looking but clearly fabricated response, used only
    when no real model is loaded, so the UI always has something real
    shaped to animate."""
    rng = random.Random(",".join(sorted(selected_readable)))  # stable per selection
    disease = rng.choice(DEMO_DISEASES)
    base = rng.uniform(58, 95)
    others = rng.sample([d for d in DEMO_DISEASES if d != disease], 2)
    top3 = sorted(
        [(disease, base)] + [(o, rng.uniform(4, base - 10)) for o in others],
        key=lambda x: -x[1],
    )
    level = ("Very High" if base >= 90 else "High" if base >= 75
              else "Moderate" if base >= 25 else "Low")
    lime = [(s, round(rng.uniform(-0.4, 0.6), 2)) for s in selected_readable[:5]]
    return {
        "status": "ok",
        "demo": True,
        "found_symptoms": selected_readable,
        "disease": disease,
        "confidence": base,
        "confidence_level": level,
        "top3": top3,
        "medical_info": {
            "description": f"{disease} is a placeholder condition shown because no trained "
                            f"model is loaded yet - drop your .pkl files into backend/model/.",
            "precautions": "Rest, stay hydrated, monitor symptoms, seek care if they worsen.",
            "diet": "Balanced diet, plenty of fluids.",
            "medication": "Only take medication recommended by a professional.",
            "lifestyle": "Prioritize sleep and reduce stress.",
            "doctor": "Consult a doctor if symptoms are severe or persistent.",
        },
        "lime_explanation": lime,
        "lime_error": None,
    }


def compute_prediction(selected_readable):
    if DEMO_MODE:
        return compute_prediction_demo(selected_readable)

    patient = np.zeros(len(feature_names))
    found = []
    for label in selected_readable:
        raw = readable_to_raw.get(label)
        if raw and raw in feature_names:
            patient[feature_names.index(raw)] = 1
            found.append(label)

    if not found:
        return {"status": "no_symptoms"}

    patient_df = pd.DataFrame([patient], columns=feature_names)
    pred = model.predict(patient_df)[0]
    disease = encoder.inverse_transform([pred])[0]

    data = {
        "status": "ok", "demo": False, "found_symptoms": found, "disease": disease,
        "confidence": None, "confidence_level": None, "top3": [],
        "medical_info": {}, "lime_explanation": [], "lime_error": None,
    }

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(patient_df)[0]
        confidence = float(proba[pred] * 100)
        if confidence < 20:
            data["status"] = "low_confidence"
            data["confidence"] = confidence
            return data
        data["confidence"] = confidence
        data["confidence_level"] = (
            "Very High" if confidence >= 90 else
            "High" if confidence >= 75 else
            "Moderate" if confidence >= 25 else "Low"
        )
        top_idx = np.argsort(proba)[-3:][::-1]
        data["top3"] = [(encoder.inverse_transform([i])[0], float(proba[i] * 100)) for i in top_idx]

    data["medical_info"] = get_medical_info_dict(disease)

    if X_train_bg is not None:
        try:
            from lime.lime_tabular import LimeTabularExplainer
            explainer = LimeTabularExplainer(
                X_train_bg.values, feature_names=feature_names,
                class_names=encoder.classes_, mode="classification",
            )
            explanation = explainer.explain_instance(
                patient_df.iloc[0].values, model.predict_proba, num_features=5,
            )
            data["lime_explanation"] = explanation.as_list()
        except Exception as e:
            data["lime_error"] = str(e)

    return data


# ---------------------------------------------------------------------------
# 3. PDF report (mirrors generate_pdf_report from the notebook)
# ---------------------------------------------------------------------------

def generate_pdf_report(data, duration=None, severity=None):
    if not data or data.get("status") not in ("ok", "low_confidence"):
        return None

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Title2", parent=styles["Title"], textColor=colors.HexColor("#12231F"))
    heading_style = ParagraphStyle("H2", parent=styles["Heading2"], textColor=colors.HexColor("#2F8F7A"),
                                    spaceBefore=12, spaceAfter=6)
    body_style = ParagraphStyle("Body2", parent=styles["Normal"], fontSize=10.5, leading=15)
    disclaimer_style = ParagraphStyle("Disc", parent=styles["Normal"], fontSize=8.5,
                                       textColor=colors.grey, leading=12)

    tmp_path = Path(tempfile.gettempdir()) / f"medical_report_{int(datetime.now().timestamp())}.pdf"
    doc = SimpleDocTemplate(str(tmp_path), pagesize=letter,
                             topMargin=0.75 * inch, bottomMargin=0.75 * inch,
                             leftMargin=0.75 * inch, rightMargin=0.75 * inch)
    story = [
        Paragraph("AI Medical Assistant — Patient Report", title_style),
        Paragraph(datetime.now().strftime("Generated on %B %d, %Y at %I:%M %p"), body_style),
        Spacer(1, 12),
        HRFlowable(width="100%", color=colors.HexColor("#2F8F7A")),
        Spacer(1, 12),
    ]

    intake_rows = [["Symptoms Reported", _clean(", ".join(data.get("found_symptoms", [])))]]
    if duration:
        intake_rows.append(["Duration", _clean(duration)])
    if severity:
        intake_rows.append(["Severity", _clean(severity)])
    intake_table = Table(
        [[Paragraph(f"<b>{r[0]}</b>", body_style), Paragraph(r[1], body_style)] for r in intake_rows],
        colWidths=[1.6 * inch, 4.6 * inch],
    )
    intake_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF3F1")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [intake_table, Spacer(1, 16)]

    if data["status"] == "low_confidence":
        story.append(Paragraph("Low Confidence Prediction", heading_style))
        story.append(Paragraph(
            f"Confidence was only {data['confidence']:.1f}% with these symptoms — "
            "too low for a reliable prediction. Add more symptoms and try again.", body_style))
    else:
        story.append(Paragraph("Predicted Condition", heading_style))
        story.append(Paragraph(f"<b>{_clean(data['disease'])}</b>", body_style))
        story.append(Spacer(1, 6))
        if data.get("confidence") is not None:
            story.append(Paragraph(
                f"Confidence: <b>{data['confidence']:.2f}%</b> ({_clean(data['confidence_level'])})",
                body_style))
        if data.get("top3"):
            story.append(Spacer(1, 8))
            story.append(Paragraph("Top 3 Predictions", heading_style))
            rows = [["#", "Condition", "Probability"]]
            for i, (name, prob) in enumerate(data["top3"], 1):
                rows.append([str(i), _clean(name), f"{prob:.2f}%"])
            t = Table(rows, colWidths=[0.4 * inch, 3.8 * inch, 1.6 * inch])
            t.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12231F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(t)

        med = data.get("medical_info", {})
        if med:
            story.append(Spacer(1, 10))
            story.append(Paragraph("Advice", heading_style))
            labels = {"description": "Description", "precautions": "Precautions",
                      "diet": "Diet Recommendations", "medication": "Medication Guidance",
                      "lifestyle": "Lifestyle Advice", "doctor": "When to See a Doctor"}
            for field, label in labels.items():
                if field in med:
                    story.append(Paragraph(f"<b>{label}:</b> {_clean(med[field])}", body_style))
                    story.append(Spacer(1, 4))

    story += [
        Spacer(1, 16), HRFlowable(width="100%", color=colors.lightgrey), Spacer(1, 8),
        Paragraph(
            "Disclaimer: This report is generated by a machine learning model trained on a "
            "public dataset. It is intended for educational purposes only and should not "
            "replace professional medical advice, diagnosis, or treatment. If symptoms are "
            "severe or persistent, consult a qualified healthcare professional.",
            disclaimer_style),
    ]
    doc.build(story)
    return str(tmp_path)


# ---------------------------------------------------------------------------
# 4. Routes

@app.route("/")
def index():
    return send_from_directory("../frontend", "index.html")

@app.route("/<path:path>")
def frontend_files(path):
    return send_from_directory("../frontend", path)

# ---------------------------------------------------------------------------

@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "demo_mode": DEMO_MODE,
        "symptom_count": len(ALL_SYMPTOMS_READABLE),
        "disease_count": len(encoder.classes_) if encoder is not None else len(DEMO_DISEASES),
    })


@app.route("/api/symptoms")
def symptoms():
    q = (request.args.get("q") or "").lower().strip()
    matches = [s for s in ALL_SYMPTOMS_READABLE if q in s] if q else ALL_SYMPTOMS_READABLE
    return jsonify({"symptoms": matches})


@app.route("/api/region/<region>")
def region(region):
    keywords = BODY_REGION_KEYWORDS.get(region, [])
    matches = [s for s in ALL_SYMPTOMS_READABLE if any(k in s for k in keywords)]
    return jsonify({"region": region, "symptoms": matches})


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True) or {}
    selected = payload.get("symptoms") or []
    duration = payload.get("duration")
    severity = payload.get("severity")

    if not selected:
        return jsonify({"status": "no_symptoms"})

    data = compute_prediction(selected)
    data["duration"] = duration
    data["severity"] = severity
    return jsonify(data)


@app.route("/api/report", methods=["POST"])
def report():
    payload = request.get_json(force=True) or {}
    data = payload.get("prediction")
    duration = payload.get("duration")
    severity = payload.get("severity")
    if not data:
        return jsonify({"error": "No prediction to export yet."}), 400

    path = generate_pdf_report(data, duration=duration, severity=severity)
    if not path:
        return jsonify({"error": "Could not generate report for this result."}), 400
    return send_file(path, as_attachment=True, download_name="medical_report.pdf")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
