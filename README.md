# Anamnesis — AI Symptom Assistant

A full-stack rebuild of your Gradio symptom-checker: a Flask API that
runs the same prediction pipeline (symptom matching → model →
confidence/top-3 → LIME → medical info → PDF report), and an animated
single-page frontend in front of it.

```
ai_medical_assistant_web/
├── backend/
│   ├── app.py                 Flask API — mirrors compute_prediction(),
│   │                          generate_pdf_report(), region suggestions
│   ├── requirements.txt
│   └── model/                 <- put your .pkl files + CSVs here
│       └── README.md          exact file names it looks for
└── frontend/
    ├── index.html
    ├── style.css
    └── script.js               no build step — plain HTML/CSS/JS
```

## Run it

**1. Backend**
```bash
cd backend
pip install -r requirements.txt
python app.py
```
Starts on `http://localhost:5000`. Visit `http://localhost:5000/api/health` —
if `demo_mode` is `true`, it hasn't found your model files yet (see
`backend/model/README.md`). Everything still works with clearly-labeled
placeholder predictions so you can present the flow either way.

**2. Frontend**

Just open `frontend/index.html` in a browser — no build tools, no server
required. If it can't reach the backend (e.g. you open it standalone,
or CORS blocks a `file://` origin in your browser), it automatically
runs on a small built-in demo dataset so the wizard, animations, and
results screen still work end to end. If you want it served rather
than opened directly:
```bash
cd frontend
python -m http.server 8080
```

## What changed from the notebook

- Same pipeline, exposed as HTTP endpoints (`/api/predict`, `/api/report`,
  `/api/region/<name>`, `/api/symptoms`) instead of Gradio callbacks.
- The 4-step wizard (intake → body-region/symptom picker → review →
  results) is preserved, restyled, and given a signature ECG "vitals
  strip" that tracks progress and animates through a heartbeat read
  when a prediction comes back.
- PDF export logic (ReportLab) is unchanged — same report layout, now
  streamed back from `/api/report`.

## Next steps

Drop your `medical_model.pkl`, `encoder.pkl`, `feature_names.pkl`, and
`disease_info.csv` into `backend/model/` (see that folder's README),
restart the server, and every prediction becomes real.
