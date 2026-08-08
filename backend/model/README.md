# Drop your trained artifacts here

The server checks this folder on startup and switches from **demo mode**
to **real predictions** automatically the moment these files exist —
no code changes needed.

| File | What it is |
|---|---|
| `medical_model.pkl` | The trained classifier (`joblib.dump(model, ...)`) |
| `encoder.pkl` | The `LabelEncoder` fit on the `diseases` column |
| `feature_names.pkl` | Ordered list of symptom column names used to train the model |
| `disease_info.csv` | Columns: `disease, description, medication, precautions, diet, lifestyle, doctor` |
| `Diseases_and_Symptoms_dataset.csv` *(optional)* | Used only as LIME's background distribution. A random sample of a few hundred rows works fine and keeps the folder small — full precision isn't needed here. |

Restart `python app.py` after adding files. Check `/api/health` — it
returns `"demo_mode": false` once everything loads correctly.
