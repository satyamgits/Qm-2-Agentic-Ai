# E-Commerce Profitability Decision Support

An interactive Streamlit management decision-support web application for diagnosing profitability leaks in e-commerce order data, identifying where management should intervene, and simulating the impact of corrective actions.

## Tech Stack & Environment

- **Python:** `3.12` (recorded in `.python-version` for cloud deployment)
- **Libraries:** `streamlit`, `pandas`, `numpy`, `plotly` (declared in `requirements.txt`)

### Local Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Privacy & Upload Handling

- **No local dataset assumption:** On startup, the app displays upload instructions rather than reading any local CSV file.
- **In-memory, session-isolated processing:** Uploaded CSV files are parsed and analyzed strictly in server memory (`io.BytesIO`) inside `st.session_state`.
- **No persistence or shared caching:** Uploads and derived tables are never written to disk, logged, transmitted externally, or placed in `@st.cache_data` / `@st.cache_resource`.
- **Automatic state reset:** Removing or replacing an uploaded file clears all previously stored dataset and filter state.
- **Classroom notice:** Users are advised not to upload confidential or personal data.
