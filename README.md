# WebGuard AI – LLM and Streamlit Dashboard

## Included
- `dashboard/streamlit_app.py` – Streamlit dashboard; Simulation Panel removed.
- `llm/llm_config.py` – Ollama client using `llama3.2:1b`.
- `llm/root_cause_analysis.py` – structured LLM root-cause analysis.
- `data/parsed_logs.csv` – parsed website logs.
- `data/sample_incidents.json` – valid sample incident history.

## Setup (Windows PowerShell)
Run from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Ensure Ollama is installed and the model is available:

```powershell
ollama pull llama3.2:1b
ollama run llama3.2:1b
```

Keep Ollama running. In another terminal, activate `.venv` and start:

```powershell
streamlit run dashboard/streamlit_app.py
```

## Integration status
The dashboard currently uses a temporary shortlist rule: HTTP 5xx or response time >= 2 seconds. This is NOT Member 2's Isolation Forest prediction. Replace it with Member 2's prediction output when their file/interface is available.

The incident history currently uses `data/sample_incidents.json`. Connect Member 3's RAG-retrieved incidents when their output/interface is available.

The Simulation Panel has been removed. Current pages: Overview, Live Logs, Anomaly Detection, AI Root Cause Analysis, Incident History.
