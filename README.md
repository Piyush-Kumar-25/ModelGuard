# ModelGuard — Reliability Workbench

The Streamlit UI is separate from the previously verified ModelGuard FastAPI v1.0.1 backend. The backend source and its tests are included unchanged. This is a local workspace, not a hosted or access-controlled deployment.

## Start on Windows (PowerShell)

Extract the ZIP and open the extracted folder. Use Python 3.12 and open two terminals in that folder.

**Terminal 1 — backend**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -r frontend\requirements.txt
# Optional: enable all native candidates.
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-optional.txt
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location backend
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

**Terminal 2 — frontend**

```powershell
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location frontend
& $python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open [http://localhost:8501](http://localhost:8501). Activation is not required. If you already have a compatible FastAPI instance, install only the frontend requirements and run Terminal 2.

## macOS / Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt -r frontend/requirements.txt
# Optional: .venv/bin/python -m pip install -r backend/requirements-optional.txt
# From the extracted folder, in separate terminals:
(cd backend && ../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1)
(cd frontend && ../.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501)
```

Set `MODELGUARD_API_URL` in the frontend process environment to use another trusted FastAPI address. The default is `http://127.0.0.1:8000`. Keep the unauthenticated API and browser interface on loopback for the local scope.

## First run

1. Click **Load Wine demo** or create a project and upload a labelled CSV.
2. In **DataDoctor**, confirm the target for your CSV, then run the audit. The demo is preconfigured. Review audit warnings before training.
3. In **Model Bench**, train candidates and inspect the frozen selected model, its validation comparison and final holdout evidence.
4. Run **ModelShield**, **DataTwin**, or **ExperimentLab** as needed. A challenger does not replace the incumbent until an explicit successful promotion.
5. In **DriftWatch**, submit a distinct batch. Use the demo’s held-out batch if trying the Wine project. Confirm ground truth only if those values are true outcomes, or attach a delayed-label CSV with the stable record ID. Trigger another analysis after a mapping or label update.
6. In **Reports & exports**, inspect the reliability dimensions and download the report, model card or eligible bundle. CSV inference also calls FastAPI.

The Wine demo uses the 178-record, three-class Wine Recognition dataset distributed with scikit-learn (UCI Machine Learning Repository, Wine dataset). The frontend holds back roughly one quarter of the records for offline monitoring and sends the remaining reference rows to the backend. The sample is optional; no training or reliability report is precomputed.

## Notes

- Each local project begins with one reference upload. To start with a different reference in the UI, create another project. Save the project ID to resume it from the sidebar; keep both processes pointed at the same persistent backend data directory.
- Backend jobs keep running if the user changes page; the active job ID is kept in the URL for browser reload. Interrupted jobs and optional model skips are handled in the UI.
- The sidebar colors are module cues, not status cues. Result states include text, and decorative motion is disabled when the browser requests reduced motion.
- Model fitting, eligibility, reports, reliability thresholds, and persistence remain backend responsibilities. See `backend/docs/API_CONTRACTS.md` for the interface.
