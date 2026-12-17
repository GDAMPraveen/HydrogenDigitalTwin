# Uncertainty-Aware Explainable Digital Twin for Resilient Green Hydrogen Production (PEM Electrolysis)

A modular, physics-informed AI Digital Twin for a **1 MW Proton Exchange Membrane (PEM) Green Hydrogen plant** powered by Wind and Solar PV. Every incoming sensor packet is wrapped in a uniquely tagged **`TwinFrame`** and processed sequentially through five synchronized layers—**Physics → Hybrid Forecasting → Resilience & OOD → Uncertainty Quantification → Local XAI**—streaming live into an interactive **3D Industrial SCADA Dashboard** and **Streamlit Analytics App**.

---

## Live Deployment

| Component | Platform | Live Endpoint |
| :--- | :--- | :--- |
| **3D Industrial SCADA Dashboard** | Vercel (React + Vite + Three.js) | [https://hydrogen-digital-twin.vercel.app](https://hydrogen-digital-twin.vercel.app) |
| **FastAPI + WebSocket Backend** | Render (Docker / Python 3.12) | [https://hydrogendigitaltwin.onrender.com](https://hydrogendigitaltwin.onrender.com) |
| **API Health Check** | Render | [https://hydrogendigitaltwin.onrender.com/v1/health](https://hydrogendigitaltwin.onrender.com/v1/health) |
| **Interactive API Docs (Swagger)** | Render | [https://hydrogendigitaltwin.onrender.com/docs](https://hydrogendigitaltwin.onrender.com/docs) |

*(Note: The Render backend runs on the free tier and may take ~30 seconds to wake up on the first request.)*

---

## System Architecture

```text
Wind + Solar PV + BESS → EMS Dispatch → PEM Stack → BoP & 350-Bar H₂ Storage
                                           │
                                           ▼
Sensor Packet (frame_id, step_index, raw_sensors)
   └─► 1. Physics Engine        (Faraday's law, DC power, mass/thermal/water/gas balance)
   └─► 2. Hybrid Forecaster     (Physics-Residual HistGradientBoosting / Ridge, bounded >= 0)
   └─► 3. Resilience Layer      (Live sensor-fault detection + Isolation Forest OOD)
   └─► 4. Uncertainty Layer     (Adaptive Aleatoric CQR intervals + Epistemic OOD score)
   └─► 5. Local XAI Layer       (Per-frame root-cause attribution + LOEO permutation importance)
   └─► Synchronized TwinFrame   (FastAPI WebSocket → 3D React/Three.js SCADA | Streamlit | Reports)
```

---

## Key Capabilities

* **Real-Time 3D Industrial SCADA (`frontend/`):** Interactive React + Three.js + Tailwind CSS facility featuring spinning wind turbines (tied to `wind_kw`), solar PV farm, ISO BESS container with live SoC indicator, PEM electrolyzer skid with status beacon, 350-bar H₂ storage vessels, deionized water tank, control room, and H₂ tube-trailer bay—synced to a dynamic day/night sky and camera presets.
* **Live Streaming & Fault Injection (`src/api/`):** FastAPI + WebSocket server (`ws://.../ws/plant/stream`) with Play/Pause/Reset/Speed controls, live fault injection (`CURRENT_SENSOR_FAULT`, `HIGH_WIND_OOD`), real-time H₂ & voltage predictions with 90% CQR bounds, and per-frame XAI attribution.
* **Electrolyzer-to-Storage Mass Balance (`src/plant/`):** Multi-day Wind + Solar plant simulator reconciling produced H₂, 1.5% PSA dryer purge loss, industrial offtake, and net stored mass at every 15-minute step.
* **Date-Range Operational Reports:** Select any `From` → `To` date window (up to 90 days) to dynamically simulate and download multi-page **EDA Audit PDFs** (`.pdf`), timestamped **telemetry CSVs** (`.csv`), and executive **Markdown reports** (`.md`).
* **IBM watsonx.ai Diagnostic Copilot (`src/copilot/`):** On-demand operational root-cause diagnosis powered by `meta-llama/llama-3-3-70b-instruct` via the IBM watsonx.ai Sydney REST Chat API.
* **Cloud-Ready Deployment (`Dockerfile`):** Containerized FastAPI + WebSocket backend deployed on **Render** with dynamic `PORT` support, paired with the 3D React/Vite frontend on **Vercel**.

---

## Key Validated Results (12-Fold Leave-One-Experiment-Out on NLR Wind Datasets)

* **Feature Ablation (`no_history` vs. `full`):** Removing lag/rolling target history improved Ridge LOEO Macro MAE by **14.0%** (`0.1921` vs. `0.2234 kg/hr`) and stabilized the high-wind outlier fold (`windIEA3.4-9ms-A_1-400.csv`).
* **Physics–AI Hybrid vs. Pure AI:** Training-only Faraday calibration converged to $k_{\text{eff}} \approx 196.2 - 196.5$ across all 12 folds. Anchoring `HistGradientBoosting` to Faraday's law (`physics_residual`) outperformed Pure AI on every multi-step horizon with **0 physically inadmissible (<0) predictions**:

| Horizon | Hybrid MAE (kg/hr) | Pure AI MAE (kg/hr) | Persistence MAE (kg/hr) | Hybrid Gain vs. Pure AI | Neg. Preds (Hybrid) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1 step** | 0.1920 *(Ridge)* / 0.1982 *(HGB)* | 0.2017 *(HGB)* | 0.2320 | -1.7% *(HGB)* | **0** |
| **3 steps** | **0.3300** | 0.3387 | 0.5669 | **-2.6%** | **0** |
| **5 steps** | **0.4263** | 0.4451 | 0.8853 | **-4.2%** | **0** |
| **10 steps** | **0.7711** | 0.8243 | 1.5973 | **-6.5%** | **0** |

* **Uncertainty & OOD Coupling:** Split Conformal Prediction achieved **88.0%–90.1% mean LOEO coverage** (90% target) across horizons 1–10. Isolation Forest independently flagged `windIEA3.4-9ms-A_1-400.csv` #1 at **57.4% OOD**, catching the exact regime where conformal coverage dropped to 45%–52%.
* **Sensor-Fault Resilience:** Voltage faults had minimal impact (`0.198 → 0.242` MAE), whereas missing/stuck stack current caused a 10×–15× error spike (`2.07–3.11` MAE), motivating live current-sensor health checks.
* **Explainability (XAI):** LOEO Permutation Importance confirmed the hybrid model relies primarily on the live **Faraday physics residual** (`+1.36 kg/hr`), followed by **Wind Turbine Power** (`+0.094`) and **PT307 Pressure** (`+0.072`).

---

## Repository Structure

```text
HydrogenDigitalTwin/
├── app.py                              # Streamlit Benchmark & Real-Time Plotly Dashboard
├── Dockerfile                          # IBM Cloud Code Engine container definition (port 8080)
├── requirements.txt                    # Python dependencies
├── frontend/                           # React + Vite + Tailwind + Three.js 3D SCADA UI
│   └── src/
│       ├── App.jsx                     # Responsive SCADA HUD, XAI, Mass Balance & Recharts
│       └── PlantScene3D.jsx            # 3D Plant, Day/Night Sky, Camera Presets & Flow Pipes
├── src/
│   ├── api/                            # FastAPI + WebSocket streaming server (server.py)
│   ├── plant/                          # Wind/Solar grid, EMS/BESS, BoP/Storage, date-range reports
│   ├── physics/                        # 7 validated PEM physics modules (Faraday, thermal, gas, water, etc.)
│   ├── integration/                    # PEMPhysicsEngine + HybridPEMForecaster
│   ├── forecasting/                    # Data prep, feature engineering, multi-horizon pipeline
│   ├── uncertainty/                    # Split Conformal Prediction & Adaptive CQR
│   ├── resilience/                     # Isolation Forest OOD & sensor-fault injection
│   └── digital_twin/                   # Tagged TwinFrame contract & sequential DigitalTwinOrchestrator
├── scripts/                            # Reproducible LOEO ablation, hybrid, uncertainty, resilience & XAI benchmarks
├── tests/                              # 105 unit & integration tests (pytest)
└── reports/                            # Saved LOEO benchmark CSVs & validation notes
```

---

## Quickstart

### 1. Backend Setup & Test Suite

```bash
pip install -r requirements.txt

# Run the full 105-test suite
python -m pytest

# Start the FastAPI + WebSocket streaming server (port 8080)
uvicorn src.api.server:app --reload --port 8080
```

* Interactive API docs: `http://127.0.0.1:8080/docs`
* Health check: `http://127.0.0.1:8080/v1/health`

### 2. Launch the 3D Industrial SCADA Frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser.

### 3. Optional: Launch the Streamlit Benchmark Dashboard

```bash
streamlit run app.py
```

### 4. Reproducing LOEO Benchmarks

```bash
python -m scripts.ridge_feature_ablation
python -m scripts.run_hybrid_loeo --horizons 1 3 5 10
python -m scripts.run_uncertainty_loeo --horizons 1 3 5 10 --alpha 0.10
python -m scripts.run_resilience_benchmark --horizon 1
python -m scripts.run_xai_analysis --horizon 1 --repeats 5
```

### 5. Docker / IBM Cloud Code Engine

```bash
docker build -t pem-digital-twin .
docker run -p 8080:8080 pem-digital-twin
```