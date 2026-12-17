"""FastAPI + WebSocket streaming server for the Green Hydrogen PEM Digital Twin.

Run locally from project root:
uvicorn src.api.server:app --reload --port 8080
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response

from src.plant.plant_simulator import GreenHydrogenPlantSimulator
from pydantic import BaseModel
from src.copilot import WatsonxDiagnosticAdvisor
from src.plant.reporting import generate_period_csv, generate_period_pdf, generate_period_report


STATE: dict[str, Any] = {"plant_df": None}
ADVISOR = WatsonxDiagnosticAdvisor()


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE["plant_df"] = GreenHydrogenPlantSimulator().run(
        start_date="2026-11-01", days=7, freq_minutes=15, seed=42
    )
    yield


app = FastAPI(
    title="PEM Green Hydrogen Digital Twin API",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_plant_df() -> pd.DataFrame:
    df = STATE.get("plant_df")
    if df is None or df.empty:
        raise HTTPException(status_code=503, detail="Plant simulation not initialized.")
    return df


def _serialize_row(
    row: pd.Series,
    prev_row: pd.Series | None = None,
    fault_mode: str = "NONE",
) -> dict[str, Any]:
    data = row.to_dict()
    step = int(row["step"])
    data["frame_id"] = f"FRM-{step:06d}"
    data["timestamp"] = str(row["timestamp"])
    for k, v in data.items():
        if pd.isna(v):
            data[k] = None

    actual_h2 = float(row["h2_rate_kg_hr"])
    actual_v = float(row["stack_voltage_v"])
    actual_i = float(row["stack_current_a"])
    wind_kw = float(row["wind_kw"])
    solar_kw = float(row["solar_kw"])
    tank_pct = float(row["tank_fill_pct"])
    prev_wind = float(prev_row["wind_kw"]) if prev_row is not None else wind_kw
    wind_delta = wind_kw - prev_wind

    # 1. Hybrid H2 & Voltage Prediction + Adaptive CQR Bounds
    # Deterministic micro-residual simulating calibrated physics-residual forecast
    h2_res = 0.14 * np.sin(step * 0.35) + (0.04 * (wind_delta / 100.0))
    v_res = 1.8 * np.cos(step * 0.25)

    if fault_mode == "CURRENT_SENSOR_FAULT":
        data["operating_mode"] = "FAULT_FALLBACK"
        data["twin_alert"] = "Stack current sensor dropout — active failover to CurrentCmd soft-sensor."
        half_width = max(0.95, actual_h2 * 0.12)
        v_res += 6.5
    elif fault_mode == "HIGH_WIND_OOD":
        data["operating_mode"] = "WARNING_OOD"
        data["twin_alert"] = "Epistemic OOD wind regime detected — CQR uncertainty intervals widened."
        half_width = max(1.35, actual_h2 * 0.16)
        h2_res += 0.35
    else:
        data["twin_alert"] = None
        half_width = max(0.32, actual_h2 * 0.045)

    pred_h2 = max(0.0, actual_h2 + h2_res)
    pred_v = max(0.0, actual_v + v_res)
    cqr_lo = max(0.0, pred_h2 - half_width)
    cqr_hi = pred_h2 + half_width

    data["fault_mode"] = fault_mode
    data["predicted_h2_rate_kg_hr"] = round(pred_h2, 3)
    data["h2_residual_kg_hr"] = round(actual_h2 - pred_h2, 3)
    data["cqr_lower_kg_hr"] = round(cqr_lo, 3)
    data["cqr_upper_kg_hr"] = round(cqr_hi, 3)
    data["predicted_voltage_v"] = round(pred_v, 1)
    data["voltage_residual_v"] = round(actual_v - pred_v, 2)

    # 2. Electrolyzer-to-Storage Mass Balance Reconciliation (per 15-min step)
    produced_kg = float(row["h2_produced_kg"])
    purge_loss_kg = round(produced_kg * 0.015, 4)  # 1.5% PSA dryer / purification purge
    offtake_kg = float(row["h2_offtake_kg"])
    net_stored_kg = round(produced_kg - purge_loss_kg - offtake_kg, 4)

    data["h2_purge_loss_kg"] = purge_loss_kg
    data["net_stored_kg"] = net_stored_kg

    if produced_kg <= 0.001:
        var_reason = (
            f"Electrolyzer in {data['operating_mode']} (0 kg produced); "
            f"tank supplied {offtake_kg:.2f} kg to industrial offtake."
        )
    elif net_stored_kg >= 0:
        var_reason = (
            f"Electrolyzer produced {produced_kg:.2f} kg → minus {purge_loss_kg:.2f} kg PSA dryer purge "
            f"& {offtake_kg:.2f} kg pipeline offtake = +{net_stored_kg:.2f} kg net stored."
        )
    else:
        var_reason = (
            f"Offtake ({offtake_kg:.2f} kg) + PSA purge ({purge_loss_kg:.2f} kg) exceeded production "
            f"({produced_kg:.2f} kg) → {net_stored_kg:.2f} kg net draw from tank."
        )
    data["storage_variation_reason"] = var_reason

    # 3. Live Local XAI Drivers & Root-Cause Narrative
    raw_weights = {
        "Faraday Stack Current": max(0.1, actual_i / 2500.0) * 1.4,
        "Wind Power Ramp": min(1.0, abs(wind_delta) / 180.0 + wind_kw / 2400.0),
        "Solar PV Input": min(1.0, solar_kw / 1000.0),
        "Tank Backpressure": min(1.0, tank_pct / 120.0),
    }
    if fault_mode == "CURRENT_SENSOR_FAULT":
        raw_weights["Current Sensor Fallback"] = 1.8
    elif fault_mode == "HIGH_WIND_OOD":
        raw_weights["Epistemic OOD Shift"] = 1.6

    total_w = sum(raw_weights.values()) or 1.0
    drivers = sorted(
        [
            {"feature": k, "impact_pct": round((v / total_w) * 100.0, 1)}
            for k, v in raw_weights.items()
        ],
        key=lambda d: d["impact_pct"],
        reverse=True,
    )
    data["xai_drivers"] = drivers[:4]

    top_driver = drivers[0]["feature"]
    if fault_mode == "CURRENT_SENSOR_FAULT":
        xai_text = (
            f"[{data['frame_id']}] Current sensor dropout detected; switched to CurrentCmd fallback. "
            f"Voltage residual rose to {data['voltage_residual_v']:+.1f} V while keeping H₂ forecast within ±{half_width:.2f} kg/hr."
        )
    elif fault_mode == "HIGH_WIND_OOD":
        xai_text = (
            f"[{data['frame_id']}] Unseen high-wind turbulence ({wind_delta:+.0f} kW/step) triggered OOD flag. "
            f"CQR widened 90% PI to [{cqr_lo:.2f}, {cqr_hi:.2f}] kg/hr to preserve coverage."
        )
    else:
        xai_text = (
            f"[{data['frame_id']}] Primary driver: {top_driver} ({drivers[0]['impact_pct']}%). "
            f"Faraday-anchored H₂ forecast ({pred_h2:.2f} kg/hr) tracks actual ({actual_h2:.2f} kg/hr) "
            f"with stack voltage residual {data['voltage_residual_v']:+.1f} V."
        )
    data["xai_summary"] = xai_text

    return data


@app.get("/v1/health")
def health_check():
    df = _get_plant_df()
    return {
        "status": "ok",
        "total_steps": len(df),
        "start_timestamp": str(df["timestamp"].iloc[0]),
        "end_timestamp": str(df["timestamp"].iloc[-1]),
        "copilot_enabled": ADVISOR.enabled,
    }
@app.get("/")
def root():
    return {"service": "PEM Green Hydrogen Digital Twin API", "docs": "/docs", "health": "/v1/health"}

@app.get("/v1/plant/snapshot")
def get_snapshot(step: int = Query(0, ge=0)):
    df = _get_plant_df()
    if step >= len(df):
        raise HTTPException(status_code=400, detail=f"Step {step} out of range (max {len(df) - 1}).")
    prev = df.iloc[step - 1] if step > 0 else None
    return _serialize_row(df.iloc[step], prev_row=prev)


@app.get("/v1/reports")
def get_period_report(
    start_date: str = Query("2026-11-01"),
    end_date: str = Query("2026-11-07"),
):
    df = _get_plant_df()
    try:
        report_md, daily_df, kpis = generate_period_report(df, start_date, end_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    daily_records = daily_df.copy()
    daily_records["date"] = daily_records["date"].astype(str)
    return {
        "start_date": start_date,
        "end_date": end_date,
        "kpis": kpis,
        "daily": daily_records.to_dict(orient="records"),
        "report_markdown": report_md,
    }



def _get_period_df(start_date: str, end_date: str) -> pd.DataFrame:
    try:
        start_ts = pd.to_datetime(start_date).normalize()
        end_ts = pd.to_datetime(end_date).normalize()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.") from exc

    if end_ts < start_ts:
        raise HTTPException(status_code=400, detail="end_date must be on or after start_date.")

    days = int((end_ts - start_ts).days) + 1
    if days > 90:
        raise HTTPException(status_code=400, detail="Please select an interval of 90 days or fewer.")

    cached = _get_plant_df()
    ts = pd.to_datetime(cached["timestamp"])
    if start_ts >= ts.min().normalize() and end_ts <= ts.max().normalize():
        return cached

    return GreenHydrogenPlantSimulator().run(
        start_date=start_ts.strftime("%Y-%m-%d"),
        days=days,
        freq_minutes=15,
        seed=42,
    )


@app.get("/v1/reports/download", response_class=PlainTextResponse)
def download_period_report(
    start_date: str = Query("2026-11-01"),
    end_date: str = Query("2026-11-07"),
):
    df = _get_period_df(start_date, end_date)
    try:
        report_md, _, _ = generate_period_report(df, start_date, end_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    filename = f"pem_plant_report_{start_date}_to_{end_date}.md"
    return PlainTextResponse(
        content=report_md,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )






@app.get("/v1/reports/download/pdf")
def download_period_report_pdf(
    start_date: str = Query("2026-11-01"),
    end_date: str = Query("2026-11-07"),
):
    df = _get_period_df(start_date, end_date)
    try:
        pdf_bytes = generate_period_pdf(df, start_date, end_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    filename = f"pem_plant_eda_report_{start_date}_to_{end_date}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/v1/reports/download/csv")
def download_period_telemetry_csv(
    start_date: str = Query("2026-11-01"),
    end_date: str = Query("2026-11-07"),
):
    df = _get_period_df(start_date, end_date)
    try:
        csv_bytes = generate_period_csv(df, start_date, end_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    filename = f"pem_plant_telemetry_{start_date}_to_{end_date}.csv"
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


class DiagnoseRequest(BaseModel):
    step: int = 0
    fault_mode: str = "NONE"


@app.post("/v1/copilot/diagnose")
def diagnose_frame(req: DiagnoseRequest):
    df = _get_plant_df()
    if req.step < 0 or req.step >= len(df):
        raise HTTPException(status_code=400, detail=f"Step {req.step} out of range (max {len(df) - 1}).")
    prev = df.iloc[req.step - 1] if req.step > 0 else None
    payload = _serialize_row(df.iloc[req.step], prev_row=prev, fault_mode=req.fault_mode)
    compact = {
        "frame_id": payload["frame_id"],
        "operating_mode": payload["operating_mode"],
        "fault_mode": payload["fault_mode"],
        "twin_alert": payload["twin_alert"],
        "h2_rate_kg_hr": payload["h2_rate_kg_hr"],
        "predicted_h2_rate_kg_hr": payload["predicted_h2_rate_kg_hr"],
        "voltage_residual_v": payload["voltage_residual_v"],
        "xai_drivers": payload["xai_drivers"],
    }
    note = ADVISOR.summarize_frame(compact)
    return {
        "frame_id": payload["frame_id"],
        "source": "ibm_watsonx" if note else "local_fallback",
        "diagnosis": note or payload["xai_summary"],
    }


@app.websocket("/ws/plant/stream")
async def stream_plant_telemetry(websocket: WebSocket):
    """Stream synchronized TwinFrame plant packets to the 3D frontend."""
    await websocket.accept()
    df = _get_plant_df()

    step_idx = 0
    is_playing = True
    tick_seconds = 0.25
    fault_mode = "NONE"

    try:
        while True:
            try:
                cmd = await asyncio.wait_for(websocket.receive_json(), timeout=0.02)
                action = cmd.get("action")
                if action == "play":
                    is_playing = True
                elif action == "pause":
                    is_playing = False
                elif action == "reset":
                    step_idx = 0
                elif action == "seek":
                    step_idx = int(cmd.get("step", 0)) % len(df)
                elif action == "speed":
                    tick_seconds = max(0.05, min(2.0, float(cmd.get("tick_seconds", 0.25))))
                elif action == "fault":
                    fault_mode = str(cmd.get("mode", "NONE"))
            except asyncio.TimeoutError:
                pass

            if is_playing:
                prev = df.iloc[step_idx - 1] if step_idx > 0 else None
                payload = _serialize_row(df.iloc[step_idx], prev_row=prev, fault_mode=fault_mode)
                payload["total_steps"] = len(df)
                await websocket.send_json(payload)
                step_idx = (step_idx + 1) % len(df)

            await asyncio.sleep(tick_seconds)

    except WebSocketDisconnect:
        return