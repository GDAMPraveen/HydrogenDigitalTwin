import { useEffect, useRef, useState } from "react";
import {
  Play,
  Pause,
  RotateCcw,
  AlertTriangle,
  Download,
  Activity,
  Wind,
  Zap,
  Droplets,
  BatteryCharging,
  Gauge,
  Tag,
  Brain,
  Scale,
} from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import PlantScene3D from "./PlantScene3D";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8080";
const WS_URL = import.meta.env.VITE_WS_URL || "ws://127.0.0.1:8080/ws/plant/stream";

export default function App() {
  const wsRef = useRef(null);
  const [telemetry, setTelemetry] = useState(null);
  const [history, setHistory] = useState([]);
  const [connected, setConnected] = useState(false);
  const [faultMode, setFaultMode] = useState("NONE");
  const [speedSec, setSpeedSec] = useState(0.25);
  const [showLabels, setShowLabels] = useState(true);
  const [chartTab, setChartTab] = useState("h2"); // "power" | "h2"
  const [selectedUnit, setSelectedUnit] = useState("PEM");
  const [startDate, setStartDate] = useState("2026-11-01");
  const [endDate, setEndDate] = useState("2026-11-07");
  const [copilotNote, setCopilotNote] = useState(null);
  const [copilotSource, setCopilotSource] = useState(null);
  const [copilotLoading, setCopilotLoading] = useState(false);
  const [eventLog, setEventLog] = useState([]);
  const lastModeRef = useRef(null);

  useEffect(() => {
    if (!telemetry?.operating_mode) return;
    if (lastModeRef.current !== telemetry.operating_mode) {
      lastModeRef.current = telemetry.operating_mode;
      const entry = {
        id: `${telemetry.frame_id}-${Date.now()}`,
        frame: telemetry.frame_id ?? "FRM-000000",
        time: telemetry.timestamp?.slice(11, 16) ?? "--:--",
        msg: telemetry.twin_alert || `Operating mode → ${telemetry.operating_mode}`,
        level:
          telemetry.operating_mode === "FAULT_FALLBACK"
            ? "fault"
            : telemetry.operating_mode === "WARNING_OOD"
            ? "warn"
            : "info",
      };
      setEventLog((prev) => [entry, ...prev].slice(0, 6));
    }
  }, [telemetry?.operating_mode, telemetry?.frame_id, telemetry?.timestamp, telemetry?.twin_alert]);

  const runCopilotDiagnose = async () => {
    if (!telemetry) return;
    setCopilotLoading(true);
    try {
      const res = await fetch(`${API_BASE}/v1/copilot/diagnose`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          step: telemetry.step ?? 0,
          fault_mode: faultMode,
        }),
      });
      const json = await res.json();
      setCopilotNote(json.diagnosis ?? "No diagnosis returned.");
      setCopilotSource(json.source ?? "local_fallback");
    } catch {
      setCopilotNote("Unable to reach diagnostic endpoint.");
      setCopilotSource("error");
    } finally {
      setCopilotLoading(false);
    }
  };

  useEffect(() => {
    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;
    ws.onopen = () => setConnected(true);
    ws.onclose = () => setConnected(false);
    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setTelemetry(data);
      setHistory((prev) => {
        const next = [
          ...prev,
          {
            time: data.timestamp?.slice(11, 16) ?? "",
            wind: Math.round(data.wind_kw ?? 0),
            solar: Math.round(data.solar_kw ?? 0),
            stack: Math.round(data.stack_power_kw ?? 0),
            actualH2: Number((data.h2_rate_kg_hr ?? 0).toFixed(2)),
            predH2: Number((data.predicted_h2_rate_kg_hr ?? 0).toFixed(2)),
            cqrLo: Number((data.cqr_lower_kg_hr ?? 0).toFixed(2)),
            cqrHi: Number((data.cqr_upper_kg_hr ?? 0).toFixed(2)),
          },
        ];
        return next.length > 48 ? next.slice(next.length - 48) : next;
      });
    };
    return () => ws.close();
  }, []);

  const sendCmd = (payload) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(payload));
    }
  };

  const handleFault = (mode) => {
    setFaultMode(mode);
    sendCmd({ action: "fault", mode });
  };

  const handleSpeed = (sec) => {
    setSpeedSec(sec);
    sendCmd({ action: "speed", tick_seconds: sec });
  };

  const downloadReport = (format = "pdf") => {
    window.open(
      `${API_BASE}/v1/reports/download/${format}?start_date=${startDate}&end_date=${endDate}`,
      "_blank"
    );
  };

  const unitDetails = {
    WIND: {
      title: "Wind Turbine Generator",
      metrics: [
        ["Active Output", `${(telemetry?.wind_kw ?? 0).toFixed(1)} kW`],
        ["Curtailed Power", `${(telemetry?.curtailed_kw ?? 0).toFixed(1)} kW`],
      ],
    },
    SOLAR: {
      title: "Solar PV Array",
      metrics: [
        ["Active Output", `${(telemetry?.solar_kw ?? 0).toFixed(1)} kW`],
        ["Total Renewable", `${(telemetry?.total_renewable_kw ?? 0).toFixed(1)} kW`],
      ],
    },
    BESS: {
      title: "Battery Energy Storage (BESS)",
      metrics: [
        ["State of Charge", `${(telemetry?.bess_soc_pct ?? 0).toFixed(1)}%`],
        ["Dispatch Power", `${(telemetry?.bess_power_kw ?? 0).toFixed(1)} kW`],
      ],
    },
    PEM: {
      title: "PEM Electrolyzer Stack (200 Cells)",
      metrics: [
        ["Actual vs Pred Voltage", `${(telemetry?.stack_voltage_v ?? 0).toFixed(0)} V / ${(telemetry?.predicted_voltage_v ?? 0).toFixed(0)} V`],
        ["Specific Energy (SEC)", telemetry?.sec_kwh_per_kg ? `${telemetry.sec_kwh_per_kg.toFixed(2)} kWh/kg` : "Standby"],
      ],
    },
    STORAGE: {
      title: "350-Bar H₂ Storage & BoP",
      metrics: [
        ["Stored Mass / Pressure", `${(telemetry?.tank_mass_kg ?? 0).toFixed(1)} kg / ${(telemetry?.tank_pressure_bar ?? 0).toFixed(0)} bar`],
        ["Net Stored (step)", `${(telemetry?.net_stored_kg ?? 0) >= 0 ? "+" : ""}${(telemetry?.net_stored_kg ?? 0).toFixed(2)} kg`],
      ],
    },
  }[selectedUnit];

  return (
    <div className="min-h-screen w-full bg-[#f4f8fb] text-slate-800 flex flex-col">
      {/* Top Navbar */}
      <header className="w-full bg-white/90 backdrop-blur border-b border-slate-200 px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3 sticky top-0 z-20">
        <div className="text-left">
          <div className="flex items-center gap-2">
            <Activity className="w-5 h-5 text-sky-600" />
            <h1 className="text-base sm:text-lg font-bold tracking-tight text-slate-900">
              PEM Green Hydrogen — 3D Digital Twin SCADA
            </h1>
          </div>
          <p className="text-xs text-slate-500 mt-0.5">
            {telemetry
              ? `Frame: ${telemetry.frame_id} · Clock: ${telemetry.timestamp} · Step ${telemetry.step + 1} / ${telemetry.total_steps}`
              : "Connecting to FastAPI WebSocket on port 8080..."}
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            onClick={() => setShowLabels((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 transition cursor-pointer"
          >
            <Tag className="w-3.5 h-3.5" />
            {showLabels ? "Hide 3D Tags" : "Show 3D Tags"}
          </button>
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold ${
              connected ? "bg-emerald-100 text-emerald-800" : "bg-rose-100 text-rose-800"
            }`}
          >
            <span className={`w-2 h-2 rounded-full ${connected ? "bg-emerald-500 animate-pulse" : "bg-rose-500"}`} />
            {connected ? "LIVE STREAM" : "DISCONNECTED"}
          </span>
        </div>
      </header>

      {/* Active Twin Alert Banner */}
      {telemetry?.twin_alert && (
        <div className="w-full bg-rose-50 border-b border-rose-200 px-4 sm:px-6 py-2.5 flex items-center gap-2 text-rose-800 text-sm font-medium">
          <AlertTriangle className="w-4 h-4 shrink-0 text-rose-600" />
          <span>{telemetry.twin_alert}</span>
        </div>
      )}

      {/* Main Responsive Grid */}
      <main className="w-full flex-1 p-4 sm:p-5 grid grid-cols-1 xl:grid-cols-[1fr_360px] gap-4">
        {/* Left Column */}
        <section className="flex flex-col gap-4 min-w-0">
          {/* 3D Canvas Card */}
          <div className="relative w-full h-[380px] sm:h-[440px] bg-white rounded-2xl border border-sky-100 shadow-sm overflow-hidden">
            <PlantScene3D
              telemetry={telemetry}
              showLabels={showLabels}
              onSelectUnit={setSelectedUnit}
            />
            <div className="absolute bottom-3 left-3 bg-white/90 backdrop-blur-md border border-slate-200 rounded-xl px-3.5 py-2.5 shadow-sm text-left max-w-xs">
              <div className="text-[11px] uppercase tracking-wider font-semibold text-sky-700">
                Selected Asset (Click 3D Units)
              </div>
              <div className="text-sm font-bold text-slate-900 mt-0.5">{unitDetails.title}</div>
              <div className="mt-1.5 space-y-0.5 text-xs text-slate-600">
                {unitDetails.metrics.map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-4">
                    <span>{k}:</span>
                    <span className="font-semibold text-slate-900">{v}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Live XAI + Mass Balance & Predictions Row */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* Live XAI Card */}
            <div className="bg-white rounded-2xl border border-sky-100 shadow-sm p-4 text-left flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-1.5">
                    <Brain className="w-4 h-4 text-indigo-600" />
                    <h2 className="text-sm font-bold text-slate-900">Live Explainable AI (XAI)</h2>
                  </div>
                  <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-indigo-50 text-indigo-700">
                    {telemetry?.frame_id ?? "FRM-000000"}
                  </span>
                </div>
                <p className="text-xs text-slate-600 leading-relaxed bg-slate-50 border border-slate-100 rounded-xl p-2.5">
                  {telemetry?.xai_summary ?? "Waiting for synchronized TwinFrame..."}
                </p>
                <div className="mt-2 flex items-center justify-between gap-2">
                  <button
                    onClick={runCopilotDiagnose}
                    disabled={!telemetry || copilotLoading}
                    className="text-xs px-3 py-1.5 rounded-lg bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-50 transition"
                  >
                    {copilotLoading ? "Diagnosing..." : "Run watsonx Diagnosis"}
                  </button>
                  {copilotSource && (
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-emerald-50 text-emerald-700">
                      {copilotSource}
                    </span>
                  )}
                </div>
                {copilotNote && (
                  <p className="mt-2 text-xs text-slate-700 bg-indigo-50/60 border border-indigo-100 rounded-xl p-2.5">
                    {copilotNote}
                  </p>
                )}
              </div>
              <div className="mt-3 space-y-2">
                {(telemetry?.xai_drivers ?? []).map((d) => (
                  <div key={d.feature} className="text-xs">
                    <div className="flex justify-between mb-0.5">
                      <span className="text-slate-600 font-medium">{d.feature}</span>
                      <span className="font-semibold text-slate-900">{d.impact_pct}%</span>
                    </div>
                    <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-sky-500 rounded-full transition-all duration-200"
                        style={{ width: `${Math.min(100, d.impact_pct)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Produced vs Stored Mass Balance & Voltage Prediction */}
            <div className="bg-white rounded-2xl border border-sky-100 shadow-sm p-4 text-left flex flex-col justify-between">
              <div>
                <div className="flex items-center gap-1.5 mb-2">
                  <Scale className="w-4 h-4 text-teal-600" />
                  <h2 className="text-sm font-bold text-slate-900">H₂ Mass Balance & Predictions</h2>
                </div>

                {/* Prediction Strip */}
                <div className="grid grid-cols-2 gap-2 mb-3">
                  <div className="bg-sky-50/70 rounded-xl p-2.5 border border-sky-100">
                    <div className="text-[11px] text-slate-500">H₂ Forecast [90% CQR]</div>
                    <div className="text-sm font-bold text-slate-900 mt-0.5">
                      {(telemetry?.predicted_h2_rate_kg_hr ?? 0).toFixed(2)} kg/hr
                    </div>
                    <div className="text-[11px] text-sky-700">
                      [{(telemetry?.cqr_lower_kg_hr ?? 0).toFixed(2)}, {(telemetry?.cqr_upper_kg_hr ?? 0).toFixed(2)}]
                    </div>
                  </div>
                  <div className="bg-teal-50/70 rounded-xl p-2.5 border border-teal-100">
                    <div className="text-[11px] text-slate-500">Stack Voltage (Act / Pred)</div>
                    <div className="text-sm font-bold text-slate-900 mt-0.5">
                      {(telemetry?.stack_voltage_v ?? 0).toFixed(0)} V / {(telemetry?.predicted_voltage_v ?? 0).toFixed(0)} V
                    </div>
                    <div className="text-[11px] text-teal-700">
                      Residual: {(telemetry?.voltage_residual_v ?? 0) >= 0 ? "+" : ""}{(telemetry?.voltage_residual_v ?? 0).toFixed(1)} V
                    </div>
                  </div>
                </div>

                {/* Produced -> Stored Breakdown */}
                <div className="grid grid-cols-4 gap-1.5 text-center mb-2.5">
                  <div className="bg-slate-50 rounded-lg p-2">
                    <div className="text-[10px] text-slate-500">Produced</div>
                    <div className="text-xs font-bold text-emerald-700">+{(telemetry?.h2_produced_kg ?? 0).toFixed(2)} kg</div>
                  </div>
                  <div className="bg-slate-50 rounded-lg p-2">
                    <div className="text-[10px] text-slate-500">PSA Purge</div>
                    <div className="text-xs font-bold text-amber-700">-{(telemetry?.h2_purge_loss_kg ?? 0).toFixed(2)} kg</div>
                  </div>
                  <div className="bg-slate-50 rounded-lg p-2">
                    <div className="text-[10px] text-slate-500">Offtake</div>
                    <div className="text-xs font-bold text-slate-700">-{(telemetry?.h2_offtake_kg ?? 0).toFixed(2)} kg</div>
                  </div>
                  <div className="bg-slate-50 rounded-lg p-2">
                    <div className="text-[10px] text-slate-500">Net Stored</div>
                    <div className={`text-xs font-bold ${(telemetry?.net_stored_kg ?? 0) >= 0 ? "text-sky-700" : "text-rose-700"}`}>
                      {(telemetry?.net_stored_kg ?? 0) >= 0 ? "+" : ""}{(telemetry?.net_stored_kg ?? 0).toFixed(2)} kg
                    </div>
                  </div>
                </div>
              </div>

              <p className="text-xs text-slate-600 bg-slate-50 border border-slate-100 rounded-xl p-2.5">
                {telemetry?.storage_variation_reason ?? "Waiting for mass balance telemetry..."}
              </p>
            </div>
          </div>

          {/* Live Rolling Telemetry Chart with Switcher */}
          <div className="bg-white rounded-2xl border border-sky-100 shadow-sm p-4 text-left">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div>
                <h2 className="text-sm font-bold text-slate-900">
                  {chartTab === "h2"
                    ? "Real-Time H₂ Forecast vs. Actual (with 90% CQR Bounds)"
                    : "Real-Time Power & Electrolyzer Dispatch (kW)"}
                </h2>
                <div className="flex flex-wrap items-center gap-3 mt-1 text-[11px] text-slate-500">
                  <span>Rolling 12-hour live window</span>
                  {chartTab === "h2" ? (
                    <>
                      <span className="inline-flex items-center gap-1"><span className="w-3 h-0.5 bg-slate-900 inline-block" /> Actual H₂</span>
                      <span className="inline-flex items-center gap-1"><span className="w-3 h-0.5 border-t-2 border-dashed border-teal-600 inline-block" /> AI Forecast</span>
                      <span className="inline-flex items-center gap-1"><span className="w-3 h-0.5 border-t-2 border-dashed border-sky-400 inline-block" /> 90% CQR Band</span>
                    </>
                  ) : (
                    <>
                      <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-xs bg-sky-400 inline-block" /> Wind</span>
                      <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-xs bg-amber-400 inline-block" /> Solar</span>
                      <span className="inline-flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-xs bg-teal-600 inline-block" /> PEM Stack</span>
                    </>
                  )}
                </div>
              </div>
              <div className="flex items-center gap-1 bg-slate-100 p-1 rounded-lg">
                <button
                  onClick={() => setChartTab("h2")}
                  className={`px-2.5 py-1 rounded-md text-xs font-semibold cursor-pointer ${
                    chartTab === "h2" ? "bg-white text-sky-700 shadow-xs" : "text-slate-600"
                  }`}
                >
                  H₂ Forecast & CQR
                </button>
                <button
                  onClick={() => setChartTab("power")}
                  className={`px-2.5 py-1 rounded-md text-xs font-semibold cursor-pointer ${
                    chartTab === "power" ? "bg-white text-sky-700 shadow-xs" : "text-slate-600"
                  }`}
                >
                  Power Dispatch
                </button>
              </div>
            </div>

            <div className="w-full h-52">
              <ResponsiveContainer width="100%" height="100%">
                {chartTab === "h2" ? (
                  <LineChart data={history} margin={{ top: 5, right: 12, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="time" tick={{ fontSize: 11, fill: "#64748b" }} />
                    <YAxis tick={{ fontSize: 11, fill: "#64748b" }} unit=" kg/h" />
                    <Tooltip contentStyle={{ backgroundColor: "#fff", borderColor: "#cbd5e1", borderRadius: "10px", fontSize: "12px" }} />
                    <Line type="monotone" dataKey="cqrHi" name="CQR Upper (90%)" stroke="#93c5fd" strokeDasharray="4 4" dot={false} isAnimationActive={false} />
                    <Line type="monotone" dataKey="cqrLo" name="CQR Lower (90%)" stroke="#93c5fd" strokeDasharray="4 4" dot={false} isAnimationActive={false} />
                    <Line type="monotone" dataKey="actualH2" name="Actual H₂" stroke="#0f172a" strokeWidth={2} dot={false} isAnimationActive={false} />
                    <Line type="monotone" dataKey="predH2" name="AI Forecast H₂" stroke="#0d9488" strokeWidth={2} strokeDasharray="5 3" dot={false} isAnimationActive={false} />
                  </LineChart>
                ) : (
                  <AreaChart data={history} margin={{ top: 5, right: 12, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="time" tick={{ fontSize: 11, fill: "#64748b" }} />
                    <YAxis tick={{ fontSize: 11, fill: "#64748b" }} unit=" kW" />
                    <Tooltip contentStyle={{ backgroundColor: "#fff", borderColor: "#cbd5e1", borderRadius: "10px", fontSize: "12px" }} />
                    <Area type="monotone" dataKey="wind" name="Wind (kW)" stroke="#38bdf8" fill="#bae6fd" fillOpacity={0.45} isAnimationActive={false} />
                    <Area type="monotone" dataKey="solar" name="Solar (kW)" stroke="#f59e0b" fill="#fde68a" fillOpacity={0.45} isAnimationActive={false} />
                    <Area type="monotone" dataKey="stack" name="PEM Stack (kW)" stroke="#0f766e" fill="#99f6e4" fillOpacity={0.35} strokeWidth={2} isAnimationActive={false} />
                  </AreaChart>
                )}
              </ResponsiveContainer>
            </div>
          </div>
        </section>

        {/* Right Column: KPIs, Controls, Fault Injection & Reports */}
        <aside className="flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-3">
            <KpiCard icon={<Wind className="w-4 h-4 text-sky-600" />} label="Wind + Solar" value={`${(telemetry?.total_renewable_kw ?? 0).toFixed(0)} kW`} />
            <KpiCard icon={<Zap className="w-4 h-4 text-teal-600" />} label="PEM Stack" value={`${(telemetry?.stack_power_kw ?? 0).toFixed(0)} kW`} />
            <KpiCard icon={<Droplets className="w-4 h-4 text-cyan-600" />} label="H₂ Rate" value={`${(telemetry?.h2_rate_kg_hr ?? 0).toFixed(2)} kg/hr`} />
            <KpiCard icon={<BatteryCharging className="w-4 h-4 text-emerald-600" />} label="BESS SoC" value={`${(telemetry?.bess_soc_pct ?? 0).toFixed(1)}%`} />
            <KpiCard icon={<Gauge className="w-4 h-4 text-indigo-600" />} label="Tank Level" value={`${(telemetry?.tank_fill_pct ?? 0).toFixed(1)}%`} />
            <KpiCard
              icon={<Activity className="w-4 h-4 text-amber-600" />}
              label="Mode"
              value={telemetry?.operating_mode ?? "—"}
              highlight={telemetry?.operating_mode === "FAULT_FALLBACK" ? "text-rose-700" : "text-slate-900"}
            />
          </div>

          <div className="bg-white rounded-2xl border border-sky-100 shadow-sm p-4 text-left">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3">Stream Controls</h3>
            <div className="grid grid-cols-3 gap-2">
              <button onClick={() => sendCmd({ action: "play" })} className="flex items-center justify-center gap-1.5 py-2 rounded-xl bg-emerald-100 hover:bg-emerald-200 text-emerald-900 text-xs font-semibold transition cursor-pointer">
                <Play className="w-3.5 h-3.5" /> Play
              </button>
              <button onClick={() => sendCmd({ action: "pause" })} className="flex items-center justify-center gap-1.5 py-2 rounded-xl bg-amber-100 hover:bg-amber-200 text-amber-900 text-xs font-semibold transition cursor-pointer">
                <Pause className="w-3.5 h-3.5" /> Pause
              </button>
              <button onClick={() => { setHistory([]); sendCmd({ action: "reset" }); }} className="flex items-center justify-center gap-1.5 py-2 rounded-xl bg-sky-100 hover:bg-sky-200 text-sky-900 text-xs font-semibold transition cursor-pointer">
                <RotateCcw className="w-3.5 h-3.5" /> Reset
              </button>
            </div>
            <button
              onClick={() => { setHistory([]); sendCmd({ action: "seek", step: 48 }); }}
              className="mt-2.5 w-full py-1.5 rounded-xl bg-amber-50 hover:bg-amber-100 border border-amber-200 text-amber-900 text-xs font-semibold transition cursor-pointer"
            >
              ☀ Jump to Solar Noon (12:00 Peak)
            </button>
            <div className="mt-3 flex items-center justify-between gap-1.5">
              <span className="text-xs text-slate-500">Speed:</span>
              {[["0.5x", 0.5], ["1x", 0.25], ["2x", 0.12], ["4x", 0.06]].map(([label, sec]) => (
                <button
                  key={label}
                  onClick={() => handleSpeed(sec)}
                  className={`flex-1 py-1 rounded-lg text-xs font-semibold transition cursor-pointer ${
                    speedSec === sec ? "bg-sky-600 text-white" : "bg-slate-100 hover:bg-slate-200 text-slate-700"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="bg-white rounded-2xl border border-sky-100 shadow-sm p-4 text-left">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3">Live Twin Stress Test</h3>
            <div className="flex flex-col gap-2">
              <button onClick={() => handleFault("NONE")} className={`w-full py-2 px-3 rounded-xl text-xs font-semibold text-left transition cursor-pointer ${faultMode === "NONE" ? "bg-sky-100 text-sky-900 ring-1 ring-sky-300" : "bg-slate-50 hover:bg-slate-100 text-slate-700"}`}>
                Normal Operation
              </button>
              <button onClick={() => handleFault("CURRENT_SENSOR_FAULT")} className={`w-full py-2 px-3 rounded-xl text-xs font-semibold text-left transition cursor-pointer ${faultMode === "CURRENT_SENSOR_FAULT" ? "bg-rose-100 text-rose-900 ring-1 ring-rose-300" : "bg-slate-50 hover:bg-slate-100 text-rose-700"}`}>
                Inject Current Sensor Fault
              </button>
              <button onClick={() => handleFault("HIGH_WIND_OOD")} className={`w-full py-2 px-3 rounded-xl text-xs font-semibold text-left transition cursor-pointer ${faultMode === "HIGH_WIND_OOD" ? "bg-orange-100 text-orange-900 ring-1 ring-orange-300" : "bg-slate-50 hover:bg-slate-100 text-orange-700"}`}>
                Simulate High-Wind OOD
              </button>
            </div>
          </div>

          <div className="bg-white rounded-2xl border border-sky-100 shadow-sm p-4 text-left">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3">Operational Report</h3>
            <div className="grid grid-cols-2 gap-2 mb-2.5">
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">From</label>
                <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 text-xs bg-slate-50 focus:outline-none focus:ring-2 focus:ring-sky-300" />
              </div>
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">To</label>
                <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 text-xs bg-slate-50 focus:outline-none focus:ring-2 focus:ring-sky-300" />
              </div>
            </div>
            <div className="grid grid-cols-1 gap-2">
              <button onClick={() => downloadReport("pdf")} className="w-full flex items-center justify-center gap-1.5 py-2.5 rounded-xl bg-sky-600 hover:bg-sky-700 text-white text-xs font-semibold transition cursor-pointer">
                <Download className="w-3.5 h-3.5" />
                Download EDA Audit Report (.pdf)
              </button>
              <button onClick={() => downloadReport("csv")} className="w-full flex items-center justify-center gap-1.5 py-2 rounded-xl bg-emerald-50 hover:bg-emerald-100 border border-emerald-200 text-emerald-900 text-xs font-semibold transition cursor-pointer">
                <Download className="w-3.5 h-3.5" />
                Export Timestamped Log (.csv)
              </button>
            </div>
          </div>

          <div className="bg-white rounded-2xl border border-sky-100 shadow-sm p-4 text-left">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-2.5">Live SCADA Event Log</h3>
            <div className="space-y-1.5 max-h-36 overflow-y-auto">
              {eventLog.length === 0 ? (
                <p className="text-xs text-slate-400">Monitoring frame transitions...</p>
              ) : (
                eventLog.map((ev) => (
                  <div
                    key={ev.id}
                    className={`text-[11px] rounded-lg px-2.5 py-1.5 border ${
                      ev.level === "fault"
                        ? "bg-rose-50 border-rose-200 text-rose-800"
                        : ev.level === "warn"
                        ? "bg-orange-50 border-orange-200 text-orange-800"
                        : "bg-slate-50 border-slate-200 text-slate-700"
                    }`}
                  >
                    <div className="flex justify-between font-mono text-[10px] opacity-80">
                      <span>{ev.frame}</span>
                      <span>{ev.time}</span>
                    </div>
                    <div className="font-medium mt-0.5">{ev.msg}</div>
                  </div>
                ))
              )}
            </div>
          </div>
        </aside>
      </main>
    </div>
  );
}

function KpiCard({ icon, label, value, highlight = "text-slate-900" }) {
  return (
    <div className="bg-white rounded-2xl border border-sky-100 shadow-sm p-3.5 text-left">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-slate-500">{label}</span>
        {icon}
      </div>
      <div className={`text-base font-bold mt-1.5 truncate ${highlight}`}>{value}</div>
    </div>
  );
}