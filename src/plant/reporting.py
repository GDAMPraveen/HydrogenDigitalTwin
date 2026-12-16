"""Date-range operational report generator (Markdown, EDA PDF, and Timestamped CSV)
for the Green Hydrogen Digital Twin."""
from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(str(val) for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def _filter_period(
    df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp, float]:
    """Filter plant DataFrame by inclusive date range and enrich mass-balance columns."""
    work = df.copy()
    work["frame_id"] = [f"FRM-{i:06d}" for i in range(len(work))]
    ts = pd.to_datetime(work["timestamp"])
    start_ts = pd.to_datetime(start_date)
    end_ts = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    period = work[(ts >= start_ts) & (ts <= end_ts)].copy()
    if period.empty:
        raise ValueError(f"No plant data found between {start_date} and {end_date}.")

    period["timestamp"] = pd.to_datetime(period["timestamp"])
    dt_hours = (
        (period["timestamp"].iloc[1] - period["timestamp"].iloc[0]).total_seconds() / 3600.0
        if len(period) > 1
        else 0.25
    )

    if "total_renewable_kw" not in period.columns:
        period["total_renewable_kw"] = period["wind_kw"] + period["solar_kw"]
    if "h2_purge_loss_kg" not in period.columns:
        period["h2_purge_loss_kg"] = (period["h2_produced_kg"] * 0.015).round(4)
    if "h2_offtake_kg" not in period.columns:
        period["h2_offtake_kg"] = 0.0
    if "net_stored_kg" not in period.columns:
        period["net_stored_kg"] = (
            period["h2_produced_kg"] - period["h2_purge_loss_kg"] - period["h2_offtake_kg"]
        ).round(4)

    return period, start_ts, end_ts, dt_hours


def generate_period_report(
    df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> tuple[str, pd.DataFrame, dict[str, float]]:
    """Filter plant telemetry by date range and build a Markdown report + daily summary table."""
    period, start_ts, end_ts, dt_hours = _filter_period(df, start_date, end_date)

    period["date"] = period["timestamp"].dt.date
    daily = (
        period.groupby("date")
        .agg(
            Wind_MWh=("wind_kw", lambda s: round(s.sum() * dt_hours / 1000.0, 2)),
            Solar_MWh=("solar_kw", lambda s: round(s.sum() * dt_hours / 1000.0, 2)),
            Stack_MWh=("stack_power_kw", lambda s: round(s.sum() * dt_hours / 1000.0, 2)),
            Curtailed_MWh=("curtailed_kw", lambda s: round(s.sum() * dt_hours / 1000.0, 2)),
            H2_Produced_kg=("h2_produced_kg", lambda s: round(s.sum(), 2)),
            Avg_SEC_kWh_kg=("sec_kwh_per_kg", lambda s: round(s.mean(), 2)),
            Water_Used_L=("water_used_l", lambda s: round(s.sum(), 1)),
            CO2_Avoided_kg=("co2_avoided_kg", lambda s: round(s.sum(), 1)),
            End_Tank_Pct=("tank_fill_pct", "last"),
        )
        .reset_index()
    )

    kpis = {
        "total_h2_kg": float(period["h2_produced_kg"].sum()),
        "total_purge_kg": float(period["h2_purge_loss_kg"].sum()),
        "total_offtake_kg": float(period["h2_offtake_kg"].sum()),
        "total_net_stored_kg": float(period["net_stored_kg"].sum()),
        "total_wind_mwh": float(period["wind_kw"].sum() * dt_hours / 1000.0),
        "total_solar_mwh": float(period["solar_kw"].sum() * dt_hours / 1000.0),
        "total_stack_mwh": float(period["stack_power_kw"].sum() * dt_hours / 1000.0),
        "total_curtailed_mwh": float(period["curtailed_kw"].sum() * dt_hours / 1000.0),
        "total_grid_mwh": float(period["grid_import_kw"].sum() * dt_hours / 1000.0),
        "avg_sec_kwh_kg": float(period["sec_kwh_per_kg"].mean()),
        "total_water_l": float(period["water_used_l"].sum()),
        "total_co2_avoided_kg": float(period["co2_avoided_kg"].sum()),
        "standby_hours": float((period["operating_mode"] == "HOT_STANDBY").sum() * dt_hours),
        "curtailed_tank_hours": float((period["operating_mode"] == "CURTAILED_TANK_FULL").sum() * dt_hours),
    }

    mode_counts = period["operating_mode"].value_counts()
    mode_lines = "\n".join(
        f"- **{mode}:** {count * dt_hours:.2f} hours ({count / len(period) * 100:.1f}%)"
        for mode, count in mode_counts.items()
    )

    report_md = f"""# Green Hydrogen PEM Plant — Operational Report
**Reporting Period:** {start_ts.strftime('%Y-%m-%d')} to {end_ts.strftime('%Y-%m-%d')}  
**Total Steps Analyzed:** {len(period):,} ({len(period) * dt_hours:.1f} hours)

---

## 1. Executive KPI Summary
| Metric | Value |
| :--- | :--- |
| **Total Green H₂ Produced** | {kpis['total_h2_kg']:.2f} kg |
| **Wind Energy Supplied** | {kpis['total_wind_mwh']:.2f} MWh |
| **Solar PV Energy Supplied** | {kpis['total_solar_mwh']:.2f} MWh |
| **Electrolyzer Stack Consumption** | {kpis['total_stack_mwh']:.2f} MWh |
| **Renewable Curtailment** | {kpis['total_curtailed_mwh']:.2f} MWh |
| **Grid Trickle Import** | {kpis['total_grid_mwh']:.2f} MWh |
| **Average Specific Energy Consumption (SEC)** | {kpis['avg_sec_kwh_kg']:.2f} kWh/kg H₂ |
| **Deionized Water Consumed** | {kpis['total_water_l']:.1f} L |
| **CO₂ Emissions Avoided (vs. Grey H₂)** | {kpis['total_co2_avoided_kg']:.1f} kg CO₂ |

---

## 2. Operating Mode Breakdown
{mode_lines}

---

## 3. Day-by-Day Operational Breakdown
{_df_to_markdown(daily)}
"""
    return report_md, daily, kpis


def generate_period_csv(
    df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> bytes:
    """Export full step-by-step timestamped plant telemetry CSV for the selected period."""
    period, _, _, _ = _filter_period(df, start_date, end_date)
    period["timestamp"] = period["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

    preferred_order = [
        "frame_id",
        "timestamp",
        "operating_mode",
        "wind_kw",
        "solar_kw",
        "total_renewable_kw",
        "bess_power_kw",
        "bess_soc_pct",
        "grid_import_kw",
        "curtailed_kw",
        "stack_power_kw",
        "stack_current_a",
        "stack_voltage_v",
        "h2_rate_kg_hr",
        "h2_produced_kg",
        "h2_purge_loss_kg",
        "h2_offtake_kg",
        "net_stored_kg",
        "sec_kwh_per_kg",
        "water_used_l",
        "co2_avoided_kg",
        "tank_fill_pct",
        "tank_pressure_bar",
    ]
    ordered_cols = [c for c in preferred_order if c in period.columns] + [
        c for c in period.columns if c not in preferred_order
    ]
    return period[ordered_cols].to_csv(index=False).encode("utf-8")


def _draw_styled_table(
    ax: plt.Axes,
    columns: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: float = 8.0,
    header_color: str = "#0f172a",
) -> None:
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, 1.38)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f8fafc" if r % 2 == 1 else "#ffffff")
            cell.set_text_props(color="#0f172a")
            if c == 0:
                cell.set_text_props(color="#0f172a", weight="bold", ha="left")


def generate_period_pdf(
    df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
) -> bytes:
    """Build a multi-page landscape A4 Operational & EDA Audit PDF report."""
    period, start_ts, end_ts, dt_hours = _filter_period(df, start_date, end_date)
    _, daily, kpis = generate_period_report(df, start_date, end_date)

    total_hours = len(period) * dt_hours
    total_ren_mwh = kpis["total_wind_mwh"] + kpis["total_solar_mwh"]
    utilization_pct = (kpis["total_stack_mwh"] / total_ren_mwh * 100.0) if total_ren_mwh > 0 else 0.0
    curtail_pct = (kpis["total_curtailed_mwh"] / total_ren_mwh * 100.0) if total_ren_mwh > 0 else 0.0
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # ==================== PAGE 1: EXECUTIVE SUMMARY, MASS BALANCE & EDA TABLE ====================
        fig1 = plt.figure(figsize=(11.69, 8.27), facecolor="white")

        # Top Header Banner
        header_ax = fig1.add_axes([0.03, 0.88, 0.94, 0.09])
        header_ax.set_facecolor("#0f172a")
        header_ax.set_xticks([])
        header_ax.set_yticks([])
        for sp in header_ax.spines.values():
            sp.set_visible(False)
        header_ax.text(
            0.02, 0.64,
            "PEM GREEN HYDROGEN DIGITAL TWIN — OPERATIONAL & EDA AUDIT REPORT",
            color="white", fontsize=13.5, fontweight="bold", va="center",
        )
        header_ax.text(
            0.02, 0.24,
            f"Reporting Window: {start_ts.strftime('%Y-%m-%d')} to {end_ts.strftime('%Y-%m-%d')}   |   "
            f"Telemetry Steps: {len(period):,} ({total_hours:.1f} hrs @ {int(dt_hours * 60)}-min resolution)   |   "
            f"Generated: {generated_at}",
            color="#94a3b8", fontsize=8.5, va="center",
        )

        # Executive KPI Cards Row
        kpi_cards = [
            ("Total H2 Produced", f"{kpis['total_h2_kg']:.1f} kg", f"Net Stored: {kpis['total_net_stored_kg']:+.1f} kg", "#0284c7"),
            ("Renewable Supply", f"{total_ren_mwh:.2f} MWh", f"Wind {kpis['total_wind_mwh']:.1f} | Solar {kpis['total_solar_mwh']:.1f}", "#0f766e"),
            ("PEM Stack Load", f"{kpis['total_stack_mwh']:.2f} MWh", f"Ren. Utilization: {utilization_pct:.1f}%", "#2563eb"),
            ("Average SEC", f"{kpis['avg_sec_kwh_kg']:.2f} kWh/kg", f"Water: {kpis['total_water_l']:.0f} L", "#7c3aed"),
            ("Curtailment / CO2", f"{kpis['total_curtailed_mwh']:.2f} MWh", f"CO2 Saved: {kpis['total_co2_avoided_kg']:.0f} kg", "#d97706"),
        ]
        card_w = 0.178
        gap = 0.0125
        for idx, (title, val, sub, accent) in enumerate(kpi_cards):
            left = 0.03 + idx * (card_w + gap)
            cax = fig1.add_axes([left, 0.74, card_w, 0.115])
            cax.set_facecolor("#f8fafc")
            cax.set_xticks([])
            cax.set_yticks([])
            for sp in cax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.8)
            cax.axhline(1.0, color=accent, linewidth=4.5)
            cax.set_xlim(0, 1)
            cax.set_ylim(0, 1)
            cax.text(0.07, 0.76, title, fontsize=8.0, color="#475569", fontweight="bold")
            cax.text(0.07, 0.43, val, fontsize=12.5, color="#0f172a", fontweight="bold")
            cax.text(0.07, 0.15, sub, fontsize=7.2, color=accent, fontweight="bold")

        # Section 1: Descriptive EDA Statistics Table
        fig1.text(0.03, 0.705, "1. Exploratory Data Analysis (EDA) — Telemetry Distribution Summary", fontsize=10.5, fontweight="bold", color="#0f172a")
        eda_specs = [
            ("Wind Generation (kW)", "wind_kw"),
            ("Solar PV Generation (kW)", "solar_kw"),
            ("PEM Stack Power (kW)", "stack_power_kw"),
            ("Stack Voltage (V)", "stack_voltage_v"),
            ("H2 Production Rate (kg/hr)", "h2_rate_kg_hr"),
            ("BESS State of Charge (%)", "bess_soc_pct"),
            ("Storage Tank Level (%)", "tank_fill_pct"),
            ("Storage Tank Pressure (bar)", "tank_pressure_bar"),
            ("Specific Energy (kWh/kg)", "sec_kwh_per_kg"),
            ("Curtailed Power (kW)", "curtailed_kw"),
        ]
        eda_rows = []
        for label, col in eda_specs:
            if col not in period.columns:
                continue
            s = pd.to_numeric(period[col], errors="coerce").dropna()
            if s.empty:
                continue
            eda_rows.append([
                label,
                f"{s.min():.2f}",
                f"{s.mean():.2f}",
                f"{s.median():.2f}",
                f"{s.quantile(0.95):.2f}",
                f"{s.max():.2f}",
                f"{s.std():.2f}",
            ])

        eda_ax = fig1.add_axes([0.03, 0.34, 0.94, 0.35])
        _draw_styled_table(
            eda_ax,
            columns=["Telemetry Parameter", "Min", "Mean", "Median", "P95", "Max", "Std Dev"],
            rows=eda_rows,
            col_widths=[0.31, 0.11, 0.115, 0.115, 0.115, 0.115, 0.12],
            font_size=8.0,
        )

        # Bottom Left: H2 Mass Balance Reconciliation
        fig1.text(0.03, 0.305, "2. Electrolyzer-to-Storage Mass Balance Reconciliation", fontsize=10.0, fontweight="bold", color="#0f172a")
        mb_ax = fig1.add_axes([0.03, 0.06, 0.44, 0.23])
        mb_rows = [
            ["Gross Electrolyzer H2 Produced", f"+{kpis['total_h2_kg']:.2f} kg", "100.0%"],
            ["PSA Dryer Purification Purge (1.5%)", f"-{kpis['total_purge_kg']:.2f} kg", f"{(kpis['total_purge_kg']/max(1e-6, kpis['total_h2_kg']))*100:.1f}%"],
            ["Industrial Pipeline / Trailer Offtake", f"-{kpis['total_offtake_kg']:.2f} kg", f"{(kpis['total_offtake_kg']/max(1e-6, kpis['total_h2_kg']))*100:.1f}%"],
            ["Net Tank Inventory Change", f"{kpis['total_net_stored_kg']:+.2f} kg", f"End Fill: {period['tank_fill_pct'].iloc[-1]:.1f}%"],
        ]
        _draw_styled_table(
            mb_ax,
            columns=["Mass Balance Component", "Quantity", "Share / Status"],
            rows=mb_rows,
            col_widths=[0.52, 0.24, 0.24],
            font_size=7.8,
            header_color="#0f766e",
        )

        # Bottom Right: Operating Mode Distribution Bar Chart
        fig1.text(0.51, 0.305, "3. Plant Operating Mode Distribution (Hours & Share)", fontsize=10.0, fontweight="bold", color="#0f172a")
        mode_ax = fig1.add_axes([0.55, 0.08, 0.41, 0.20])
        mode_counts = period["operating_mode"].value_counts()
        mode_hours = mode_counts * dt_hours
        colors = ["#0284c7", "#0f766e", "#f59e0b", "#ef4444", "#6366f1"]
        bars = mode_ax.barh(mode_hours.index[::-1], mode_hours.values[::-1], color=colors[: len(mode_hours)][::-1], height=0.58)
        mode_ax.set_xlabel("Duration (Hours)", fontsize=8)
        mode_ax.tick_params(labelsize=7.5)
        mode_ax.grid(axis="x", linestyle="--", alpha=0.4)
        mode_ax.spines["top"].set_visible(False)
        mode_ax.spines["right"].set_visible(False)
        max_h = max(mode_hours.values) if len(mode_hours) else 1.0
        mode_ax.set_xlim(0, max_h * 1.28)
        for bar in bars:
            w = bar.get_width()
            pct = (w / total_hours * 100.0) if total_hours > 0 else 0.0
            mode_ax.text(w + max_h * 0.02, bar.get_y() + bar.get_height() / 2, f"{w:.1f}h ({pct:.1f}%)", va="center", fontsize=7.5, fontweight="bold", color="#1e293b")

        fig1.text(0.97, 0.015, "Page 1 of 3", ha="right", fontsize=7.5, color="#64748b")
        pdf.savefig(fig1)
        plt.close(fig1)

        # ==================== PAGE 2: DETAILED ENGINEERING EDA CHARTS ====================
        fig2, axes = plt.subplots(2, 2, figsize=(11.69, 8.27), facecolor="white")
        fig2.suptitle(
            f"Detailed Engineering EDA Visualizations ({start_ts.strftime('%Y-%m-%d')} to {end_ts.strftime('%Y-%m-%d')})",
            fontsize=12.5, fontweight="bold", color="#0f172a", y=0.97,
        )

        # Chart 1: Renewable Supply vs PEM Stack Dispatch
        ax1 = axes[0, 0]
        ax1.fill_between(period["timestamp"], 0, period["wind_kw"], color="#38bdf8", alpha=0.35, label="Wind (kW)")
        ax1.fill_between(period["timestamp"], 0, period["solar_kw"], color="#f59e0b", alpha=0.40, label="Solar PV (kW)")
        ax1.plot(period["timestamp"], period["stack_power_kw"], color="#0f766e", linewidth=1.3, label="PEM Stack (kW)")
        ax1.set_title("Renewable Supply vs. PEM Stack Power Dispatch", fontsize=9.5, fontweight="bold", color="#0f172a")
        ax1.set_ylabel("Power (kW)", fontsize=8)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax1.tick_params(labelsize=7.5)
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="upper right", fontsize=7.2, frameon=True)

        # Chart 2: H2 Production Rate & Tank Fill Level Trajectory
        ax2 = axes[0, 1]
        h2_col = "h2_rate_kg_hr" if "h2_rate_kg_hr" in period.columns else "h2_produced_kg"
        l1 = ax2.plot(period["timestamp"], period[h2_col], color="#0284c7", linewidth=1.2, label="H2 Rate (kg/hr)")
        ax2.set_ylabel("H2 Rate (kg/hr)", fontsize=8, color="#0284c7")
        ax2.tick_params(axis="y", labelcolor="#0284c7", labelsize=7.5)
        ax2.tick_params(axis="x", labelsize=7.5)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2b = ax2.twinx()
        l2 = ax2b.plot(period["timestamp"], period["tank_fill_pct"], color="#7c3aed", linewidth=1.4, linestyle="--", label="Tank Fill (%)")
        ax2b.set_ylabel("Tank Fill (%)", fontsize=8, color="#7c3aed")
        ax2b.set_ylim(0, 105)
        ax2b.tick_params(axis="y", labelcolor="#7c3aed", labelsize=7.5)
        ax2.set_title("Hydrogen Production Rate & Storage Fill Trajectory", fontsize=9.5, fontweight="bold", color="#0f172a")
        lines = l1 + l2
        ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.2, frameon=True)

        # Chart 3: Average 24-Hour Diurnal Generation & Electrolyzer Profile
        ax3 = axes[1, 0]
        diurnal = period.groupby(period["timestamp"].dt.hour).agg(
            wind=("wind_kw", "mean"),
            solar=("solar_kw", "mean"),
            stack=("stack_power_kw", "mean"),
        )
        ax3.plot(diurnal.index, diurnal["wind"], marker="o", markersize=3.5, color="#0284c7", label="Mean Wind (kW)")
        ax3.plot(diurnal.index, diurnal["solar"], marker="s", markersize=3.5, color="#f59e0b", label="Mean Solar PV (kW)")
        ax3.plot(diurnal.index, diurnal["stack"], marker="^", markersize=3.5, color="#0f766e", linewidth=1.6, label="Mean PEM Stack (kW)")
        ax3.set_title("Average 24-Hour Diurnal Generation & Dispatch Profile", fontsize=9.5, fontweight="bold", color="#0f172a")
        ax3.set_xlabel("Hour of Day (00:00 - 23:00)", fontsize=8)
        ax3.set_ylabel("Mean Power (kW)", fontsize=8)
        ax3.set_xticks(range(0, 24, 3))
        ax3.tick_params(labelsize=7.5)
        ax3.grid(True, linestyle="--", alpha=0.35)
        ax3.legend(loc="upper right", fontsize=7.2, frameon=True)

        # Chart 4: Daily H2 Produced vs Renewable Curtailment
        ax4 = axes[1, 1]
        x = np.arange(len(daily))
        day_labels = [str(d)[5:] for d in daily["date"]]
        b1 = ax4.bar(x - 0.18, daily["H2_Produced_kg"], width=0.36, color="#0f766e", label="H2 Produced (kg)")
        ax4.set_ylabel("H2 Produced (kg/day)", fontsize=8, color="#0f766e")
        ax4.tick_params(axis="y", labelcolor="#0f766e", labelsize=7.5)
        ax4.set_xticks(x)
        ax4.set_xticklabels(day_labels, fontsize=7.5, rotation=20 if len(daily) > 7 else 0)
        ax4.grid(axis="y", linestyle="--", alpha=0.35)
        ax4b = ax4.twinx()
        b2 = ax4b.bar(x + 0.18, daily["Curtailed_MWh"], width=0.36, color="#f97316", alpha=0.85, label="Curtailed (MWh)")
        ax4b.set_ylabel("Curtailed Energy (MWh/day)", fontsize=8, color="#c2410c")
        ax4b.tick_params(axis="y", labelcolor="#c2410c", labelsize=7.5)
        ax4.set_title("Daily Hydrogen Output vs. Renewable Curtailment", fontsize=9.5, fontweight="bold", color="#0f172a")
        ax4.legend([b1, b2], ["H2 Produced (kg)", "Curtailed (MWh)"], loc="upper right", fontsize=7.2, frameon=True)

        fig2.tight_layout(rect=[0.02, 0.03, 0.98, 0.94])
        fig2.text(0.97, 0.015, "Page 2 of 3", ha="right", fontsize=7.5, color="#64748b")
        pdf.savefig(fig2)
        plt.close(fig2)

        # ==================== PAGE 3: DAILY ROLLUP TABLE & AUTOMATED FINDINGS ====================
        fig3 = plt.figure(figsize=(11.69, 8.27), facecolor="white")
        fig3.text(
            0.03, 0.93,
            "4. Day-by-Day Operational Breakdown & Automated Engineering Diagnostics",
            fontsize=12.5, fontweight="bold", color="#0f172a",
        )
        fig3.text(
            0.03, 0.895,
            f"Period: {start_ts.strftime('%Y-%m-%d')} to {end_ts.strftime('%Y-%m-%d')}   |   "
            f"All figures aggregated from 15-minute physics-anchored TwinFrame telemetry.",
            fontsize=8.5, color="#475569",
        )

        # Daily Summary Table (cap at 18 rows cleanly if user selects very long window)
        daily_display = daily.head(18)
        daily_cols = [
            "Date", "Wind (MWh)", "Solar (MWh)", "Stack (MWh)", "Curtailed (MWh)",
            "H2 Prod (kg)", "Avg SEC", "Water (L)", "CO2 Saved (kg)", "End Tank (%)",
        ]
        daily_rows = [
            [
                str(r.date),
                f"{r.Wind_MWh:.2f}",
                f"{r.Solar_MWh:.2f}",
                f"{r.Stack_MWh:.2f}",
                f"{r.Curtailed_MWh:.2f}",
                f"{r.H2_Produced_kg:.2f}",
                f"{r.Avg_SEC_kWh_kg:.2f}",
                f"{r.Water_Used_L:.1f}",
                f"{r.CO2_Avoided_kg:.1f}",
                f"{r.End_Tank_Pct:.1f}%",
            ]
            for r in daily_display.itertuples(index=False)
        ]

        tbl_ax = fig3.add_axes([0.03, 0.42, 0.94, 0.45])
        _draw_styled_table(
            tbl_ax,
            columns=daily_cols,
            rows=daily_rows,
            col_widths=[0.11, 0.095, 0.095, 0.095, 0.11, 0.10, 0.09, 0.095, 0.11, 0.10],
            font_size=7.6,
        )

        # Automated Engineering Findings Box
        peak_wind_row = period.loc[period["wind_kw"].idxmax()]
        peak_solar_row = period.loc[period["solar_kw"].idxmax()]
        best_day = daily.loc[daily["H2_Produced_kg"].idxmax()]
        worst_curtail_day = daily.loc[daily["Curtailed_MWh"].idxmax()]

        findings = [
            f"• Peak Renewable Events: Wind peaked at {peak_wind_row['wind_kw']:.1f} kW on "
            f"{peak_wind_row['timestamp'].strftime('%Y-%m-%d %H:%M')}; Solar PV peaked at "
            f"{peak_solar_row['solar_kw']:.1f} kW on {peak_solar_row['timestamp'].strftime('%Y-%m-%d %H:%M')}.",
            f"• Highest Production Day: {best_day['date']} yielded {best_day['H2_Produced_kg']:.2f} kg H2 "
            f"at an average SEC of {best_day['Avg_SEC_kWh_kg']:.2f} kWh/kg (end-of-day tank fill: {best_day['End_Tank_Pct']:.1f}%).",
            f"• Curtailment & Storage Bottleneck: Total renewable curtailment was {kpis['total_curtailed_mwh']:.2f} MWh "
            f"({curtail_pct:.1f}% of renewable supply), peaking on {worst_curtail_day['date']} ({worst_curtail_day['Curtailed_MWh']:.2f} MWh). "
            f"Storage tank-full curtailment accounted for {kpis['curtailed_tank_hours']:.1f} hours.",
            f"• Reliability & Grid Independence: Electrolyzer spent {kpis['standby_hours']:.1f} hours in HOT_STANDBY "
            f"with {kpis['total_grid_mwh']:.2f} MWh total grid trickle import to preserve membrane thermal readiness.",
            f"• Sustainability Impact: Produced {kpis['total_h2_kg']:.2f} kg green hydrogen using {kpis['total_water_l']:.1f} L "
            f"deionized water, avoiding {kpis['total_co2_avoided_kg']:.1f} kg CO2 equivalent compared to grey SMR hydrogen.",
        ]

        notes_ax = fig3.add_axes([0.03, 0.07, 0.94, 0.30])
        notes_ax.set_facecolor("#f8fafc")
        notes_ax.set_xticks([])
        notes_ax.set_yticks([])
        for sp in notes_ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.8)
        notes_ax.set_xlim(0, 1)
        notes_ax.set_ylim(0, 1)
        notes_ax.text(0.02, 0.88, "5. Automated Operational Insights & Bottleneck Diagnostics", fontsize=10.0, fontweight="bold", color="#0f172a")
        y_pos = 0.72
        for line in findings:
            notes_ax.text(0.02, y_pos, line, fontsize=8.3, color="#1e293b", va="top", wrap=True)
            y_pos -= 0.145

        fig3.text(0.97, 0.015, "Page 3 of 3", ha="right", fontsize=7.5, color="#64748b")
        pdf.savefig(fig3)
        plt.close(fig3)

    return buf.getvalue()
