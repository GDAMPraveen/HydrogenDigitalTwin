"""Standalone explainability engine (SHAP TreeExplainer with z-score fallback)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    import shap
except ImportError:  # pragma: no cover
    shap = None


class ExplainabilityEngine:
    """Computes top feature drivers and human-readable summaries for XAISnapshot."""

    def __init__(
        self,
        feature_columns: list[str],
        tree_model: Any | None = None,
        feature_means: dict[str, float] | None = None,
        feature_stds: dict[str, float] | None = None,
    ):
        self.feature_columns = list(feature_columns)
        self.feature_means = feature_means or {}
        self.feature_stds = feature_stds or {}
        self.explainer = None

        if tree_model is not None and shap is not None:
            try:
                self.explainer = shap.TreeExplainer(tree_model)
            except Exception:
                self.explainer = None

    def top_drivers(self, row: pd.Series, top_k: int = 3) -> tuple[dict[str, float], str]:
        """Return (top_drivers_dict, method_label) where method_label is 'SHAP' or 'Z-SCORE'."""
        if self.explainer is not None:
            X_row = pd.DataFrame([{col: row.get(col, np.nan) for col in self.feature_columns}])[
                self.feature_columns
            ]
            shap_values = self.explainer.shap_values(X_row)
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            vals = np.asarray(shap_values, dtype=float).reshape(-1)[: len(self.feature_columns)]
            pairs = {
                col: round(float(val), 4)
                for col, val in zip(self.feature_columns, vals)
                if np.isfinite(val)
            }
            ranked = dict(sorted(pairs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k])
            return ranked, "SHAP"

        z_scores: dict[str, float] = {}
        for col, mean_val in self.feature_means.items():
            std_val = self.feature_stds.get(col, 0.0)
            val = row.get(col, np.nan)
            if pd.notna(val) and std_val > 1e-6:
                z_scores[col] = round(float((float(val) - mean_val) / std_val), 2)
        ranked = dict(sorted(z_scores.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k])
        return ranked, "Z-SCORE"

    def build_summary(
        self,
        frame_id: str,
        status: str,
        faults: list[str],
        drivers: dict[str, float],
        method: str,
        faraday_flow: float,
        ai_residual: float,
    ) -> str:
        if status == "FAULT_DETECTED":
            return f"[{frame_id}] Sensor fault(s): {', '.join(faults)}."
        if status == "WARNING_OOD":
            unit = "SHAP" if method == "SHAP" else "σ"
            driver_str = ", ".join(f"{k} ({v:+.2f} {unit})" for k, v in drivers.items())
            return f"[{frame_id}] OOD regime ({method}) driven by: {driver_str}."
        return (
            f"[{frame_id}] Normal operation. Faraday={faraday_flow:.2f} kg/hr, "
            f"AI residual={ai_residual:+.2f} kg/hr."
        )
