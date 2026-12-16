"""Standalone anomaly, out-of-distribution (OOD), and live sensor-fault detection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.resilience.ood_and_faults import OODDetector as _BaseOODDetector
from src.resilience.ood_and_faults import inject_sensor_fault


class AnomalyDetector(_BaseOODDetector):
    """Standalone Isolation Forest detector for unfamiliar operating regimes."""


class LiveFaultMonitor:
    """Tracks missing or stuck telemetry channels across sequential TwinFrames."""

    def __init__(
        self,
        current_col: str,
        voltage_col: str,
        stuck_tolerance: float = 1e-6,
        stuck_step_threshold: int = 10,
    ):
        self.current_col = current_col
        self.voltage_col = voltage_col
        self.stuck_tolerance = stuck_tolerance
        self.stuck_step_threshold = stuck_step_threshold
        self._last_current: float | None = None
        self._stuck_count: int = 0

    def detect(self, row: pd.Series) -> list[str]:
        faults: list[str] = []
        current_val = row.get(self.current_col, np.nan)
        voltage_val = row.get(self.voltage_col, np.nan)

        if pd.isna(current_val):
            faults.append("MISSING_STACK_CURRENT")
        else:
            cur_float = float(current_val)
            if self._last_current is not None and abs(cur_float - self._last_current) < self.stuck_tolerance:
                self._stuck_count += 1
            else:
                self._stuck_count = 0
            self._last_current = cur_float
            if self._stuck_count >= self.stuck_step_threshold:
                faults.append("STUCK_STACK_CURRENT")

        if pd.isna(voltage_val):
            faults.append("MISSING_STACK_VOLTAGE")

        return faults
