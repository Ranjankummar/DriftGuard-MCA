"""Report response shape: the eight sections of the analysis report."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class AnalysisReport(BaseModel):
    report_version: str
    generated_at: str
    analysis_id: str
    analysis_status: str
    section_1_model: dict[str, Any]
    section_2_datasets: dict[str, Any]
    section_3_data_drift: dict[str, Any] | None
    section_4_predictions: dict[str, Any] | None
    section_5_performance: dict[str, Any] | None
    section_6_recommendation: dict[str, Any] | None
    section_7_retraining: dict[str, Any]
    section_8_limitations: list[str]
