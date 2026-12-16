"""Optional IBM watsonx.ai operator diagnostic helper for anomalous TwinFrames."""
from __future__ import annotations

import os
from typing import Any


class WatsonxDiagnosticAdvisor:
    """Generates concise operator notes via IBM watsonx.ai when configured."""

    def __init__(
        self,
        api_key: str | None = None,
        url: str | None = None,
        project_id: str | None = None,
        model_id: str = "ibm/granite-3-8b-instruct",
    ):
        self.api_key = api_key or os.getenv("WATSONX_API_KEY")
        self.url = url or os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
        self.project_id = project_id or os.getenv("WATSONX_PROJECT_ID")
        self.model_id = model_id

    @property
    def enabled(self) -> bool:
        return bool(self.api_key and self.project_id)

    def summarize_frame(self, payload: dict[str, Any]) -> str | None:
        if not self.enabled:
            return None
        try:
            from ibm_watsonx_ai import Credentials
            from ibm_watsonx_ai.foundation_models import ModelInference

            model = ModelInference(
                model_id=self.model_id,
                credentials=Credentials(url=self.url, api_key=self.api_key),
                project_id=self.project_id,
                params={"max_new_tokens": 120, "temperature": 0.1},
            )
            prompt = (
                "You are a PEM electrolysis digital twin operator assistant. "
                "Give a 2-sentence technical diagnosis and immediate check from this telemetry JSON:\n"
                f"{payload}"
            )
            response = model.generate_text(prompt=prompt)
            return str(response).strip() if response else None
        except Exception:
            return None
