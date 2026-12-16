"""Optional IBM watsonx.ai operator diagnostic helper for anomalous TwinFrames."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)


class WatsonxDiagnosticAdvisor:
    """Generates concise operator notes via IBM watsonx.ai REST Chat API."""

    IAM_TOKEN_URL = "https://iam.cloud.ibm.com/identity/token"
    API_VERSION = "2025-02-06"

    def __init__(
        self,
        api_key: str | None = None,
        url: str | None = None,
        project_id: str | None = None,
        model_id: str | None = None,
    ):
        self.api_key = api_key or os.getenv("WATSONX_API_KEY")
        self.url = (url or os.getenv("WATSONX_URL") or "https://au-syd.ml.cloud.ibm.com").rstrip("/")
        self.project_id = project_id or os.getenv("WATSONX_PROJECT_ID")
        self.model_id = model_id or os.getenv("WATSONX_MODEL_ID") or "meta-llama/llama-3-3-70b-instruct"
        self._access_token: str | None = None
        self._token_expiry: float = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.api_key and self.project_id)

    def _get_bearer_token(self) -> str:
        now = time.time()
        if self._access_token and now < self._token_expiry:
            return self._access_token

        resp = requests.post(
            self.IAM_TOKEN_URL,
            data={
                "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                "apikey": self.api_key,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        self._access_token = data["access_token"]
        expires_in = int(data.get("expires_in", 3600))
        self._token_expiry = now + max(60, expires_in - 120)
        return self._access_token

    def summarize_frame(self, payload: dict[str, Any]) -> str | None:
        if not self.enabled:
            return None
        try:
            token = self._get_bearer_token()
            endpoint = f"{self.url}/ml/v1/text/chat"
            body = {
                "model_id": self.model_id,
                "project_id": self.project_id,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a PEM electrolysis digital twin operator assistant. "
                            "Give a concise 2-sentence technical diagnosis and one immediate "
                            "corrective check based on the telemetry JSON."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Telemetry JSON:\n{json.dumps(payload, default=str)}",
                    },
                ],
                "max_tokens": 160,
                "temperature": 0.1,
            }
            resp = requests.post(
                endpoint,
                params={"version": self.API_VERSION},
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json=body,
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if choices:
                content = choices[0].get("message", {}).get("content", "")
                if content:
                    return str(content).strip()
            return None
        except Exception as exc:
            logger.warning("watsonx.ai diagnosis failed: %s", exc)
            return None
