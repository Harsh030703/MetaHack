from __future__ import annotations

from typing import Any, Dict, Optional

import httpx

from support_ops_openenv.models import (
    ResetRequest,
    StepRequest,
    StepResult,
    SupportOpsAction,
    SupportOpsState,
)


class SupportOpsEnvClient:
    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def reset(self, task_id: Optional[str] = None) -> StepResult:
        payload = ResetRequest(task_id=task_id).model_dump()
        response = self._client.post("/reset", json=payload)
        response.raise_for_status()
        return StepResult.model_validate(response.json())

    def step(self, action: SupportOpsAction) -> StepResult:
        payload = StepRequest(action=action).model_dump()
        response = self._client.post("/step", json=payload)
        response.raise_for_status()
        return StepResult.model_validate(response.json())

    def state(self) -> SupportOpsState:
        response = self._client.get("/state")
        response.raise_for_status()
        return SupportOpsState.model_validate(response.json())

    def tasks(self) -> Dict[str, Any]:
        response = self._client.get("/tasks")
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        self._client.close()
