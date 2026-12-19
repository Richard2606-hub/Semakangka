"""Optional OpenAI-compatible / vLLM / Ollama / Gemini LLM client for SemakAngka.

When no external API key or local vLLM server is configured (`provider == 'builtin'`),
SemakAngka runs seamlessly on its deterministic + semantic bilingual engine with zero API cost.
When an external endpoint is configured (e.g. local vLLM serving Qwen2.5-7B-Instruct or OpenAI),
constrained JSON decoding is used for frame extraction and code generation.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

import httpx

from semakangka.config import LLMConfig


class LLMClient:
    """Unified chat-completion client for OpenAI-compatible / vLLM / Ollama endpoints."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()

    @property
    def enabled(self) -> bool:
        return self.config.is_external

    def complete_json(self, system_prompt: str, user_prompt: str) -> Optional[dict[str, Any]]:
        """Call configured LLM expecting structured JSON output; returns None on failure/disabled."""
        if not self.enabled:
            return None
        base = self.config.api_base.rstrip("/") or "https://api.openai.com/v1"
        url = f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        try:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                # Extract JSON object cleanly
                m = re.search(r"\{.*\}", text, re.DOTALL)
                return json.loads(m.group(0) if m else text)
        except Exception:
            return None

    def test_connection(self) -> dict[str, Any]:
        if not self.enabled:
            return {
                "status": "builtin",
                "message": "Using built-in Zero-API bilingual StatCheck-PoT engine (no external key required).",
            }
        res = self.complete_json(
            "Return JSON {\"ok\": true}.",
            "Ping test.",
        )
        if res and res.get("ok"):
            return {"status": "connected", "model": self.config.model, "api_base": self.config.api_base}
        return {
            "status": "error",
            "message": "Could not reach configured LLM endpoint; falling back to built-in engine.",
        }
