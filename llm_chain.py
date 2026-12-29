"""
LLM provider chain: DeepSeek → OpenAI → None (caller handles fallback).

Tries each provider in order, using the first one with a key in the environment.
Returns parsed JSON dict/list, or None if no provider is available or all calls fail.

Usage:
    from llm_chain import call_chain

    result = call_chain(
        system="You are a JSON-only evaluator.",
        user='Rate this stack: "FastAPI + pgvector". Return {"score": <int>, "reason": "<str>"}',
        schema_keys=["score", "reason"],
    )
    if result:
        print(result["score"], result["reason"])
    else:
        # no API key set, or provider failed — use your own template fallback
        ...
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

import requests

log = logging.getLogger(__name__)

PROVIDERS: list[dict] = [
    {
        "name": "deepseek",
        "url": "https://api.deepseek.com/v1/chat/completions",
        "model": "deepseek-flash",
        "env": "DEEPSEEK_API_KEY",
        # Thinking is on by default and ignores temperature; deepseek-chat ran without it.
        "extra_body": {"thinking": {"type": "disabled"}},
    },
    {
        "name": "openai",
        "url": "https://api.openai.com/v1/chat/completions",
        "model": "gpt-4o-mini",
        "env": "OPENAI_API_KEY",
    },
]


@dataclass
class LLMChain:
    """Multi-provider LLM call with JSON output and graceful degradation."""

    providers: list[dict] = field(default_factory=lambda: list(PROVIDERS))
    timeout: int = 60
    temperature: float = 0.2

    def pick_provider(self) -> tuple[dict, str] | None:
        """Return (provider_config, api_key) for the first provider with a key in env."""
        for p in self.providers:
            key = os.environ.get(p["env"])
            if key:
                return p, key
        return None

    def _http_call(self, provider: dict, key: str, system: str, user: str) -> str:
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": provider["model"],
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            **provider.get("extra_body", {}),
        }
        r = requests.post(provider["url"], headers=headers, json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def call(
        self,
        system: str,
        user: str,
        schema_keys: list[str] | None = None,
    ) -> dict[str, Any] | list | None:
        """
        Call the first available provider and return parsed JSON.

        schema_keys: if set, verifies these keys are present in the response dict.
        Returns None if no provider is available, the call fails, or JSON can't be parsed.
        """
        available = self.pick_provider()
        if not available:
            log.info("llm_chain: no API keys found in env, returning None")
            return None

        provider, key = available
        log.info("llm_chain: calling %s (%s)", provider["name"], provider["model"])

        try:
            raw = self._http_call(provider, key, system, user)
        except Exception as exc:
            log.warning("llm_chain: %s call failed: %s", provider["name"], exc)
            return None

        parsed = _parse_json(raw)
        if parsed is None:
            log.warning("llm_chain: could not parse JSON from %s response", provider["name"])
            return None

        if schema_keys and isinstance(parsed, dict):
            missing = [k for k in schema_keys if k not in parsed]
            if missing:
                log.warning("llm_chain: response missing keys %s", missing)
                return None

        return parsed


def _parse_json(raw: str) -> dict | list | None:
    """Parse JSON, stripping markdown fences and finding embedded objects/arrays."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        for pattern in (r"\{.*\}", r"\[.*\]"):
            m = re.search(pattern, raw, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(0))
                except json.JSONDecodeError:
                    pass
    return None


def call_chain(
    system: str,
    user: str,
    schema_keys: list[str] | None = None,
    temperature: float = 0.2,
    timeout: int = 60,
) -> dict[str, Any] | list | None:
    """Convenience wrapper using the default provider chain."""
    return LLMChain(temperature=temperature, timeout=timeout).call(
        system=system,
        user=user,
        schema_keys=schema_keys,
    )
