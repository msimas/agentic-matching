"""Thin client for an OpenAI-compatible LLM server: a local/remote Ollama server, or a
Databricks Model Serving pay-per-token endpoint (see config.DatabricksSettings).
`LLM_DEVICE` selects the backend.

Every agent-loop module (blocking, attributes, linking) calls `LLMClient.complete_json`
and never touches the OpenAI SDK, httpx, or raw HTTP directly. This keeps the hosting
details swappable via `get_llm_client()` / `LLM_DEVICE`, including a mock backend for
offline development.

Databricks uses a direct HTTP POST (httpx), not the `openai` SDK, even though the rest
of this module is SDK-based. Reason: the openai SDK always appends "/chat/completions"
to `base_url`. That matches Databricks' shared gateway path ("<host>/serving-endpoints",
routed by a "model" field in the request body), but a real named serving endpoint
returned an HTML login-page redirect through that shared gateway. Posting directly to
the endpoint's own literal ".../serving-endpoints/<name>/invocations" URL
(LLMSettings.effective_invocation_url) returned a valid API response instead. Not every
Databricks endpoint supports the shared-gateway pattern, but every endpoint's own
invocations URL does, so this module always uses that.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx
from openai import OpenAI

from agentic_matching.config import LLMSettings, llm_settings

log = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL)


def _strip_code_fence(content: str) -> str:
    """Strip a wrapping ```json ... ``` (or bare ``` ... ```) markdown code fence.

    Databricks-hosted Llama-3.3-70B wraps every JSON response in a markdown fence,
    even when told to reply with ONLY a JSON object. Ollama-served qwen3 models don't
    do this, and also get response_format={"type": "json_object"} enforcement that
    Databricks doesn't (see LLMClient._send's docstring). Without this strip, every
    Databricks call fails json.loads and burns all of complete_json's retries. Returns
    the input unchanged if there's no fence.
    """
    stripped = content.strip()
    match = _CODE_FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


class ChatClient(ABC):
    """Common interface for the real Ollama-backed client and the offline mock used
    for development and testing without a running LLM server."""

    def __init__(self) -> None:
        # Cumulative token usage across every complete_json call made through THIS
        # client instance. Tracked on the client, not per call-site, because a single
        # client is shared across an entire outer-loop run (blocking -> attributes ->
        # linking all reuse the same instance; see outer_loop.run_outer_loop's
        # `client = client or get_llm_client()`). So this equals the real per-block API
        # cost by the time a run finishes, not just one stage's. MockChatClient
        # inherits this unmodified and leaves it at zero: it makes no real API calls,
        # so reporting a nonzero number here would be fabricated, not estimated.
        self.usage_totals: dict[str, int] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    @abstractmethod
    def complete_json(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """Send a chat completion and parse the response as JSON. Raise ValueError if
        the response is not valid JSON after retries."""
        raise NotImplementedError

    def log_usage_summary(self, label: str = "") -> None:
        """Log this client's cumulative usage so far. Called at the end of each
        agent-loop stage (run_blocking_agent/run_attribute_agent/run_linking_agent) and
        at the end of run_outer_loop. A full outer-loop run therefore logs a running
        total after each stage and a grand total at the end, from one accumulator, with
        no separate aggregation logic needed."""
        log.info(
            "LLM usage%s: %d call(s), %d prompt tokens + %d completion tokens = %d total tokens.",
            f" ({label})" if label else "",
            self.usage_totals["calls"],
            self.usage_totals["prompt_tokens"],
            self.usage_totals["completion_tokens"],
            self.usage_totals["total_tokens"],
        )


class LLMClient(ChatClient):
    """Real client, talking to an Ollama, Databricks, or any OpenAI-compatible server."""

    def __init__(self, settings: LLMSettings | None = None) -> None:
        super().__init__()
        self.settings = settings or llm_settings
        self._is_databricks = self.settings.device == "databricks"
        if self._is_databricks:
            self._httpx_client = httpx.Client(timeout=self.settings.request_timeout_s)
        else:
            self._client = OpenAI(
                base_url=self.settings.effective_base_url,
                api_key=self.settings.effective_api_key,
                timeout=self.settings.request_timeout_s,
            )

    def _send(self, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> tuple[str, dict[str, int] | None]:
        """Return (content, usage). `usage` is the API's own reported
        {"prompt_tokens", "completion_tokens", "total_tokens"} for this one call, or
        None if the response didn't include one. Not every OpenAI-compatible server
        reports usage despite it being part of the spec, so treat it as optional. See
        this module's docstring for why Databricks bypasses the openai SDK."""
        if self._is_databricks:
            resp = self._httpx_client.post(
                self.settings.effective_invocation_url,
                headers={"Authorization": f"Bearer {self.settings.effective_api_key}"},
                json={"messages": messages, "max_tokens": max_tokens, "temperature": temperature},
            )
            resp.raise_for_status()
            body = resp.json()
            usage = body.get("usage")
            return body["choices"][0]["message"]["content"] or "", usage
        resp = self._client.chat.completions.create(
            model=self.settings.effective_model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            # Not requested for Databricks: it's unverified whether a given
            # Databricks-served model honors OpenAI's strict response_format contract.
            # The system prompts already instruct "reply with ONLY a JSON object", and
            # complete_json's retry-on-parse-failure loop below is the fallback.
            response_format={"type": "json_object"},
        )
        usage = (
            {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }
            if resp.usage is not None
            else None
        )
        return resp.choices[0].message.content or "", usage

    def _record_usage(self, usage: dict[str, int] | None) -> None:
        self.usage_totals["calls"] += 1
        if usage is None:
            return
        self.usage_totals["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.usage_totals["completion_tokens"] += usage.get("completion_tokens", 0)
        self.usage_totals["total_tokens"] += usage.get("total_tokens", 0)

    def complete_json(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        effective_max_tokens = max_tokens or self.settings.max_tokens
        effective_temperature = temperature if temperature is not None else self.settings.temperature
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            # Logged at DEBUG, not INFO: this is the actual reasoning input/output for
            # every agent-loop call, useful when diagnosing a bad proposal, but too
            # verbose to want on by default. Set LOG_LEVEL=DEBUG (see
            # config.configure_logging) to see it.
            log.debug(
                "LLM request (model=%s, attempt %d/%d):\n----- system -----\n%s\n----- user -----\n%s",
                self.settings.effective_model,
                attempt + 1,
                max_retries + 1,
                system,
                user,
            )
            # At INFO, not DEBUG: this is the one message every caller needs to see by
            # default. An LLM call is the only slow step in these agent loops
            # (everything else finishes in seconds), so without this the program can
            # look hung for a minute or more with no indication of what it's doing.
            log.info(
                "Waiting for LLM response (model=%s%s)...",
                self.settings.effective_model,
                f", retry {attempt}/{max_retries}" if attempt else "",
            )
            content, usage = self._send(messages, effective_max_tokens, effective_temperature)
            # Recorded for every attempt, including ones that fail JSON parsing below:
            # a retry due to malformed output still consumed real tokens on the API
            # side, so skipping it here would undercount usage_totals against the
            # actual bill.
            self._record_usage(usage)
            log.info(
                "LLM usage this call: %s (cumulative: %d call(s), %d total tokens)",
                usage if usage is not None else "not reported by this backend",
                self.usage_totals["calls"],
                self.usage_totals["total_tokens"],
            )
            log.debug("LLM response (attempt %d):\n%s", attempt + 1, content)
            try:
                return json.loads(_strip_code_fence(content))
            except json.JSONDecodeError as e:
                last_err = e
                log.warning("LLM response was not valid JSON (attempt %d): %s", attempt, content[:500])
        raise ValueError(f"LLM did not return valid JSON after {max_retries + 1} attempts: {last_err}")


def get_llm_client(settings: LLMSettings | None = None) -> ChatClient:
    """Factory. LLM_DEVICE=mock returns the offline stand-in (see llm/mock.py); any
    other value returns the real Ollama/Databricks-backed client."""
    settings = settings or llm_settings
    if settings.device == "mock":
        from agentic_matching.llm.mock import MockChatClient

        return MockChatClient()
    return LLMClient(settings)
