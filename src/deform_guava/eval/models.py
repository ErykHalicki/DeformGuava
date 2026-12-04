"""Model clients for evaluation: a local OpenAI-compatible server or a hosted provider through RemoteEvalClient."""
from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

from deform_guava.agent.llm.provider_settings import DEFAULTS

PROVIDERS = {k: v for k, v in DEFAULTS.items() if k != "nvidia"}


def cache_breakpoint(messages: list[dict]) -> list[dict]:
    """Mark the end of the prompt for OpenRouter prompt caching: the next call repeats this whole prompt and appends
    the reply and a new observation, so it reads everything up to here from the cache."""
    *head, last = messages
    parts = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
    return [*head, {**last, "content": [*parts[:-1], {**parts[-1], "cache_control": {"type": "ephemeral"}}]}]


class Retrying:
    """Repeats a hosted completion that failed or came back unusable; nothing is executed between attempts."""

    def __init__(self, client, tries=3, cache=False):
        self.client, self.tries, self.cache = client, tries, cache
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kw):
        if self.cache:
            kw["messages"] = cache_breakpoint(kw["messages"])
        for attempt in range(self.tries):
            try:
                response = self.client.chat.completions.create(**kw)
                if response.choices[0].finish_reason != "length" or attempt == self.tries - 1:
                    return response
                print(f"[vlm] output hit max_tokens; retry {attempt + 1}", flush=True)
                continue
            except Exception as e:
                if attempt == self.tries - 1:
                    raise
                print(f"[vlm] {type(e).__name__}: {e}; retry {attempt + 1}", flush=True)
                time.sleep(5 * (attempt + 1))


def add_model_arguments(ap):
    ap.add_argument("--model", default="AIcell/guava-v13b-qwen3.5-4b")
    ap.add_argument("--vlm-url", default=None, help="OpenAI-compatible endpoint (default: the local server, or the "
                                                    "provider's endpoint)")
    ap.add_argument("--provider", default=None, choices=sorted(PROVIDERS),
                    help="hosted general-purpose model through guava's RemoteEvalClient instead of a guava checkpoint")
    ap.add_argument("--api-key-env", default=None, help="environment variable holding the endpoint's API key")
    ap.add_argument("--reasoning-effort", default=None, choices=["minimal", "low", "medium", "high"],
                    help="hosted model's native reasoning effort (default: the provider's)")
    ap.add_argument("--pin-provider", default=None,
                    help="OpenRouter provider to route every call to, without fallbacks, so calls share one prompt "
                         "cache (e.g. google-vertex/global)")


def openrouter_options(client, effort=None, pin=None):
    """Request the given native reasoning effort and provider, and save the serving provider and its reasoning
    summary as the response audit, kept in responses.json but never added to the model's context."""
    complete = client.provider.complete
    extra = {**({"reasoning": {"effort": effort}} if effort else {}),
             **({"provider": {"order": [pin], "allow_fallbacks": False}} if pin else {})}

    def complete_and_keep(messages, **kw):
        data = complete(messages, **extra, **kw)
        choice = data["choices"][0]
        reasoning = choice["message"].get("reasoning")
        content = choice["message"].get("content")
        if choice.get("finish_reason") != "stop" or not isinstance(content, str) or not content.strip():
            print("[vlm] rejected reply " + json.dumps({
                "finish_reason": choice.get("finish_reason"), "native_finish_reason": choice.get("native_finish_reason"),
                "provider": data.get("provider"), "usage": data.get("usage"), "content": content,
                "reasoning": reasoning, "reasoning_details": choice["message"].get("reasoning_details")}), flush=True)
        data["response_audit"] = {**(data.get("response_audit") or {}), "provider": data.get("provider"),
                                  **({"reasoning": reasoning} if reasoning else {})}
        return data

    client.provider.complete = complete_and_keep
    return client


def model_client(a):
    if a.provider:
        from deform_guava.agent.llm.hosted import RemoteEvalClient
        a.vlm_url = a.vlm_url or PROVIDERS[a.provider][0]
        client = RemoteEvalClient(a.provider, a.model, a.vlm_url, a.api_key_env)
        if a.provider == "openrouter":
            openrouter_options(client, a.reasoning_effort, a.pin_provider)
        return Retrying(client, cache=a.provider == "openrouter")
    from openai import OpenAI
    a.vlm_url = a.vlm_url or "http://127.0.0.1:8000/v1"
    key = os.environ.get(a.api_key_env, "") if a.api_key_env else "EMPTY"
    if not key:
        raise RuntimeError(f"{a.api_key_env} is missing")
    client = OpenAI(base_url=a.vlm_url, api_key=key, timeout=3600, max_retries=1)
    if a.model not in [m.id for m in client.models.list().data]:
        raise ValueError("Requested model is not served")
    return client
