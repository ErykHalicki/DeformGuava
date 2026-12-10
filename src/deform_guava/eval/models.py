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


class NativeTools:
    """Calls a local server through its native tool-calling interface: the tool schema goes in the request, earlier
    <tool_call> text in the history is sent as structured calls, and the returned call is written back as <tool_call>
    text so the episode parser sees the same reply format as with any other model."""

    def __init__(self, client, sampling=None, tries=3):
        from deform_guava.agent.tools.model_contract import tools_schema
        self.client, self.tools, self.sampling, self.tries = client, tools_schema(), sampling or {}, tries
        self.chat = SimpleNamespace(completions=self)

    @staticmethod
    def structured(messages):
        out, pending = [], None
        for m in messages:
            if m["role"] == "assistant" and isinstance(m["content"], str) and "<tool_call>" in m["content"]:
                text, _, call = m["content"].partition("<tool_call>")
                call = json.JSONDecoder().raw_decode(call.split("</tool_call>")[0].strip())[0]
                pending = f"call_{len(out)}"
                out.append({"role": "assistant", "content": text.strip(), "tool_calls": [
                    {"id": pending, "type": "function",
                     "function": {"name": call["name"], "arguments": json.dumps(call.get("arguments", {}))}}]})
            elif m["role"] == "tool" and pending:
                out.append(dict(m, tool_call_id=pending))
                pending = None
            else:
                out.append(m)
        return out

    def create(self, **kw):
        kw["messages"] = self.structured(kw["messages"])
        extra = {k: v for k, v in self.sampling.items() if k not in ("temperature", "top_p")}
        kw.update({k: v for k, v in self.sampling.items() if k in ("temperature", "top_p")})
        rejected = []
        for attempt in range(self.tries):
            response = self.client.chat.completions.create(tools=self.tools, parallel_tool_calls=False,
                                                           extra_body=extra or None, **kw)
            message = response.choices[0].message
            calls = message.tool_calls or []
            if calls:
                c = calls[0].function
                try:
                    body = json.dumps({"name": c.name, "arguments": json.loads(c.arguments or "{}")})
                except ValueError:
                    body = f'{{"name": {json.dumps(c.name)}, "arguments": {c.arguments}}}'
                message.content = f"{(message.content or '').rstrip()}\n<tool_call>{body}</tool_call>"
            tail = (message.content or "").rpartition("</plan>")[2]
            if calls or response.choices[0].finish_reason == "length" or \
                    "Task complete." in tail or "Task failed." in tail or attempt == self.tries - 1:
                break
            rejected.append(message.content or "")
            print(f"[vlm] reply had no tool call or terminal line; retry {attempt + 1}", flush=True)
        response.response_audit = {"native_tool_calls": len(calls), "rejected_replies": rejected}
        return response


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
    ap.add_argument("--native-tools", action="store_true",
                    help="send the tool schema through the local server's native tool-calling interface, retrying "
                         "a reply with neither a tool call nor a terminal line up to twice")
    ap.add_argument("--sampling", default=None,
                    help='JSON sampling overrides for --native-tools, e.g. {"temperature": 0.6, "top_k": 20}')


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
    return NativeTools(client, json.loads(a.sampling) if a.sampling else None) if a.native_tools else client
