"""Hosted model adapter for the benchmark's chat-style interface."""
import os
from types import SimpleNamespace

from deform_guava.agent.config import LLMConfig
from deform_guava.agent.llm.providers import get_provider
from deform_guava.agent.llm.provider_settings import DEFAULTS


class RemoteEvalClient:
    def __init__(self, backend, model, endpoint=None, key_env=None):
        default_endpoint, default_key_env, _ = DEFAULTS[backend]
        endpoint, key_env = endpoint or default_endpoint, key_env or default_key_env
        if not os.environ.get(key_env):
            raise RuntimeError(f'{key_env} is missing')
        self.model = model
        self.provider = get_provider(LLMConfig(base_url=endpoint, api_key_env=key_env, model=model))
        self.chat = SimpleNamespace(completions=self)

    def create(self, *, model, messages, temperature, max_tokens):
        if model != self.model:
            raise ValueError('Requested model differs from configured model')
        messages = [{**m, 'role': 'user' if m['role'] == 'tool' else m['role']}
                    for m in messages]
        # Leave sampling to the hosted provider; reasoning models may reject temperature.
        data = self.provider.complete(messages, max_tokens=max_tokens)
        choice = data['choices'][0]
        if choice.get('finish_reason') == 'length':
            return SimpleNamespace(response_audit=data.get('response_audit'),
                                   choices=[SimpleNamespace(finish_reason='length', message=SimpleNamespace(content=''))],
                                   usage=SimpleNamespace(model_dump=lambda: data.get('usage')) if data.get('usage') else None)
        if choice.get('finish_reason') != 'stop' or choice['message'].get('tool_calls'):
            raise ValueError(f"Incomplete, filtered, or unsupported hosted response (finish_reason={choice.get('finish_reason')}); no action executed")
        if not isinstance(choice['message'].get('content'), str) or not choice['message']['content'].strip():
            raise ValueError('Hosted response has no public text; no action executed')
        usage = data.get('usage')
        return SimpleNamespace(
            response_audit=data.get('response_audit'),
            choices=[SimpleNamespace(finish_reason=choice['finish_reason'],
                message=SimpleNamespace(content=choice['message'].get('content')))],
            usage=SimpleNamespace(model_dump=lambda: usage) if usage else None)
