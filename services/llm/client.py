"""The LLM service contract: an OpenAI-shaped chat completion, nothing more.

Callers depend on ChatClient only. The Modal implementation forwards to the deployed
MedGemma server; tests use a scripted fake.
"""

from collections.abc import Callable
from typing import Protocol

MODEL_ID = "google/medgemma-2-E4B-it"
APP_NAME = "clinical-scribe-llm"
CLASS_NAME = "MedGemma"

# Google's recommended sampling for Gemma 4 / MedGemma 2 (model card, "Best Practices: Sampling
# settings"; also the checkpoint's generation_config.json). MedGemma 2's benchmark scores were
# measured with these. Greedy decoding (temperature 0) made the checker loop on "Wait, I should
# check the dose first" until it ran out of tokens. A fixed seed keeps runs repeatable.
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 0}


def chat_request(model: str, messages: list[dict], max_tokens: int, **extra) -> dict:
    """The one place a MedGemma request is built. `extra` carries tools, response_format, etc."""
    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        **SAMPLING,
        "chat_template_kwargs": {"enable_thinking": False},
        **extra,
    }


class ChatClient(Protocol):
    model: str

    def chat(self, request: dict) -> dict: ...


class ModalChatClient:
    """Calls the deployed MedGemma class on Modal. Needs Modal credentials in the environment."""

    def __init__(self, model: str = MODEL_ID):
        import modal

        self.model = model
        self._remote = modal.Cls.from_name(APP_NAME, CLASS_NAME)()

    def chat(self, request: dict) -> dict:
        return self._remote.chat.remote(request)


class ScriptedChatClient:
    """Test double: returns responses produced by a function of the request."""

    def __init__(self, respond: Callable[[dict], dict], model: str = "scripted"):
        self.model = model
        self._respond = respond
        self.requests: list[dict] = []

    def chat(self, request: dict) -> dict:
        self.requests.append(request)
        return self._respond(request)


def text_response(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def tool_call_response(calls: list[tuple[str, dict]]) -> dict:
    import json

    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{i}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for i, (name, args) in enumerate(calls)
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
