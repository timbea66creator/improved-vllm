"""OpenAI-compatible client and bounded local tool-calling agent."""

from __future__ import annotations

import copy
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol

from hkvimproved.tools import ToolRegistry


class ChatClient(Protocol):
    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]: ...


class OpenAICompatibleClient:
    """Minimal stdlib HTTP client for vLLM and llama.cpp chat completions."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("base_url must be an HTTP(S) URL without credentials or query")
        if not isinstance(model, str) or not model:
            raise ValueError("model must be non-empty")
        if api_key is not None and not isinstance(api_key, str):
            raise ValueError("api_key must be a string")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._max_tokens = max_tokens
        self._temperature = temperature

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(
            self._base_url + "/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                result = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read(2048).decode("utf-8", errors="replace")
            raise RuntimeError(
                f"chat completion endpoint returned HTTP {exc.code}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(f"could not reach chat completion endpoint: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError("chat completion endpoint returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise ValueError("chat completion response must be a JSON object")
        return result


class LocalAgent:
    """Conversation agent that can call only the explicitly registered tools."""

    def __init__(
        self,
        client: ChatClient,
        tools: ToolRegistry,
        *,
        system_prompt: str = (
            "You are a concise local assistant. Use tools only when they help "
            "answer the user. The available tools are the only local actions "
            "you may request; never claim an action ran unless its tool result confirms it."
        ),
        max_tool_rounds: int = 4,
        max_tool_calls_per_round: int = 8,
        max_history_messages: int = 32,
    ) -> None:
        if type(max_tool_rounds) is not int or not 0 <= max_tool_rounds <= 16:
            raise ValueError("max_tool_rounds must be an integer from 0 to 16")
        if type(max_tool_calls_per_round) is not int or not 1 <= max_tool_calls_per_round <= 32:
            raise ValueError("max_tool_calls_per_round must be an integer from 1 to 32")
        if type(max_history_messages) is not int or max_history_messages < 2:
            raise ValueError("max_history_messages must be an integer of at least 2")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be non-empty")
        self._client = client
        self._tools = tools
        self._max_tool_rounds = max_tool_rounds
        self._max_tool_calls_per_round = max_tool_calls_per_round
        self._max_history_messages = max_history_messages
        self._messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]

    def respond(self, user_text: str) -> str:
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be non-empty")
        self._messages.append({"role": "user", "content": user_text})
        schemas = self._tools.api_schemas()
        for round_number in range(self._max_tool_rounds + 1):
            result = self._client.complete(copy.deepcopy(self._messages), schemas)
            choices = result.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ValueError("chat completion response has no choice")
            message = choices[0].get("message")
            if not isinstance(message, dict):
                raise ValueError("chat completion choice has no message")
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                content = message.get("content")
                if content is None:
                    content = ""
                if not isinstance(content, str):
                    raise ValueError("assistant message content must be a string")
                self._messages.append({"role": "assistant", "content": content})
                self._trim_history()
                return content
            if round_number >= self._max_tool_rounds:
                content = "Stopped because the configured tool-call round limit was reached."
                self._messages.append({"role": "assistant", "content": content})
                self._trim_history()
                return content
            if not isinstance(tool_calls, list) or len(tool_calls) > self._max_tool_calls_per_round:
                raise ValueError("assistant requested too many tool calls in one response")
            normalized_calls: list[tuple[str, str, Any]] = []
            for call in tool_calls:
                if not isinstance(call, dict):
                    raise ValueError("tool call must be an object")
                call_id = call.get("id")
                function = call.get("function")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError("tool call is missing its id")
                if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                    raise ValueError("tool call is missing its function name")
                normalized_calls.append(
                    (call_id, function["name"], function.get("arguments", "{}"))
                )
            self._messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content"),
                    "tool_calls": tool_calls,
                }
            )
            for call_id, function_name, arguments in normalized_calls:
                try:
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    output = self._tools.invoke(function_name, arguments)
                except (
                    ArithmeticError,
                    KeyError,
                    TypeError,
                    ValueError,
                    json.JSONDecodeError,
                ) as exc:
                    output = json.dumps({"error": str(exc)}, ensure_ascii=False)
                self._messages.append(
                    {"role": "tool", "tool_call_id": call_id, "content": output}
                )
        raise RuntimeError("agent stopped without a response")

    def _trim_history(self) -> None:
        while len(self._messages) - 1 > self._max_history_messages:
            next_user = next(
                (
                    index
                    for index in range(2, len(self._messages))
                    if self._messages[index].get("role") == "user"
                ),
                None,
            )
            if next_user is None:
                return
            del self._messages[1:next_user]

    def reset(self) -> None:
        """Clear conversation state while preserving the original system prompt."""
        self._messages[:] = [self._messages[0]]
