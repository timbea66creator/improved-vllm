from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hkvimproved.agent import LocalAgent, OpenAICompatibleClient
from hkvimproved.tools import ToolRegistry, create_default_registry


class ScriptedClient:
    def __init__(self, *responses: dict) -> None:
        self.responses = list(responses)
        self.requests: list[tuple[list[dict], list[dict]]] = []

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        self.requests.append((messages, tools))
        return self.responses.pop(0)


class FakeHTTPResponse:
    status = 200

    def __init__(self, payload: dict) -> None:
        self.payload = json.dumps(payload).encode()

    def __enter__(self) -> FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self.payload if size < 0 else self.payload[:size]


class AgentTests(unittest.TestCase):
    def test_tool_call_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "notes.txt").write_text("KV cache helps inference\n", encoding="utf-8")
            client = ScriptedClient(
                {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {
                                            "name": "calculator",
                                            "arguments": '{"expression":"6*7"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
                {"choices": [{"message": {"content": "The answer is 42."}}]},
            )
            agent = LocalAgent(client, create_default_registry(root))

            self.assertEqual(agent.respond("What is six times seven?"), "The answer is 42.")
            messages = client.requests[1][0]
            self.assertEqual(messages[-1]["role"], "tool")
            self.assertEqual(messages[-1]["content"], "42")
            self.assertEqual(client.requests[0][1][0]["function"]["name"], "calculator")

    def test_unknown_tool_returns_error_to_model(self) -> None:
        registry = ToolRegistry()
        client = ScriptedClient(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call-unknown",
                                    "function": {
                                        "name": "not_registered",
                                        "arguments": "{}",
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "That tool is unavailable."}}]},
        )
        agent = LocalAgent(client, registry)

        self.assertEqual(agent.respond("Try a tool."), "That tool is unavailable.")
        error = json.loads(client.requests[1][0][-1]["content"])
        self.assertIn("not registered", error["error"])

    def test_calculator_arithmetic_failure_is_reported_as_tool_error(self) -> None:
        client = ScriptedClient(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call-divide",
                                    "function": {
                                        "name": "calculator",
                                        "arguments": '{"expression":"1/0"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "Division by zero is undefined."}}]},
        )
        agent = LocalAgent(client, create_default_registry(Path.cwd()))

        self.assertIn("undefined", agent.respond("What is one divided by zero?"))
        error = json.loads(client.requests[1][0][-1]["content"])
        self.assertIn("division by zero", error["error"])

    def test_calculator_rejects_code_execution(self) -> None:
        registry = create_default_registry(Path.cwd())
        with self.assertRaisesRegex(ValueError, "arithmetic operators"):
            registry.invoke("calculator", {"expression": "__import__('os').getcwd()"})
        with self.assertRaisesRegex(ValueError, "unexpected field"):
            registry.invoke(
                "calculator", {"expression": "2+2", "unexpected": "value"}
            )

    def test_project_search_is_read_only_and_returns_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root = workspace / "project"
            root.mkdir()
            (root / "source.py").write_text("answer = 42\n", encoding="utf-8")
            (root / ".env").write_text("answer=secret\n", encoding="utf-8")
            outside = workspace / "outside.txt"
            outside.write_text("answer=outside\n", encoding="utf-8")
            (root / "linked.txt").symlink_to(outside)
            result = json.loads(
                create_default_registry(root).invoke(
                    "project_search", {"query": "answer", "max_results": 10}
                )
            )

            self.assertEqual(len(result["matches"]), 1)
            self.assertEqual(result["matches"][0]["path"], "source.py")
            self.assertEqual(result["matches"][0]["line"], 1)
            self.assertEqual(result["warnings"], [])

    def test_registry_rejects_duplicate_and_invalid_tool_names(self) -> None:
        registry = ToolRegistry()
        schema = {"type": "object", "properties": {}}
        registry.register("safe-tool", "A test tool.", schema, lambda _: "ok")
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register("safe-tool", "Duplicate.", schema, lambda _: "no")
        with self.assertRaisesRegex(ValueError, "tool name"):
            registry.register("bad name", "Invalid.", schema, lambda _: "no")

    def test_registry_validates_tool_argument_schema(self) -> None:
        registry = create_default_registry(Path.cwd())
        with self.assertRaisesRegex(ValueError, "must be string"):
            registry.invoke("calculator", {"expression": 42})

    def test_custom_tool_numeric_constraints_are_enforced(self) -> None:
        registry = ToolRegistry()
        registry.register(
            "bounded",
            "Accept an integer from zero through five.",
            {
                "type": "object",
                "properties": {"value": {"type": "integer", "minimum": 0, "maximum": 5}},
                "required": ["value"],
                "additionalProperties": False,
            },
            lambda args: args["value"],
        )
        self.assertEqual(registry.invoke("bounded", {"value": 4}), "4")
        with self.assertRaisesRegex(ValueError, "maximum"):
            registry.invoke("bounded", {"value": 6})

    def test_conversation_history_is_trimmed_by_complete_turns(self) -> None:
        client = ScriptedClient(
            *(
                {"choices": [{"message": {"content": f"answer-{index}"}}]}
                for index in range(3)
            )
        )
        agent = LocalAgent(client, ToolRegistry(), max_history_messages=2)

        agent.respond("first question")
        agent.respond("second question")
        agent.respond("third question")

        last_request = client.requests[-1][0]
        self.assertNotIn("first question", [message.get("content") for message in last_request])
        self.assertEqual(last_request[1]["content"], "second question")

    def test_openai_client_sends_expected_payload_and_auth(self) -> None:
        response = FakeHTTPResponse({"choices": [{"message": {"content": "ok"}}]})
        client = OpenAICompatibleClient(
            "http://127.0.0.1:8000/v1", "local-model", api_key="test-key"
        )

        with patch("urllib.request.urlopen", return_value=response) as urlopen:
            result = client.complete([{"role": "user", "content": "hi"}], [])

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertTrue(request.full_url.endswith("/v1/chat/completions"))
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(payload["model"], "local-model")
        self.assertEqual(result["choices"][0]["message"]["content"], "ok")


if __name__ == "__main__":
    unittest.main()
