from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from hkvimproved.runtime import ManagedRuntime, RuntimeConfig


class FakeProcess:
    def __init__(self) -> None:
        self.terminated = False
        self.killed = False

    def poll(self) -> None:
        return None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        self.killed = True


class FakeResponse:
    status = 200

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class RuntimeTests(unittest.TestCase):
    def test_vllm_command_configures_horizonkv_and_device(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = RuntimeConfig(
                backend="vllm",
                model="org/model",
                device="cpu",
                cache_dir=Path(directory) / "cache",
                vllm_tool_call_parser="hermes",
            )
            command, env = config.command_and_environment(
                executable="/opt/venv/bin/vllm", inherited_environment={}
            )

        self.assertEqual(env["VLLM_TARGET_DEVICE"], "cpu")
        self.assertIn("--no-enable-prefix-caching", command)
        self.assertIn("--enable-auto-tool-choice", command)
        self.assertEqual(command[command.index("--tool-call-parser") + 1], "hermes")
        transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
        self.assertEqual(transfer["kv_connector"], "HorizonKVConnector")
        self.assertEqual(
            transfer["kv_connector_extra_config"]["storage_chunk_blocks"], 8
        )
        self.assertTrue(
            transfer["kv_connector_extra_config"]["storage_path"].endswith("/vllm")
        )

    def test_llama_cpp_command_uses_hf_repo_and_disk_prompt_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = RuntimeConfig(
                backend="llama.cpp",
                model="org/model-GGUF:Q4_K_M",
                device="cpu",
                cache_dir=Path(directory) / "cache",
                llama_cache_disk_max_mib=2048,
            )
            command, _ = config.command_and_environment(
                executable="/usr/local/bin/llama-server", inherited_environment={}
            )

        self.assertEqual(command[command.index("--hf-repo") + 1], "org/model-GGUF:Q4_K_M")
        self.assertEqual(command[command.index("--n-gpu-layers") + 1], "0")
        self.assertEqual(command[command.index("--cache-disk-max-size") + 1], "2048")
        self.assertIn("--cache-disk", command)
        self.assertIn("--cache-ram", command)
        self.assertIn("--jinja", command)
        self.assertTrue(
            Path(command[command.index("--cache-disk") + 1]).name == "llama.cpp"
        )

    def test_llama_cpp_uses_local_model_path_without_shell_interpolation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model with spaces.gguf"
            model.write_bytes(b"gguf-placeholder")
            config = RuntimeConfig(
                backend="llama.cpp",
                model=str(model),
                device="cuda",
                cache_dir=Path(directory) / "cache",
            )
            command, _ = config.command_and_environment(
                executable="/usr/local/bin/llama-server", inherited_environment={}
            )

        self.assertEqual(command[command.index("--model") + 1], str(model))
        self.assertEqual(command[command.index("--n-gpu-layers") + 1], "-1")
        self.assertNotIn("--hf-repo", command)

    def test_config_rejects_gpu_layers_for_cpu(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be 0"):
            RuntimeConfig(
                backend="llama.cpp",
                model="org/model",
                device="cpu",
                llama_gpu_layers=4,
            )

    def test_config_rejects_host_url_injection(self) -> None:
        with self.assertRaisesRegex(ValueError, "hostname or IP"):
            RuntimeConfig(backend="vllm", model="org/model", host="127.0.0.1/path")

    def test_config_rejects_gpu_budget_for_cpu(self) -> None:
        with self.assertRaisesRegex(ValueError, "only to CUDA"):
            RuntimeConfig(
                backend="vllm",
                model="org/model",
                device="cpu",
                gpu_memory_utilization=0.5,
            )

    def test_vllm_config_rejects_parallel_layout_not_supported_by_connector(self) -> None:
        with self.assertRaisesRegex(ValueError, "tensor_parallel_size=1"):
            RuntimeConfig(
                backend="vllm",
                model="org/model",
                tensor_parallel_size=2,
            )

    def test_llama_cpp_rejects_missing_local_gguf_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = RuntimeConfig(
                backend="llama.cpp",
                model=str(Path(directory) / "missing.gguf"),
                cache_dir=Path(directory) / "cache",
            )
            with self.assertRaisesRegex(FileNotFoundError, "GGUF model path"):
                config.command_and_environment(
                    executable="llama-server", inherited_environment={}
                )

    def test_manager_waits_for_health_and_stops_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = RuntimeConfig(
                backend="vllm",
                model="org/model",
                vllm_tool_call_parser="hermes",
                cache_dir=Path(directory) / "cache",
            )
            process = FakeProcess()
            manager = ManagedRuntime(
                config, executable="vllm", startup_timeout=0.1, poll_interval=0.001
            )
            with (
                patch("subprocess.Popen", return_value=process),
                patch("urllib.request.urlopen", return_value=FakeResponse()),
            ):
                manager.start()
                manager.stop()

        self.assertTrue(process.terminated)

    def test_manager_times_out_and_cleans_up_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = RuntimeConfig(
                backend="vllm",
                model="org/model",
                vllm_tool_call_parser="hermes",
                cache_dir=Path(directory) / "cache",
            )
            process = FakeProcess()
            manager = ManagedRuntime(
                config, executable="vllm", startup_timeout=0.01, poll_interval=0.001
            )
            with (
                patch("subprocess.Popen", return_value=process),
                patch(
                    "urllib.request.urlopen",
                    side_effect=urllib.error.URLError("not ready"),
                ),
                self.assertRaises(TimeoutError),
            ):
                manager.start()

        self.assertTrue(process.terminated)


if __name__ == "__main__":
    unittest.main()
