"""Validated launch and lifecycle management for local inference servers."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Backend = Literal["vllm", "llama.cpp"]
Device = Literal["cpu", "cuda"]


@dataclass(frozen=True)
class RuntimeConfig:
    backend: Backend
    model: str
    device: Device = "cuda"
    host: str = "127.0.0.1"
    port: int | None = None
    cache_dir: Path | None = None
    storage_chunk_blocks: int = 8
    vllm_dtype: str = "auto"
    vllm_tool_call_parser: str | None = None
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float | None = None
    llama_context_size: int = 4096
    llama_gpu_layers: int | None = None
    llama_chat_template_file: Path | None = None
    llama_cache_ram_mib: int = 8192
    llama_cache_disk_max_mib: int = 8192
    llama_cache_disk_min_tokens: int = 1024

    def __post_init__(self) -> None:
        if self.backend not in {"vllm", "llama.cpp"}:
            raise ValueError("backend must be 'vllm' or 'llama.cpp'")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty local path or model ID")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'cpu' or 'cuda'")
        if not isinstance(self.host, str) or not self.host:
            raise ValueError("host must be a non-empty hostname or IP address")
        parsed_host = urllib.parse.urlsplit(f"http://{self.host}")
        if (
            not parsed_host.hostname
            or parsed_host.path not in ("", "/")
            or parsed_host.query
            or parsed_host.fragment
            or parsed_host.port is not None
        ):
            raise ValueError("host must be a hostname or IP address without a port")
        if self.port is not None and (
            type(self.port) is not int or not 1 <= self.port <= 65535
        ):
            raise ValueError("port must be an integer from 1 to 65535")
        if type(self.storage_chunk_blocks) is not int or self.storage_chunk_blocks <= 0:
            raise ValueError("storage_chunk_blocks must be a positive integer")
        if not isinstance(self.vllm_dtype, str) or not self.vllm_dtype:
            raise ValueError("vllm_dtype must be non-empty")
        if self.vllm_tool_call_parser is not None and (
            not isinstance(self.vllm_tool_call_parser, str)
            or not self.vllm_tool_call_parser
        ):
            raise ValueError("vllm_tool_call_parser must be non-empty")
        if type(self.tensor_parallel_size) is not int or self.tensor_parallel_size <= 0:
            raise ValueError("tensor_parallel_size must be a positive integer")
        if self.backend == "vllm" and self.tensor_parallel_size != 1:
            raise ValueError(
                "HorizonKV's current vLLM connector requires tensor_parallel_size=1"
            )
        if self.gpu_memory_utilization is not None and (
            isinstance(self.gpu_memory_utilization, bool)
            or not math.isfinite(self.gpu_memory_utilization)
            or not 0 < self.gpu_memory_utilization <= 1
        ):
            raise ValueError(
                "gpu_memory_utilization must be greater than 0 and at most 1"
            )
        if self.device == "cpu" and self.gpu_memory_utilization is not None:
            raise ValueError("gpu_memory_utilization applies only to CUDA execution")
        if type(self.llama_context_size) is not int or self.llama_context_size <= 0:
            raise ValueError("llama_context_size must be positive")
        if self.llama_gpu_layers is not None and (
            type(self.llama_gpu_layers) is not int or self.llama_gpu_layers < -1
        ):
            raise ValueError("llama_gpu_layers must be -1 or a non-negative integer")
        if self.device == "cpu" and self.llama_gpu_layers not in (None, 0):
            raise ValueError("llama_gpu_layers must be 0 when device is cpu")
        if self.llama_chat_template_file is not None:
            template = self.llama_chat_template_file.expanduser()
            if not template.is_file():
                raise FileNotFoundError(f"chat template file does not exist: {template}")
        if self.backend == "llama.cpp" and self.vllm_tool_call_parser is not None:
            raise ValueError("vllm_tool_call_parser applies only to the vLLM backend")
        if self.backend == "llama.cpp" and self.tensor_parallel_size != 1:
            raise ValueError("tensor_parallel_size applies only to the vLLM backend")
        if self.backend == "vllm" and self.llama_chat_template_file is not None:
            raise ValueError("llama_chat_template_file applies only to llama.cpp")
        if type(self.llama_cache_ram_mib) is not int or self.llama_cache_ram_mib <= 0:
            raise ValueError("llama_cache_ram_mib must be a positive integer")
        if type(self.llama_cache_disk_max_mib) is not int or (
            self.llama_cache_disk_max_mib == 0 or self.llama_cache_disk_max_mib < -1
        ):
            raise ValueError("llama_cache_disk_max_mib must be -1 or a positive integer")
        if (
            type(self.llama_cache_disk_min_tokens) is not int
            or self.llama_cache_disk_min_tokens < 0
        ):
            raise ValueError("llama_cache_disk_min_tokens must be non-negative")

    @property
    def resolved_port(self) -> int:
        if self.port is not None:
            return self.port
        return 8000 if self.backend == "vllm" else 8080

    @property
    def resolved_cache_dir(self) -> Path:
        root = (
            self.cache_dir.expanduser()
            if self.cache_dir is not None
            else Path.home() / ".cache" / "hkvimproved"
        )
        return (root / self.backend).resolve()

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.resolved_port}/v1"

    def command_and_environment(
        self,
        *,
        executable: str | None = None,
        inherited_environment: dict[str, str] | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        model_path = Path(self.model).expanduser()
        if (
            self.backend == "llama.cpp"
            and not self.model.startswith(("http://", "https://"))
            and not model_path.is_file()
            and (
                self.model.startswith((".", "~", "/"))
                or model_path.suffix.lower() == ".gguf"
            )
        ):
            raise FileNotFoundError(f"GGUF model path does not exist: {model_path}")
        cache_dir = self.resolved_cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ if inherited_environment is None else inherited_environment)
        if self.backend == "vllm":
            if not self.vllm_tool_call_parser:
                raise ValueError(
                    "vLLM agent startup requires --vllm-tool-call-parser for automatic tool calling"
                )
            program = executable or shutil.which("vllm")
            if not program:
                raise FileNotFoundError(
                    "vLLM is not installed or 'vllm' is not on PATH; install a compatible "
                    "vLLM 0.36.x build for the selected device"
                )
            env["VLLM_TARGET_DEVICE"] = self.device
            transfer_config = {
                "kv_connector": "HorizonKVConnector",
                "kv_role": "kv_both",
                "kv_connector_module_path": "hkvimproved.vllm_connector",
                "kv_connector_extra_config": {
                    "storage_path": str(cache_dir),
                    "storage_chunk_blocks": self.storage_chunk_blocks,
                },
            }
            command = [
                str(program),
                "serve",
                self.model,
                "--host",
                self.host,
                "--port",
                str(self.resolved_port),
                "--dtype",
                self.vllm_dtype,
                "--tensor-parallel-size",
                str(self.tensor_parallel_size),
                "--no-enable-prefix-caching",
                "--kv-transfer-config",
                json.dumps(transfer_config, separators=(",", ":")),
            ]
            if self.device == "cuda" and self.gpu_memory_utilization is not None:
                command.extend(
                    ["--gpu-memory-utilization", str(self.gpu_memory_utilization)]
                )
            if self.vllm_tool_call_parser is not None:
                command.extend(
                    [
                        "--enable-auto-tool-choice",
                        "--tool-call-parser",
                        self.vllm_tool_call_parser,
                    ]
                )
            return command, env

        program = executable or shutil.which("llama-server")
        if not program:
            raise FileNotFoundError(
                "llama-server is not installed or is not on PATH; install a build "
                "compatible with the selected CPU/GPU"
            )
        command = [
            str(program),
            "--host",
            self.host,
            "--port",
            str(self.resolved_port),
            "--ctx-size",
            str(self.llama_context_size),
            "--n-gpu-layers",
            str(
                self.llama_gpu_layers
                if self.llama_gpu_layers is not None
                else (-1 if self.device == "cuda" else 0)
            ),
            "--cache-ram",
            str(self.llama_cache_ram_mib),
            "--cache-disk",
            str(cache_dir),
            "--cache-disk-max-size",
            str(self.llama_cache_disk_max_mib),
            "--cache-disk-min-tokens",
            str(self.llama_cache_disk_min_tokens),
            "--jinja",
        ]
        if self.llama_chat_template_file is not None:
            command.extend(
                ["--chat-template-file", str(self.llama_chat_template_file.expanduser())]
            )
        if model_path.is_file():
            command.extend(["--model", str(model_path.resolve())])
        elif self.model.startswith(("http://", "https://")):
            command.extend(["--model-url", self.model])
        else:
            command.extend(["--hf-repo", self.model])
        return command, env


class ManagedRuntime:
    """Starts a configured local server and waits for its HTTP health endpoint."""

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        executable: str | None = None,
        startup_timeout: float = 600.0,
        poll_interval: float = 1.0,
    ) -> None:
        if (
            not math.isfinite(startup_timeout)
            or not math.isfinite(poll_interval)
            or startup_timeout <= 0
            or poll_interval <= 0
        ):
            raise ValueError("startup_timeout and poll_interval must be positive")
        self.config = config
        self._executable = executable
        self._startup_timeout = startup_timeout
        self._poll_interval = poll_interval
        self._process: subprocess.Popen[bytes] | None = None

    def start(self) -> subprocess.Popen[bytes]:
        if self._process is not None and self._process.poll() is None:
            raise RuntimeError("runtime is already running")
        command, env = self.config.command_and_environment(
            executable=self._executable
        )
        self._process = subprocess.Popen(command, env=env)
        try:
            self._wait_ready()
        except (KeyboardInterrupt, TimeoutError):
            self.stop()
            raise
        return self._process

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self._startup_timeout
        health_url = f"http://{self.config.host}:{self.config.resolved_port}/health"
        last_error: str | None = None
        while time.monotonic() < deadline:
            if self._process is None:
                raise RuntimeError("runtime process was not started")
            exit_code = self._process.poll()
            if exit_code is not None:
                raise RuntimeError(f"inference server exited during startup (code {exit_code})")
            try:
                with urllib.request.urlopen(health_url, timeout=2.0) as response:
                    if 200 <= response.status < 300:
                        return
                    last_error = f"health endpoint returned HTTP {response.status}"
            except urllib.error.HTTPError as exc:
                last_error = f"health endpoint returned HTTP {exc.code}"
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = str(exc)
            time.sleep(self._poll_interval)
        detail = f": {last_error}" if last_error else ""
        raise TimeoutError(
            f"inference server did not become ready within {self._startup_timeout:g} seconds"
            f"{detail}"
        )

    def stop(self, *, timeout: float = 10.0) -> None:
        process = self._process
        self._process = None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
