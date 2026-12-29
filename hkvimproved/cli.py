"""Command-line entry point for the local agent."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from hkvimproved.agent import LocalAgent, OpenAICompatibleClient
from hkvimproved.runtime import ManagedRuntime, RuntimeConfig
from hkvimproved.tools import create_default_registry, load_tool_plugin


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hkv-agent",
        description="Run a local tool-using agent through vLLM or llama.cpp.",
    )
    parser.add_argument("--backend", choices=("vllm", "llama.cpp"), required=True)
    parser.add_argument(
        "--model",
        required=True,
        help="vLLM model ID/path, or llama.cpp GGUF path/Hugging Face repo[:quant]",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Cache root; runtime-specific subdirectories are created beneath it",
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--tools-module",
        action="append",
        default=[],
        help="Trusted Python module exporting register_tools(registry); repeatable",
    )
    parser.add_argument("--api-key-env", help="Environment variable for API authorization")
    parser.add_argument("--api-model", help="Model name sent to the chat API")
    parser.add_argument(
        "--connect-only",
        action="store_true",
        help="Connect to an existing server instead of launching one",
    )
    parser.add_argument("--server-executable", help="Override the vllm or llama-server path")
    parser.add_argument("--startup-timeout", type=float, default=600.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--storage-chunk-blocks", type=int, default=8)
    parser.add_argument("--vllm-dtype", default="auto")
    parser.add_argument(
        "--vllm-tool-call-parser",
        help="Model-compatible vLLM parser; enables automatic tool calling",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--llama-context-size", type=int, default=4096)
    parser.add_argument("--llama-gpu-layers", type=int)
    parser.add_argument("--llama-chat-template-file", type=Path)
    parser.add_argument("--llama-cache-ram-mib", type=int, default=8192)
    parser.add_argument("--llama-cache-disk-max-mib", type=int, default=8192)
    parser.add_argument("--llama-cache-disk-min-tokens", type=int, default=1024)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = RuntimeConfig(
        backend=args.backend,
        model=args.model,
        device=args.device,
        host=args.host,
        port=args.port,
        cache_dir=args.cache_dir,
        storage_chunk_blocks=args.storage_chunk_blocks,
        vllm_dtype=args.vllm_dtype,
        vllm_tool_call_parser=args.vllm_tool_call_parser,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        llama_context_size=args.llama_context_size,
        llama_gpu_layers=args.llama_gpu_layers,
        llama_chat_template_file=args.llama_chat_template_file,
        llama_cache_ram_mib=args.llama_cache_ram_mib,
        llama_cache_disk_max_mib=args.llama_cache_disk_max_mib,
        llama_cache_disk_min_tokens=args.llama_cache_disk_min_tokens,
    )
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not api_key:
        raise ValueError(f"API key environment variable {args.api_key_env!r} is not set")
    client = OpenAICompatibleClient(
        config.base_url,
        args.api_model or args.model,
        api_key=api_key,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    registry = create_default_registry(args.project_root)
    for module_name in args.tools_module:
        load_tool_plugin(module_name, registry)
    agent = LocalAgent(client, registry)

    managed = None if args.connect_only else ManagedRuntime(
        config,
        executable=args.server_executable,
        startup_timeout=args.startup_timeout,
    )
    if managed is not None:
        managed.start()
    try:
        print(
            f"Agent ready ({config.backend}, {config.device}, {config.base_url}). "
            "Enter /quit to exit.",
            flush=True,
        )
        for line in sys.stdin:
            prompt = line.strip()
            if prompt.lower() in {"/quit", "/exit"}:
                break
            if not prompt:
                continue
            print(agent.respond(prompt), flush=True)
    except KeyboardInterrupt:
        print("\nStopping agent.", file=sys.stderr)
    finally:
        if managed is not None:
            managed.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
