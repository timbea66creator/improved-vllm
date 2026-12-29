# hkvimproved

An early, portable prototype for storing and restoring long-context KV tensors.
It has a shared Python disk store, optional tensor adapters, and an experimental
vLLM V1 connector. It is a new implementation; it does not copy HorizonKV source
code.

## Current milestone

- Versioned record format with SHA-256 payload integrity checks.
- Atomic per-record replacement; hashed filenames keep user keys out of paths.
- PyTorch adapter, usable with CPU/CUDA tensors and vLLM-owned PyTorch tensors.
- MLX adapter using MLX's native array file serialization.
- Local disk-backed vLLM V1 connector with restart persistence and chained,
  cross-request prefix reuse for standard full-attention GQA.
- Local tool-calling agent for vLLM and llama.cpp, with bounded calculator and
  read-only project search tools.
- Backend imports are lazy; the core and tests use only the Python standard
  library.

The connector targets the experimental vLLM V1 API in **vLLM 0.36.x**. Its
first supported model shape is standard full-attention GQA with one KV group,
TP=1, and PP=1 (for example Llama 3.1 8B). It supports text token-ID prompts,
not LoRA or multimodal requests. KV copies are synchronous and stage through
CPU memory; this release makes no performance or memory-reduction claims.

The connector currently has no disk quota or eviction policy, encryption,
distributed storage, asynchronous prefetch, or model-family-specific kernels.
It serializes operations through one `TensorStore` instance; separate instances
and processes are not coordinated, though each record write is atomic and
last-writer-wins. Cache hits are conservative: every stored layer must be
present, and only complete storage chunks are reused. The default chunk size is
8 vLLM blocks (128 tokens when vLLM uses 16-token blocks); lower it to `1` for
finer-grained hits at the cost of many more files. A chunk is reusable only
after the corresponding KV for every model layer has been written.

## Quick start

Python 3.10+:

```python
from hkvimproved import TensorStore

store = TensorStore("./kv-store")
store.put("conversation-17/layer-0", b"opaque tensor bytes", {
    "dtype": "float16",
    "shape": [2, 16, 128],
})

record = store.get("conversation-17/layer-0")
assert record.payload == b"opaque tensor bytes"
```

### PyTorch, CUDA, and vLLM tensors

Install a PyTorch build compatible with your platform using the official
PyTorch instructions, then:

```python
import torch
from hkvimproved import TensorStore, TorchTensorAdapter, VLLMTensorAdapter

store = TensorStore("./kv-store")
adapter = TorchTensorAdapter(device="cuda")  # Use "cpu" for portable restore.
store.put_tensor("session/layer-0", torch.randn(4, 16, device="cuda"), adapter)
restored = store.get_tensor("session/layer-0", adapter)

# vLLM KV blocks are PyTorch tensors; this adapter handles tensor serialization
# only. It does not install or wire a vLLM cache connector.
vllm_adapter = VLLMTensorAdapter(device="cuda")
```

The adapter copies tensors to CPU for serialization and uses
`torch.load(..., weights_only=True)` for restoration. Pass the desired target
device explicitly; CUDA storage is not preserved inside the on-disk payload.

### MLX

On supported Apple Silicon systems, install MLX using its official installation
instructions, then:

```python
import mlx.core as mx
from hkvimproved import MLXTensorAdapter, TensorStore

store = TensorStore("./kv-store")
adapter = MLXTensorAdapter()
store.put_tensor("session/layer-0", mx.ones((4, 16)), adapter)
restored = store.get_tensor("session/layer-0", adapter)
```

### vLLM local-disk prefix cache

Install this package and a vLLM 0.36.x build in the same environment. Make the
cache directory available to the scheduler and worker processes on the same
host, then start a standard GQA model with the external connector:

```bash
python -m pip install .
vllm serve meta-llama/Meta-Llama-3.1-8B-Instruct \
  --no-enable-prefix-caching \
  --kv-transfer-config \
  '{"kv_connector":"HorizonKVConnector","kv_role":"kv_both","kv_connector_module_path":"hkvimproved.vllm_connector","kv_connector_extra_config":{"storage_path":"/mnt/nvme/hkv-cache","storage_chunk_blocks":8}}'
```

The first request writes completed prompt chunks; later requests with the same
token prefix can restore the longest contiguous prefix available on disk. The
same cache can be reopened after a server restart. Prompt tokens are chained
with a model/config fingerprint and per-layer identity, so different token
prefixes, model revisions, dtypes, block layouts, and vLLM/PyTorch versions do
not share records. vLLM's `cache_salt` is hashed into a separate keyspace; the
raw salt and prompt token IDs are not written into record names. For locally
modified weights without a resolved immutable revision, set a unique
`model_cache_namespace` in `kv_connector_extra_config` or use a new cache
directory.

The example disables vLLM's in-memory prefix cache so repeated requests exercise
the disk connector. If that cache is enabled, vLLM's local hit takes precedence;
this connector does not combine a partial local hit with a longer disk hit.

For best reuse, ensure the first scheduled prefill contains the prompt portion
you want cached (a chunked prefill may save only its first completed portion).
The connector deliberately does not claim support for MLA, sliding-window or
hybrid attention, quantized KV layouts, tensor/pipeline parallelism, speculative
hash lookahead, multi-host sharing, or recovery from a corrupt record. A
missing/corrupt record discovered during restore fails the step rather than
silently using invalid KV.

### Local tool-using agent (CPU or GPU)

The `hkv-agent` command provides a bounded tool-calling assistant over the
OpenAI-compatible APIs in vLLM and llama.cpp. It includes a calculator and
read-only project search, and supports additional explicitly registered Python
tools. The search tool is confined to the configured project root, skips common
secret/credential files and dependency directories, and returns relative paths.
There is no model-callable shell or write-file tool.

Install this package and the selected inference server separately. The agent
does not install heavyweight runtimes or choose model weights for you. The
vLLM server downloads a supplied Hugging Face model ID when it starts; llama.cpp
accepts a local GGUF, Hugging Face repository/quantization, or model URL. Private
Hugging Face downloads use the normal `HF_TOKEN` environment variable. The
`--cache-dir` option is a root; separate `vllm/` and `llama.cpp/` directories are
created below it.

For a vLLM model with a compatible Hermes-style tool format:

```bash
python -m pip install .
hkv-agent \
  --backend vllm \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --vllm-tool-call-parser hermes \
  --device cuda \
  --cache-dir ~/.cache/hkvimproved \
  --project-root .
```

For llama.cpp on CPU, using a GGUF repository that has a tool-capable Jinja
template:

```bash
hkv-agent \
  --backend llama.cpp \
  --model bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M \
  --device cpu \
  --cache-dir ~/.cache/hkvimproved \
  --project-root .
```

Change `--device` to `cuda` for GPU execution; llama.cpp uses all available
layers on GPU by default and accepts `--llama-gpu-layers` to adjust the offload.
vLLM's CPU mode requires a CPU-enabled vLLM installation; a CUDA build cannot be
turned into a CPU build by a runtime flag. vLLM remains limited to TP=1 by the
current HorizonKV connector. Select a model-compatible
`--vllm-tool-call-parser` for vLLM tool calls. llama.cpp launches with `--jinja`;
if the model's embedded chat template is not tool-compatible, supply
`--llama-chat-template-file`.

The vLLM backend uses HorizonKV's persistent block cache. The llama.cpp backend
uses llama.cpp's separate, experimental disk prompt cache, backed by its
`--cache-ram` and `--cache-disk` options; the formats cannot be shared. The
llama.cpp disk cache defaults to an 8 GiB limit and supports
`--llama-cache-disk-max-mib`. The current vLLM connector has no disk quota or
eviction policy. Neither backend has a measured speedup claim; CPU/GPU
performance depends on the selected model, quantization, hardware, context, and
cache hit rate.

Use `--connect-only` to connect to a server you started yourself. For API
authorization, `--api-key-env NAME` reads the key from that environment
variable without printing it. The default bind address is loopback.

To register caller-defined tools, create a trusted Python module:

```python
from datetime import datetime, timezone


def register_tools(registry):
    registry.register(
        "current_time",
        "Return the current UTC time.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        lambda arguments: {"utc": datetime.now(timezone.utc).isoformat()},
    )
```

Then pass `--tools-module my_package.agent_tools`. Plugin modules execute as
ordinary Python code and must be trusted; the model can request only tools
registered by the application. Tool calls and conversation history are bounded
to limit runaway agent loops and context growth.

## Record behavior

Each key maps to a SHA-256-derived filename. The record contains a format
version, the original key, JSON metadata, payload length, and payload checksum.
Writes use a temporary file in the store directory, fsync the record, and
atomically replace the final path. Reads reject malformed headers, unsupported
versions, path symlinks, inconsistent lengths, and checksum mismatches.

Checksums detect accidental corruption; they do not authenticate data or
protect against an attacker able to modify both the record and its checksum.
Do not treat this format as encrypted or as a security boundary.

## Development

The core has no runtime dependencies:

```bash
python -m unittest discover -s tests -v
```

Optional backend tests run when the corresponding library is installed and are
otherwise skipped. CI currently tests the dependency-free core on Python 3.10,
3.12, and 3.13.

## Roadmap

1. Validate and benchmark core round trips, concurrent access, and failure
   recovery.
2. Measure host-staging cost and explore chunked, bounded-memory IO.
3. Exercise the vLLM 0.36.x connector with a real single-GPU Llama model.
4. Add bounded disk eviction, load-error fallback, and efficient batched block
   files before broadening model or parallelism support.
5. Evaluate prefetch, encryption, and native kernels as separate, measured
   milestones.
