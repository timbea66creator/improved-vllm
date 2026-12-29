"""Synchronous local-disk KV connector for the vLLM V1 connector API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import torch
    import vllm
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorMetadata,
        KVConnectorRole,
        SupportsHMA,
    )
    from vllm.v1.metrics.cache_hit_source import CacheHitSource
    from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec
except ImportError as exc:
    raise ImportError(
        "HorizonKVConnector requires a compatible vLLM and PyTorch installation"
    ) from exc

from hkvimproved.adapters import VLLMTensorAdapter
from hkvimproved.prefix_cache import (
    PrefixKeyspace,
    compute_model_fingerprint,
    namespace_model_fingerprint,
    slot_mapping,
)
from hkvimproved.store import TensorStore

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


@dataclass(frozen=True)
class KVBlockTransfer:
    prefix_hash: str
    slots: tuple[int, ...]


@dataclass(frozen=True)
class KVRequestTransfer:
    request_id: str
    model_fingerprint: str
    load_blocks: tuple[KVBlockTransfer, ...]
    save_blocks: tuple[KVBlockTransfer, ...]


@dataclass
class HorizonKVConnectorMetadata(KVConnectorMetadata):
    requests: tuple[KVRequestTransfer, ...]


class HorizonKVConnector(KVConnectorBase_V1, SupportsHMA):
    """Local, disk-persistent prefix KV for standard single-group GQA models.

    The first integration is synchronous and single-GPU. It stores complete
    groups of scheduler blocks for token-ID prompts; unsupported layouts fail
    during initialization rather than risking a cache hit with incompatible KV.
    """

    _cache_hit_source = CacheHitSource.DISK

    def __init__(
        self,
        vllm_config: Any,
        role: KVConnectorRole,
        kv_cache_config: Any,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        if not str(vllm.__version__).startswith("0.36."):
            raise RuntimeError(
                "HorizonKVConnector currently targets the vLLM 0.36.x V1 API"
            )
        self._block_size, self._layer_names, spec_identity = self._validate_layout(
            vllm_config, kv_cache_config
        )
        extra = self._kv_transfer_config.kv_connector_extra_config
        if not isinstance(extra, dict):
            raise ValueError("kv_connector_extra_config must be an object")
        storage_chunk_blocks = extra.get("storage_chunk_blocks", 8)
        if type(storage_chunk_blocks) is not int or storage_chunk_blocks <= 0:
            raise ValueError("storage_chunk_blocks must be a positive integer")
        storage_path = extra.get(
            "storage_path", "~/.cache/hkvimproved/vllm"
        )
        if not isinstance(storage_path, str) or not storage_path:
            raise ValueError("storage_path must be a non-empty path string")
        model_cache_namespace = extra.get("model_cache_namespace")
        if model_cache_namespace is not None and (
            not isinstance(model_cache_namespace, str) or not model_cache_namespace
        ):
            raise ValueError("model_cache_namespace must be a non-empty string")

        model_config = vllm_config.model_config
        hf_config = model_config.hf_config
        identity = {
            "format": 1,
            "model": str(getattr(model_config, "model", "")),
            "revision": getattr(model_config, "revision", None),
            "code_revision": getattr(model_config, "code_revision", None),
            "tokenizer": str(getattr(model_config, "tokenizer", "")),
            "tokenizer_revision": getattr(model_config, "tokenizer_revision", None),
            "resolved_commit": getattr(hf_config, "_commit_hash", None),
            "model_cache_namespace": model_cache_namespace,
            "model_config": {
                name: getattr(hf_config, name, None)
                for name in (
                    "model_type",
                    "hidden_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "max_position_embeddings",
                    "rope_theta",
                    "rope_scaling",
                    "sliding_window",
                )
            },
            "model_dtype": str(getattr(model_config, "dtype", None)),
            "quantization": str(getattr(model_config, "quantization", None)),
            "cache_dtype": str(getattr(vllm_config.cache_config, "cache_dtype", None)),
            "block_size": self._block_size,
            "layers": list(self._layer_names),
            "kv_specs": spec_identity,
            "torch_version": str(torch.__version__),
            "vllm_version": str(vllm.__version__),
        }
        self._keyspace = PrefixKeyspace(
            model_fingerprint=compute_model_fingerprint(identity),
            block_size=self._block_size,
            storage_chunk_blocks=storage_chunk_blocks,
        )
        self._store = TensorStore(Path(storage_path).expanduser())
        self._tensor_adapter = VLLMTensorAdapter(device="cpu")
        self._pending_loads: dict[str, int] = {}
        self._request_keyspaces: dict[str, PrefixKeyspace] = {}
        self._can_load = bool(self._kv_transfer_config.is_kv_consumer)
        self._can_save = bool(self._kv_transfer_config.is_kv_producer)
        self._num_hash_lookahead_tokens = int(
            getattr(vllm_config, "num_hash_lookahead_tokens", 0)
        )

    @staticmethod
    def _validate_layout(
        vllm_config: Any, kv_cache_config: Any
    ) -> tuple[int, tuple[str, ...], dict[str, dict[str, Any]]]:
        parallel = vllm_config.parallel_config
        parallel_sizes = {
            name: getattr(parallel, name, 1)
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "data_parallel_size",
                "decode_context_parallel_size",
            )
        }
        if any(size != 1 for size in parallel_sizes.values()):
            raise ValueError(
                "HorizonKVConnector currently requires a single-device, "
                "non-parallel vLLM configuration"
            )

        groups = getattr(kv_cache_config, "kv_cache_groups", ())
        if len(groups) != 1:
            raise ValueError("HorizonKVConnector supports exactly one KV cache group")
        group = groups[0]
        block_size = group.block_size
        specs = group.kv_cache_specs
        layer_names = tuple(specs)
        if not layer_names:
            raise ValueError("vLLM did not provide any KV cache layer names")
        if not getattr(group, "enable_kv_transfer", True):
            raise ValueError("vLLM disabled KV transfer for the only cache group")
        cache_dtype = str(getattr(vllm_config.cache_config, "cache_dtype", "auto"))
        if cache_dtype not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError(f"unsupported vLLM cache dtype: {cache_dtype}")

        spec_identity: dict[str, dict[str, Any]] = {}
        for layer_name, spec in specs.items():
            if not isinstance(spec, AttentionSpec) or isinstance(spec, MLAAttentionSpec):
                raise ValueError(
                    "HorizonKVConnector supports full-attention GQA cache specs only"
                )
            if spec.block_size != block_size:
                raise ValueError("vLLM KV cache layers must use one block size")
            quant_mode = getattr(spec, "kv_quant_mode", None)
            if quant_mode is not None and str(
                getattr(quant_mode, "value", quant_mode)
            ).lower() != "none":
                raise ValueError("quantized vLLM KV layouts are not supported yet")
            spec_identity[layer_name] = {
                "type": type(spec).__name__,
                "block_size": spec.block_size,
                "num_kv_heads": spec.num_kv_heads,
                "head_size": spec.head_size,
                "dtype": str(spec.dtype),
            }

        hf_config = vllm_config.model_config.hf_config
        num_attention_heads = getattr(hf_config, "num_attention_heads", None)
        num_kv_heads = getattr(hf_config, "num_key_value_heads", None)
        if (
            type(num_attention_heads) is not int
            or type(num_kv_heads) is not int
            or not 0 < num_kv_heads < num_attention_heads
        ):
            raise ValueError("HorizonKVConnector requires a standard GQA model")
        if getattr(hf_config, "sliding_window", None):
            raise ValueError("sliding-window attention is not supported yet")
        return block_size, layer_names, spec_identity

    @classmethod
    def supports_lookahead_block_hashes(cls, kv_transfer_config: Any) -> bool:
        return False

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config: Any) -> bool:
        return True

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        keyspace = self._keyspace_for_salt(getattr(request, "cache_salt", None))
        self._request_keyspaces[request.request_id] = keyspace
        if (
            not self._can_load
            or num_computed_tokens != 0
            or self._num_hash_lookahead_tokens != 0
            or getattr(request, "lora_request", None) is not None
            or getattr(request, "mm_features", ())
        ):
            return 0, False
        prompt = request.prompt_token_ids
        if not prompt:
            return 0, False

        max_tokens = ((len(prompt) - 1) // self._block_size) * self._block_size
        cached_tokens = keyspace.longest_cached_prefix(
            self._store,
            prompt,
            self._layer_names,
            max_tokens=max_tokens,
        )
        return cached_tokens, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        if not self._can_load or num_external_tokens <= 0:
            return
        if num_external_tokens % self._keyspace.storage_chunk_tokens:
            raise ValueError("external cache hits must be storage-chunk aligned")
        self._pending_loads[request.request_id] = num_external_tokens

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> HorizonKVConnectorMetadata:
        transfers: list[KVRequestTransfer] = []
        for new_request in scheduler_output.scheduled_new_reqs:
            request_id = new_request.req_id
            load_tokens = self._pending_loads.pop(request_id, 0)
            prompt = new_request.prompt_token_ids
            unsupported_request = (
                not prompt
                or getattr(new_request, "prompt_embeds", None) is not None
                or getattr(new_request, "lora_request", None) is not None
                or getattr(new_request, "mm_features", ())
            )
            if unsupported_request or not new_request.block_ids:
                if load_tokens:
                    raise RuntimeError(
                        f"cannot restore external KV for unsupported request {request_id!r}"
                    )
                continue

            keyspace = self._request_keyspaces.get(request_id, self._keyspace)
            block_tables = new_request.block_ids
            if len(block_tables) != 1:
                raise ValueError("HorizonKVConnector requires one block table per request")
            block_ids = tuple(int(block_id) for block_id in block_tables[0])

            load_blocks = (
                self._make_transfers(keyspace, prompt, block_ids, 0, load_tokens)
                if self._can_load and load_tokens
                else ()
            )
            if (
                load_tokens
                and len(load_blocks) * self._keyspace.storage_chunk_tokens != load_tokens
            ):
                raise RuntimeError("vLLM load metadata does not cover the requested prefix")
            computed_end = min(
                len(prompt),
                max(0, new_request.num_computed_tokens)
                + max(0, scheduler_output.num_scheduled_tokens.get(request_id, 0)),
            )
            computed_end -= computed_end % self._keyspace.storage_chunk_tokens
            save_start = load_tokens if self._can_load and load_tokens else 0
            save_blocks = (
                self._make_transfers(
                    keyspace, prompt, block_ids, save_start, computed_end
                )
                if self._can_save and computed_end > save_start
                else ()
            )
            if load_blocks or save_blocks:
                transfers.append(
                    KVRequestTransfer(
                        request_id=request_id,
                        model_fingerprint=keyspace.model_fingerprint,
                        load_blocks=load_blocks,
                        save_blocks=save_blocks,
                    )
                )
        return HorizonKVConnectorMetadata(requests=tuple(transfers))

    def _make_transfers(
        self,
        keyspace: PrefixKeyspace,
        prompt: list[int],
        block_ids: tuple[int, ...],
        start_token: int,
        end_token: int,
    ) -> tuple[KVBlockTransfer, ...]:
        return tuple(
            KVBlockTransfer(
                prefix_hash=block.prefix_hash,
                slots=slot_mapping(
                    block_ids, self._block_size, block.start_token, block.end_token
                ),
            )
            for block in keyspace.storage_blocks(
                prompt, start_token=start_token, end_token=end_token
            )
        )

    def _keyspace_for_salt(self, cache_salt: str | None) -> PrefixKeyspace:
        return PrefixKeyspace(
            model_fingerprint=namespace_model_fingerprint(
                self._keyspace.model_fingerprint, cache_salt
            ),
            block_size=self._block_size,
            storage_chunk_blocks=self._keyspace.storage_chunk_blocks,
        )

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, HorizonKVConnectorMetadata):
            raise TypeError("unexpected connector metadata type")
        if not any(request.load_blocks for request in metadata.requests):
            return
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            raise RuntimeError("vLLM attention metadata is unavailable for KV restore")

        layers = forward_context.no_compile_layers
        for layer_name in self._layer_names:
            layer = layers.get(layer_name)
            kv_layer = getattr(layer, "kv_cache", None) if layer is not None else None
            if kv_layer is None or layer_name not in attn_metadata:
                raise RuntimeError(f"vLLM KV cache layer {layer_name!r} is unavailable")
            for request in metadata.requests:
                keyspace = PrefixKeyspace(
                    request.model_fingerprint,
                    self._block_size,
                    self._keyspace.storage_chunk_blocks,
                )
                for block in request.load_blocks:
                    key = keyspace.record_key(block.prefix_hash, layer_name)
                    tensor = self._store.get_tensor(key, self._tensor_adapter)
                    slots = torch.tensor(block.slots, dtype=torch.long, device=kv_layer.device)
                    block_indices = slots // self._block_size
                    offsets = slots % self._block_size
                    destination = kv_layer[block_indices, :, offsets]
                    if tuple(tensor.shape) != tuple(destination.shape):
                        raise ValueError(
                            f"stored KV block shape mismatch for layer {layer_name!r}"
                        )
                    with torch.inference_mode():
                        kv_layer[block_indices, :, offsets] = tensor.to(
                            device=kv_layer.device
                        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, HorizonKVConnectorMetadata):
            raise TypeError("unexpected connector metadata type")
        if layer_name not in self._layer_names:
            return
        for request in metadata.requests:
            keyspace = PrefixKeyspace(
                request.model_fingerprint,
                self._block_size,
                self._keyspace.storage_chunk_blocks,
            )
            for block in request.save_blocks:
                slots = torch.tensor(
                    block.slots, dtype=torch.long, device=kv_layer.device
                )
                block_indices = slots // self._block_size
                offsets = slots % self._block_size
                tensor = kv_layer[block_indices, :, offsets].detach()
                key = keyspace.record_key(block.prefix_hash, layer_name)
                self._store.put_tensor(key, tensor, self._tensor_adapter)

    def wait_for_save(self) -> None:
        return

    def request_finished(
        self, request: "Request", block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        self._pending_loads.pop(request.request_id, None)
        self._request_keyspaces.pop(request.request_id, None)
        return False, None

    def request_finished_all_groups(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        self._pending_loads.pop(request.request_id, None)
        self._request_keyspaces.pop(request.request_id, None)
        return False, None
