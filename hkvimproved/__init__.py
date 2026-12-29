"""Portable disk-backed tensor storage."""

from hkvimproved.adapters import (
    BackendUnavailableError,
    MLXTensorAdapter,
    TorchTensorAdapter,
    VLLMTensorAdapter,
)
from hkvimproved.agent import LocalAgent, OpenAICompatibleClient
from hkvimproved.prefix_cache import (
    PrefixBlock,
    PrefixKeyspace,
    compute_model_fingerprint,
    namespace_model_fingerprint,
    slot_mapping,
)
from hkvimproved.runtime import ManagedRuntime, RuntimeConfig
from hkvimproved.store import (
    CorruptRecordError,
    MissingRecordError,
    StoredTensor,
    TensorStore,
)
from hkvimproved.tools import ToolRegistry, create_default_registry

__all__ = [
    "BackendUnavailableError",
    "CorruptRecordError",
    "LocalAgent",
    "ManagedRuntime",
    "MLXTensorAdapter",
    "MissingRecordError",
    "OpenAICompatibleClient",
    "PrefixBlock",
    "PrefixKeyspace",
    "StoredTensor",
    "TensorStore",
    "ToolRegistry",
    "TorchTensorAdapter",
    "VLLMTensorAdapter",
    "RuntimeConfig",
    "create_default_registry",
    "compute_model_fingerprint",
    "namespace_model_fingerprint",
    "slot_mapping",
]
