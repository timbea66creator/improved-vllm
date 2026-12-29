"""Portable disk-backed tensor storage."""

from hkvimproved.adapters import (
    BackendUnavailableError,
    MLXTensorAdapter,
    TorchTensorAdapter,
    VLLMTensorAdapter,
)
from hkvimproved.prefix_cache import (
    PrefixBlock,
    PrefixKeyspace,
    compute_model_fingerprint,
    namespace_model_fingerprint,
    slot_mapping,
)
from hkvimproved.store import (
    CorruptRecordError,
    MissingRecordError,
    StoredTensor,
    TensorStore,
)

__all__ = [
    "BackendUnavailableError",
    "CorruptRecordError",
    "MLXTensorAdapter",
    "MissingRecordError",
    "PrefixBlock",
    "PrefixKeyspace",
    "StoredTensor",
    "TensorStore",
    "TorchTensorAdapter",
    "VLLMTensorAdapter",
    "compute_model_fingerprint",
    "namespace_model_fingerprint",
    "slot_mapping",
]
