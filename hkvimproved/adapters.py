"""Optional tensor adapters. Backend libraries are imported only when used."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

from hkvimproved.store import StoredTensor


class BackendUnavailableError(ImportError):
    """Raised when an optional tensor backend is not installed."""


class TorchTensorAdapter:
    """Serialize strided PyTorch tensors through a CPU staging copy.

    Loading defaults to CPU. Pass ``device="cuda"`` to restore on CUDA when
    available. The payload is loaded with ``weights_only=True``.
    """

    name = "torch"

    def __init__(self, device: str | None = "cpu") -> None:
        self.device = device

    @staticmethod
    def _torch() -> Any:
        try:
            import torch
        except ImportError as exc:
            raise BackendUnavailableError(
                "PyTorch is optional; install a compatible torch build to use this adapter"
            ) from exc
        return torch

    def encode(self, tensor: Any) -> StoredTensor:
        torch = self._torch()
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("TorchTensorAdapter requires a torch.Tensor")
        if tensor.layout != torch.strided:
            raise TypeError("only strided PyTorch tensors are supported")
        cpu_tensor = tensor.detach().to(device="cpu").contiguous()
        buffer = io.BytesIO()
        torch.save(cpu_tensor, buffer)
        return StoredTensor(
            payload=buffer.getvalue(),
            metadata={
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "source_device": str(tensor.device),
            },
        )

    def decode(self, stored: StoredTensor) -> Any:
        torch = self._torch()
        try:
            tensor = torch.load(
                io.BytesIO(stored.payload), map_location="cpu", weights_only=True
            )
        except TypeError as exc:
            if "weights_only" not in str(exc):
                raise
            raise BackendUnavailableError(
                "this adapter requires a PyTorch version supporting weights_only=True"
            ) from exc
        if not isinstance(tensor, torch.Tensor):
            raise ValueError("stored PyTorch payload did not contain a tensor")
        if list(tensor.shape) != stored.metadata.get("shape"):
            raise ValueError("stored tensor shape does not match its metadata")
        if str(tensor.dtype) != stored.metadata.get("dtype"):
            raise ValueError("stored tensor dtype does not match its metadata")
        return tensor.to(device=self.device) if self.device is not None else tensor


class VLLMTensorAdapter(TorchTensorAdapter):
    """Adapter for vLLM KV tensors, which are PyTorch tensors.

    This class handles tensor serialization only; it does not patch vLLM or
    implement a cache connector.
    """

    name = "vllm-torch"


class MLXTensorAdapter:
    """Serialize MLX arrays via MLX's native file serializer and CPU-backed IO."""

    name = "mlx"

    @staticmethod
    def _mlx() -> Any:
        try:
            import mlx.core as mx
        except ImportError as exc:
            raise BackendUnavailableError(
                "MLX is optional and is available on supported Apple Silicon systems"
            ) from exc
        return mx

    def encode(self, tensor: Any) -> StoredTensor:
        mx = self._mlx()
        shape = getattr(tensor, "shape", None)
        dtype = getattr(tensor, "dtype", None)
        if shape is None or dtype is None:
            raise TypeError("MLXTensorAdapter requires an MLX array")
        with tempfile.TemporaryDirectory(prefix="hkvimproved-mlx-") as directory:
            path = Path(directory) / "tensor.npy"
            mx.save(str(path), tensor)
            payload = path.read_bytes()
        return StoredTensor(
            payload=payload,
            metadata={"dtype": str(dtype), "shape": list(shape)},
        )

    def decode(self, stored: StoredTensor) -> Any:
        mx = self._mlx()
        with tempfile.TemporaryDirectory(prefix="hkvimproved-mlx-") as directory:
            path = Path(directory) / "tensor.npy"
            path.write_bytes(stored.payload)
            tensor = mx.load(str(path))
        if list(tensor.shape) != stored.metadata.get("shape"):
            raise ValueError("stored tensor shape does not match its metadata")
        if str(tensor.dtype) != stored.metadata.get("dtype"):
            raise ValueError("stored tensor dtype does not match its metadata")
        return tensor
