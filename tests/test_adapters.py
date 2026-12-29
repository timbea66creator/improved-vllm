from __future__ import annotations

import importlib.util
import tempfile
import unittest

from hkvimproved import (
    BackendUnavailableError,
    MLXTensorAdapter,
    TensorStore,
    TorchTensorAdapter,
    VLLMTensorAdapter,
)


class OptionalAdapterTests(unittest.TestCase):
    def test_missing_optional_backends_fail_explicitly(self) -> None:
        if importlib.util.find_spec("torch") is None:
            with self.assertRaisesRegex(BackendUnavailableError, "PyTorch is optional"):
                TorchTensorAdapter().encode(None)
        if importlib.util.find_spec("mlx") is None:
            with self.assertRaisesRegex(BackendUnavailableError, "MLX is optional"):
                MLXTensorAdapter().encode(None)

    def test_torch_round_trip(self) -> None:
        if importlib.util.find_spec("torch") is None:
            self.skipTest("PyTorch is not installed")
        import torch

        tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        with tempfile.TemporaryDirectory() as directory:
            store = TensorStore(directory)
            store.put_tensor("torch", tensor, TorchTensorAdapter())
            loaded = store.get_tensor("torch", TorchTensorAdapter())
        self.assertTrue(torch.equal(tensor, loaded))
        self.assertEqual(loaded.device.type, "cpu")

    def test_vllm_tensor_path_uses_torch_tensors(self) -> None:
        if importlib.util.find_spec("torch") is None:
            self.skipTest("PyTorch is not installed")
        import torch

        tensor = torch.arange(8, dtype=torch.int64)
        adapter = VLLMTensorAdapter()
        with tempfile.TemporaryDirectory() as directory:
            store = TensorStore(directory)
            store.put_tensor("vllm-kv-block", tensor, adapter)
            loaded = store.get_tensor("vllm-kv-block", adapter)
        self.assertTrue(torch.equal(tensor, loaded))

    def test_mlx_round_trip(self) -> None:
        if importlib.util.find_spec("mlx") is None:
            self.skipTest("MLX is not installed")
        import mlx.core as mx

        tensor = mx.arange(12, dtype=mx.float32).reshape(3, 4)
        with tempfile.TemporaryDirectory() as directory:
            store = TensorStore(directory)
            store.put_tensor("mlx", tensor, MLXTensorAdapter())
            loaded = store.get_tensor("mlx", MLXTensorAdapter())
        self.assertEqual(tuple(loaded.shape), tuple(tensor.shape))
        self.assertEqual(str(loaded.dtype), str(tensor.dtype))


if __name__ == "__main__":
    unittest.main()
