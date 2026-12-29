from __future__ import annotations

import importlib.util
import unittest


class VLLMConnectorContractTests(unittest.TestCase):
    def test_connector_is_concrete_against_vllm_036(self) -> None:
        if importlib.util.find_spec("vllm") is None:
            self.skipTest("vLLM is not installed")
        import vllm

        if not str(vllm.__version__).startswith("0.36."):
            self.skipTest("connector contract is pinned to vLLM 0.36.x")
        from hkvimproved.vllm_connector import HorizonKVConnector

        self.assertFalse(HorizonKVConnector.__abstractmethods__)


if __name__ == "__main__":
    unittest.main()
