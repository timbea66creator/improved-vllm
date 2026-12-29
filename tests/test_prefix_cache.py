from __future__ import annotations

import tempfile
import unittest

from hkvimproved import TensorStore
from hkvimproved.prefix_cache import (
    PrefixKeyspace,
    compute_model_fingerprint,
    namespace_model_fingerprint,
    slot_mapping,
)


class PrefixKeyspaceTests(unittest.TestCase):
    def test_model_fingerprint_is_canonical_and_sensitive(self) -> None:
        first = compute_model_fingerprint({"model": "llama", "dtype": "bf16"})
        reordered = compute_model_fingerprint({"dtype": "bf16", "model": "llama"})
        changed = compute_model_fingerprint({"model": "llama", "dtype": "fp16"})

        self.assertEqual(first, reordered)
        self.assertNotEqual(first, changed)
        self.assertNotEqual(
            namespace_model_fingerprint(first, "tenant-a"),
            namespace_model_fingerprint(first, "tenant-b"),
        )
        self.assertEqual(namespace_model_fingerprint(first, None), first)

    def test_prefix_hashes_chain_and_include_model_identity(self) -> None:
        tokens = [1, 2, 3, 4, 5, 6]
        first = PrefixKeyspace(compute_model_fingerprint({"model": "a"}), 2)
        second = PrefixKeyspace(compute_model_fingerprint({"model": "b"}), 2)

        first_blocks = first.blocks(tokens)
        second_blocks = second.blocks(tokens)

        self.assertEqual(len(first_blocks), 3)
        self.assertNotEqual(first_blocks[0].prefix_hash, first_blocks[1].prefix_hash)
        self.assertNotEqual(first_blocks[0].prefix_hash, second_blocks[0].prefix_hash)
        self.assertEqual(first.blocks([1, 2, 3, 4])[1].prefix_hash, first_blocks[1].prefix_hash)

    def test_longest_prefix_stops_before_missing_layer_or_block(self) -> None:
        tokens = [1, 2, 3, 4, 5, 6]
        keyspace = PrefixKeyspace(compute_model_fingerprint({"model": "llama"}), 2)
        blocks = keyspace.blocks(tokens)
        with tempfile.TemporaryDirectory() as directory:
            store = TensorStore(directory)
            for block in blocks[:2]:
                store.put(keyspace.record_key(block.prefix_hash, "layer.0"), b"kv", {})
            store.put(keyspace.record_key(blocks[0].prefix_hash, "layer.1"), b"kv", {})

            self.assertEqual(
                keyspace.longest_cached_prefix(
                    store, tokens, ["layer.0", "layer.1"], max_tokens=5
                ),
                2,
            )

    def test_record_keys_separate_layers(self) -> None:
        keyspace = PrefixKeyspace(compute_model_fingerprint({"model": "llama"}), 16)
        prefix_hash = keyspace.blocks(list(range(16)))[0].prefix_hash

        self.assertNotEqual(
            keyspace.record_key(prefix_hash, "layer.0"),
            keyspace.record_key(prefix_hash, "layer.1"),
        )

    def test_storage_chunks_group_vllm_blocks_and_reduce_prefix_granularity(self) -> None:
        keyspace = PrefixKeyspace(
            compute_model_fingerprint({"model": "llama"}),
            2,
            storage_chunk_blocks=2,
        )
        tokens = list(range(9))

        chunks = keyspace.storage_blocks(tokens)

        self.assertEqual(
            [(chunk.start_token, chunk.end_token) for chunk in chunks],
            [(0, 4), (4, 8)],
        )
        self.assertEqual(
            chunks[0].prefix_hash,
            keyspace.blocks(tokens)[1].prefix_hash,
        )
        with tempfile.TemporaryDirectory() as directory:
            store = TensorStore(directory)
            store.put(keyspace.record_key(chunks[0].prefix_hash, "layer.0"), b"kv", {})
            self.assertEqual(
                keyspace.longest_cached_prefix(store, tokens, ["layer.0"]),
                4,
            )

    def test_slot_mapping_resolves_logical_tokens(self) -> None:
        self.assertEqual(
            slot_mapping([7, 2, 10], 4, 4, 12),
            (8, 9, 10, 11, 40, 41, 42, 43),
        )

    def test_rejects_misaligned_ranges_and_bad_tokens(self) -> None:
        keyspace = PrefixKeyspace(compute_model_fingerprint({"model": "llama"}), 4)
        with self.assertRaises(ValueError):
            keyspace.blocks([1, 2, 3, 4], start_token=2)
        with self.assertRaises(ValueError):
            keyspace.blocks([1, 2, 3, 4], end_token=5)
        with self.assertRaises(ValueError):
            keyspace.blocks([1, 2, 3, -1])
        with self.assertRaises(ValueError):
            slot_mapping([1], 4, 1, 4)


if __name__ == "__main__":
    unittest.main()
