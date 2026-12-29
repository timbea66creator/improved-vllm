from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hkvimproved import CorruptRecordError, MissingRecordError, StoredTensor, TensorStore


class ByteAdapter:
    name = "bytes"

    def encode(self, tensor: bytes) -> StoredTensor:
        return StoredTensor(payload=tensor, metadata={"length": len(tensor)})

    def decode(self, stored: StoredTensor) -> bytes:
        return stored.payload


class TensorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.store = TensorStore(self.tempdir.name)

    def test_round_trip_metadata_and_payload(self) -> None:
        self.store.put("a/session:layer/0", b"kv-data", {"shape": [2, 4], "dtype": "f16"})

        stored = self.store.get("a/session:layer/0")

        self.assertEqual(stored.payload, b"kv-data")
        self.assertEqual(stored.metadata, {"shape": [2, 4], "dtype": "f16"})

    def test_overwrite_is_visible_as_one_complete_record(self) -> None:
        self.store.put("key", b"old", {"generation": 1})
        self.store.put("key", b"new payload", {"generation": 2})

        stored = self.store.get("key")

        self.assertEqual(stored.payload, b"new payload")
        self.assertEqual(stored.metadata, {"generation": 2})

    def test_tensor_adapter_round_trip_and_type_guard(self) -> None:
        adapter = ByteAdapter()
        self.store.put_tensor("tensor", b"encoded", adapter)
        other_adapter = ByteAdapter()
        other_adapter.name = "other"

        self.assertEqual(self.store.get_tensor("tensor", adapter), b"encoded")
        with self.assertRaisesRegex(ValueError, "not 'other'"):
            self.store.get_tensor("tensor", other_adapter)

    def test_concurrent_writes_leave_one_complete_record(self) -> None:
        values = [bytes([index]) * (index + 1) for index in range(16)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(self.store.put, "shared", value, {"size": len(value)})
                for value in values
            ]
            for future in futures:
                future.result()

        result = self.store.get("shared")
        self.assertIn(result.payload, values)
        self.assertEqual(result.metadata["size"], len(result.payload))

    def test_missing_key_has_specific_error(self) -> None:
        with self.assertRaises(MissingRecordError):
            self.store.get("not-here")

    def test_rejects_invalid_keys_and_non_json_metadata(self) -> None:
        for key in ("", None):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.store.put(key, b"x", {})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.store.put("key", b"x", {"bad": object()})

    def test_path_like_key_is_stored_as_opaque_data(self) -> None:
        self.store.put("../escape", b"safe", {})

        self.assertEqual(self.store.get("../escape").payload, b"safe")
        self.assertEqual(len(list(Path(self.tempdir.name).iterdir())), 1)

    def test_detects_payload_corruption(self) -> None:
        self.store.put("key", b"payload", {})
        record = next(Path(self.tempdir.name).glob("*.hkv"))
        raw = bytearray(record.read_bytes())
        raw[-1] ^= 0x01
        record.write_bytes(raw)

        with self.assertRaisesRegex(CorruptRecordError, "SHA-256"):
            self.store.get("key")

    def test_rejects_unknown_format_version(self) -> None:
        self.store.put("key", b"payload", {})
        record = next(Path(self.tempdir.name).glob("*.hkv"))
        raw = record.read_bytes()
        header_size = struct.unpack(">I", raw[8:12])[0]
        header_start = 12
        header = json.loads(raw[header_start : header_start + header_size])
        header["format_version"] = 2
        replacement = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
        record.write_bytes(raw[:8] + struct.pack(">I", len(replacement)) + replacement + raw[12 + header_size :])

        with self.assertRaisesRegex(CorruptRecordError, "unsupported"):
            self.store.get("key")

    def test_rejects_symlink_record(self) -> None:
        self.store.put("key", b"payload", {})
        record = next(Path(self.tempdir.name).glob("*.hkv"))
        target = Path(self.tempdir.name) / "outside"
        target.write_bytes(record.read_bytes())
        record.unlink()
        record.symlink_to(target)

        with self.assertRaisesRegex(CorruptRecordError, "symlink"):
            self.store.get("key")

    def test_delete_and_contains(self) -> None:
        self.assertFalse(self.store.contains("key"))
        self.store.put("key", b"payload", {})
        self.assertTrue(self.store.contains("key"))
        self.assertTrue(self.store.delete("key"))
        self.assertFalse(self.store.delete("key"))
        self.assertFalse(self.store.contains("key"))

    def test_checksum_is_sha256_of_payload(self) -> None:
        self.store.put("key", b"data", {})
        record = next(Path(self.tempdir.name).glob("*.hkv")).read_bytes()
        header_size = struct.unpack(">I", record[8:12])[0]
        header = json.loads(record[12 : 12 + header_size])

        self.assertEqual(header["sha256"], hashlib.sha256(b"data").hexdigest())


if __name__ == "__main__":
    unittest.main()
