"""Versioned, atomic storage for opaque tensor payloads."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import struct
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

_MAGIC = b"HKVSTR01"
_FORMAT_VERSION = 1
_MAX_HEADER_BYTES = 1 << 20
_HEADER_LENGTH = struct.Struct(">I")


class CorruptRecordError(ValueError):
    """A stored record is malformed, incomplete, or fails its integrity check."""


class MissingRecordError(FileNotFoundError):
    """No record exists for the requested key."""


@dataclass(frozen=True)
class StoredTensor:
    payload: bytes
    metadata: dict[str, Any]


class TensorAdapter(Protocol):
    name: str

    def encode(self, tensor: Any) -> StoredTensor: ...

    def decode(self, stored: StoredTensor) -> Any: ...


class TensorStore:
    """Store tensors by opaque key using atomic replacement and SHA-256 checksums.

    Operations through one instance are serialized. Separate instances and
    processes are not coordinated; atomic replacement makes completed records
    visible as whole files, with last-writer-wins behavior.
    """

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        if not self.directory.is_dir():
            raise NotADirectoryError(self.directory)
        self._lock = threading.RLock()

    @staticmethod
    def _validate_key(key: str) -> None:
        if not isinstance(key, str) or not key or len(key) > 4096:
            raise ValueError("key must be a non-empty string of at most 4096 characters")

    def _record_path(self, key: str) -> Path:
        self._validate_key(key)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.directory / f"{digest}.hkv"

    @staticmethod
    def _encode_header(key: str, stored: StoredTensor) -> bytes:
        if not isinstance(stored.payload, bytes):
            raise TypeError("tensor payload must be bytes")
        if not isinstance(stored.metadata, dict):
            raise TypeError("tensor metadata must be a dictionary")
        try:
            header = json.dumps(
                {
                    "format_version": _FORMAT_VERSION,
                    "key": key,
                    "metadata": stored.metadata,
                    "payload_size": len(stored.payload),
                    "sha256": hashlib.sha256(stored.payload).hexdigest(),
                },
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must contain only finite JSON values") from exc
        if not header or len(header) > _MAX_HEADER_BYTES:
            raise ValueError("serialized record header exceeds the 1 MiB limit")
        return header

    def put(self, key: str, payload: bytes, metadata: dict[str, Any]) -> None:
        """Atomically store bytes and JSON metadata under ``key``."""
        self._validate_key(key)
        stored = StoredTensor(payload, metadata)
        header = self._encode_header(key, stored)
        record_path = self._record_path(key)

        with self._lock:
            temp_path: Path | None = None
            try:
                fd, temp_name = tempfile.mkstemp(
                    prefix=".hkv-", suffix=".tmp", dir=self.directory
                )
                temp_path = Path(temp_name)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(_MAGIC)
                    stream.write(_HEADER_LENGTH.pack(len(header)))
                    stream.write(header)
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp_path, record_path)
                temp_path = None
                if os.name != "nt":
                    directory_fd = os.open(self.directory, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

    def get(self, key: str) -> StoredTensor:
        """Load and verify a record before returning its payload."""
        record_path = self._record_path(key)
        with self._lock:
            if record_path.is_symlink():
                raise CorruptRecordError("record path must not be a symlink")
            try:
                file_size = record_path.stat().st_size
                with record_path.open("rb") as stream:
                    if stream.read(len(_MAGIC)) != _MAGIC:
                        raise CorruptRecordError("invalid record magic")
                    raw_length = stream.read(_HEADER_LENGTH.size)
                    if len(raw_length) != _HEADER_LENGTH.size:
                        raise CorruptRecordError("truncated record header length")
                    header_size = _HEADER_LENGTH.unpack(raw_length)[0]
                    if not 0 < header_size <= _MAX_HEADER_BYTES:
                        raise CorruptRecordError("invalid record header size")
                    header_bytes = stream.read(header_size)
                    if len(header_bytes) != header_size:
                        raise CorruptRecordError("truncated record header")
                    try:
                        header = json.loads(header_bytes)
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise CorruptRecordError("invalid record header JSON") from exc
                    if not isinstance(header, dict):
                        raise CorruptRecordError("record header must be an object")
                    if type(header.get("format_version")) is not int:
                        raise CorruptRecordError("record format version must be an integer")
                    if header["format_version"] != _FORMAT_VERSION:
                        raise CorruptRecordError("unsupported record format version")
                    if header.get("key") != key:
                        raise CorruptRecordError("record key does not match requested key")
                    metadata = header.get("metadata")
                    if not isinstance(metadata, dict):
                        raise CorruptRecordError("record metadata must be an object")
                    payload_size = header.get("payload_size")
                    if type(payload_size) is not int or payload_size < 0:
                        raise CorruptRecordError("invalid payload size")
                    expected_size = len(_MAGIC) + _HEADER_LENGTH.size + header_size + payload_size
                    if file_size != expected_size:
                        raise CorruptRecordError("record length does not match its header")
                    payload = stream.read(payload_size)
                    if len(payload) != payload_size:
                        raise CorruptRecordError("truncated record payload")
            except FileNotFoundError as exc:
                raise MissingRecordError(key) from exc

        expected_digest = header.get("sha256")
        if not isinstance(expected_digest, str) or not hmac.compare_digest(
            hashlib.sha256(payload).hexdigest(), expected_digest
        ):
            raise CorruptRecordError("payload SHA-256 mismatch")
        return StoredTensor(payload=payload, metadata=metadata)

    def delete(self, key: str) -> bool:
        """Delete a record. Return ``False`` when it does not exist."""
        record_path = self._record_path(key)
        with self._lock:
            if record_path.is_symlink():
                raise CorruptRecordError("record path must not be a symlink")
            try:
                record_path.unlink()
                return True
            except FileNotFoundError:
                return False

    def contains(self, key: str) -> bool:
        """Return whether a non-symlink record path exists for ``key``."""
        record_path = self._record_path(key)
        with self._lock:
            if record_path.is_symlink():
                raise CorruptRecordError("record path must not be a symlink")
            return record_path.is_file()

    def put_tensor(self, key: str, tensor: Any, adapter: TensorAdapter) -> None:
        """Encode and store a tensor using the provided optional backend adapter."""
        stored = adapter.encode(tensor)
        metadata = dict(stored.metadata)
        metadata["adapter"] = adapter.name
        self.put(key, stored.payload, metadata)

    def get_tensor(self, key: str, adapter: TensorAdapter) -> Any:
        """Load and decode a tensor using the provided optional backend adapter."""
        stored = self.get(key)
        if stored.metadata.get("adapter") != adapter.name:
            raise ValueError(
                f"record uses adapter {stored.metadata.get('adapter')!r}, "
                f"not {adapter.name!r}"
            )
        return adapter.decode(stored)
