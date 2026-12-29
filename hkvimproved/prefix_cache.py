"""Stable model-scoped keys for block-aligned prefix KV records."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from typing import Any, Protocol

_PREFIX_DOMAIN = b"hkvimproved-prefix-v1\0"
_CACHE_SALT_DOMAIN = b"hkvimproved-cache-salt-v1\0"
_TOKEN = struct.Struct("<Q")
_BLOCK_SIZE = struct.Struct("<I")


class RecordLookup(Protocol):
    def contains(self, key: str) -> bool: ...


def compute_model_fingerprint(identity: dict[str, Any]) -> str:
    """Return a stable fingerprint for model, KV layout, and runtime identity."""
    try:
        canonical = json.dumps(
            identity,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("model identity must be finite JSON data") from exc
    return hashlib.sha256(canonical).hexdigest()


def namespace_model_fingerprint(model_fingerprint: str, cache_salt: str | None) -> str:
    """Derive a tenant-isolated keyspace without persisting the raw cache salt."""
    if cache_salt is None:
        return model_fingerprint
    if not isinstance(cache_salt, str):
        raise ValueError("cache_salt must be a string")
    try:
        fingerprint_bytes = bytes.fromhex(model_fingerprint)
    except ValueError as exc:
        raise ValueError("model_fingerprint must be hexadecimal") from exc
    if len(fingerprint_bytes) != 32:
        raise ValueError("model_fingerprint must be 32 bytes")
    return hashlib.sha256(
        _CACHE_SALT_DOMAIN + fingerprint_bytes + cache_salt.encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class PrefixBlock:
    index: int
    start_token: int
    end_token: int
    prefix_hash: str


@dataclass(frozen=True)
class PrefixKeyspace:
    model_fingerprint: str
    block_size: int
    storage_chunk_blocks: int = 1

    def __post_init__(self) -> None:
        if (
            len(self.model_fingerprint) != 64
            or any(char not in "0123456789abcdef" for char in self.model_fingerprint)
        ):
            raise ValueError("model_fingerprint must be 64 lowercase hex characters")
        if type(self.block_size) is not int or not 0 < self.block_size < 2**32:
            raise ValueError("block_size must be a positive 32-bit integer")
        if type(self.storage_chunk_blocks) is not int or self.storage_chunk_blocks <= 0:
            raise ValueError("storage_chunk_blocks must be a positive integer")

    @property
    def storage_chunk_tokens(self) -> int:
        return self.block_size * self.storage_chunk_blocks

    def blocks(
        self,
        token_ids: tuple[int, ...] | list[int],
        *,
        start_token: int = 0,
        end_token: int | None = None,
    ) -> tuple[PrefixBlock, ...]:
        """Create chained identities for full blocks in the requested range."""
        limit = (
            len(token_ids) - len(token_ids) % self.block_size
            if end_token is None
            else end_token
        )
        if start_token < 0 or limit < start_token:
            raise ValueError("invalid token range")
        if start_token % self.block_size or limit % self.block_size:
            raise ValueError("prefix blocks must use block-aligned token ranges")
        if limit > len(token_ids):
            raise ValueError("token range exceeds supplied token IDs")

        parent = bytes.fromhex(self.model_fingerprint)
        result: list[PrefixBlock] = []
        for index, offset in enumerate(range(0, limit, self.block_size)):
            block = token_ids[offset : offset + self.block_size]
            encoded = bytearray(_PREFIX_DOMAIN)
            encoded.extend(parent)
            encoded.extend(_BLOCK_SIZE.pack(self.block_size))
            for token_id in block:
                if type(token_id) is not int or not 0 <= token_id < 2**64:
                    raise ValueError("token IDs must be unsigned 64-bit integers")
                encoded.extend(_TOKEN.pack(token_id))
            parent = hashlib.sha256(encoded).digest()
            block_end = offset + self.block_size
            if offset >= start_token:
                result.append(
                    PrefixBlock(
                        index=index,
                        start_token=offset,
                        end_token=block_end,
                        prefix_hash=parent.hex(),
                    )
                )
        return tuple(result)

    def storage_blocks(
        self,
        token_ids: tuple[int, ...] | list[int],
        *,
        start_token: int = 0,
        end_token: int | None = None,
    ) -> tuple[PrefixBlock, ...]:
        """Group consecutive vLLM blocks to reduce per-layer file count."""
        limit = (
            len(token_ids) - len(token_ids) % self.storage_chunk_tokens
            if end_token is None
            else end_token
        )
        if (
            start_token < 0
            or limit < start_token
            or start_token % self.storage_chunk_tokens
            or limit % self.storage_chunk_tokens
        ):
            raise ValueError("storage ranges must align to storage chunk boundaries")
        if limit > len(token_ids):
            raise ValueError("token range exceeds supplied token IDs")
        blocks = self.blocks(token_ids, end_token=limit)
        result: list[PrefixBlock] = []
        first_group = start_token // self.storage_chunk_tokens
        group_count = limit // self.storage_chunk_tokens
        for group_index in range(first_group, group_count):
            first_block = group_index * self.storage_chunk_blocks
            last_block = first_block + self.storage_chunk_blocks - 1
            result.append(
                PrefixBlock(
                    index=group_index,
                    start_token=first_block * self.block_size,
                    end_token=(last_block + 1) * self.block_size,
                    prefix_hash=blocks[last_block].prefix_hash,
                )
            )
        return tuple(result)

    def record_key(self, prefix_hash: str, layer_name: str) -> str:
        if len(prefix_hash) != 64 or any(
            char not in "0123456789abcdef" for char in prefix_hash
        ):
            raise ValueError("prefix_hash must be 64 lowercase hex characters")
        if not isinstance(layer_name, str) or not layer_name:
            raise ValueError("layer_name must be a non-empty string")
        layer_digest = hashlib.sha256(layer_name.encode("utf-8")).hexdigest()
        return (
            f"vllm:v1:{self.model_fingerprint}:"
            f"g{self.storage_chunk_blocks}:{prefix_hash}:{layer_digest}"
        )

    def longest_cached_prefix(
        self,
        store: RecordLookup,
        token_ids: tuple[int, ...] | list[int],
        layer_names: tuple[str, ...] | list[str],
        *,
        max_tokens: int | None = None,
    ) -> int:
        """Return the longest contiguous prefix with records for every layer."""
        if not layer_names:
            return 0
        limit = len(token_ids) if max_tokens is None else min(max_tokens, len(token_ids))
        limit -= limit % self.storage_chunk_tokens
        matched = 0
        for block in self.storage_blocks(token_ids, end_token=limit):
            if not all(
                store.contains(self.record_key(block.prefix_hash, layer))
                for layer in layer_names
            ):
                break
            matched = block.end_token
        return matched


def slot_mapping(
    block_ids: tuple[int, ...] | list[int],
    block_size: int,
    start_token: int,
    end_token: int,
) -> tuple[int, ...]:
    """Map logical token positions to vLLM's flattened block/offset slots."""
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if (
        start_token < 0
        or end_token < start_token
        or start_token % block_size
        or end_token % block_size
    ):
        raise ValueError("slot mapping range must be non-negative and block-aligned")
    if end_token > len(block_ids) * block_size:
        raise ValueError("block table does not cover the requested token range")
    slots: list[int] = []
    for token_pos in range(start_token, end_token):
        block_id = block_ids[token_pos // block_size]
        if type(block_id) is not int or block_id < 0:
            raise ValueError("vLLM block IDs must be non-negative integers")
        slots.append(block_id * block_size + token_pos % block_size)
    return tuple(slots)
