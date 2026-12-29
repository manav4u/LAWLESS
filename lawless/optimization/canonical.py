"""One canonical byte representation for every manifest identity."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_bytes(value: Any) -> bytes:
    """Serialise a value so every producer and consumer agrees byte for byte."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    """SHA-256 of the canonical representation."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()
