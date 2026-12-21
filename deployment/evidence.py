"""Portable fingerprints for physical campaigns. Hashes detect drift, not forgery."""

import hashlib
import json
import math

import numpy as np

EVIDENCE_KINDS = ("physical", "simulated", "estimated", "unverified")


def strict_json(data):
    """JSON evidence must have a single interpretation, including nested fields."""

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate evidence key")
        return obj

    def finite(token):
        number = float(token)
        if not math.isfinite(number):
            raise ValueError("Nonfinite evidence value")
        return number

    return json.loads(data, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def codes(window, quant):
    return (
        np.clip(np.rint(window.T / quant["input_scale"]) + quant["input_zero_point"], -128, 127)
        .astype(np.int8)
        .tobytes()
    )


def sample_hash(samples, quant=None):
    if quant is not None:
        return digest([hashlib.sha256(codes(x, quant)).hexdigest() for x in samples])
    return hashlib.sha256(memoryview(np.ascontiguousarray(samples)).cast("B")).hexdigest()


def seal(report):
    """Bind the complete capture before transit, including raw errors and build options."""
    return dict(report, evidence_sha256=digest(report))
