"""Precision helpers for the CerebrasHLO §5.4 policy.

bf16 is widened to f32 on the device — lossless, since bf16 is a truncated
f32. The host side rounds inputs to bf16 precision and narrows bf16 outputs;
the device always computes in f32. NumPy has no native bf16, so bf16 values
are carried as f32 that has been rounded to bf16 precision.
"""
import numpy as np


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Round f32 values to bf16 precision (round-to-nearest-even), kept as f32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # RNE: the rounding bias depends on the lsb of the retained mantissa.
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + bias) & np.uint32(0xFFFF0000)).view(np.float32).copy()


def cast_host(x: np.ndarray, dtype: str) -> np.ndarray:
    """Apply a host dtype to data: f32 passes through, bf16 is rounded."""
    x = np.asarray(x, dtype=np.float32)
    return round_bf16(x) if dtype == "bf16" else x


# Per-dtype numeric-parity tolerance bands (DESIGN.md §5.4). bf16's band
# absorbs the ~1-ULP drift from narrowing the f32 device result.
TOLERANCE = {
    "f32": dict(rtol=1e-5, atol=1e-6),
    "bf16": dict(rtol=1e-2, atol=1e-2),
}
