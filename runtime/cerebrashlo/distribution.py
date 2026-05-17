"""SUMMA "cliff" tensor distribution for the WSE PE grid.

A logical matrix is tiled across an `h x w` grid of PEs; each PE holds its tile
column-major in local SRAM. This mirrors the layout the `gemm-collectives_2d`
SDK example expects.

This is P0-specific glue. At P1 it is subsumed by the Fabric dialect's
`dtensor` type, whose `layout` attribute expresses the same axis-to-PE mapping
declaratively (DESIGN.md §5.1).
"""
import numpy as np


def to_cliff(mat: np.ndarray, h: int, w: int) -> np.ndarray:
    """Distribute an `(h*rt, w*ct)` matrix to `(h, w, rt*ct)` per-PE tiles.

    Each PE's `rt x ct` tile is laid out column-major, matching the device
    side of the SUMMA kernel.
    """
    rows, cols = mat.shape
    if rows % h or cols % w:
        raise ValueError(f"matrix {mat.shape} not divisible by grid {h}x{w}")
    rt, ct = rows // h, cols // w
    return (mat.reshape(h, rt, w, ct)
               .transpose(0, 2, 3, 1)        # (h, w, ct, rt)
               .reshape(h, w, rt * ct))


def from_cliff(flat: np.ndarray, h: int, w: int, rt: int, ct: int) -> np.ndarray:
    """Reassemble per-PE output tiles into an `(h*rt, w*ct)` matrix.

    Inverse of `to_cliff`. The device stores each output tile as `rt x ct`
    column-major, i.e. flattened as `(ct, rt)`.
    """
    return (flat.reshape(h, w, ct, rt)
                .transpose(0, 3, 1, 2)        # (h, rt, w, ct)
                .reshape(h * rt, w * ct))
