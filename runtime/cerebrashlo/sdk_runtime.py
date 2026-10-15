"""CerebrasHLO runtime — a thin wrapper over the Cerebras SdkRuntime.

There is no Cerebras XLA/PjRt backend (DESIGN.md §2), so CerebrasHLO owns its
runtime end to end. This P0 wrapper drives one compiled artifact: load,
host<->device memcpy, RPC launch, collect. It is the seed of the P1+ runtime.

Importable only inside the `cs_sdk` VM under `cs_python` — it imports the SDK's
`sdkruntimepybind`.
"""
import os

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=no-name-in-module
    SdkRuntime, MemcpyDataType, MemcpyOrder)

# numpy itemsize (bytes) -> memcpy element width
_MEMCPY_DTYPE = {
    4: MemcpyDataType.MEMCPY_32BIT,
    2: MemcpyDataType.MEMCPY_16BIT,
}


class CerebrasRuntime:
    """Drives one compiled CSL artifact on the WSE simulator or hardware.

    Usage::

        with CerebrasRuntime(artifact_dir) as rt:
            rt.h2d("A", tiles, w, h, elems_per_pe)
            rt.launch("main")
            out = rt.d2h("C", w, h, elems_per_pe)
    """

    def __init__(self, artifact_dir, cmaddr=None):
        self.artifact_dir = str(artifact_dir)
        # The simulator traces every tile's instructions, wavelet landings
        # and stalls to simfab_traces/ unless told not to: tens of GB for a
        # few hundred PEs, and most of the simulation time. Off unless
        # CEREBRASHLO_SIMFAB_TRACE=1 (only the simulator honours it).
        trace = os.environ.get("CEREBRASHLO_SIMFAB_TRACE") == "1"
        kwargs = {} if cmaddr or trace else {"suppress_simfab_trace": True}
        # Simulator worker threads (SDK default 16): CEREBRASHLO_SIMFAB_THREADS.
        # Small fabrics simulate fastest with one (a 17-tile program: 3.6 s
        # with 1 thread, 15.7 s with 16, on a 4-vCPU VM).
        threads = os.environ.get("CEREBRASHLO_SIMFAB_THREADS")
        if threads and not cmaddr:
            kwargs["simfab_numthreads"] = int(threads)
        self._runner = SdkRuntime(self.artifact_dir, cmaddr=cmaddr, **kwargs)
        self._loaded = False

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self):
        self.load()
        return self

    def __exit__(self, *_exc):
        self.stop()
        return False

    def load(self):
        """Load the artifact onto the device and start it."""
        self._runner.load()
        self._runner.run()
        self._loaded = True

    def stop(self):
        """Stop the device. Idempotent."""
        if self._loaded:
            self._runner.stop()
            self._loaded = False

    # -- data movement -----------------------------------------------------
    def h2d(self, symbol, tiles, w, h, elems_per_pe, x=0, y=0):
        """Copy a host array onto a `w x h` PE region whose top-left is (x, y)."""
        arr = np.ascontiguousarray(tiles).ravel()
        self._runner.memcpy_h2d(
            self._runner.get_id(symbol), arr, x, y, w, h, elems_per_pe,
            streaming=False, data_type=_MEMCPY_DTYPE[arr.itemsize],
            order=MemcpyOrder.ROW_MAJOR, nonblock=True)

    def d2h(self, symbol, w, h, elems_per_pe, dtype=np.float32, x=0, y=0):
        """Collect an array off a `w x h` PE region whose top-left is (x, y)."""
        out = np.zeros(w * h * elems_per_pe, dtype=dtype)
        self._runner.memcpy_d2h(
            out, self._runner.get_id(symbol), x, y, w, h, elems_per_pe,
            streaming=False, data_type=_MEMCPY_DTYPE[out.itemsize],
            order=MemcpyOrder.ROW_MAJOR, nonblock=False)
        return out

    # -- execution ---------------------------------------------------------
    def launch(self, fn, nonblock=False):
        """Invoke an exported device function by name (RPC)."""
        self._runner.launch(fn, nonblock=nonblock)
